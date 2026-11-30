//! The card's account in the benchmark: textures placed in 64 MiB blocks
//! against the budget the system gives, a load that moves through areas of
//! play, and the rules that choose what to let go when the card is over.
//!
//! A texture let go leaves the card only when its block goes; one read
//! again after it was let go is uploaded again (a refault: it shows nothing,
//! or less, until then). The rules are the game's own code where it is in
//! this crate ([`block_covering`], [`Account`], [`Line`]).

use std::collections::HashMap;

use crate::policy::{Candidate, block_covering};
use crate::{Account, Ghosts, Heat, Holds, Line, Moment, Reading};

/// The pool's block (VIctory: a 64 MiB heap of textures).
pub const BLOCK: u64 = 64 << 20;
const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// One second of load on the card.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CardSecond {
    /// The budget the system gives, and the card's memory not ours to let
    /// go here (render targets, buffer copies, the driver's).
    pub budget: u64,
    pub other: u64,
    pub frames: u32,
    /// Textures read this second.
    pub used: Vec<u64>,
}

/// A load: its seconds and every texture's size.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CardLoad {
    pub seconds: Vec<CardSecond>,
    pub sizes: HashMap<u64, u64>,
}

/// The card at a look, for a rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardLook {
    pub second: u64,
    pub budget: u64,
    pub used: u64,
    /// Bytes free inside the blocks (the old rule weighs use less these).
    pub free_in_blocks: u64,
}

/// How idle textures are ranked for letting go, least worth keeping first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rank {
    /// By the last use (the guard now).
    LastUse,
    /// By how many of the last 44 s they were used, then the last use (LFU:
    /// keeps an area play has just left, lets go of what the area played
    /// now reads now and then).
    Frequency,
    /// By the second newest second they were used (LRU-2): read once lately
    /// counts as not read; read steadily until a while ago counts as that
    /// while ago.
    SecondLastUse,
    /// By how overdue they are against their own rhythm: seconds idle times
    /// the seconds of the last 44 they were used (idle 10 s after being
    /// read every second is overdue; idle 3 s after being read every fifth
    /// second is not), the most overdue first; none in the history: first
    /// of all.
    Overdue,
}

/// A rule choosing which idle textures to let go at a look.
pub trait CardRule {
    fn name(&self) -> String;
    /// How the idle textures handed to [`CardRule::choose`] are ranked
    /// (their `used`: less is let go first).
    fn rank(&self) -> Rank {
        Rank::LastUse
    }
    /// Whether a texture read again soon after being let go waits longer
    /// before it may go again (`crate::Holds`: 3 s idle, then 6, 12, 24 s;
    /// the rule that cut the windows' remakes).
    fn holds_refaults(&self) -> bool {
        false
    }
    /// With [`CardRule::holds_refaults`]: held textures are ranked last
    /// rather than kept out.
    fn hold_yields(&self) -> bool {
        false
    }
    /// Whether, while over, new textures are cut from the fullest block
    /// with room (so the emptiest blocks can empty).
    fn fullest_first(&self) -> bool {
        false
    }
    /// The keys of `idle` (textures idle 3 s or more) to let go, given the
    /// look and the live bytes of each block.
    fn choose(&mut self, look: &CardLook, idle: Vec<Candidate>, live: &[u64]) -> Vec<usize>;
    /// Whether the rule's account was over at its last look.
    fn over(&self) -> bool {
        false
    }
}

/// The old rule's need at a look (`crate`'s users: VIctory's
/// `vram_keep_below` around the texture queue's line, at most slot
/// eviction's 256 MiB a pass): the use less the free part of the blocks,
/// brought 5 % under a line of the budget less max(768 MiB, 1/20).
fn old_need(look: &CardLook) -> u64 {
    let line = look
        .budget
        .saturating_sub((768 * MIB).max(look.budget / 20));
    let weighed = look.used.saturating_sub(look.free_in_blocks);
    if weighed + 2 * look.budget / 100 > line {
        (weighed + 5 * look.budget / 100)
            .saturating_sub(line)
            .min(256 * MIB)
    } else {
        0
    }
}

/// The longest idle first until `need` bytes are taken.
fn oldest(mut idle: Vec<Candidate>, need: u64) -> Vec<usize> {
    idle.sort_by_key(|c| c.used);
    let mut taken = 0;
    idle.into_iter()
        .take_while(|c| {
            let more = taken < need;
            taken += c.bytes;
            more
        })
        .map(|c| c.at)
        .collect()
}

/// Before the guard: idle textures let go, the longest idle first, by the
/// weighed use (use less the free part of the blocks). A texture let go
/// gives its piece back to a block that stays.
#[derive(Clone, Copy, Debug, Default)]
pub struct KeepBelow;

impl CardRule for KeepBelow {
    fn name(&self) -> String {
        "idle textures by the weighed use (before the guard)".into()
    }
    fn choose(&mut self, look: &CardLook, idle: Vec<Candidate>, _: &[u64]) -> Vec<usize> {
        oldest(idle, old_need(look))
    }
}

/// A card budget guard (as one VIctory fork runs it, `budget.rs`): over within a margin
/// of the lowest budget of five looks, under at twice it; while over, whole
/// idle blocks first, then textures of their own, then the old rule's need,
/// at most 512 MiB and 1,024 textures past those a pass; new textures cut
/// from the fullest block. Idle textures are ranked by `rank` ([`Rank`]).
#[derive(Clone, Copy, Debug)]
pub struct Guard {
    account: Account,
    pub rank: Rank,
    /// [`CardRule::holds_refaults`].
    pub hold: bool,
    /// With `hold`: a texture held is still a candidate, ranked after every
    /// other, so the guard takes it when nothing else covers its need.
    pub yields: bool,
}

impl Guard {
    pub const fn new(rank: Rank) -> Self {
        Guard {
            account: Account::new(5),
            rank,
            hold: false,
            yields: false,
        }
    }

    /// Ranked by last use, textures read again soon after being let go held
    /// longer; `yields`: ranked last instead of kept out.
    pub const fn holding(yields: bool) -> Self {
        Guard {
            account: Account::new(5),
            rank: Rank::LastUse,
            hold: true,
            yields,
        }
    }
}

impl CardRule for Guard {
    fn holds_refaults(&self) -> bool {
        self.hold
    }
    fn hold_yields(&self) -> bool {
        self.yields
    }
    fn name(&self) -> String {
        if self.hold && self.yields {
            return "the guard, textures read again soon ranked last (the tiers)".into();
        }
        if self.hold {
            return "the guard, textures read again soon held out".into();
        }
        match self.rank {
            Rank::LastUse => "the budget guard (now: by last use)".into(),
            Rank::Frequency => "the guard by use count of 44 s (LFU)".into(),
            Rank::SecondLastUse => "the guard by second last use (LRU-2)".into(),
            Rank::Overdue => "the guard by how overdue against its own rhythm".into(),
        }
    }
    fn rank(&self) -> Rank {
        self.rank
    }
    fn fullest_first(&self) -> bool {
        true
    }
    fn over(&self) -> bool {
        self.account.state().over()
    }
    fn choose(&mut self, look: &CardLook, idle: Vec<Candidate>, live: &[u64]) -> Vec<usize> {
        let line = |budget: u64| Line::margin((budget / 40).max(256 * MIB));
        let l = self.account.look(
            Reading {
                limit: look.budget,
                used: look.used,
            },
            line,
            true,
            look.second,
            60,
        );
        let any = old_need(look);
        if !l.over {
            return oldest(idle, any);
        }
        block_covering(idle, live, BLOCK, l.need.min(512 * MIB), any, 1024).0
    }
}

/// What uploading a texture costs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CardCosts {
    /// Per texture (staging, a view, a slot made again), milliseconds.
    pub per_upload_ms: f64,
    /// Detiling and copying its bytes, GB/s.
    pub upload_gb_s: f64,
}

impl Default for CardCosts {
    fn default() -> Self {
        CardCosts {
            per_upload_ms: 0.05,
            upload_gb_s: 2.0,
        }
    }
}

/// What a replay of a load cost on the card.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CardReport {
    pub rule: String,
    pub seconds: usize,
    /// Seconds the card's use was over the budget the system gave, and the
    /// over bytes summed over those seconds (MB-seconds).
    pub over_seconds: u64,
    pub over_mb_s: f64,
    /// Use: mean and most.
    pub used_mean: f64,
    pub used_most: u64,
    /// Textures uploaded and their bytes; of them read again within 30 s of
    /// being let go (refaults: drawn without them until uploaded), and
    /// their bytes; textures let go and their bytes; blocks made.
    pub uploads: u64,
    pub upload_bytes: u64,
    pub refaults: u64,
    pub refault_bytes: u64,
    pub let_go: u64,
    pub let_go_bytes: u64,
    pub blocks_made: u64,
    /// The time uploading took, all and refaults alone (milliseconds).
    pub upload_ms: f64,
    pub refault_ms: f64,
}

/// The pool's blocks by live bytes, and textures of their own.
struct Blocks {
    live: Vec<Option<u64>>,
    own: u64,
    made: u64,
}

impl Blocks {
    fn count(&self) -> u64 {
        self.live.iter().filter(|b| b.is_some()).count() as u64
    }
    fn free_inside(&self) -> u64 {
        self.live.iter().flatten().map(|&l| BLOCK - l).sum()
    }
    /// Places `bytes`: its block, or `None` for an allocation of its own.
    fn place(&mut self, bytes: u64, fullest: bool) -> Option<usize> {
        if bytes > BLOCK / 2 {
            self.own += bytes;
            return None;
        }
        let fits = self
            .live
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.filter(|&l| l + bytes <= BLOCK).map(|l| (i, l)));
        let pick = if fullest {
            fits.max_by_key(|&(_, l)| l)
        } else {
            fits.min_by_key(|&(i, _)| i)
        };
        let i = match pick {
            Some((i, _)) => i,
            None => {
                self.made += 1;
                match self.live.iter().position(|b| b.is_none()) {
                    Some(i) => i,
                    None => {
                        self.live.push(None);
                        self.live.len() - 1
                    }
                }
            }
        };
        *self.live[i].get_or_insert(0) += bytes;
        Some(i)
    }
    fn free(&mut self, block: Option<usize>, bytes: u64) {
        match block {
            None => self.own -= bytes,
            Some(i) => {
                let l = self.live[i].as_mut().expect("a live block");
                *l -= bytes;
                if *l == 0 {
                    self.live[i] = None;
                }
            }
        }
    }
    fn live(&self) -> Vec<u64> {
        self.live.iter().map(|b| b.unwrap_or(0)).collect()
    }
}

/// Replays `load` against `rule`.
pub fn replay(load: &CardLoad, rule: &mut dyn CardRule, costs: CardCosts) -> CardReport {
    const IDLE_MS: u64 = 3_000;
    const IDLE_FRAMES: u64 = 4;
    struct Held {
        heat: Heat,
        block: Option<usize>,
    }
    let mut held: HashMap<u64, Held> = HashMap::new();
    let mut blocks = Blocks {
        live: Vec::new(),
        own: 0,
        made: 0,
    };
    let mut ghosts = Ghosts::new(1 << 20, 30_000);
    let mut holds = Holds::new(1 << 20, 3);
    let hold = rule.holds_refaults();
    let yields = rule.hold_yields();
    let mut r = CardReport {
        rule: rule.name(),
        seconds: load.seconds.len(),
        ..Default::default()
    };
    let (mut frames, mut used_sum) = (0u64, 0f64);
    for (t, second) in load.seconds.iter().enumerate() {
        let t = t as u64;
        let now = Moment::at(frames, t * 1000);
        let fullest = rule.fullest_first() && rule.over();
        for key in &second.used {
            if let Some(h) = held.get(key) {
                h.heat.used_at(now);
                continue;
            }
            let bytes = load.sizes.get(key).copied().unwrap_or(0);
            r.uploads += 1;
            r.upload_bytes += bytes;
            let back = ghosts.made(*key, now).is_some();
            if back {
                r.refaults += 1;
                r.refault_bytes += bytes;
            }
            if hold {
                holds.made(*key, back);
            }
            let block = blocks.place(bytes, fullest);
            held.insert(
                *key,
                Held {
                    heat: Heat::new(now),
                    block,
                },
            );
        }
        frames += u64::from(second.frames.max(1));
        let at = Moment::at(frames, (t + 1) * 1000);
        ghosts.expire(at);
        let use_now = |b: &Blocks| second.other + b.count() * BLOCK + b.own;
        let look = CardLook {
            second: t,
            budget: second.budget,
            used: use_now(&blocks),
            free_in_blocks: blocks.free_inside(),
        };
        let mut idle: Vec<Candidate> = held
            .iter()
            .filter(|(key, h)| {
                h.heat.idle(
                    at,
                    if hold && !yields {
                        IDLE_MS << holds.get(**key)
                    } else {
                        IDLE_MS
                    },
                    IDLE_FRAMES,
                )
            })
            .map(|(&key, h)| {
                let held_back =
                    hold && yields && !h.heat.idle(at, IDLE_MS << holds.get(key), IDLE_FRAMES);
                let last = h.heat.last().0 & 0xffff_ffff;
                let used = match rule.rank() {
                    Rank::LastUse => last,
                    Rank::Frequency => (u64::from(h.heat.seen(at).used) << 32) | last,
                    Rank::SecondLastUse => {
                        let second = h
                            .heat
                            .used_nth_ago(at, 2)
                            .map_or(0, |ago| at.second().saturating_sub(u64::from(ago)));
                        (second << 32) | last
                    }
                    Rank::Overdue => {
                        let (idle_ms, _) = at.since(h.heat.last());
                        let count = u64::from(h.heat.seen(at).used);
                        // Idle seconds (tenths) times reads in 44 s: more is
                        // more overdue, so less is kept.
                        let overdue = if count == 0 {
                            u64::MAX >> 1
                        } else {
                            (idle_ms / 100) * count
                        };
                        (u64::MAX >> 1).saturating_sub(overdue)
                    }
                };
                // Held back: after every other in the rules' sorts.
                let used = if held_back { used | (1 << 63) } else { used };
                Candidate {
                    at: key as usize,
                    used,
                    bytes: load.sizes.get(&key).copied().unwrap_or(0),
                    block: h.block,
                }
            })
            .collect();
        // In key order: the map's order is not the same from run to run, and
        // ties in the rules' sorts would follow it.
        idle.sort_unstable_by_key(|c| c.at);
        let mut victims = rule.choose(&look, idle, &blocks.live());
        victims.sort_unstable();
        for key in victims {
            let key = key as u64;
            if let Some(h) = held.remove(&key) {
                let bytes = load.sizes.get(&key).copied().unwrap_or(0);
                blocks.free(h.block, bytes);
                ghosts.let_go(key, bytes, 0, at);
                r.let_go += 1;
                r.let_go_bytes += bytes;
            }
        }
        let used = use_now(&blocks);
        used_sum += used as f64;
        r.used_most = r.used_most.max(used);
        if used > second.budget {
            r.over_seconds += 1;
            r.over_mb_s += (used - second.budget) as f64 / MIB as f64;
        }
    }
    r.blocks_made = blocks.made;
    r.used_mean = used_sum / r.seconds.max(1) as f64;
    let ms = |n: u64, b: u64| {
        n as f64 * costs.per_upload_ms + b as f64 / (costs.upload_gb_s * 1e9) * 1000.0
    };
    r.upload_ms = ms(r.uploads, r.upload_bytes);
    r.refault_ms = ms(r.refaults, r.refault_bytes);
    r
}

/// A load made up to a shape, deterministic by seed: no play needed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub seconds: usize,
    /// The budget the system gives (bytes), and from when to when (seconds)
    /// it is cut to `cut` (the system giving room to other programs).
    pub budget: u64,
    pub cut: Option<(usize, usize, u64)>,
    /// The card's memory not ours to let go (render targets, buffer copies,
    /// the driver's).
    pub other: u64,
    /// Areas of play: how many, each one's textures' bytes, how long play
    /// stays in one (seconds, at least and at most), and how long two
    /// overlap while moving on.
    pub areas: usize,
    pub area_bytes: u64,
    pub stay: (u64, u64),
    pub overlap: u64,
    /// Textures read everywhere (the interface, the player).
    pub everywhere: u64,
}

impl Shape {
    /// Play moving through areas at full budget (the 2026-11-29 14:58 log:
    /// 14.3 GB budget, 8.3 GB of targets, copies and the rest, 4.5-6.9 GB
    /// of texture blocks).
    pub const STREAMING: Shape = Shape {
        seconds: 300,
        budget: 14_300 * MIB,
        cut: None,
        other: 8_300 * MIB,
        areas: 6,
        area_bytes: 4_500 * MIB,
        stay: (40, 60),
        overlap: 10,
        everywhere: 512 * MIB,
    };
    /// The same, with the budget cut to 12.6 GB for 90 s (that log at
    /// 20:05-20:08).
    pub const BUDGET_CUT: Shape = Shape {
        cut: Some((100, 190, 12_600 * MIB)),
        ..Shape::STREAMING
    };
    /// Play staying in one smaller area: everything fits, well under the
    /// texture queue's line (the control: no rule should act).
    pub const STEADY: Shape = Shape {
        areas: 1,
        area_bytes: 3_000 * MIB,
        stay: (300, 300),
        ..Shape::STREAMING
    };
}

/// Makes a load of `shape` from `seed`: textures of 64 KiB to 16 MiB; in
/// an area seven in ten are read nearly every second and three in ten now
/// and then; areas follow one another with an overlap.
pub fn load(seed: u64, shape: &Shape) -> CardLoad {
    let mut rng = seed | 1;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    const SIZES: [u64; 9] = [
        64 << 10,
        64 << 10,
        128 << 10,
        256 << 10,
        512 << 10,
        1 << 20,
        2 << 20,
        4 << 20,
        16 << 20,
    ];
    let mut load = CardLoad::default();
    let mut key = 0x1000u64;
    // Each set: its textures, and how often each is read (percent a second).
    let mut make_set = |bytes: u64, load: &mut CardLoad, next: &mut dyn FnMut() -> u64| {
        let mut set = Vec::new();
        let mut total = 0;
        while total < bytes {
            let size = SIZES[(next() % SIZES.len() as u64) as usize];
            let often = if next() % 10 < 7 { 95 } else { 20 };
            key += 0x1000;
            load.sizes.insert(key, size);
            set.push((key, often));
            total += size;
        }
        set
    };
    let everywhere = make_set(shape.everywhere, &mut load, &mut next);
    let areas: Vec<_> = (0..shape.areas.max(1))
        .map(|_| make_set(shape.area_bytes, &mut load, &mut next))
        .collect();
    // When each area is played: [from, to) seconds, with overlaps.
    let mut spans = Vec::new();
    let mut at = 0u64;
    let mut a = 0usize;
    while (at as usize) < shape.seconds {
        let stay = shape.stay.0 + next() % (shape.stay.1 - shape.stay.0 + 1);
        spans.push((a % areas.len(), at, at + stay + shape.overlap));
        at += stay;
        a += 1;
    }
    for t in 0..shape.seconds {
        let budget = match shape.cut {
            Some((from, to, cut)) if (from..to).contains(&t) => cut,
            _ => shape.budget,
        };
        let mut used = Vec::new();
        let mut read = |set: &[(u64, u64)], next: &mut dyn FnMut() -> u64| {
            for &(k, often) in set {
                if next() % 100 < often {
                    used.push(k);
                }
            }
        };
        read(&everywhere, &mut next);
        for &(area, from, to) in &spans {
            if (from..to).contains(&(t as u64)) {
                read(&areas[area], &mut next);
            }
        }
        used.sort_unstable();
        used.dedup();
        load.seconds.push(CardSecond {
            budget,
            other: shape.other,
            frames: 20,
            used,
        });
    }
    load
}

/// Reports of several seeds for each rule (`runs[rule][seed]`) as a
/// Markdown table of means, the first rule the baseline.
pub fn table(title: &str, shape: &Shape, runs: &[Vec<CardReport>]) -> String {
    let gb = |b: f64| b / GIB as f64;
    let mean = |rs: &[CardReport], f: &dyn Fn(&CardReport) -> f64| {
        rs.iter().map(f).sum::<f64>() / rs.len().max(1) as f64
    };
    let range = |rs: &[CardReport], f: &dyn Fn(&CardReport) -> f64| {
        let v: Vec<f64> = rs.iter().map(f).collect();
        (
            v.iter().cloned().fold(f64::INFINITY, f64::min),
            v.iter().cloned().fold(0.0, f64::max),
        )
    };
    let seeds = runs.first().map_or(0, |r| r.len());
    let mut out = format!(
        "### {title}\n\n{} s; budget {:.1} GB{}; other card memory {:.1} GB; {} areas of {:.1} GB; means over {seeds} seeds \
         (refaults: least-most)\n\n| rule | seconds over the budget | GB-s over | refaults (read again ≤30 s after let go) | GB \
         uploaded | time uploading | GB let go | blocks made | GB used, mean | most |\n|---|---|---|---|---|---|---|---|---|---|\n",
        shape.seconds,
        gb(shape.budget as f64),
        shape.cut.map_or(String::new(), |(f, t, c)| format!(
            ", cut to {:.1} GB at {f}-{t} s",
            gb(c as f64)
        )),
        gb(shape.other as f64),
        shape.areas,
        gb(shape.area_bytes as f64),
    );
    let base = runs.first();
    for rs in runs {
        let vs = |f: &dyn Fn(&CardReport) -> f64| {
            let (now, was) = (mean(rs, f), base.map_or(0.0, |b| mean(b, f)));
            if std::ptr::eq(rs, base.unwrap()) || was == 0.0 {
                String::new()
            } else {
                format!(" ({:+.0} %)", (now - was) / was * 100.0)
            }
        };
        let (lo, hi) = range(rs, &|r| r.refaults as f64);
        out.push_str(&format!(
            "| {} | {:.0}{} | {:.0}{} | {:.0} ({lo:.0}-{hi:.0}){} | {:.1}{} | {:.0} ms{} | {:.1} | {:.0} | {:.2} | {:.2} |\n",
            rs.first().map_or("", |r| r.rule.as_str()),
            mean(rs, &|r| r.over_seconds as f64),
            vs(&|r| r.over_seconds as f64),
            mean(rs, &|r| r.over_mb_s / 1024.0),
            vs(&|r| r.over_mb_s),
            mean(rs, &|r| r.refaults as f64),
            vs(&|r| r.refaults as f64),
            gb(mean(rs, &|r| r.upload_bytes as f64)),
            vs(&|r| r.upload_bytes as f64),
            mean(rs, &|r| r.upload_ms),
            vs(&|r| r.upload_ms),
            gb(mean(rs, &|r| r.let_go_bytes as f64)),
            mean(rs, &|r| r.blocks_made as f64),
            gb(mean(rs, &|r| r.used_mean)),
            gb(mean(rs, &|r| r.used_most as f64)),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_given_back_only_when_empty_and_the_fullest_is_cut_from() {
        let mut b = Blocks {
            live: Vec::new(),
            own: 0,
            made: 0,
        };
        let x = b.place(30 * MIB, false);
        let y = b.place(30 * MIB, false);
        assert_eq!((x, y, b.count()), (Some(0), Some(0), 1));
        let z = b.place(30 * MIB, false);
        assert_eq!((z, b.count(), b.made), (Some(1), 2, 2));
        assert_eq!(b.place(40 * MIB, false), None, "past half a block: its own");
        // First fit takes block 0's room; the fullest first takes block 0
        // too (60 MiB live, 4 free) for a small piece.
        assert_eq!(b.place(MIB, true), Some(0));
        b.free(x, 30 * MIB);
        assert_eq!(b.count(), 2, "a piece given back: the block stays");
        b.free(y, 30 * MIB);
        b.free(Some(0), MIB);
        assert_eq!(b.count(), 1);
        assert_eq!(b.free_inside(), BLOCK - 30 * MIB);
    }

    #[test]
    fn at_full_budget_in_one_area_no_rule_lets_anything_go() {
        let load = load(3, &Shape::STEADY);
        for rule in [
            &mut KeepBelow as &mut dyn CardRule,
            &mut Guard::new(Rank::LastUse),
            &mut Guard::new(Rank::Frequency),
            &mut Guard::new(Rank::SecondLastUse),
            &mut Guard::new(Rank::Overdue),
            &mut Guard::holding(false),
            &mut Guard::holding(true),
        ] {
            let r = replay(&load, rule, CardCosts::default());
            assert_eq!((r.over_seconds, r.refaults), (0, 0), "{r:?}");
        }
    }

    #[test]
    fn a_replay_is_the_same_every_time() {
        let load = load(11, &Shape::STREAMING);
        let one = replay(&load, &mut Guard::new(Rank::LastUse), CardCosts::default());
        let two = replay(&load, &mut Guard::new(Rank::LastUse), CardCosts::default());
        assert_eq!(one, two);
    }

    #[test]
    fn counting_uses_keeps_an_area_play_has_left_and_refaults_more_than_the_last_use() {
        // LFU's failure on streaming loads, which ruled out ranking the
        // guard's victims by heat.
        let load = load(13, &Shape::STREAMING);
        let last = replay(&load, &mut Guard::new(Rank::LastUse), CardCosts::default());
        let lfu = replay(
            &load,
            &mut Guard::new(Rank::Frequency),
            CardCosts::default(),
        );
        assert!(
            lfu.refaults > last.refaults * 3 / 2,
            "{lfu:?} against {last:?}"
        );
    }

    #[test]
    fn with_the_budget_cut_the_guard_keeps_the_card_nearer_its_budget() {
        let load = load(5, &Shape::BUDGET_CUT);
        let before = replay(&load, &mut KeepBelow, CardCosts::default());
        let guard = replay(&load, &mut Guard::new(Rank::LastUse), CardCosts::default());
        assert!(before.over_seconds > 0, "{before:?}");
        assert!(
            guard.over_mb_s < before.over_mb_s,
            "{guard:?} against {before:?}"
        );
        let text = table("cut", &Shape::BUDGET_CUT, &[vec![before], vec![guard]]);
        assert!(
            text.contains("| idle textures by the weighed use (before the guard) |"),
            "{text}"
        );
    }
}
