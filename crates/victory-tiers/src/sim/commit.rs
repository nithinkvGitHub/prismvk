//! The commit account in the benchmark: the system's commit charge against
//! its limit, the rest of the system and the title moving under it, and our
//! pools of buffers kept for reuse (staging blocks, send memory, scratch
//! chunks, copy sources, snapshot buffers), and the rules that decide which
//! kept buffers to free when commit runs short.
//!
//! A buffer a pool needs and does not have is made (committed and faulted
//! in again); one made within 30 s of the pool freeing one is a remake: the
//! free gave back nothing that stayed given. Commit left under 0 is an
//! allocation that fails (VIctory: E_OUTOFMEMORY, a texture refused, a
//! pipeline not made). The made-up loads need no play.

use crate::{Line, Reading};

// (The ranked rule is `crate::policy::commit_cutoff`, the game's.)

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// A pool of buffers kept for reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolShape {
    pub name: &'static str,
    /// Each buffer's bytes.
    pub buffer: u64,
    /// The most kept spare (bytes); past it a buffer given back is freed.
    pub cap: u64,
    /// How today's rule trims it under pressure.
    pub trim: Trim,
}

/// How today's rule (VIctory's sweep under `residency::pressured`) trims a
/// pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trim {
    /// Spares given back 10 s or more ago are freed (send memory,
    /// snapshots: `commit::take_idle`).
    Idle,
    /// Spares down to this many bytes (staging, upload and shared blocks:
    /// one block; copy sources and scratch: 128 MiB).
    KeepBytes(u64),
}

/// VIctory's pools, as the 2026-11-29 logs' commit lines show them.
pub const POOLS: [PoolShape; 5] = [
    PoolShape {
        name: "staging blocks",
        buffer: 64 * MIB,
        cap: 8 * 64 * MIB,
        trim: Trim::KeepBytes(64 * MIB),
    },
    PoolShape {
        name: "send memory",
        buffer: 32 * MIB,
        cap: 768 * MIB,
        trim: Trim::Idle,
    },
    PoolShape {
        name: "scratch chunks",
        buffer: 16 * MIB,
        cap: GIB,
        trim: Trim::KeepBytes(128 * MIB),
    },
    PoolShape {
        name: "copy sources",
        buffer: 16 * MIB,
        cap: GIB,
        trim: Trim::KeepBytes(128 * MIB),
    },
    PoolShape {
        name: "snapshot buffers",
        buffer: 8 * MIB,
        cap: 512 * MIB,
        trim: Trim::Idle,
    },
];

/// One second of load.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CommitSecond {
    /// The system's commit limit, and what everything but our pools'
    /// buffers commits (the rest of the system, the title, the card's
    /// memory the driver charges, our other copies).
    pub limit: u64,
    pub other: u64,
    /// Buffers each pool has in use this second.
    pub in_use: Vec<u32>,
}

/// A load: its pools and seconds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CommitLoad {
    pub pools: Vec<PoolShape>,
    pub seconds: Vec<CommitSecond>,
}

/// A pool at a look, for a rule: the seconds its spares were given back
/// (oldest first).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Spares {
    pub given: Vec<u64>,
}

/// A rule freeing spares at a look, given commit left. Returns how many of
/// each pool's spares to free, the oldest given first.
pub trait CommitRule {
    fn name(&self) -> String;
    fn look(
        &mut self,
        second: u64,
        left: u64,
        pools: &[PoolShape],
        spares: &[Spares],
    ) -> Vec<usize>;
}

/// Today's rule (as one VIctory fork runs it: `residency`, the sweep's trims and a `commit` shed): pressure
/// begins under 4 GiB left and ends at 6 GiB; while pressed each pool is
/// trimmed its own way ([`Trim`]); under 2 GiB left every spare of every
/// pool is freed at once (`VICTORY_COMMIT_SHED`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Today {
    pressed: bool,
}

/// Pressure on commit left: under 4 GiB, until 6 GiB (`residency`).
pub const PRESSURE: Line = Line {
    begin: 4 * GIB,
    end: 6 * GIB,
};
/// The shed's line (`VICTORY_COMMIT_SHED_MB`).
pub const SHED: u64 = 2 * GIB;

impl CommitRule for Today {
    fn name(&self) -> String {
        "each pool's trim under pressure, everything under 2 GiB (now)".into()
    }
    fn look(
        &mut self,
        second: u64,
        left: u64,
        pools: &[PoolShape],
        spares: &[Spares],
    ) -> Vec<usize> {
        self.pressed = PRESSURE.over(self.pressed, Reading::left(left));
        if left < SHED {
            return spares.iter().map(|s| s.given.len()).collect();
        }
        if !self.pressed {
            return vec![0; pools.len()];
        }
        pools
            .iter()
            .zip(spares)
            .map(|(p, s)| match p.trim {
                Trim::Idle => s
                    .given
                    .iter()
                    .filter(|&&g| second.saturating_sub(g) >= 10)
                    .count(),
                Trim::KeepBytes(keep) => s.given.len().saturating_sub((keep / p.buffer) as usize),
            })
            .collect()
    }
}

/// The tiers' rule: freeing a spare helps only if what is left would
/// otherwise run out, and every spare freed and needed again is made again.
/// So: under [`SHED`] left everything, as today; under [`FLOOR`] as much as
/// brings it back to the floor (no more), the spares given back longest ago
/// first across every pool, never one given back this second; while pressed
/// ([`PRESSURE`]) only spares idle [`COLD_S`] or more (the cold ones).
#[derive(Clone, Copy, Debug, Default)]
pub struct Ranked {
    over: bool,
}

/// The tiers' floor: what the ranked rule keeps left.
pub const FLOOR: u64 = 2 * GIB + 512 * MIB;
/// A spare given back this long ago (seconds) is cold.
pub const COLD_S: u64 = 30;

impl CommitRule for Ranked {
    fn name(&self) -> String {
        "the coldest spares of every pool, only what keeps 2.5 GiB left (the tiers)".into()
    }
    fn look(
        &mut self,
        second: u64,
        left: u64,
        pools: &[PoolShape],
        spares: &[Spares],
    ) -> Vec<usize> {
        self.over = PRESSURE.over(self.over, Reading::left(left));
        // Under the shed's line every spare goes, as today: an allocation
        // about to fail outweighs any remake.
        if left < SHED {
            return spares.iter().map(|s| s.given.len()).collect();
        }
        let mut out = vec![0; pools.len()];
        if !self.over {
            return out;
        }
        let need = FLOOR.saturating_sub(left);
        // The game's rule (`policy::commit_cutoff`), in milliseconds: a
        // spare given back in second `g` counts as given at its start.
        let mut all: Vec<(u64, u64)> = spares
            .iter()
            .zip(pools)
            .flat_map(|(s, p)| s.given.iter().map(move |&g| (g * 1000, p.buffer)))
            .collect();
        let Some(cutoff) =
            crate::policy::commit_cutoff(&mut all, second * 1000, need, COLD_S * 1000)
        else {
            return out;
        };
        for (i, s) in spares.iter().enumerate() {
            out[i] = s.given.iter().filter(|&&g| g * 1000 <= cutoff).count();
        }
        out
    }
}

/// What making a buffer again costs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommitCosts {
    /// Committing it (a heap or a resource made, a wait to be resident).
    pub per_buffer_ms: f64,
    /// Faulting its pages in at first touch (GB/s).
    pub fault_gb_s: f64,
}

impl Default for CommitCosts {
    fn default() -> Self {
        CommitCosts {
            per_buffer_ms: 0.5,
            fault_gb_s: 4.0,
        }
    }
}

/// What a replay cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CommitReport {
    pub rule: String,
    pub seconds: usize,
    /// Seconds with commit left under 2 GiB, under 512 MiB, and under 0
    /// (allocations failing); the least left.
    pub under_2g: u64,
    pub under_512m: u64,
    pub failing: u64,
    pub least_left: i64,
    /// Buffers made and their bytes; of them made within 30 s of the pool
    /// freeing one (remakes) and their bytes; spares freed and their bytes.
    pub made: u64,
    pub made_bytes: u64,
    pub remade: u64,
    pub remade_bytes: u64,
    pub freed: u64,
    pub freed_bytes: u64,
    /// Our pools' commit: mean, most.
    pub ours_mean: f64,
    pub ours_most: u64,
    /// The time making buffers took, all and remakes alone (ms).
    pub make_ms: f64,
    pub remake_ms: f64,
}

/// Replays `load` against `rule`.
pub fn replay(load: &CommitLoad, rule: &mut dyn CommitRule, costs: CommitCosts) -> CommitReport {
    let n = load.pools.len();
    let mut in_use = vec![0u32; n];
    let mut spares: Vec<Spares> = vec![Spares::default(); n];
    // Per pool: the seconds of frees in the last 30 s (oldest first).
    let mut frees: Vec<std::collections::VecDeque<u64>> = vec![Default::default(); n];
    let mut r = CommitReport {
        rule: rule.name(),
        seconds: load.seconds.len(),
        least_left: i64::MAX,
        ..Default::default()
    };
    let mut ours_sum = 0f64;
    let ours = |in_use: &[u32], spares: &[Spares]| -> u64 {
        load.pools
            .iter()
            .enumerate()
            .map(|(i, p)| (u64::from(in_use[i]) + spares[i].given.len() as u64) * p.buffer)
            .sum()
    };
    for (t, second) in load.seconds.iter().enumerate() {
        let t = t as u64;
        for (i, p) in load.pools.iter().enumerate() {
            let want = second.in_use.get(i).copied().unwrap_or(0);
            while frees[i].front().is_some_and(|&f| t.saturating_sub(f) > 30) {
                frees[i].pop_front();
            }
            while in_use[i] < want {
                in_use[i] += 1;
                if spares[i].given.pop().is_some() {
                    continue;
                }
                r.made += 1;
                r.made_bytes += p.buffer;
                if frees[i].pop_front().is_some() {
                    r.remade += 1;
                    r.remade_bytes += p.buffer;
                }
            }
            while in_use[i] > want {
                in_use[i] -= 1;
                spares[i].given.push(t);
                // Past the cap: the oldest goes.
                if spares[i].given.len() as u64 * p.buffer > p.cap {
                    spares[i].given.remove(0);
                    frees[i].push_back(t);
                    r.freed += 1;
                    r.freed_bytes += p.buffer;
                }
            }
        }
        let left = |in_use: &[u32], spares: &[Spares]| {
            second.limit as i64 - (second.other + ours(in_use, spares)) as i64
        };
        let now_left = left(&in_use, &spares).max(0) as u64;
        let free = rule.look(t, now_left, &load.pools, &spares);
        for (i, k) in free.into_iter().enumerate() {
            let k = k.min(spares[i].given.len());
            spares[i].given.drain(..k);
            for _ in 0..k {
                frees[i].push_back(t);
            }
            r.freed += k as u64;
            r.freed_bytes += k as u64 * load.pools[i].buffer;
        }
        let after = left(&in_use, &spares);
        r.least_left = r.least_left.min(after);
        r.under_2g += u64::from(after < 2 * GIB as i64);
        r.under_512m += u64::from(after < 512 * MIB as i64);
        r.failing += u64::from(after < 0);
        let o = ours(&in_use, &spares);
        ours_sum += o as f64;
        r.ours_most = r.ours_most.max(o);
    }
    r.ours_mean = ours_sum / r.seconds.max(1) as f64;
    let ms = |n: u64, b: u64| {
        n as f64 * costs.per_buffer_ms + b as f64 / (costs.fault_gb_s * 1e9) * 1000.0
    };
    r.make_ms = ms(r.made, r.made_bytes);
    r.remake_ms = ms(r.remade, r.remade_bytes);
    r
}

/// A load made up to a shape, deterministic by seed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommitShape {
    pub seconds: usize,
    pub limit: u64,
    /// What the rest commits, at least and at most, and a burst on top
    /// (from, to, bytes: a build or another program starting).
    pub other: (u64, u64),
    pub burst: Option<(usize, usize, u64)>,
}

impl CommitShape {
    /// Commit left 10-12 GB: the control.
    pub const ROOMY: CommitShape = CommitShape {
        seconds: 300,
        limit: 77_000 * MIB,
        other: (63_000 * MIB, 64_500 * MIB),
        burst: None,
    };
    /// Commit left wandering about 1.5-5 GB with our pools' ~2 GB, as the
    /// 2026-11-29 20:07 log from 01:09 on (0.5-3 GB left at its worst).
    pub const TIGHT: CommitShape = CommitShape {
        seconds: 300,
        limit: 77_000 * MIB,
        other: (70_000 * MIB, 73_500 * MIB),
        burst: None,
    };
    /// Tight, and something else taking 3 GB for 40 s in the middle.
    pub const SQUEEZE: CommitShape = CommitShape {
        burst: Some((120, 160, 3_000 * MIB)),
        ..CommitShape::TIGHT
    };
    /// Tight, and something else taking 5 GB for 40 s: commit runs out.
    pub const CRUNCH: CommitShape = CommitShape {
        burst: Some((120, 160, 5_000 * MIB)),
        ..CommitShape::TIGHT
    };
}

/// Makes a load of `shape` from `seed` over [`POOLS`]: the rest's commit
/// wanders between its bounds; each pool's buffers in use rise and fall in
/// bursts (staging and sends with texture streaming, scratch with lists,
/// copy sources and snapshots now and then).
pub fn load(seed: u64, shape: &CommitShape) -> CommitLoad {
    let mut rng = seed | 1;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    // Per pool: the least and most in use, and the chance a second moves to
    // a new level (percent).
    let ranges: [(u32, u32, u64); 5] = [
        (1, 10, 15),
        (2, 20, 25),
        (8, 40, 30),
        (0, 12, 10),
        (0, 30, 8),
    ];
    let mut level: Vec<u32> = ranges.iter().map(|r| r.0).collect();
    let (lo, hi) = shape.other;
    let mut other = (lo + hi) / 2;
    let mut seconds = Vec::with_capacity(shape.seconds);
    for t in 0..shape.seconds {
        // The rest wanders by up to 200 MB a second, within its bounds.
        let step = (next() % (400 * MIB)) as i64 - (200 * MIB) as i64;
        other = (other as i64 + step).clamp(lo as i64, hi as i64) as u64;
        let burst = match shape.burst {
            Some((from, to, b)) if (from..to).contains(&t) => b,
            _ => 0,
        };
        for (i, &(min, max, move_chance)) in ranges.iter().enumerate() {
            if next() % 100 < move_chance {
                level[i] = min + (next() % u64::from(max - min + 1)) as u32;
            }
        }
        seconds.push(CommitSecond {
            limit: shape.limit,
            other: other + burst,
            in_use: level.clone(),
        });
    }
    CommitLoad {
        pools: POOLS.to_vec(),
        seconds,
    }
}

/// Reports of several seeds for each rule (`runs[rule][seed]`) as a
/// Markdown table of means, the first rule the baseline.
pub fn table(title: &str, shape: &CommitShape, runs: &[Vec<CommitReport>]) -> String {
    let gb = |b: f64| b / GIB as f64;
    let mean = |rs: &[CommitReport], f: &dyn Fn(&CommitReport) -> f64| {
        rs.iter().map(f).sum::<f64>() / rs.len().max(1) as f64
    };
    let seeds = runs.first().map_or(0, |r| r.len());
    let mut out = format!(
        "### {title}\n\n{} s; limit {:.1} GB; the rest {:.1}-{:.1} GB{}; means over {seeds} seeds\n\n| rule | s under 2 GiB \
         left | s under 512 MiB | s failing | least left GB | buffers made | made again ≤30 s after a free | time making \
         buffers | GB freed | our pools GB, mean | most |\n|---|---|---|---|---|---|---|---|---|---|---|\n",
        shape.seconds,
        gb(shape.limit as f64),
        gb(shape.other.0 as f64),
        gb(shape.other.1 as f64),
        shape.burst.map_or(String::new(), |(f, t, b)| format!(
            ", {:.1} GB more at {f}-{t} s",
            gb(b as f64)
        )),
    );
    let base = runs.first();
    for rs in runs {
        let vs = |f: &dyn Fn(&CommitReport) -> f64| {
            let (now, was) = (mean(rs, f), base.map_or(0.0, |b| mean(b, f)));
            if std::ptr::eq(rs, base.unwrap()) || was == 0.0 {
                String::new()
            } else {
                format!(" ({:+.0} %)", (now - was) / was * 100.0)
            }
        };
        out.push_str(&format!(
            "| {} | {:.1}{} | {:.1} | {:.1} | {:.2} | {:.0}{} | {:.0}{} | {:.0} ms{} | {:.1} | {:.2} | {:.2} |\n",
            rs.first().map_or("", |r| r.rule.as_str()),
            mean(rs, &|r| r.under_2g as f64),
            vs(&|r| r.under_2g as f64),
            mean(rs, &|r| r.under_512m as f64),
            mean(rs, &|r| r.failing as f64),
            mean(rs, &|r| r.least_left as f64) / GIB as f64,
            mean(rs, &|r| r.made as f64),
            vs(&|r| r.made as f64),
            mean(rs, &|r| r.remade as f64),
            vs(&|r| r.remade as f64),
            mean(rs, &|r| r.make_ms),
            vs(&|r| r.make_ms),
            gb(mean(rs, &|r| r.freed_bytes as f64)),
            gb(mean(rs, &|r| r.ours_mean)),
            gb(mean(rs, &|r| r.ours_most as f64)),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spares(given: &[u64]) -> Spares {
        Spares {
            given: given.to_vec(),
        }
    }

    #[test]
    fn today_trims_each_pool_its_way_and_sheds_everything_under_2_gib() {
        let pools = [POOLS[0], POOLS[1]];
        let s = [spares(&[1, 2, 3]), spares(&[1, 9, 20])];
        let mut rule = Today::default();
        // Roomy: nothing.
        assert_eq!(rule.look(25, 10 * GIB, &pools, &s), vec![0, 0]);
        // Pressed: staging down to one block, sends idle 10 s or more.
        assert_eq!(rule.look(25, 3 * GIB, &pools, &s), vec![2, 2]);
        // Under the shed's line: all.
        assert_eq!(rule.look(25, GIB, &pools, &s), vec![3, 3]);
    }

    #[test]
    fn the_ranked_rule_frees_the_cold_and_only_the_need_of_the_rest() {
        let pools = [POOLS[0], POOLS[1]];
        let s = [spares(&[1, 2, 50]), spares(&[1, 40, 59])];
        // Pressed with 3.5 GiB left: only the spares idle 30 s (given at 1, 2
        // and 1; at second 60).
        let mut rule = Ranked::default();
        assert_eq!(rule.look(60, 3 * GIB + GIB / 2, &pools, &s), vec![2, 1]);
        // 64 MiB under the floor: the cold ones cover it.
        assert_eq!(rule.look(60, FLOOR - 64 * MIB, &pools, &s), vec![2, 1]);
        // 200 MiB under it: the next oldest too (given at 40: 32 MiB, at
        // 50: 64 MiB) until the need is met.
        assert_eq!(rule.look(60, FLOOR - 200 * MIB, &pools, &s), vec![3, 2]);
        // Between the shed's line and the floor: not one given this second.
        let s = [spares(&[1, 2, 50]), spares(&[1, 40, 60])];
        assert_eq!(rule.look(60, SHED + MIB, &pools, &s), vec![3, 2]);
        // Under the shed's line: everything, as today.
        assert_eq!(rule.look(60, 0, &pools, &s), vec![3, 3]);
        // Roomy: nothing.
        let mut rule = Ranked::default();
        assert_eq!(rule.look(60, 10 * GIB, &pools, &s), vec![0, 0]);
    }

    #[test]
    fn with_room_no_rule_frees_and_squeezed_the_ranked_rule_remakes_less() {
        let roomy = load(3, &CommitShape::ROOMY);
        let a = replay(&roomy, &mut Today::default(), CommitCosts::default());
        let b = replay(&roomy, &mut Ranked::default(), CommitCosts::default());
        assert_eq!(
            (a.made, a.remade, a.under_2g),
            (b.made, b.remade, b.under_2g)
        );
        let squeeze = load(3, &CommitShape::SQUEEZE);
        let today = replay(&squeeze, &mut Today::default(), CommitCosts::default());
        let ranked = replay(&squeeze, &mut Ranked::default(), CommitCosts::default());
        assert!(today.under_2g > 0, "{today:?}");
        assert!(
            ranked.remade <= today.remade,
            "{ranked:?} against {today:?}"
        );
        assert_eq!(
            replay(&squeeze, &mut Ranked::default(), CommitCosts::default()),
            ranked,
            "deterministic"
        );
        let text = table(
            "squeeze",
            &CommitShape::SQUEEZE,
            &[vec![today], vec![ranked]],
        );
        assert!(text.contains("(now) |"), "{text}");
    }
}
