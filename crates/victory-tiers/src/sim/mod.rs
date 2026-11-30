//! A benchmark for tiering rules: a workload (what the guest used, second
//! by second, and the host's idle time each second) replayed against a
//! rule, deterministically, with what it cost: copies made, copies made
//! again soon after being let go (refaults), bytes copied, memory held.
//!
//! The same workload against two rules is a before/after. Workloads come
//! from a trace recorded in play ([`Trace::parse`], the format below) or
//! are made up to a shape ([`synthetic`]). Nothing here runs a GPU: the
//! cost of making a copy is a parameter ([`Costs`]), measured elsewhere.
//!
//! Trace format, one record a line:
//!
//! ```text
//! victory-tiers trace 1
//! s <ms> <frames> <idle_ms>   a second's look: the host's idle time then
//! m <key> <bytes>             a copy made (its size)
//! u <key>                     a copy used, the first time this second
//! g <key>                     a copy let go by the recorded run's rule
//! ```
//!
//! Keys are hex. Uses and makes belong to the second whose look comes next.

pub mod card;
pub mod commit;

use std::collections::{HashMap, HashSet};

use crate::{Ghosts, Heat, Holds, IdleRule, Moment};

/// What a workload asks of the copies in one second.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Second {
    /// The host's idle time at this second's look (milliseconds).
    pub idle_ms: u64,
    /// Frames begun in this second.
    pub frames: u32,
    /// The copies used in it (each once).
    pub used: Vec<u64>,
}

/// A workload: its seconds and every copy's size.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trace {
    pub seconds: Vec<Second>,
    pub sizes: HashMap<u64, u64>,
    /// Copies the recorded run let go (0 for made-up workloads), to check a
    /// replay of that run's rule against.
    pub recorded_let_go: u64,
}

impl Trace {
    /// Reads a trace in the format above. Lines it does not know are
    /// skipped; a use before any look belongs to the first second.
    pub fn parse(text: &str) -> Result<Trace, String> {
        let mut lines = text.lines();
        match lines.next() {
            Some(head) if head.trim() == "victory-tiers trace 1" => {}
            other => return Err(format!("not a victory-tiers trace 1: {other:?}")),
        }
        let mut t = Trace::default();
        let mut pending = Second::default();
        let mut seen: HashSet<u64> = HashSet::new();
        let mut last_frames = None;
        let hex = |s: Option<&str>, n: usize| -> Result<u64, String> {
            let s = s.ok_or_else(|| format!("line {n}: a field is missing"))?;
            u64::from_str_radix(s.trim_start_matches("0x"), 16)
                .map_err(|e| format!("line {n}: {e}"))
        };
        let dec = |s: Option<&str>, n: usize| -> Result<u64, String> {
            s.ok_or_else(|| format!("line {n}: a field is missing"))?
                .parse::<u64>()
                .map_err(|e| format!("line {n}: {e}"))
        };
        for (i, line) in lines.enumerate() {
            let n = i + 2;
            let mut f = line.split_ascii_whitespace();
            match f.next() {
                Some("s") => {
                    let _ms = dec(f.next(), n)?;
                    let frames = dec(f.next(), n)?;
                    pending.idle_ms = dec(f.next(), n)?;
                    pending.frames =
                        last_frames.map_or(0, |l: u64| frames.saturating_sub(l)) as u32;
                    last_frames = Some(frames);
                    t.seconds.push(std::mem::take(&mut pending));
                    seen.clear();
                }
                Some("m") => {
                    let key = hex(f.next(), n)?;
                    t.sizes.insert(key, dec(f.next(), n)?);
                    if seen.insert(key) {
                        pending.used.push(key);
                    }
                }
                Some("u") => {
                    let key = hex(f.next(), n)?;
                    if seen.insert(key) {
                        pending.used.push(key);
                    }
                }
                Some("g") => t.recorded_let_go += 1,
                _ => {}
            }
        }
        // The first look's frame count is unknown: as the next one.
        if let (Some(first), Some(second)) = (
            t.seconds.first().map(|s| s.frames),
            t.seconds.get(1).map(|s| s.frames),
        ) && first == 0
        {
            t.seconds[0].frames = second;
        }
        Ok(t)
    }

    /// Seconds whose idle time is under `ms` (memory pressure).
    pub fn pressed_seconds(&self, ms: u64) -> usize {
        self.seconds.iter().filter(|s| s.idle_ms < ms).count()
    }
}

/// A rule deciding how long an idle copy is kept.
pub trait Policy {
    fn name(&self) -> String;
    /// The idle time for a copy, given the host's (`base`), the copy's heat
    /// read now, and its steps in [`Holds`].
    fn idle_ms(&self, base: u64, used_seconds: u32, back: u8) -> u64;
}

/// The host's idle time alone: VIctory's windows before the tiers.
#[derive(Clone, Copy, Debug)]
pub struct HostIdle;

impl Policy for HostIdle {
    fn name(&self) -> String {
        "the host's idle time (before)".into()
    }
    fn idle_ms(&self, base: u64, _: u32, _: u8) -> u64 {
        base
    }
}

impl Policy for IdleRule {
    fn name(&self) -> String {
        let heat = if self.hot_seconds > 44 {
            "heat: none".to_owned()
        } else {
            format!(
                "heat: in use at {} of 44 s, {} s",
                self.hot_seconds,
                self.floor_ms / 1000
            )
        };
        let back = if self.hold_most_ms == 0 {
            "refaults: none".to_owned()
        } else {
            format!(
                "refaults: made again soon, up to {} s",
                self.hold_most_ms / 1000
            )
        };
        format!("{heat}; {back}")
    }
    fn idle_ms(&self, base: u64, used_seconds: u32, back: u8) -> u64 {
        IdleRule::idle_ms(self, base, used_seconds, back).0
    }
}

/// What making a copy costs, to turn counts into time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    /// Fixed per copy made: creating its buffer and waiting for it to be
    /// resident (milliseconds).
    pub per_copy_ms: f64,
    /// Copying its bytes the first time (GB/s).
    pub copy_gb_s: f64,
}

impl Default for Costs {
    /// VIctory's windows: 1-3 ms to make a buffer and wait for it to be
    /// resident (`shadow::loose_apart`'s measurement), copies at ~5 GB/s.
    fn default() -> Self {
        Costs {
            per_copy_ms: 2.0,
            copy_gb_s: 5.0,
        }
    }
}

/// What a replay cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    pub policy: String,
    pub seconds: usize,
    /// Copies made, and their bytes; of them made again within 30 s of a
    /// let-go (refaults), and their bytes; copies let go.
    pub made: u64,
    pub made_bytes: u64,
    pub refaults: u64,
    pub refault_bytes: u64,
    pub let_go: u64,
    /// Bytes held: mean over all seconds, the most, and the mean over the
    /// seconds under pressure (idle time under 10 s).
    pub held_mean: f64,
    pub held_most: u64,
    pub held_mean_pressed: f64,
    /// The time making copies took, at [`Costs`] (milliseconds), all and
    /// refaults alone.
    pub make_ms: f64,
    pub refault_ms: f64,
    /// Of the seconds of the last 44, those the copies held were used in,
    /// on average over every look (how hot the workload is).
    pub used_of_44: f64,
}

/// Replays `trace` against `policy`: a copy used and not held is made (a
/// refault if let go within 30 s); at each second's look a copy not used
/// since the policy's idle time (and 4 frames) is let go.
pub fn replay(trace: &Trace, policy: &dyn Policy, costs: Costs) -> Report {
    const IDLE_FRAMES: u64 = 4;
    let mut held: HashMap<u64, Heat> = HashMap::new();
    let mut ghosts = Ghosts::new(1 << 20, 30_000);
    let mut holds = Holds::new(1 << 20, 3);
    let mut r = Report {
        policy: policy.name(),
        seconds: trace.seconds.len(),
        ..Default::default()
    };
    let (mut frames, mut bytes_held) = (0u64, 0u64);
    let (mut sum, mut sum_pressed, mut pressed) = (0f64, 0f64, 0usize);
    let (mut used_sum, mut used_n) = (0f64, 0u64);
    let size = |key: &u64| trace.sizes.get(key).copied().unwrap_or(0);
    let mut gone = Vec::new();
    for (t, second) in trace.seconds.iter().enumerate() {
        let t = t as u64;
        let now = Moment::at(frames, t * 1000);
        for key in &second.used {
            if let Some(heat) = held.get(key) {
                heat.used_at(now);
                continue;
            }
            let bytes = size(key);
            let back = ghosts.made(*key, now).is_some();
            holds.made(*key, back);
            r.made += 1;
            r.made_bytes += bytes;
            if back {
                r.refaults += 1;
                r.refault_bytes += bytes;
            }
            held.insert(*key, Heat::new(now));
            bytes_held += bytes;
        }
        frames += u64::from(second.frames.max(1));
        let look = Moment::at(frames, (t + 1) * 1000);
        ghosts.expire(look);
        gone.clear();
        for (key, heat) in &held {
            let seen = heat.seen(look);
            used_sum += f64::from(seen.used);
            used_n += 1;
            let ms = policy.idle_ms(second.idle_ms, seen.used, holds.get(*key));
            if heat.idle(look, ms, IDLE_FRAMES) {
                gone.push(*key);
            }
        }
        gone.sort_unstable();
        for key in &gone {
            held.remove(key);
            let bytes = size(key);
            bytes_held -= bytes;
            ghosts.let_go(*key, bytes, 0, look);
            r.let_go += 1;
        }
        sum += bytes_held as f64;
        r.held_most = r.held_most.max(bytes_held);
        if second.idle_ms < 10_000 {
            sum_pressed += bytes_held as f64;
            pressed += 1;
        }
    }
    r.held_mean = sum / r.seconds.max(1) as f64;
    r.held_mean_pressed = sum_pressed / pressed.max(1) as f64;
    let ms = |n: u64, bytes: u64| {
        n as f64 * costs.per_copy_ms + bytes as f64 / (costs.copy_gb_s * 1e9) * 1000.0
    };
    r.make_ms = ms(r.made, r.made_bytes);
    r.refault_ms = ms(r.refaults, r.refault_bytes);
    r.used_of_44 = used_sum / used_n.max(1) as f64;
    r
}

/// Reports as a Markdown table, the first row the baseline the others are
/// compared with.
pub fn table(title: &str, trace: &Trace, reports: &[Report]) -> String {
    let gb = |b: f64| b / f64::from(1u32 << 30);
    let mut out = format!(
        "### {title}\n\n{} s, {} of them under memory pressure (idle time under 10 s); {} copies, {:.1} GB; held copies used {:.1} \
         of the last 44 s on average{}\n\n| rule | made | made again within 30 s | GB copied | time making copies | GB held, mean | \
         under pressure | most |\n|---|---|---|---|---|---|---|---|\n",
        trace.seconds.len(),
        trace.pressed_seconds(10_000),
        trace.sizes.len(),
        gb(trace.sizes.values().sum::<u64>() as f64),
        reports.first().map_or(0.0, |r| r.used_of_44),
        if trace.recorded_let_go > 0 {
            format!("; the recorded run let go of {}", trace.recorded_let_go)
        } else {
            String::new()
        },
    );
    let base = reports.first();
    for r in reports {
        let vs = |now: f64, was: f64| {
            if std::ptr::eq(r, base.unwrap()) || was == 0.0 {
                String::new()
            } else {
                format!(" ({:+.0} %)", (now - was) / was * 100.0)
            }
        };
        let b = base.unwrap();
        out.push_str(&format!(
            "| {} | {}{} | {}{} | {:.2}{} | {:.0} ms{} | {:.2}{} | {:.2}{} | {:.2} |\n",
            r.policy,
            r.made,
            vs(r.made as f64, b.made as f64),
            r.refaults,
            vs(r.refaults as f64, b.refaults as f64),
            gb(r.made_bytes as f64),
            vs(r.made_bytes as f64, b.made_bytes as f64),
            r.make_ms,
            vs(r.make_ms, b.make_ms),
            gb(r.held_mean),
            vs(r.held_mean, b.held_mean),
            gb(r.held_mean_pressed),
            vs(r.held_mean_pressed, b.held_mean_pressed),
            gb(r.held_most as f64),
        ));
    }
    out
}

/// Workloads made up to a shape, deterministic by seed.
pub mod synthetic {
    use super::{Second, Trace};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// In `[low, high]`.
        fn range(&mut self, low: u64, high: u64) -> u64 {
            low + self.next() % (high - low + 1)
        }
        fn chance(&mut self, percent: u64) -> bool {
            self.next() % 100 < percent
        }
    }

    /// The host's idle time each second: `phases` of (seconds, idle ms).
    pub fn idle(phases: &[(usize, u64)]) -> Vec<u64> {
        phases
            .iter()
            .flat_map(|&(n, ms)| std::iter::repeat_n(ms, n))
            .collect()
    }

    /// VIctory's windows outside buffers in a play stretch, shaped on the
    /// 2026-11-29 20:07 log (800-900 windows of 6 MiB, used 24 of every 44
    /// seconds on average): `windows` copies of 6 MiB, of which three in ten
    /// are used every second, nearly half in bursts of 2-8 s with gaps of
    /// 3-15 s or 30-120 s (half each), and a quarter streamed once (5-30 s)
    /// as play moves on, one in five of those coming back once 20-60 s
    /// later. `idle` gives the
    /// host's idle time per second and so the length.
    pub fn windows(seed: u64, windows: usize, idle: &[u64]) -> Trace {
        const SIZE: u64 = 6 << 20;
        const FPS: u32 = 20;
        let len = idle.len();
        let mut rng = Rng(seed | 1);
        let mut used: Vec<Vec<u64>> = vec![Vec::new(); len];
        let mut t = Trace::default();
        for w in 0..windows {
            let key = 0x1_0000_0000 + (w as u64) * SIZE;
            t.sizes.insert(key, SIZE);
            let kind = rng.next() % 100;
            let on = |from: usize, to: usize, used: &mut Vec<Vec<u64>>| {
                for s in used.iter_mut().take(to.min(len)).skip(from) {
                    s.push(key);
                }
            };
            if kind < 30 {
                // Every second.
                on(0, len, &mut used);
            } else if kind < 75 {
                // Bursts.
                let mut at = rng.range(0, 10) as usize;
                while at < len {
                    let run = rng.range(2, 8) as usize;
                    on(at, at + run, &mut used);
                    // Half the gaps short (the next burst soon), half long
                    // (play moved elsewhere for a while).
                    at += run
                        + if rng.chance(50) {
                            rng.range(3, 15)
                        } else {
                            rng.range(30, 120)
                        } as usize;
                }
            } else {
                // Streamed once as play moves on, sometimes once more.
                let at = rng.range(0, len.saturating_sub(5) as u64) as usize;
                let run = rng.range(5, 30) as usize;
                on(at, at + run, &mut used);
                if rng.chance(20) {
                    let again = at + run + rng.range(20, 60) as usize;
                    on(again, again + rng.range(3, 10) as usize, &mut used);
                }
            }
        }
        t.seconds = idle
            .iter()
            .zip(used)
            .map(|(&idle_ms, used)| Second {
                idle_ms,
                frames: FPS,
                used,
            })
            .collect();
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn one(idle_ms: u64, used: &[u64]) -> Second {
        Second {
            idle_ms,
            frames: 20,
            used: used.to_vec(),
        }
    }

    #[test]
    fn a_copy_used_in_bursts_is_made_again_under_the_short_idle_and_kept_by_the_rule() {
        // Used 4 s, idle 3 s, over and over, with a 2 s idle time.
        let mut t = Trace::default();
        t.sizes.insert(1, 6 * MIB);
        for s in 0..70 {
            t.seconds
                .push(one(2_000, if s % 7 < 4 { &[1] } else { &[] }));
        }
        let before = replay(&t, &HostIdle, Costs::default());
        let after = replay(&t, &IdleRule::WINDOWS, Costs::default());
        assert_eq!(before.made, 10, "made at each burst");
        assert_eq!(before.refaults, 9);
        // Let go at the first gap (not yet in use 8 of 44 s), made again,
        // and from then held across the gaps.
        assert_eq!(after.made, 2, "{after:?}");
        assert_eq!(after.refaults, 1);
        assert!(after.held_mean > before.held_mean);
        assert!((before.make_ms - 10.0 * (2.0 + 6.0 * MIB as f64 / 5e9 * 1000.0)).abs() < 1e-6);
    }

    #[test]
    fn with_plenty_of_memory_the_rule_changes_nothing() {
        let idle = synthetic::idle(&[(200, 300_000)]);
        let t = synthetic::windows(7, 300, &idle);
        let before = replay(&t, &HostIdle, Costs::default());
        let after = replay(&t, &IdleRule::WINDOWS, Costs::default());
        assert_eq!(
            (before.made, before.refaults, before.let_go),
            (after.made, after.refaults, after.let_go)
        );
    }

    #[test]
    fn under_pressure_the_rule_cuts_the_remakes_of_a_play_shaped_workload() {
        let idle = synthetic::idle(&[(60, 10_000), (180, 5_000), (60, 2_000)]);
        let t = synthetic::windows(42, 900, &idle);
        let before = replay(&t, &HostIdle, Costs::default());
        let after = replay(&t, &IdleRule::WINDOWS, Costs::default());
        // About half the let-gos come straight back before (the log: 31 %
        // over the run, 75 % at its end).
        assert!(before.refaults * 10 > before.let_go * 3, "{before:?}");
        assert!(
            after.refaults * 4 < before.refaults * 3,
            "{after:?} against {before:?}"
        );
        assert!(after.made < before.made);
        // What it holds more under pressure is bounded.
        assert!(
            after.held_mean_pressed < before.held_mean_pressed * 1.5,
            "{after:?} against {before:?}"
        );
        // The shape matches the log's: windows held used some 20-30 of 44 s.
        assert!(
            (15.0..35.0).contains(&before.used_of_44),
            "{}",
            before.used_of_44
        );
        let text = table("windows", &t, &[before, after]);
        assert!(text.contains("| the host's idle time (before) |"), "{text}");
    }

    #[test]
    fn a_trace_reads_back_into_seconds_of_uses() {
        let text = "victory-tiers trace 1\nm 10 6291456\nu 10\nu 10\ns 1000 20 5000\nu 10\nm 20 4096\ng 10\ns 2000 41 2000\n";
        let t = Trace::parse(text).unwrap();
        assert_eq!(t.seconds.len(), 2);
        assert_eq!(
            t.seconds[0],
            Second {
                idle_ms: 5_000,
                frames: 21,
                used: vec![0x10]
            }
        );
        assert_eq!(
            t.seconds[1],
            Second {
                idle_ms: 2_000,
                frames: 21,
                used: vec![0x10, 0x20]
            }
        );
        assert_eq!(
            (t.sizes[&0x10], t.sizes[&0x20], t.recorded_let_go),
            (6 << 20, 4096, 1)
        );
        assert!(Trace::parse("nonsense\n").is_err());
    }
}
