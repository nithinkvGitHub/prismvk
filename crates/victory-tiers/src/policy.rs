//! Rules for which copies to let go, and when:
//!
//! - [`IdleRule`] and [`Holds`]: how long a copy must be idle before it is
//!   let go, from its heat ([`crate::Heat`]) and its refaults
//!   ([`crate::Ghosts`]). For copies an emulator makes again cheaply but not
//!   for free (a buffer to create, a wait for it to be resident, a whole
//!   copy): under memory pressure the host's idle time shrinks to seconds,
//!   and a copy in use, idle for those seconds between two bursts, was let
//!   go and made again at once. The rule never shortens the host's idle
//!   time; it only keeps copies in use, or made again soon after their last
//!   let-go, longer than pressure alone would.
//! - [`block_covering`]: which idle copies to let go when copies share
//!   blocks that leave the device only when empty.
//! - [`commit_cutoff`]: which spares kept for reuse to free when commit runs
//!   short, the coldest first and no more than needed.

use std::collections::HashMap;

/// Why a copy idle for the host's idle time was kept ([`IdleRule::idle_ms`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kept {
    /// Not kept: the idle time is the host's.
    No,
    /// In use: used in [`IdleRule::hot_seconds`] of the last 44.
    Hot,
    /// Made again soon after its last let-go ([`Holds`]).
    Back,
}

/// How long a copy must be idle before it is let go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleRule {
    /// A copy used in this many of the last 44 seconds is in use.
    pub hot_seconds: u32,
    /// The least idle time of a copy in use. A copy made again soon after
    /// its let-go waits this doubled once per step ([`Holds`]): twice it
    /// after one such remake, four times after two.
    pub floor_ms: u64,
    /// The most a copy made again soon after is held.
    pub hold_most_ms: u64,
    /// The most steps [`Holds`] counts.
    pub hold_steps: u8,
}

impl IdleRule {
    /// Windows of guest memory outside buffers (VIctory: 4 MiB cells and
    /// 2 MiB of reach, a host buffer each): in use at 8 of 44 s, at least
    /// 10 s; made again soon after, 20, 40, then 60 s.
    pub const WINDOWS: IdleRule = IdleRule {
        hot_seconds: 8,
        floor_ms: 10_000,
        hold_most_ms: 60_000,
        hold_steps: 3,
    };

    /// The idle time given the host's (`base`), the seconds of the last 44
    /// the copy was used (`used`), and its steps in [`Holds`] (`back`): never
    /// shorter than `base`.
    pub fn idle_ms(&self, base: u64, used: u32, back: u8) -> (u64, Kept) {
        let mut ms = base;
        let mut kept = Kept::No;
        if used >= self.hot_seconds && ms < self.floor_ms {
            ms = self.floor_ms;
            kept = Kept::Hot;
        }
        if back > 0 {
            let hold = (self.floor_ms << back.min(self.hold_steps).min(16)).min(self.hold_most_ms);
            if hold > ms {
                ms = hold;
                kept = Kept::Back;
            }
        }
        (ms, kept)
    }
}

/// Copies made again soon after their let-go, by key: one step more at each
/// such remake, forgotten at a remake that was not soon. Bounded: past
/// `most` keys the book starts over. Not thread-safe.
#[derive(Debug)]
pub struct Holds {
    steps: HashMap<u64, u8>,
    most: usize,
    top: u8,
}

impl Holds {
    pub fn new(most: usize, top: u8) -> Self {
        Holds {
            steps: HashMap::new(),
            most: most.max(1),
            top,
        }
    }

    /// The copy `key` was made; `back`: soon after its let-go (a
    /// [`crate::Ghosts::made`] refault).
    pub fn made(&mut self, key: u64, back: bool) {
        if back {
            if self.steps.len() >= self.most && !self.steps.contains_key(&key) {
                self.steps.clear();
            }
            let step = self.steps.entry(key).or_insert(0);
            *step = step.saturating_add(1).min(self.top);
        } else {
            self.steps.remove(&key);
        }
    }

    /// The copy's steps (0: not made again soon lately).
    pub fn get(&self, key: u64) -> u8 {
        self.steps.get(&key).copied().unwrap_or(0)
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

/// A copy [`block_covering`] may let go: its key (VIctory: the title
/// texture's address), its last use (a moment's low half: older is less),
/// its bytes, and the block of the pool it lies in (`None`: an allocation
/// of its own). Copies of the device's memory placed in shared blocks
/// (VIctory: 64 MiB heaps of textures) give the memory back only when the
/// whole block goes; [`block_covering`] weighs that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub at: usize,
    pub used: u64,
    pub bytes: u64,
    pub block: Option<usize>,
}

/// What [`block_covering`] chose, besides the textures: blocks emptied and
/// the bytes taken from them, own allocations and their bytes, the rest and
/// their bytes, and the blocks that were all idle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Chosen {
    pub blocks: u64,
    pub block_bytes: u64,
    pub own: u64,
    pub own_bytes: u64,
    pub rest: u64,
    pub rest_bytes: u64,
    pub drainable: u64,
}

/// Which of `copies` to let go so that `free` bytes leave the card, and at
/// least `any` bytes go in all (the old rule's need, weighed with the free
/// part of the blocks), given the bytes textures hold in each block of the
/// pool (`live`, by block; pieces resting count as free). Sorted by address.
///
/// A piece given back to a block leaves the card only with the block: blocks
/// whose every live texture is among `copies` come first, those holding the
/// fewest bytes first (64 MiB leave for the least that has to be uploaded
/// again if it is read), each counted as a whole block; then textures of
/// allocations of their own, the longest idle first, each its own bytes.
/// What `any` asks past that is taken as before, the longest idle first, at
/// most `rest_most` of them.
pub fn block_covering(
    copies: Vec<Candidate>,
    live: &[u64],
    block_bytes: u64,
    free: u64,
    any: u64,
    rest_most: usize,
) -> (Vec<usize>, Chosen) {
    let mut chosen = Chosen::default();
    let mut by_block: std::collections::BTreeMap<usize, (u64, Vec<Candidate>)> = Default::default();
    let mut own = Vec::new();
    for c in copies {
        match c.block {
            Some(b) => {
                let entry = by_block.entry(b).or_default();
                entry.0 += c.bytes;
                entry.1.push(c);
            }
            None => own.push(c),
        }
    }
    // Blocks all of whose live bytes are idle copies.
    let mut drainable: Vec<(u64, usize)> = by_block
        .iter()
        .filter(|&(&b, &(idle, _))| live.get(b).is_some_and(|&held| held > 0 && idle >= held))
        .map(|(&b, &(idle, _))| (idle, b))
        .collect();
    drainable.sort_unstable();
    chosen.drainable = drainable.len() as u64;
    let mut out = Vec::new();
    let mut freed = 0u64;
    let mut taken = 0u64;
    for (idle, b) in drainable {
        if freed >= free {
            break;
        }
        let (_, list) = by_block.remove(&b).unwrap_or_default();
        out.extend(list.iter().map(|c| c.at));
        freed += block_bytes;
        taken += idle;
        chosen.blocks += 1;
        chosen.block_bytes += idle;
    }
    own.sort_by_key(|c| c.used);
    let mut own = own.into_iter().peekable();
    while freed < free {
        let Some(c) = own.next() else { break };
        out.push(c.at);
        freed += c.bytes;
        taken += c.bytes;
        chosen.own += 1;
        chosen.own_bytes += c.bytes;
    }
    if taken < any {
        let mut rest: Vec<Candidate> = own
            .chain(by_block.into_values().flat_map(|(_, list)| list))
            .collect();
        rest.sort_by_key(|c| c.used);
        for c in rest {
            if taken >= any || chosen.rest as usize >= rest_most {
                break;
            }
            out.push(c.at);
            taken += c.bytes;
            chosen.rest += 1;
            chosen.rest_bytes += c.bytes;
        }
    }
    out.sort_unstable();
    (out, chosen)
}

/// Which spares kept for reuse to free when commit (or memory) runs short:
/// the cut-off time at or before which every spare given back is freed, or
/// `None` for none. `spares` are (given back at, bytes), any order; times in
/// milliseconds. Spares given back `cold_ms` or more before `now` go (they
/// are not used); past those, the oldest go until `need` bytes are freed,
/// never one given back within the last second (it is in use again at
/// once). Freeing a spare that is needed again only makes it again, so no
/// more than the need goes.
///
/// In the tiers' benchmark (`sim::commit`) this freed 53-65 % fewer buffers
/// than freeing each pool down by its own rule every second under pressure,
/// with the same commit left at every second.
pub fn commit_cutoff(spares: &mut [(u64, u64)], now: u64, need: u64, cold_ms: u64) -> Option<u64> {
    spares.sort_unstable();
    let mut freed = 0u64;
    let mut cutoff = None;
    for &(given, bytes) in spares.iter() {
        let cold = now.saturating_sub(given) >= cold_ms;
        if now.saturating_sub(given) < 1000 || (!cold && freed >= need) {
            break;
        }
        freed += bytes;
        cutoff = Some(given);
    }
    cutoff
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_in_use_or_made_again_soon_is_held_past_the_short_idle() {
        let r = IdleRule::WINDOWS;
        assert_eq!(r.idle_ms(300_000, 44, 3), (300_000, Kept::No));
        assert_eq!(r.idle_ms(2_000, 7, 0), (2_000, Kept::No));
        assert_eq!(r.idle_ms(2_000, 8, 0), (10_000, Kept::Hot));
        assert_eq!(r.idle_ms(10_000, 44, 0), (10_000, Kept::No));
        assert_eq!(r.idle_ms(2_000, 0, 1), (20_000, Kept::Back));
        assert_eq!(r.idle_ms(2_000, 30, 2), (40_000, Kept::Back));
        assert_eq!(r.idle_ms(5_000, 30, 3), (60_000, Kept::Back));
        assert_eq!(r.idle_ms(5_000, 30, 200), (60_000, Kept::Back));
    }

    #[test]
    fn the_cutoff_frees_the_cold_and_then_the_oldest_up_to_the_need() {
        let mib = 1u64 << 20;
        // Given at 1 s, 5 s (64 MiB each), 40 s, 59.5 s (32 MiB); now 60 s.
        let spares = || {
            vec![
                (40_000, 32 * mib),
                (1_000, 64 * mib),
                (59_500, 32 * mib),
                (5_000, 64 * mib),
            ]
        };
        // No need: the cold ones (30 s or more idle): up to 5 s.
        assert_eq!(commit_cutoff(&mut spares(), 60_000, 0, 30_000), Some(5_000));
        // A need past them: the one at 40 s too, not the one of the last
        // second.
        assert_eq!(
            commit_cutoff(&mut spares(), 60_000, 150 * mib, 30_000),
            Some(40_000)
        );
        assert_eq!(
            commit_cutoff(&mut spares(), 60_000, u64::MAX, 30_000),
            Some(40_000)
        );
        // Nothing cold, no need: none.
        assert_eq!(commit_cutoff(&mut [(50_000, mib)], 60_000, 0, 30_000), None);
        assert_eq!(commit_cutoff(&mut [], 60_000, mib, 30_000), None);
    }

    #[test]
    fn the_cutoff_keeps_warm_spares_with_no_need_and_frees_a_tied_group_whole() {
        let mib = 1u64 << 20;
        // Warm (older than a second, younger than cold): kept with no need.
        assert_eq!(
            commit_cutoff(&mut [(50_000, mib), (55_000, mib)], 60_000, 0, 30_000),
            None
        );
        // Spares given back in the same tick share a time: a need met part
        // way through them frees them all (the cut is a time).
        let mut tied = [(40_000, 64 * mib), (40_000, 64 * mib), (40_000, 64 * mib)];
        assert_eq!(commit_cutoff(&mut tied, 60_000, mib, 30_000), Some(40_000));
    }

    fn c(at: usize, used: u64, bytes: u64, block: Option<usize>) -> Candidate {
        Candidate {
            at,
            used,
            bytes,
            block,
        }
    }

    #[test]
    fn whole_idle_blocks_go_first_then_own_allocations_then_the_weighed_need() {
        const MIB: u64 = 1 << 20;
        const BLOCK: u64 = 64 * MIB;
        // Block 0: 3 MiB live, all idle. Block 1: 1 MiB live, all idle.
        // Block 2: 8 MiB live, 4 of them idle (older than all the rest).
        let live = [3 * MIB, MIB, 8 * MIB];
        let copies = vec![
            c(0x10, 5, MIB, Some(0)),
            c(0x11, 6, 2 * MIB, Some(0)),
            c(0x20, 7, MIB, Some(1)),
            c(0x30, 1, 4 * MIB, Some(2)),
            c(0x40, 9, 2 * MIB, None),
        ];
        let (out, chosen) = block_covering(copies.clone(), &live, BLOCK, BLOCK, 0, usize::MAX);
        assert_eq!(
            out,
            vec![0x20],
            "one block's worth: the one with the fewest bytes"
        );
        assert_eq!((chosen.blocks, chosen.drainable), (1, 2));
        let (out, _) = block_covering(copies.clone(), &live, BLOCK, 2 * BLOCK + 1, 0, usize::MAX);
        assert_eq!(out, vec![0x10, 0x11, 0x20, 0x40]);
        assert!(
            !out.contains(&0x30),
            "a partly idle block never goes for the device's need"
        );
        let (out, chosen) = block_covering(copies, &live, BLOCK, 0, 0, usize::MAX);
        assert!(out.is_empty() && chosen.drainable == 2, "no need: nothing");
    }

    #[test]
    fn holds_step_up_at_quick_remakes_and_forget_at_slow_ones() {
        let mut h = Holds::new(2, 3);
        h.made(1, true);
        h.made(1, true);
        assert_eq!(h.get(1), 2);
        for _ in 0..5 {
            h.made(1, true);
        }
        assert_eq!(h.get(1), 3);
        h.made(1, false);
        assert_eq!((h.get(1), h.len()), (0, 0));
        // Bounded: a third key starts the book over.
        h.made(1, true);
        h.made(2, true);
        h.made(3, true);
        assert_eq!((h.len(), h.get(3), h.get(1)), (1, 1, 0));
    }
}
