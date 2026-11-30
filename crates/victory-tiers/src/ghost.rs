//! What was let go lately, to tell a refault: a copy made again soon after
//! it was let go. Refaults are what a wrong choice of what to let go costs
//! (the copy is read and uploaded again), and the one statistic no policy
//! can see from the objects it still holds.

use std::collections::{HashMap, VecDeque};

use crate::Moment;

/// A copy made again after it was let go ([`Ghosts::made`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refault {
    /// Its bytes when it was let go, and why it was ([`Ghosts::let_go`]'s
    /// tag).
    pub bytes: u64,
    pub tag: usize,
    /// Milliseconds and frames between letting it go and making it again.
    pub after_ms: u64,
    pub after_frames: u64,
}

/// The reasons ([`Ghosts::let_go`]'s tags) a book tells apart.
pub const TAGS: usize = 4;

/// A bounded book of copies let go, by key (an address, a hash: whatever
/// names the same guest data again), the oldest forgotten first, with why
/// each went (a tag below [`TAGS`]: which rule let it go). Not thread-safe:
/// keep it behind the lock of whatever lets go.
#[derive(Debug)]
pub struct Ghosts {
    most: usize,
    window_ms: u64,
    by_key: HashMap<u64, (Moment, u64, usize)>,
    order: VecDeque<(u64, Moment)>,
    /// Since the start, by tag: copies let go and their bytes; refaults
    /// within the window, their bytes and the milliseconds after summed.
    pub let_go: [[u64; 2]; TAGS],
    pub refaults: [[u64; 3]; TAGS],
}

impl Ghosts {
    /// A book of at most `most` copies, counting a refault only within
    /// `window_ms` of letting go.
    pub fn new(most: usize, window_ms: u64) -> Self {
        Ghosts {
            most: most.max(1),
            window_ms,
            by_key: HashMap::new(),
            order: VecDeque::new(),
            let_go: [[0; 2]; TAGS],
            refaults: [[0; 3]; TAGS],
        }
    }

    /// The copy named `key` of `bytes` was let go at `now`, by the rule
    /// `tag` (below [`TAGS`]; others count as the last).
    pub fn let_go(&mut self, key: u64, bytes: u64, tag: usize, now: Moment) {
        let tag = tag.min(TAGS - 1);
        self.let_go[tag][0] += 1;
        self.let_go[tag][1] += bytes;
        self.by_key.insert(key, (now, bytes, tag));
        self.order.push_back((key, now));
        while self.order.len() > self.most {
            self.forget_oldest();
        }
    }

    fn forget_oldest(&mut self) {
        if let Some((key, at)) = self.order.pop_front() {
            // A key let go again since has a newer entry: keep that.
            if self.by_key.get(&key).is_some_and(|&(then, ..)| then == at) {
                self.by_key.remove(&key);
            }
        }
    }

    /// A copy named `key` is made at `now`: a refault if it was let go
    /// within the window.
    pub fn made(&mut self, key: u64, now: Moment) -> Option<Refault> {
        let (then, bytes, tag) = self.by_key.remove(&key)?;
        let (after_ms, after_frames) = now.since(then);
        if after_ms > self.window_ms {
            return None;
        }
        let r = &mut self.refaults[tag];
        r[0] += 1;
        r[1] += bytes;
        r[2] += after_ms;
        Some(Refault {
            bytes,
            tag,
            after_ms,
            after_frames,
        })
    }

    /// Forgets what was let go more than the window before `now`.
    pub fn expire(&mut self, now: Moment) {
        while let Some(&(_, at)) = self.order.front() {
            if now.since(at).0 <= self.window_ms {
                break;
            }
            self.forget_oldest();
        }
    }

    /// Copies in the book now.
    pub fn len(&self) -> usize {
        self.by_key.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_made_again_within_the_window_is_a_refault() {
        let mut g = Ghosts::new(4, 10_000);
        g.let_go(0x1000, 64 << 10, 1, Moment::at(10, 1_000));
        g.let_go(0x2000, 1 << 20, 0, Moment::at(10, 1_000));
        assert_eq!(
            g.made(0x1000, Moment::at(70, 4_000)),
            Some(Refault {
                bytes: 64 << 10,
                tag: 1,
                after_ms: 3_000,
                after_frames: 60
            })
        );
        // Counted once: the ghost is gone.
        assert_eq!(g.made(0x1000, Moment::at(71, 4_100)), None);
        // Past the window it is not a refault.
        assert_eq!(g.made(0x2000, Moment::at(500, 12_000)), None);
        assert_eq!(g.let_go[..2], [[1, 1 << 20], [1, 64 << 10]]);
        assert_eq!(g.refaults[..2], [[0, 0, 0], [1, 64 << 10, 3_000]]);
        // A tag past the last counts as the last.
        g.let_go(0x4000, 1, 9, Moment::at(1, 1));
        assert_eq!(g.let_go[TAGS - 1], [1, 1]);
        // Never let go: nothing.
        assert_eq!(g.made(0x3000, Moment::at(1, 1)), None);
    }

    #[test]
    fn the_book_is_bounded_and_expires_the_oldest() {
        let mut g = Ghosts::new(2, 5_000);
        g.let_go(1, 1, 0, Moment::at(0, 0));
        g.let_go(2, 1, 0, Moment::at(0, 1_000));
        // Let go again: the newer entry stays when the older one is forgotten.
        g.let_go(1, 1, 0, Moment::at(0, 2_000));
        assert_eq!(g.len(), 2);
        assert!(g.made(1, Moment::at(1, 2_500)).is_some());
        g.let_go(3, 1, 0, Moment::at(0, 3_000));
        // Key 2 was the oldest past the bound; key 1's old entry expires.
        g.expire(Moment::at(9, 7_500));
        assert!(g.made(2, Moment::at(9, 7_500)).is_none());
        assert_eq!(g.len(), 1);
        assert!(g.made(3, Moment::at(9, 7_500)).is_some());
    }
}
