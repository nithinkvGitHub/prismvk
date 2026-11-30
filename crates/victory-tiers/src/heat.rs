//! An object's access statistics, kept on the object in a few atomics.
//!
//! The hot paths (a draw binding a copy, a refresh finding CPU writes, a
//! submission declaring shader writes) note a use with a load and a compare
//! when the object was already noted this second, and one compare-exchange
//! once a second otherwise. Nothing is scanned or decayed: a reader works
//! out how long ago and how often from the stored epoch and bits.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::Moment;

/// Seconds of history kept per kind of access.
pub const HISTORY: u32 = 44;
const EPOCH_BITS: u32 = 64 - HISTORY;
const EPOCH_MASK: u64 = (1 << EPOCH_BITS) - 1;
const HISTORY_MASK: u64 = (1 << HISTORY) - 1;

/// In which of the last [`HISTORY`] seconds something happened: the newest
/// second noted (20 bits, wrapping after 12 days) and one bit per second
/// back from it (44 bits, bit 0 the newest).
#[derive(Debug, Default)]
pub struct Bits(AtomicU64);

fn pack(epoch: u64, bits: u64) -> u64 {
    ((epoch & EPOCH_MASK) << HISTORY) | (bits & HISTORY_MASK)
}

fn unpack(v: u64) -> (u64, u64) {
    (v >> HISTORY, v & HISTORY_MASK)
}

/// `bits` of epoch `from` as seen at epoch `to` (shifted; empty when `to`
/// is past the history, or before `from`).
fn shifted(from: u64, bits: u64, to: u64) -> u64 {
    let ahead = to.wrapping_sub(from) & EPOCH_MASK;
    if ahead == 0 {
        bits
    } else if ahead >= u64::from(HISTORY) {
        0
    } else {
        (bits << ahead) & HISTORY_MASK
    }
}

impl Bits {
    pub const fn new() -> Self {
        Bits(AtomicU64::new(0))
    }

    /// Notes second `second`, and says whether it was not noted yet. A
    /// thread noting a second older than the newest noted (its moment taken
    /// a little earlier) sets that second's bit.
    #[inline]
    pub fn note(&self, second: u64) -> bool {
        let epoch = second & EPOCH_MASK;
        let mut v = self.0.load(Relaxed);
        loop {
            let (at, bits) = unpack(v);
            let behind = at.wrapping_sub(epoch) & EPOCH_MASK;
            let next = if v != 0 && behind < u64::from(HISTORY) {
                // This second or one a little before the newest noted.
                if bits & (1 << behind) != 0 {
                    return false;
                }
                pack(at, bits | (1 << behind))
            } else if v != 0 && behind < EPOCH_MASK >> 1 {
                // Older than the history: nothing to note.
                return false;
            } else {
                pack(epoch, shifted(at, bits, epoch) | 1)
            };
            match self.0.compare_exchange_weak(v, next, Relaxed, Relaxed) {
                Ok(_) => return true,
                Err(now) => v = now,
            }
        }
    }

    /// The bits as seen at second `now` (bit 0: `now`).
    pub fn at(&self, now: u64) -> u64 {
        let v = self.0.load(Relaxed);
        if v == 0 {
            return 0;
        }
        let (at, bits) = unpack(v);
        shifted(at, bits, now & EPOCH_MASK)
    }

    /// Of the last [`HISTORY`] seconds up to `now`, how many saw this.
    pub fn count(&self, now: u64) -> u32 {
        self.at(now).count_ones()
    }

    /// Seconds from the newest second that saw this to `now`, within the
    /// history; `None`: not within it.
    pub fn ago(&self, now: u64) -> Option<u32> {
        let bits = self.at(now);
        (bits != 0).then(|| bits.trailing_zeros())
    }

    /// Seconds from the `n`-th newest second that saw this (1: the newest)
    /// to `now`, within the history; `None`: fewer than `n` within it. The
    /// second newest is LRU-2's measure: a copy read once lately looks no
    /// hotter than one never read, and one read steadily until a while ago
    /// shows how long ago that was.
    pub fn nth_ago(&self, now: u64, n: u32) -> Option<u32> {
        let mut bits = self.at(now);
        for _ in 1..n.max(1) {
            bits &= bits.wrapping_sub(1);
        }
        (bits != 0).then(|| bits.trailing_zeros())
    }
}

/// An object's access statistics: its last use (to the tenth of a second
/// and the frame) and, for the last [`HISTORY`] seconds, the seconds it was
/// used by the GPU, written by the CPU and written by the GPU.
#[derive(Debug, Default)]
pub struct Heat {
    last: AtomicU64,
    used: Bits,
    cpu: Bits,
    gpu: Bits,
}

/// [`Heat`] read at a moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    /// The last use.
    pub last: Moment,
    /// Of the last [`HISTORY`] seconds, those used, written by the CPU,
    /// written by the GPU.
    pub used: u32,
    pub cpu_written: u32,
    pub gpu_written: u32,
}

impl Heat {
    /// Made at `now`, which counts as a use (a copy is made to be used).
    pub fn new(now: Moment) -> Self {
        let heat = Heat::default();
        heat.used_at(now);
        heat
    }

    /// The GPU is to use the object (a draw binds it, a submission names
    /// it); whether this is its first use in this second.
    #[inline]
    pub fn used_at(&self, now: Moment) -> bool {
        // A plain store, not a read-modify-write: every thread that uses a
        // hot object writes this line once a tenth of a second. A thread
        // with a moment a tick older may move it back one tick, which no
        // idle time (seconds) can tell.
        if self.last.load(Relaxed) < now.0 {
            self.last.store(now.0, Relaxed);
        }
        self.used.note(now.second())
    }

    /// The CPU was found to have written the object's memory.
    #[inline]
    pub fn cpu_written_at(&self, now: Moment) {
        self.cpu.note(now.second());
    }

    /// The GPU was found or declared to write the object.
    #[inline]
    pub fn gpu_written_at(&self, now: Moment) {
        self.gpu.note(now.second());
    }

    /// The last use.
    pub fn last(&self) -> Moment {
        Moment(self.last.load(Relaxed))
    }

    /// Whether the last use lies `ms` milliseconds and `frames` frames
    /// before `now` ([`Moment::long_ago`]).
    pub fn idle(&self, now: Moment, ms: u64, frames: u64) -> bool {
        now.long_ago(self.last(), ms, frames)
    }

    /// Seconds from the `n`-th newest second the object was used to `now`
    /// ([`Bits::nth_ago`]; `None`: used in fewer than `n` of the last 44).
    pub fn used_nth_ago(&self, now: Moment, n: u32) -> Option<u32> {
        self.used.nth_ago(now.second(), n)
    }

    /// The statistics as seen at `now`.
    pub fn seen(&self, now: Moment) -> Seen {
        let s = now.second();
        Seen {
            last: self.last(),
            used: self.used.count(s),
            cpu_written: self.cpu.count(s),
            gpu_written: self.gpu.count(s),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_count_the_seconds_seen_and_forget_past_the_history() {
        let b = Bits::new();
        assert_eq!((b.count(1005), b.ago(1005)), (0, None));
        assert!(b.note(1010));
        assert!(!b.note(1010), "noted already");
        assert!(b.note(1011) && b.note(1013));
        assert_eq!(b.at(1013), 0b1101);
        assert_eq!((b.count(1013), b.ago(1013)), (3, Some(0)));
        // Read later without a note: shifted, not stored.
        assert_eq!((b.count(1020), b.ago(1020)), (3, Some(7)));
        // A note from a thread a second behind sets that second's bit.
        b.note(1012);
        assert_eq!(b.at(1013), 0b1111);
        // One from further back than the history notes nothing.
        b.note(1013 - u64::from(HISTORY));
        assert_eq!(b.at(1013), 0b1111);
        // The second newest of 1010, 1011, 1012, 1013 seen at 1015: 1012.
        assert_eq!(
            (
                b.nth_ago(1015, 1),
                b.nth_ago(1015, 2),
                b.nth_ago(1015, 4),
                b.nth_ago(1015, 5)
            ),
            (Some(2), Some(3), Some(5), None)
        );
        // Past the history all is forgotten, and a new note starts again.
        assert_eq!(b.count(1013 + u64::from(HISTORY)), 0);
        b.note(1100);
        assert_eq!((b.count(1100), b.ago(1101)), (1, Some(1)));
    }

    #[test]
    fn a_reader_behind_the_newest_note_sees_nothing_and_old_notes_are_ignored() {
        let b = Bits::new();
        b.note(5_000);
        // A reader whose clock is a second behind the writer's: its "now" is
        // before the newest note, which it must not count as seen.
        assert_eq!((b.at(4_999), b.count(4_999), b.ago(4_999)), (0, 0, None));
        // A note from further back than the history (a stale moment) is
        // ignored, not taken as a new epoch.
        assert!(!b.note(5_000 - u64::from(HISTORY) - 10));
        assert_eq!(b.at(5_000), 1);
    }

    #[test]
    fn many_threads_noting_the_same_seconds_note_each_once() {
        let b = std::sync::Arc::new(Bits::new());
        let firsts = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (b, firsts) = (b.clone(), firsts.clone());
                std::thread::spawn(move || {
                    for s in 7_000..7_040u64 {
                        for _ in 0..50 {
                            if b.note(s) {
                                firsts.fetch_add(1, Relaxed);
                            }
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        // Each of the 40 seconds noted first by exactly one call.
        assert_eq!(firsts.load(Relaxed), 40);
        assert_eq!(b.count(7_039), 40);
    }

    #[test]
    fn epoch_wraps_without_seeing_old_bits_as_new() {
        let b = Bits::new();
        let near_end = EPOCH_MASK - 1;
        b.note(near_end);
        b.note(near_end + 3); // wraps to 1
        assert_eq!(b.at(near_end + 3), 0b1001);
        assert_eq!(b.ago(near_end + 5), Some(2));
    }

    #[test]
    fn heat_keeps_the_last_use_and_the_seconds_by_kind() {
        let made = Moment::at(10, 1_000);
        let h = Heat::new(made);
        assert_eq!(h.last(), made);
        h.used_at(Moment::at(12, 1_500));
        h.cpu_written_at(Moment::at(12, 1_500));
        h.used_at(Moment::at(40, 3_200));
        h.gpu_written_at(Moment::at(40, 3_200));
        // An older moment never moves the last use back.
        h.used_at(Moment::at(30, 2_000));
        let now = Moment::at(41, 3_900);
        assert_eq!(h.last(), Moment::at(40, 3_200));
        assert_eq!(
            h.seen(now),
            Seen {
                last: Moment::at(40, 3_200),
                used: 3,
                cpu_written: 1,
                gpu_written: 1
            }
        );
        assert!(!h.idle(now, 1_000, 1) && h.idle(now, 500, 1));
        assert!(h.idle(Moment::at(200, 13_200), 10_000, 120));
    }

    #[test]
    fn notes_from_many_threads_lose_no_second() {
        let h = std::sync::Arc::new(Heat::new(Moment::at(0, 0)));
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let h = h.clone();
                std::thread::spawn(move || {
                    for s in 0..40u64 {
                        if s % 4 == t {
                            h.used_at(Moment::at(s, s * 1000));
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        // Seconds 0..40 each noted by one thread, in any order: all within
        // the history of second 39.
        assert_eq!(h.seen(Moment::at(39, 39_000)).used, 40);
    }
}
