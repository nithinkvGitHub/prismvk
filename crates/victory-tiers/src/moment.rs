//! One clock for "when was this last used": frames and tenths of a second.

/// A moment: the frames begun so far (high half) and tenths of a second
/// since the start (low half). Idle is told by both ([`Moment::long_ago`]):
/// at seconds per frame what every frame uses is not touched for seconds,
/// and at many frames a second not for many frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Moment(pub u64);

impl Moment {
    /// The moment of frame `frame` at `ms` milliseconds since the start.
    pub const fn at(frame: u64, ms: u64) -> Self {
        Moment((frame << 32) | ((ms / 100) & 0xffff_ffff))
    }

    /// The frames begun at this moment.
    pub const fn frame(self) -> u64 {
        self.0 >> 32
    }

    /// Milliseconds since the start, to a tenth of a second.
    pub const fn ms(self) -> u64 {
        (self.0 & 0xffff_ffff) * 100
    }

    /// Whole seconds since the start: the epoch [`crate::Heat`] counts in.
    pub const fn second(self) -> u64 {
        (self.0 & 0xffff_ffff) / 10
    }

    /// Whether `then` lies at least `ms` milliseconds and `frames` frames
    /// before this moment. (A title that never waits for frames has no frame
    /// count: nothing is then idle.)
    pub fn long_ago(self, then: Moment, ms: u64, frames: u64) -> bool {
        self.frame().saturating_sub(then.frame()) >= frames
            && self.ms().saturating_sub(then.ms()) >= ms
    }

    /// Milliseconds and frames from `then` to this moment.
    pub fn since(self, then: Moment) -> (u64, u64) {
        (
            self.ms().saturating_sub(then.ms()),
            self.frame().saturating_sub(then.frame()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_takes_both_the_time_and_the_frames() {
        let then = Moment::at(100, 5_000);
        assert_eq!((then.frame(), then.ms(), then.second()), (100, 5_000, 5));
        // Ten seconds, but only 60 frames (6 fps): not idle at 120 frames.
        assert!(!Moment::at(160, 15_000).long_ago(then, 10_000, 120));
        // 200 frames in 2 seconds: not idle at 10 s.
        assert!(!Moment::at(300, 7_000).long_ago(then, 10_000, 120));
        assert!(Moment::at(220, 15_000).long_ago(then, 10_000, 120));
        assert_eq!(Moment::at(220, 15_050).since(then), (10_000, 120));
        // The same tenth is the same moment.
        assert_eq!(Moment::at(7, 1_210), Moment::at(7, 1_299));
    }
}
