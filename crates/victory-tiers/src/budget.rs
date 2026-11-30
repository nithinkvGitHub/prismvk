//! A budget an account of memory is held to: its reading at a look, the
//! line where it is over (with hysteresis), its state, and the limit kept
//! as the lowest of the last few looks.
//!
//! One shape for every account: the card's memory against the budget the
//! system gives the process, the system's commit against its limit, free
//! physical memory. Each look (once a second, and early when the system
//! says the budget changed) moves the state; everything else reads it.

/// An account at a look: what it may hold and what it holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    /// 0: not known (never over).
    pub limit: u64,
    pub used: u64,
}

impl Reading {
    /// An account known only by what is left of it (free memory, commit
    /// left).
    pub const fn left(left: u64) -> Self {
        Reading {
            limit: u64::MAX,
            used: u64::MAX - left,
        }
    }

    /// What is left under the limit.
    pub const fn headroom(self) -> u64 {
        self.limit.saturating_sub(self.used)
    }
}

/// Where an account is over: once less than `begin` is left under its
/// limit, and until `end` or more is left again (`end >= begin`: the gap
/// keeps one look's swing from ending what the last began).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Line {
    pub begin: u64,
    pub end: u64,
}

impl Line {
    /// Over within `margin` of the limit, under at twice it.
    pub const fn margin(margin: u64) -> Self {
        Line {
            begin: margin,
            end: margin.saturating_mul(2),
        }
    }

    /// Whether `r` is over, `was` over at the look before.
    pub fn over(self, was: bool, r: Reading) -> bool {
        if r.limit == 0 {
            return false;
        }
        r.used
            > r.limit
                .saturating_sub(if was { self.end } else { self.begin })
    }

    /// The bytes to let go of for `r` to be under again.
    pub fn need(self, r: Reading) -> u64 {
        if r.limit == 0 {
            0
        } else {
            r.used.saturating_sub(r.limit.saturating_sub(self.end))
        }
    }
}

/// An account's state, moved only by its looks ([`Account::look`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pressure {
    /// Under the line, and not lately over.
    #[default]
    Under,
    /// Over since second `since`: memory is let go of.
    Over { since: u64 },
    /// Under again, until second `until`: what was given up while over
    /// stays given up, so that going over again at once (a flap) does not
    /// choose it again.
    Cooling { until: u64 },
}

impl Pressure {
    /// The state after a look at second `now` found the account `over` or
    /// not, cooling for `cool` seconds after being over (0: none); and
    /// whether it went over again while cooling (a flap).
    pub fn next(self, over: bool, now: u64, cool: u64) -> (Pressure, bool) {
        match (self, over) {
            (Pressure::Over { .. }, true) | (Pressure::Under, false) => (self, false),
            (Pressure::Under, true) => (Pressure::Over { since: now }, false),
            (Pressure::Cooling { .. }, true) => (Pressure::Over { since: now }, true),
            (Pressure::Over { .. }, false) if cool > 0 => (
                Pressure::Cooling {
                    until: now.saturating_add(cool),
                },
                false,
            ),
            (Pressure::Over { .. }, false) => (Pressure::Under, false),
            (Pressure::Cooling { until }, false) if now >= until => (Pressure::Under, false),
            (Pressure::Cooling { .. }, false) => (self, false),
        }
    }

    pub fn over(self) -> bool {
        matches!(self, Pressure::Over { .. })
    }

    pub fn cooling(self) -> bool {
        matches!(self, Pressure::Cooling { .. })
    }
}

/// The lowest of the last `n` limits (at most 8): a limit the system moves
/// several times a second is held to its low point for `n` looks, so that a
/// state begun does not end with every move up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lowest {
    last: [u64; 8],
    n: usize,
    next: usize,
}

impl Lowest {
    pub const fn new(n: usize) -> Self {
        Lowest {
            last: [0; 8],
            n: if n == 0 {
                1
            } else if n > 8 {
                8
            } else {
                n
            },
            next: 0,
        }
    }

    /// Notes `limit` and gives the lowest of the last `n`. 0s (a look that
    /// did not know the limit) are not counted: such a look goes by the
    /// limits known lately, and only with none known is the result 0.
    pub fn note(&mut self, limit: u64) -> u64 {
        self.last[self.next % self.n] = limit;
        self.next = (self.next + 1) % self.n;
        self.last[..self.n]
            .iter()
            .copied()
            .filter(|&b| b != 0)
            .min()
            .unwrap_or(limit)
    }
}

/// What a look found ([`Account::look`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Look {
    /// The limit gone by (the lowest of the last few) and the use.
    pub limit: u64,
    pub used: u64,
    /// Over now, and the bytes to let go of to be under again (0 if not).
    pub over: bool,
    pub need: u64,
    pub state: Pressure,
    /// This look began a time over, or ended one.
    pub began: bool,
    pub ended: bool,
    /// Over again while cooling: the seconds it had been under.
    pub flap: Option<u64>,
}

/// One account: its limit kept low ([`Lowest`]) and its state
/// ([`Pressure`]). Looked at by one thread at a time (behind a lock).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Account {
    lowest: Lowest,
    state: Pressure,
    /// Since the start: times over, times under again, looks over, flaps.
    pub counts: [u64; 4],
}

impl Account {
    /// An account whose limit is the lowest of the last `smooth` looks.
    pub const fn new(smooth: usize) -> Self {
        Account {
            lowest: Lowest::new(smooth),
            state: Pressure::Under,
            counts: [0; 4],
        }
    }

    pub fn state(&self) -> Pressure {
        self.state
    }

    /// A look at second `now` found `r`. The line is drawn for the limit
    /// gone by (`line`); `enabled` false: never over (the state still
    /// cools down and ends). Cools for `cool` seconds after being over.
    pub fn look(
        &mut self,
        r: Reading,
        line: impl FnOnce(u64) -> Line,
        enabled: bool,
        now: u64,
        cool: u64,
    ) -> Look {
        let limit = self.lowest.note(r.limit);
        let seen = Reading {
            limit,
            used: r.used,
        };
        let was = self.state;
        let line = line(limit);
        let over = enabled && line.over(was.over(), seen);
        let need = if over { line.need(seen) } else { 0 };
        let (state, flapped) = was.next(over, now, cool);
        let flap = flapped.then(|| match was {
            Pressure::Cooling { until } => now.saturating_sub(until.saturating_sub(cool)),
            _ => 0,
        });
        self.state = state;
        let began = over && !was.over();
        let ended = !over && was.over();
        for (i, yes) in [began, ended, over, flap.is_some()].into_iter().enumerate() {
            self.counts[i] += u64::from(yes);
        }
        Look {
            limit,
            used: r.used,
            over,
            need,
            state,
            began,
            ended,
            flap,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn the_line_begins_within_the_margin_and_ends_at_twice_it() {
        let budget = 13_850 * MIB;
        let m = budget / 40;
        let line = Line::margin(m);
        let at = |used| Reading {
            limit: budget,
            used,
        };
        assert!(!line.over(false, at(budget - m)));
        assert!(line.over(false, at(budget - m + MIB)));
        assert_eq!(line.need(at(budget - m + MIB)), m + MIB);
        // Once over, over until twice the margin under.
        assert!(line.over(true, at(budget - m - MIB)));
        assert_eq!(line.need(at(budget - m - MIB)), m - MIB);
        assert!(!line.over(true, at(budget - 2 * m)));
        // The 2026-11-29 01:36 play log's end: 15,007 MB of 13,857.
        let end = Reading {
            limit: 13_857 * MIB,
            used: 15_007 * MIB,
        };
        let line = Line::margin(13_857 * MIB / 40);
        assert!(line.over(false, end));
        assert_eq!(
            line.need(end) >> 20,
            15_007 - 13_857 + 2 * ((13_857 * MIB / 40) >> 20)
        );
        // No limit known: never over.
        assert!(!line.over(
            false,
            Reading {
                limit: 0,
                used: GIB
            }
        ));
        assert_eq!(
            line.need(Reading {
                limit: 0,
                used: GIB
            }),
            0
        );
    }

    #[test]
    fn an_account_known_by_what_is_left_is_over_below_its_line() {
        let line = Line {
            begin: 4 * GIB,
            end: 6 * GIB,
        };
        assert!(line.over(false, Reading::left(4 * GIB - 1)));
        assert!(!line.over(false, Reading::left(4 * GIB)));
        assert!(line.over(true, Reading::left(6 * GIB - 1)));
        assert!(!line.over(true, Reading::left(6 * GIB)));
        assert!(line.over(false, Reading::left(0)));
        assert_eq!(Reading::left(5 * GIB).headroom(), 5 * GIB);
    }

    #[test]
    fn the_state_cools_before_it_is_under_and_a_return_while_cooling_is_a_flap() {
        let cool = 60;
        assert_eq!(
            Pressure::Under.next(false, 10, cool),
            (Pressure::Under, false)
        );
        let (over, _) = Pressure::Under.next(true, 10, cool);
        assert_eq!(over, Pressure::Over { since: 10 });
        assert_eq!(
            over.next(true, 11, cool),
            (over, false),
            "still over: since stays"
        );
        let (cooling, flap) = over.next(false, 20, cool);
        assert_eq!((cooling, flap), (Pressure::Cooling { until: 80 }, false));
        assert_eq!(cooling.next(false, 79, cool), (cooling, false));
        assert_eq!(
            cooling.next(true, 30, cool),
            (Pressure::Over { since: 30 }, true),
            "a flap"
        );
        assert_eq!(cooling.next(false, 80, cool), (Pressure::Under, false));
        // No cooling: under at once.
        assert_eq!(over.next(false, 20, 0), (Pressure::Under, false));
    }

    #[test]
    fn the_lowest_limit_of_the_last_looks_is_kept() {
        let mut b = Lowest::new(5);
        assert_eq!(b.note(14 * GIB), 14 * GIB);
        assert_eq!(b.note(13 * GIB), 13 * GIB);
        for _ in 0..4 {
            assert_eq!(b.note(15 * GIB), 13 * GIB);
        }
        // Five looks later the low one is gone.
        assert_eq!(b.note(15 * GIB), 15 * GIB);
        // One look: the limit itself.
        let mut one = Lowest::new(1);
        assert_eq!((one.note(3), one.note(9)), (3, 9));
    }

    #[test]
    fn a_look_that_does_not_know_the_limit_goes_by_the_ones_known() {
        let mut b = Lowest::new(3);
        assert_eq!(b.note(0), 0, "none known yet");
        assert_eq!(b.note(12 * GIB), 12 * GIB);
        assert_eq!(b.note(0), 12 * GIB);
        assert_eq!(b.note(14 * GIB), 12 * GIB);
    }

    #[test]
    fn an_account_begins_ends_cools_and_counts_its_flaps() {
        let mut a = Account::new(5);
        let line = |limit: u64| Line::margin(limit / 40);
        let budget = 14 * GIB;
        let at = |used| Reading {
            limit: budget,
            used,
        };
        let l = a.look(at(10 * GIB), line, true, 1, 60);
        assert_eq!((l.over, l.began, l.state), (false, false, Pressure::Under));
        let l = a.look(at(budget), line, true, 2, 60);
        assert!(l.over && l.began && l.need > 0);
        assert_eq!(l.state, Pressure::Over { since: 2 });
        // The system raises the budget: the lowest of five still holds it over.
        let l = a.look(
            Reading {
                limit: 16 * GIB,
                used: budget - budget / 40,
            },
            line,
            true,
            3,
            60,
        );
        assert!(l.over && !l.began);
        assert_eq!(l.limit, budget);
        let l = a.look(at(10 * GIB), line, true, 4, 60);
        assert!(l.ended && !l.over);
        assert_eq!(l.state, Pressure::Cooling { until: 64 });
        let l = a.look(at(budget), line, true, 14, 60);
        assert_eq!(l.flap, Some(10));
        // Turned off: never over, and the state cools and ends.
        let l = a.look(at(budget), line, false, 15, 60);
        assert!(!l.over && l.ended && l.need == 0);
        assert_eq!(a.counts, [2, 2, 3, 1]);
    }
}
