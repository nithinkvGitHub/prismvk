//! Windows of title memory outside buffers, let go by how they are used
//! (`victory_tiers`), not by the idle time the PC's memory gives alone.
//!
//! With the PC's memory short, `crate::host::ram_idle_ms` gives windows 2-5
//! seconds. A window in use, idle that long between two bursts, was let go
//! and made again at once: a new 6 MiB buffer, a wait for it to be resident
//! and a whole copy, for memory that came straight back. With commit at
//! 0.5-3 GB left in one play log, 344 of 1,055 windows let go (2.1 of 6.7
//! GB) were made again within 30 s, three in four in its last 15 s, 7.6 s
//! after on average. The rule here never shortens the idle time; it keeps a
//! window in use 10 s, and one made again soon after its last let-go 20, 40,
//! then 60 s (`victory_tiers::IdleRule::WINDOWS`). The tiers' benchmark
//! (`cargo run -p victory-tiers --release --example tiers_bench`) replays
//! the rule against made-up loads and traces.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_tiers::{Ghosts, Holds, IdleRule, Kept, Moment};

/// The rule ([`window_idle_ms`]).
pub(crate) const RULE: IdleRule = IdleRule::WINDOWS;

/// A window made again within this of being let go came straight back.
const SOON_MS: u64 = 30_000;

/// This second (since the start), for windows' seconds of use.
#[inline]
pub(crate) fn second() -> u64 {
    crate::host::coarse_ms() / 1000
}

fn now() -> Moment {
    Moment(crate::host::moment())
}

fn key(start: u64, len: u64) -> u64 {
    start ^ len.rotate_left(32)
}

/// Windows let go lately, and those made again soon after (their steps).
struct Books {
    ghosts: Ghosts,
    holds: Holds,
}

static BOOKS: Mutex<Option<Books>> = Mutex::new(None);
/// Windows in the books (let go lately, or held longer): none, no lock.
static HELD: AtomicU64 = AtomicU64::new(0);

fn books<T>(f: impl FnOnce(&mut Books) -> T) -> T {
    let mut b = BOOKS.lock().unwrap_or_else(|e| e.into_inner());
    let b = b.get_or_insert_with(|| Books {
        ghosts: Ghosts::new(1 << 14, SOON_MS),
        holds: Holds::new(1 << 14, RULE.hold_steps),
    });
    let out = f(b);
    HELD.store((b.ghosts.len() + b.holds.len()) as u64, Relaxed);
    out
}

/// Since the start: windows let go and their bytes, made again within 30 s
/// and their bytes; since the last line: windows kept for their use, kept
/// for coming back, and the bytes of both.
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The window over `[start, start + len)` was let go idle.
pub(crate) fn window_let_go(start: u64, len: u64) {
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(len, Relaxed);
    let now = now();
    books(|b| {
        b.ghosts.expire(now);
        b.ghosts.let_go(key(start, len), len, 0, now);
    });
}

/// A window over `[start, start + len)` is made: made again within 30 s of
/// being let go, it is held one step longer at its next let-go.
pub(crate) fn window_made(start: u64, len: u64) {
    if HELD.load(Relaxed) == 0 {
        return;
    }
    let now = now();
    let back = books(|b| {
        // Forgotten past the window here too: with nothing let go for a
        // while the books empty, and windows made take no lock again.
        b.ghosts.expire(now);
        let back = b.ghosts.made(key(start, len), now).is_some();
        b.holds.made(key(start, len), back);
        back
    });
    if back {
        COUNTS[2].fetch_add(1, Relaxed);
        COUNTS[3].fetch_add(len, Relaxed);
    }
}

/// The steps the window over `[start, start + len)` is held longer.
#[cfg(test)]
fn window_hold(start: u64, len: u64) -> u8 {
    window_holds(|hold| hold(start, len))
}

/// `f` with a look-up of every window's steps under one hold of the lock,
/// for the sweep over all windows.
pub(crate) fn window_holds<T>(f: impl FnOnce(&dyn Fn(u64, u64) -> u8) -> T) -> T {
    if HELD.load(Relaxed) == 0 {
        return f(&|_, _| 0);
    }
    let b = BOOKS.lock().unwrap_or_else(|e| e.into_inner());
    f(&|start, len| b.as_ref().map_or(0, |b| b.holds.get(key(start, len))))
}

/// [`RULE`]'s idle time for a window: the PC's idle time `base`, the seconds
/// of the last 44 it was asked for (`used`), its steps (`back`).
pub(crate) fn window_idle_ms(base: u64, used: u32, back: u8) -> (u64, Kept) {
    RULE.idle_ms(base, used, back)
}

/// The lines said so far, plus one: a window's own record holds the line it
/// was last counted as kept for.
static LINE: AtomicU64 = AtomicU64::new(1);

/// A window of `bytes` idle for the PC's idle time was kept, `why`; counted
/// once a line (`counted`: the window's record of the line it was last
/// counted for), though the sweep looks at it once a second.
pub(crate) fn window_kept(why: Kept, bytes: u64, counted: &AtomicU64) {
    let i = match why {
        Kept::No => return,
        Kept::Hot => 4,
        Kept::Back => 5,
    };
    let line = LINE.load(Relaxed);
    if counted.swap(line, Relaxed) == line {
        return;
    }
    COUNTS[i].fetch_add(1, Relaxed);
    COUNTS[6].fetch_add(bytes, Relaxed);
}

/// The line's text: since the start `counts[0..4]`; since the last line
/// `counts[4..7]`.
fn text(c: [u64; 7]) -> String {
    format!(
        "windows outside buffers let go idle since the start: {} ({} MB), {} of them ({} MB) made again within 30 s; kept \
         past the PC's idle time since the last line: {} in use (asked for in {} of the last 44 s) and {} made again \
         soon after their last let-go ({} MB in all)",
        c[0],
        c[1] >> 20,
        c[2],
        c[3] >> 20,
        c[4],
        RULE.hot_seconds,
        c[5],
        c[6] >> 20,
    )
}

/// With the frame-rate line: what the windows' rule did, once anything was
/// let go.
pub(crate) fn line() {
    if COUNTS[0].load(Relaxed) == 0 {
        return;
    }
    let c: [u64; 7] = std::array::from_fn(|i| {
        if i < 4 {
            COUNTS[i].load(Relaxed)
        } else {
            COUNTS[i].swap(0, Relaxed)
        }
    });
    tracing::info!("{}", text(c));
    LINE.fetch_add(1, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_in_use_or_made_again_soon_is_held_past_the_short_idle() {
        assert_eq!(window_idle_ms(300_000, 44, 3), (300_000, Kept::No));
        assert_eq!(
            window_idle_ms(2_000, RULE.hot_seconds - 1, 0),
            (2_000, Kept::No)
        );
        assert_eq!(
            window_idle_ms(2_000, RULE.hot_seconds, 0),
            (10_000, Kept::Hot)
        );
        assert_eq!(window_idle_ms(2_000, 0, 1), (20_000, Kept::Back));
        assert_eq!(window_idle_ms(5_000, 30, 3), (60_000, Kept::Back));
    }

    #[test]
    fn a_window_made_again_soon_is_held_one_step_more_and_forgotten_when_not() {
        let (start, len) = (0x7fff_4560_0000u64, 6 << 20);
        assert_eq!(window_hold(start, len), 0);
        window_let_go(start, len);
        window_made(start, len);
        assert_eq!(window_hold(start, len), 1);
        window_let_go(start, len);
        window_made(start, len);
        assert_eq!(window_hold(start, len), 2);
        // Made with no let-go before it: held as any.
        window_made(start, len);
        assert_eq!(window_hold(start, len), 0);
    }

    #[test]
    fn a_window_kept_at_every_sweep_counts_once_a_line() {
        let counted = AtomicU64::new(0);
        let before = COUNTS[4].load(Relaxed);
        for _ in 0..5 {
            window_kept(Kept::Hot, 6 << 20, &counted);
        }
        assert_eq!(COUNTS[4].load(Relaxed) - before, 1);
        LINE.fetch_add(1, Relaxed);
        window_kept(Kept::Hot, 6 << 20, &counted);
        assert_eq!(
            COUNTS[4].load(Relaxed) - before,
            2,
            "counted again in the next line"
        );
    }

    #[test]
    fn the_line_says_what_was_let_go_made_again_and_kept() {
        let t = text([10, 60 << 20, 3, 18 << 20, 5, 2, 42 << 20]);
        assert!(
            t.contains("since the start: 10 (60 MB), 3 of them (18 MB) made again within 30 s"),
            "{t}"
        );
        assert!(t.contains("5 in use (asked for in 8 of the last 44 s) and 2 made again soon after their last let-go (42 MB in all)"), "{t}");
    }
}
