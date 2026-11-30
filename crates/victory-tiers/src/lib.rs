//! Tiered memory for an emulated unified memory pool.
//!
//! A console with one pool shared by its CPU and GPU, emulated on a PC with
//! system RAM and a card's own memory, keeps copies of the guest's memory in
//! several places: the card's memory (device-local), memory the CPU writes
//! and the card reads over the bus (upload or write-back heaps), plain host
//! memory, the guest's memory itself (used in place), or nowhere (dropped,
//! made again from the guest's memory at the next use). Each place costs
//! something different: room on the card, the system's commit charge, bus
//! traffic per read, CPU time per refresh.
//!
//! This crate is the part of that which does not depend on any title, API
//! or OS, so that other forks and other emulators can use it:
//!
//! - [`Tier`] and [`Account`]: the places a copy can live, and the budgets
//!   they charge (the card's memory, the system's commit). On Windows a
//!   copy in the card's memory charges both: the video memory manager
//!   promises the commit to be able to evict it.
//! - [`Moment`]: one clock of frames and tenths of a second, and the rule
//!   that something is idle only once both have passed.
//! - [`Heat`]: an object's access statistics, kept in a few atomics on the
//!   object itself and noted on the hot paths for the cost of a load and a
//!   compare: when it was last used, and in which of the last 44 seconds it
//!   was used, written by the CPU, written by the GPU.
//! - [`Ghosts`]: what was let go lately, so that a copy made again soon
//!   after counts as a refault, the measure of letting go of the wrong copy.
//! - [`budget`]: an account's reading, the line where it is over (with
//!   hysteresis), the state over / cooling / under, and the lowest of the
//!   last few limits (the system moves a card's budget several times a
//!   second).
//!
//! - [`policy`]: rules for what to let go and when ([`IdleRule`],
//!   [`Holds`], `block_covering`, `commit_cutoff`).
//! - [`sim`]: a deterministic benchmark replaying a workload (a trace
//!   recorded in play, or a made-up one) against rules, before against
//!   after: `cargo run -p victory-tiers --release --example tiers_bench --
//!   [trace ...]`.
//!
//! The policy that ranks every object of every kind against one budget per
//! account, and the backend trait the GPU code implements, come next.

pub mod budget;
mod ghost;
mod heat;
mod moment;
pub mod policy;
pub mod sim;

pub use budget::{Account, Line, Look, Lowest, Pressure, Reading};
pub use ghost::{Ghosts, Refault, TAGS};
pub use heat::{Bits, Heat, Seen};
pub use moment::Moment;
pub use policy::{Holds, IdleRule, Kept};

/// Where a copy of guest memory lives, from nearest the GPU to farthest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    /// The card's own memory (device-local, not CPU-visible).
    Device,
    /// The card's memory the CPU can write (resizable BAR, write-combined):
    /// fast for the GPU, slow for the CPU to read back.
    DeviceMapped,
    /// System memory the card reads over the bus (upload or CPU write-back
    /// heaps): every GPU read crosses the bus.
    HostShared,
    /// Plain host memory the GPU cannot read: staging, snapshots, books.
    Host,
    /// The guest's own memory, used in place: no copy at all.
    Source,
    /// Nowhere: made again from the guest's memory at the next use.
    Cold,
}

/// A budget copies are charged against.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Charge {
    /// The card's memory, against the budget the system gives the process.
    Device,
    /// The system's commit charge, against its limit.
    Commit,
}

impl Tier {
    /// What a byte held in this tier is charged against. A copy in the
    /// card's memory is charged to the commit too: the video memory manager
    /// promises the commit at creation so it can always evict it, resident
    /// or not, until it is released.
    pub fn charges(self) -> &'static [Charge] {
        match self {
            Tier::Device | Tier::DeviceMapped => &[Charge::Device, Charge::Commit],
            Tier::HostShared | Tier::Host => &[Charge::Commit],
            Tier::Source | Tier::Cold => &[],
        }
    }

    /// Whether the GPU can read a copy here without one being made first.
    pub fn gpu_visible(self) -> bool {
        matches!(
            self,
            Tier::Device | Tier::DeviceMapped | Tier::HostShared | Tier::Source
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cards_memory_is_charged_to_the_commit_too() {
        assert_eq!(Tier::Device.charges(), &[Charge::Device, Charge::Commit]);
        assert_eq!(Tier::HostShared.charges(), &[Charge::Commit]);
        assert!(Tier::Cold.charges().is_empty());
        assert!(Tier::Device < Tier::HostShared && Tier::HostShared < Tier::Cold);
        assert!(!Tier::Host.gpu_visible() && Tier::Source.gpu_visible());
    }
}
