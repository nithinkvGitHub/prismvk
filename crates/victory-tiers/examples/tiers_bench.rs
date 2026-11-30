//! The tiers' benchmark: workloads replayed against the rule before (the
//! host's idle time alone) and the rule after (heat and refaults), printed
//! as Markdown tables.
//!
//! ```text
//! cargo run -p victory-tiers --release --example tiers_bench -- [options] [trace ...]
//!   trace            a file written in play with VICTORY_TIERS_TRACE=<file>
//!   --seed N         the first seed of the made-up loads (42)
//!   --seeds N        how many seeds each card load is run with (5)
//!   --per-copy-ms X  fixed cost of making a copy: buffer and residency (2.0)
//!   --copy-gb-s X    copying a copy's bytes (5.0)
//! ```

use victory_tiers::IdleRule;
use victory_tiers::sim::card::{self, CardCosts, CardRule, Guard, KeepBelow, Rank, Shape};
use victory_tiers::sim::commit::{self, CommitCosts, CommitRule, CommitShape, Ranked, Today};
use victory_tiers::sim::{Costs, HostIdle, Policy, Trace, replay, synthetic, table};

fn main() {
    let mut seed = 42u64;
    let mut seeds = 5u64;
    let mut costs = Costs::default();
    let mut traces = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .unwrap_or_else(|| panic!("{name} needs a value"))
        };
        match arg.as_str() {
            "--seed" => seed = value("--seed").parse().expect("--seed N"),
            "--seeds" => seeds = value("--seeds").parse::<u64>().expect("--seeds N").max(1),
            "--per-copy-ms" => {
                costs.per_copy_ms = value("--per-copy-ms").parse().expect("--per-copy-ms X")
            }
            "--copy-gb-s" => costs.copy_gb_s = value("--copy-gb-s").parse().expect("--copy-gb-s X"),
            "-h" | "--help" => {
                println!(
                    "usage: tiers_bench [--seed N] [--seeds N] [--per-copy-ms X] [--copy-gb-s X] [trace ...]"
                );
                return;
            }
            path => traces.push(path.to_owned()),
        }
    }
    // Before, after, and the two halves of after alone.
    let heat_only = IdleRule {
        hold_most_ms: 0,
        ..IdleRule::WINDOWS
    };
    let refaults_only = IdleRule {
        hot_seconds: u32::MAX,
        ..IdleRule::WINDOWS
    };
    let rules: [&dyn Policy; 4] = [&HostIdle, &IdleRule::WINDOWS, &heat_only, &refaults_only];
    let run = |title: &str, trace: &Trace| {
        let reports: Vec<_> = rules
            .iter()
            .map(|rule| replay(trace, *rule, costs))
            .collect();
        println!("{}", table(title, trace, &reports));
    };
    println!(
        "# Tiered memory: windows let go, before and after\n\nA copy costs {} ms to make plus its bytes at {} GB/s. \
         \"Made again within 30 s\" counts copies made again within 30 s of being let go: memory given back that came \
         straight back.\n",
        costs.per_copy_ms, costs.copy_gb_s
    );
    let pressure = synthetic::idle(&[(60, 10_000), (180, 5_000), (60, 2_000)]);
    run(
        "Made up: a play stretch under memory pressure (900 windows of 6 MiB; idle time 10 s, then 5 s, then 2 s)",
        &synthetic::windows(seed, 900, &pressure),
    );
    let plenty = synthetic::idle(&[(300, 300_000)]);
    run(
        "Made up: the same with plenty of memory (idle time 300 s)",
        &synthetic::windows(seed, 900, &plenty),
    );
    println!(
        "# The card: textures let go when over its budget\n\nTextures sit in 64 MiB blocks; one let go leaves the card only \
         with its block. A refault is a texture read again within 30 s of being let go: drawn without it until it is \
         uploaded again (pop-in). Loads are made up (no play needed), deterministic by seed.\n"
    );
    for (title, shape) in [
        (
            "Steady: one area, everything fits (the control)",
            Shape::STEADY,
        ),
        (
            "Streaming: play moves through six areas at full budget",
            Shape::STREAMING,
        ),
        (
            "Budget cut: the same, the system cutting the budget to 12.6 GB for 90 s",
            Shape::BUDGET_CUT,
        ),
    ] {
        let mut runs: Vec<Vec<card::CardReport>> = vec![Vec::new(); 7];
        for s in 0..seeds {
            let load = card::load(seed + s, &shape);
            let rules: [&mut dyn CardRule; 7] = [
                &mut KeepBelow,
                &mut Guard::new(Rank::LastUse),
                &mut Guard::new(Rank::Frequency),
                &mut Guard::new(Rank::SecondLastUse),
                &mut Guard::new(Rank::Overdue),
                &mut Guard::holding(false),
                &mut Guard::holding(true),
            ];
            for (i, rule) in rules.into_iter().enumerate() {
                runs[i].push(card::replay(&load, rule, CardCosts::default()));
            }
        }
        println!("{}", card::table(title, &shape, &runs));
    }
    println!(
        "# Commit: the buffers we keep for reuse when the system's commit runs short\n\nOur pools (staging blocks, send \
         memory, scratch chunks, copy sources, snapshot buffers) keep freed buffers to use again. Under 0 left an \
         allocation fails. A buffer made within 30 s of its pool freeing one was freed for nothing.\n"
    );
    for (title, shape) in [
        ("Roomy: 10-12 GB left (the control)", CommitShape::ROOMY),
        (
            "Tight: about 1.5-5 GB left, as in the 20:07 log",
            CommitShape::TIGHT,
        ),
        (
            "Squeeze: tight, and something else taking 3 GB for 40 s",
            CommitShape::SQUEEZE,
        ),
        (
            "Crunch: tight, and something else taking 5 GB for 40 s (commit runs out)",
            CommitShape::CRUNCH,
        ),
    ] {
        let mut runs: Vec<Vec<commit::CommitReport>> = vec![Vec::new(); 2];
        for s in 0..seeds {
            let load = commit::load(seed + s, &shape);
            let rules: [&mut dyn CommitRule; 2] = [&mut Today::default(), &mut Ranked::default()];
            for (i, rule) in rules.into_iter().enumerate() {
                runs[i].push(commit::replay(&load, rule, CommitCosts::default()));
            }
        }
        println!("{}", commit::table(title, &shape, &runs));
    }
    for path in traces {
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        match Trace::parse(&text) {
            Ok(trace) => run(&format!("Recorded: {path}"), &trace),
            Err(e) => eprintln!("{path}: {e}"),
        }
    }
}
