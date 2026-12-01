//! RDNA2 -> SPIR-V 1.5 Coverage & Compile-Speed Benchmark CLI (`spirv-bench`).
//!
//! Scans a directory of DXBC/XDAT shader containers at runtime (read-only), decodes
//! each GFX10 RDNA2 program via `victory-shader`, compiles it with `victory-spirv`,
//! and reports exact compile rate, compile throughput, and top unsupported opcodes.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use victory_spirv::{ComputeKernelConfig, SpirvError, compile_rdna2_compute};

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = match args.next() {
        Some(p) => PathBuf::from(p),
        None => {
            eprintln!("Usage: spirv-bench <shader-cache-dir> [max_files]");
            std::process::exit(2);
        }
    };
    let max_files: usize = args
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);

    let mut files = Vec::new();
    collect_files(&dir, &mut files, max_files);
    println!("Scanning {} shader files from {}...", files.len(), dir.display());

    let mut total_programs = 0usize;
    let mut compiled_ok = 0usize;
    let mut ir_failed = 0usize;
    let mut unsupported: HashMap<String, usize> = HashMap::new();
    let mut total_words = 0usize;

    let t0 = Instant::now();
    for path in &files {
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        let Ok(container) = victory_shader::Container::parse(&bytes) else {
            continue;
        };
        let Some(dxil_part) = container.part(victory_shader::FourCC(*b"DXIL")) else {
            continue;
        };
        let Ok(progs) = victory_shader::native_programs(dxil_part.data) else {
            continue;
        };
        for np in progs {
            total_programs += 1;
            let prog = match victory_shader::ir::build(&np.code, np.wave64, np.vgprs.max(1)) {
                Ok(p) => p,
                Err(_) => {
                    ir_failed += 1;
                    continue;
                }
            };
            match compile_rdna2_compute(&prog, ComputeKernelConfig::default()) {
                Ok(words) => {
                    compiled_ok += 1;
                    total_words += words.len();
                }
                Err(SpirvError::UnsupportedInst(op)) => {
                    *unsupported.entry(op).or_insert(0) += 1;
                }
                Err(SpirvError::InvalidIr(msg)) => {
                    *unsupported.entry(format!("InvalidIr({msg})")).or_insert(0) += 1;
                }
            }
        }
    }
    let elapsed = t0.elapsed();

    let pct = if total_programs > 0 {
        (compiled_ok as f64 / total_programs as f64) * 100.0
    } else {
        0.0
    };
    println!(
        "Done in {:.2} ms | programs={} | compiled_ok={} ({:.1}%) | ir_err={} | spirv_kb={}",
        elapsed.as_secs_f64() * 1000.0,
        total_programs,
        compiled_ok,
        pct,
        ir_failed,
        (total_words * 4) / 1024
    );

    let mut top: Vec<(String, usize)> = unsupported.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    println!("Top 25 blocking opcodes:");
    for (op, cnt) in top.into_iter().take(25) {
        println!("  {:>5}  {}", cnt, op);
    }
}

fn collect_files(dir: &PathBuf, out: &mut Vec<PathBuf>, limit: usize) {
    if out.len() >= limit {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        if out.len() >= limit {
            break;
        }
        let p = entry.path();
        if p.is_dir() {
            collect_files(&p, out, limit);
        } else {
            out.push(p);
        }
    }
}
