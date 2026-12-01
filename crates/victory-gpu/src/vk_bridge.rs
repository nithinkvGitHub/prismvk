//! Live Vulkan 1.4 (`victory-vk`) + Direct RDNA2→SPIR-V (`victory-spirv`) Bridge.
//!
//! Activated only when `VICTORY_BACKEND=vk` or `VICTORY_SPIRV_AUDIT=1` is set in the
//! environment (zero overhead on the default D3D12 path).
//!
//! Provides:
//! - Lazy `VkHost` singleton initialization on the RTX 5070 (ReBAR + Async Compute +
//!   Descriptor Buffer + 64 KB Sparse Pool + GPU Detiler).
//! - Live real-game Xbox DXBC/XDAT → SPIR-V 1.5 compilation & opcode-coverage audit
//!   so we can drive `victory-spirv` directly to 100% real-title coverage.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use tracing::info;
use victory_shader::HwStage;
use victory_spirv::{
    ComputeKernelConfig, SpirvError, compile_rdna2_compute, compile_rdna2_fragment,
    compile_rdna2_mesh, compile_rdna2_vertex,
};
use victory_vk::VkHost;

static AUDIT_ENABLED: OnceLock<bool> = OnceLock::new();
static VK_DETILE_ENABLED: OnceLock<bool> = OnceLock::new();
static VK_HOST: OnceLock<Option<Mutex<VkHost>>> = OnceLock::new();
static AUDIT_STATE: OnceLock<Mutex<AuditState>> = OnceLock::new();

#[inline]
pub fn vk_detile_enabled() -> bool {
    *VK_DETILE_ENABLED.get_or_init(|| {
        std::env::var("VICTORY_VK_DETILE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

#[derive(Default)]
struct AuditState {
    containers_seen: usize,
    programs_seen: usize,
    compiled_ok: usize,
    ok_cs: usize,
    ok_ps: usize,
    ok_vs: usize,
    ok_ms: usize,
    ir_err: usize,
    total_compile_us: u64,
    total_spirv_words: usize,
    blocking_opcodes: HashMap<String, usize>,
}

/// Returns `true` when `VICTORY_BACKEND=vk`, `VICTORY_BACKEND=vk_render`, or
/// `VICTORY_SPIRV_AUDIT=1` is set.
#[inline]
pub fn is_active() -> bool {
    *AUDIT_ENABLED.get_or_init(|| {
        victory_vk::backend_selected()
            || crate::vk_render::is_vk_render_enabled()
            || std::env::var("VICTORY_SPIRV_AUDIT")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
    })
}

/// Lazily initializes the global `VkHost` singleton on the RTX 5070 when `VICTORY_BACKEND=vk`
/// or `VICTORY_BACKEND=vk_render`.
pub fn ensure_vk_host() -> Option<&'static Mutex<VkHost>> {
    VK_HOST
        .get_or_init(|| {
            if !victory_vk::backend_selected() && !crate::vk_render::is_vk_render_enabled() {
                return None;
            }
            match VkHost::new(32, 16) {
                Ok(host) => Some(Mutex::new(host)),
                Err(err) => {
                    tracing::warn!(%err, "vk_bridge: VkHost init failed");
                    None
                }
            }
        })
        .as_ref()
}

/// Audits a live raw Xbox DXBC/XDAT shader container through `victory-spirv`, logging
/// exact compile rate, speed, and top blocking RDNA2 opcodes every 250 containers.
pub fn audit_xbox_shader_container(container_bytes: &[u8]) {
    if !is_active() {
        return;
    }
    let _ = ensure_vk_host();

    let Ok(container) = victory_shader::Container::parse(container_bytes) else {
        return;
    };
    let Some(dxil_part) = container.part(victory_shader::FourCC(*b"DXIL")) else {
        return;
    };
    let Ok(progs) = victory_shader::native_programs(dxil_part.data) else {
        return;
    };
    if progs.is_empty() {
        return;
    }

    let state_lock = AUDIT_STATE.get_or_init(|| Mutex::new(AuditState::default()));
    let mut st = state_lock.lock().unwrap_or_else(|e| e.into_inner());
    st.containers_seen += 1;

    for np in progs {
        st.programs_seen += 1;
        let t0 = Instant::now();
        let prog = match victory_shader::ir::build(&np.code, np.wave64, np.vgprs.max(1)) {
            Ok(p) => p,
            Err(_) => {
                st.ir_err += 1;
                continue;
            }
        };
        let res = match np.stage {
            HwStage::Ps => compile_rdna2_fragment(&prog),
            HwStage::Vs => compile_rdna2_vertex(&prog),
            HwStage::Ms => compile_rdna2_mesh(&prog, 64, 64),
            _ => compile_rdna2_compute(&prog, ComputeKernelConfig::default()),
        };
        match res {
            Ok(words) => {
                st.compiled_ok += 1;
                let stage_name = match np.stage {
                    HwStage::Ps => {
                        st.ok_ps += 1;
                        "ps"
                    }
                    HwStage::Vs => {
                        st.ok_vs += 1;
                        "vs"
                    }
                    HwStage::Ms => {
                        st.ok_ms += 1;
                        "ms"
                    }
                    _ => {
                        st.ok_cs += 1;
                        "cs"
                    }
                };
                st.total_spirv_words += words.len();
                st.total_compile_us += t0.elapsed().as_micros() as u64;
                if crate::vk_render::is_vk_render_enabled() {
                    let hash = st.programs_seen as u64;
                    crate::vk_render::cache_spirv_shader(hash, stage_name, words);
                }
            }
            Err(SpirvError::UnsupportedInst(op)) => {
                *st.blocking_opcodes.entry(op).or_insert(0) += 1;
            }
            Err(SpirvError::InvalidIr(msg)) => {
                *st.blocking_opcodes
                    .entry(format!("InvalidIr({msg})"))
                    .or_insert(0) += 1;
            }
        }
    }

    if st.containers_seen % 250 == 0 {
        let pct = if st.programs_seen > 0 {
            (st.compiled_ok as f64 / st.programs_seen as f64) * 100.0
        } else {
            0.0
        };
        let avg_us = if st.compiled_ok > 0 {
            st.total_compile_us / st.compiled_ok as u64
        } else {
            0
        };
        let mut top: Vec<(&String, &usize)> = st.blocking_opcodes.iter().collect();
        top.sort_by(|a, b| b.1.cmp(a.1));
        let top_str: Vec<String> = top
            .into_iter()
            .take(10)
            .map(|(op, c)| format!("{op}:{c}"))
            .collect();
        info!(
            containers = st.containers_seen,
            programs = st.programs_seen,
            compiled_ok = st.compiled_ok,
            cs = st.ok_cs,
            ps = st.ok_ps,
            vs = st.ok_vs,
            ms = st.ok_ms,
            pct = format!("{pct:.1}%"),
            avg_us,
            ir_err = st.ir_err,
            top_missing = %top_str.join(", "),
            "victory-spirv live audit"
        );
    }
}

/// Offloads a 32bpp Xbox `64KB_D` texture detile directly to the RTX 5070 Vulkan 1.4
/// Async Compute queue when `VICTORY_VK_DETILE=1` + `VICTORY_BACKEND=vk` are active.
pub fn try_gpu_detile_64kb_d_32bpp(
    swizzled_src: &[u8],
    linear_dst: &mut [u8],
    width: u32,
    height: u32,
) -> bool {
    if !vk_detile_enabled() {
        return false;
    }
    let Some(lock) = ensure_vk_host() else {
        return false;
    };
    let mut host = lock.lock().unwrap_or_else(|e| e.into_inner());
    host.detile_64kb_d_32bpp(swizzled_src, linear_dst, width, height)
        .unwrap_or(false)
}
