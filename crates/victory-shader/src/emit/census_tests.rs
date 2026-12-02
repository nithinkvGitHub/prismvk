//! An ISA census: every opcode of every table is embedded in a minimal
//! pixel program and driven through the whole translation pipeline. The
//! outcome must be a translation or a refusal naming what it lacks; a
//! panic is a bug on a path a title could reach with the same encoding.

use super::container::{self, SigElement};
use super::{HostShader, emit};
use crate::dxbc::{Container, FourCC};
use crate::gfx10::opcodes;
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::{ShaderError, gfx10, io, ir, resource, structure};
use std::panic::{AssertUnwindSafe, catch_unwind};

fn program(instr: &[u32]) -> NativeProgram {
    let mut words = vec![0x7E02_0285];
    words.extend_from_slice(instr);
    words.extend_from_slice(&[0xF800_1883, 0x0000_0100, 0xBF81_0000]);
    NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 2,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn output_signature() -> Container<'static> {
    let el = |name: &str, kind, comp| SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp,
        interp: 0,
        row: None,
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    };
    let osg1 = container::signature(&[el("SV_Depth", 17, 9), el("SV_StencilRef", 20, 5)], false);
    let bytes: &'static [u8] = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]).leak();
    Container::parse(bytes).unwrap()
}

/// The instruction words each family's opcode is encoded with. Sources
/// are inline constants and registers read as v0: the census measures
/// whether the pipeline can shape and express the operation, not its
/// operands.
fn words(family: &str, op: u16) -> Vec<u32> {
    let op = u32::from(op);
    match family {
        "SOP2" => vec![0x8000_0000 | op << 23 | 128 | 128 << 8],
        "SOPK" => vec![0xB000_0000 | op << 23],
        "SOP1" => vec![0xBE80_0000 | op << 8 | 128],
        "SOPC" => vec![0xBF00_0000 | op << 16 | 128 | 128 << 8],
        "SOPP" => vec![0xBF80_0000 | (op & 0x7F) << 16],
        "SMEM" => vec![0xF400_0000 | op << 18, 0],
        "VOP2" => vec![op << 25 | 257 | 1 << 9],
        "VOP1" => vec![0x7E00_0000 | op << 9 | 257],
        "VOPC" => vec![0x7C00_0000 | op << 17 | 257 | 1 << 9],
        "VOP3" => vec![0xD400_0000 | op << 16, 128 | 128 << 9 | 128 << 18],
        "VOP3P" => vec![0xCC00_0000 | op << 16, 128 | 128 << 9 | 128 << 18],
        "VINTRP" => vec![0xC800_0000 | op << 16],
        "DS" => vec![0xD800_0000 | op << 18, 0],
        "MUBUF" => vec![0xE000_0000 | (op & 0x7F) << 18 | (op >> 7 & 1) << 25, 0],
        "MTBUF" => vec![0xE800_0000 | (op & 7) << 16, (op >> 3 & 1) << 21],
        "MIMG" => vec![0xF000_0000 | (op & 0x7F) << 18 | (op >> 7 & 1), 0],
        "GLOBAL" => vec![0xDC00_0000 | 2 << 14 | op << 18, 0],
        "SCRATCH" => vec![0xDC00_0000 | 1 << 14 | op << 18, 0],
        "FLAT" => vec![0xDC00_0000 | op << 18, 0],
        _ => unreachable!("{family}"),
    }
}

/// `v_madmk_f32` and its siblings consume the following dword as their
/// inline constant, and `s_setreg_imm32_b32` the dword after it.
fn eats_a_literal(name: &str) -> bool {
    matches!(
        name,
        "v_madmk_f32"
            | "v_madak_f32"
            | "v_fmamk_f32"
            | "v_fmaak_f32"
            | "v_madmk_f16"
            | "v_madak_f16"
            | "v_fmamk_f16"
            | "v_fmaak_f16"
            | "s_setreg_imm32_b32"
    )
}

fn families() -> Vec<(&'static str, &'static [(u16, &'static str)])> {
    vec![
        ("SOP2", opcodes::SOP2),
        ("SOPK", opcodes::SOPK),
        ("SOP1", opcodes::SOP1),
        ("SOPC", opcodes::SOPC),
        ("SOPP", opcodes::SOPP),
        ("SMEM", opcodes::SMEM),
        ("VOP2", opcodes::VOP2),
        ("VOP1", opcodes::VOP1),
        ("VOPC", opcodes::VOPC),
        ("VOP3", opcodes::VOP3),
        ("VOP3P", opcodes::VOP3P),
        ("VINTRP", opcodes::VINTRP),
        ("DS", opcodes::DS),
        ("MUBUF", opcodes::MUBUF),
        ("MTBUF", opcodes::MTBUF),
        ("MIMG", opcodes::MIMG),
        ("GLOBAL", opcodes::GLOBAL),
        ("SCRATCH", opcodes::SCRATCH),
        ("FLAT", opcodes::FLAT),
    ]
}

/// Translate one program; `Ok` if the pipeline emits a shader.
fn translate(c: &Container, native: &NativeProgram) -> Result<HostShader, ShaderError> {
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    emit(c, native, &p, &st, &io, &res)
}

#[test]
fn every_opcode_translate_or_refuse_never_panic() {
    let c = &output_signature();
    // The program around the instruction must itself be translatable.
    match translate(c, &program(&words("VOP1", 1))) {
        Ok(_) => {}
        Err(e) => panic!("baseline: {e}"),
    }

    let mut ok = 0usize;
    let mut refused = 0usize;
    let mut panics = vec![];
    let mut wrong_name = vec![];
    for (family, table) in families() {
        for &(op, name) in table {
            let mut instr = words(family, op);
            if eats_a_literal(name) {
                instr.push(0);
            }
            let native = program(&instr);
            // The decoder must read back the name the table promises, or
            // the encoder (this test) and the decoder disagree.
            match gfx10::decode(native.patched_code().as_slice()) {
                Ok(decoded) if decoded[1].name() != Some(name) => wrong_name.push(format!(
                    "{family} {op:#05x} {name} decodes as {:?}",
                    decoded[1].name()
                )),
                Err(e) => wrong_name.push(format!("{family} {op:#05x} {name} {e}")),
                Ok(_) => {}
            }
            let outcome = catch_unwind(AssertUnwindSafe(|| translate(c, &native)));
            match outcome {
                Ok(Ok(_)) => ok += 1,
                Ok(Err(e)) => {
                    refused += 1;
                    eprintln!("census {family} {op:#05x} {name} refused: {e}");
                }
                Err(_) => panics.push(format!("{family} {op:#05x} {name}")),
            }
        }
    }
    eprintln!(
        "census: {ok} translated, {refused} refused, {} panicked",
        panics.len()
    );
    assert!(
        wrong_name.is_empty(),
        "the decoder names these differently:\n{}",
        wrong_name.join("\n")
    );
    assert!(
        panics.is_empty(),
        "panicking opcodes:\n{}",
        panics.join("\n")
    );
}

#[test]
#[ignore = "profiles hot GTA 6 compute shaders from VICTORY_KNOWN_SHADERS"]
fn profile_hot_compute_shaders_from_known_cache() {
    let Some(path) = std::env::var_os("VICTORY_KNOWN_SHADERS") else {
        eprintln!("VICTORY_KNOWN_SHADERS not set");
        return;
    };
    let bytes = std::fs::read(&path).expect("read known-shaders.bin");
    let hot: &[&str] = &[
        "3b471c122be79b3e",
        "9146291b38ea9ce1",
        "764ca63daec9c616",
        "87bf9e3f2bf2f052",
        "0184869d6e47e5fa",
        "037ba4fa5aecbf89",
        "2dc364df5d3278b8",
        "34fb51b8a0312e82",
        "03c01507703d7449",
        "44fdeb707f882b7d",
        "0a5d4f9047b3dce4",
        "08055d95e9ee79c0",
        "00e6aef268b1ef81",
    ];
    let (mut total_cs, mut wave64_cs, mut vgpr_over_126, mut vgpr_over_96) = (0u32, 0u32, 0u32, 0u32);
    let (mut has_legacy_mul, mut has_trig, mut has_wide_load) = (0u32, 0u32, 0u32);
    let mut pos = 0usize;
    while pos + 37 <= bytes.len() {
        let hash = &bytes[pos + 1..pos + 9];
        let len = u32::from_le_bytes(bytes[pos + 33..pos + 37].try_into().unwrap()) as usize;
        pos += 37;
        let Some(container) = bytes.get(pos..pos + len) else { break };
        pos += len;
        let Ok(c) = crate::dxbc::Container::parse(container) else { continue };
        let Some(part) = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC)) else {
            continue;
        };
        let Ok(natives) = crate::native_programs(part.data) else { continue };
        let short: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        for n in natives.iter().filter(|n| n.stage == HwStage::Cs) {
            total_cs += 1;
            if n.wave64 {
                wave64_cs += 1;
                if n.vgprs > 126 {
                    vgpr_over_126 += 1;
                }
                if n.vgprs > 96 {
                    vgpr_over_96 += 1;
                }
            }
            let (mut lmul, mut trig, mut wload, mut inst_cnt) = (0u32, 0u32, 0u32, 0u32);
            if let Ok(insts) = gfx10::decode(&n.code) {
                inst_cnt = insts.len() as u32;
                for i in &insts {
                    if let Some(nm) = i.name() {
                        if nm.contains("mul_legacy") || nm.contains("mad_legacy") || nm.contains("fma_legacy") {
                            lmul += 1;
                        }
                        if nm.contains("sin_f32") || nm.contains("cos_f32") {
                            trig += 1;
                        }
                        if nm.contains("load_dwordx4") || nm.contains("load_dwordx3") || nm.contains("load_dwordx2") {
                            wload += 1;
                        }
                    }
                }
            }
            if lmul > 0 { has_legacy_mul += 1; }
            if trig > 0 { has_trig += 1; }
            if wload > 0 { has_wide_load += 1; }
            if hot.contains(&short.as_str()) {
                let threads = match n.io {
                    crate::native::StageIo::Cs(cs) => cs.threads,
                    _ => [0, 0, 0],
                };
                eprintln!(
                    "HOT CS {short}: wave64={} vgprs={} threads={:?} insts={} legacy_mul={} trig={} wide_load={}",
                    n.wave64, n.vgprs, threads, inst_cnt, lmul, trig, wload
                );
            }
        }
    }
    eprintln!(
        "CS CENSUS: total={total_cs} wave64={wave64_cs} wave64_vgpr>126={vgpr_over_126} wave64_vgpr>96={vgpr_over_96} legacy_mul={has_legacy_mul} trig={has_trig} wide_load={has_wide_load}"
    );
}
