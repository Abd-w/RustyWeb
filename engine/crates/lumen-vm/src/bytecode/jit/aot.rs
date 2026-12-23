//! Native images (AOT-MC) of the shared bytecode, for every language on the shared loop.
//!
//! The JIT's own translator compiles each prototype ahead of time ([`translate::Hints::aot`]):
//! the code embeds no address of this process, naming the prototype, its inline caches, its call
//! sites, the call epoch and the binary's helpers through GOT symbols instead, and it takes no
//! feedback. It keeps the JIT's speculation and deopt model: a failed guard exits to the
//! interpreter, and a prototype whose guards keep failing is recompiled by the JIT as usual.
//! Prototypes asked to run natively (`Proto::request_native`, typed code) compile without
//! speculation, as they would at run time.
//!
//! Helpers are addressed relative to an anchor of this binary, so an image runs only under the
//! build that made it; a hash of the helpers' first bytes checks that at load (the caller falls
//! back to the image's bytecode on a mismatch). Images are compiled with
//! `lumen_codegen::target_codegen::compile_aot`, linked by `aot_image::link` and framed in the
//! format-7 native container, like every other native image.

use std::rc::Rc;

use lumen_codegen::aot_image;
use lumen_codegen::ir::InstData;
use lumen_common::aot::got::Kind as GotKind;
use lumen_common::aot::{native_data, Language, NativeContainer, SEC_NATIVE_CODE, SEC_NATIVE_DATA};
use lumen_common::aot::wire::{Reader, Writer};
use lumen_common::target::{Abi, Arch, Placement, Profile, TargetSpec};

use super::analyze::Kind;
use super::translate::{self, Sym};
use super::{CallCell, Native, CALL_WAYS};
use crate::bytecode::{Lang, Proto};
use crate::exec::tier::FS_CODE;

/// Bumped when the metadata below or the translator's AOT contract changes.
const FORMAT: u64 = 1;

/// Bytes of each helper hashed into the build check.
const CHECK_BYTES: usize = 16;

#[inline(never)]
extern "C-unwind" fn anchor() {}

fn fnv(b: &[u8]) -> u64 {
    lumen_common::fasthash::fnv1a64(lumen_common::fasthash::FNV1A64_OFFSET, b)
}

fn anchor_addr() -> usize {
    anchor as *const () as usize
}

/// The host's native target for images of a language whose bytecode images have fingerprint
/// `bytecode_fp` (None where the shared JIT has no AOT backend).
pub fn host_target(lumen_version: [u8; 16], bytecode_fp: u64) -> Option<TargetSpec> {
    let (arch, abi) = if cfg!(target_arch = "x86_64") {
        (Arch::X86_64, if cfg!(target_os = "windows") { Abi::Win64 } else { Abi::SysV64 })
    } else if cfg!(all(target_arch = "aarch64", not(target_os = "ios"))) {
        let abi = if cfg!(target_vendor = "apple") {
            Abi::Apple64
        } else if cfg!(target_os = "windows") {
            Abi::Win64
        } else {
            Abi::Aapcs64
        };
        (Arch::Aarch64, abi)
    } else {
        return None;
    };
    let native_fp = fnv(&[FORMAT.to_le_bytes(), bytecode_fp.to_le_bytes()].concat()) | 1;
    Some(TargetSpec {
        lumen_version,
        bytecode_fp: bytecode_fp | 1,
        native_fp,
        arch,
        abi,
        pointer_width: 64,
        page_size: lumen_os::jitmem::host_page_size(),
        features: 0,
        builtin_modules_hash: 0,
        profile: Profile::Full,
        code_placement: Placement::Ram,
    })
}

/// A compiled image: the functions to link and the metadata the loader needs (stored next to
/// the bytecode in the image's data payload).
pub struct Compiled {
    pub functions: Vec<aot_image::Function>,
    pub meta: Vec<u8>,
    /// `(prototype name, reason)` of prototypes left to the interpreter and the JIT.
    pub skipped: Vec<(String, String)>,
}

struct Unit {
    proto: u32,
    sites: u32,
    osr: Vec<u32>,
    guarded: Vec<u32>,
    read_guards: Vec<(u32, u32, u32)>,
    entries: Vec<Vec<(u8, Kind)>>,
}

fn kind_tag(k: Kind) -> u8 {
    match k {
        Kind::Undef => 0,
        Kind::Num => 1,
        Kind::Int => 2,
        Kind::Bool => 3,
        Kind::Boxed => 4,
    }
}

fn tag_kind(t: u8) -> Result<Kind, &'static str> {
    Ok(match t {
        0 => Kind::Undef,
        1 => Kind::Num,
        2 => Kind::Int,
        3 => Kind::Bool,
        4 => Kind::Boxed,
        _ => return Err("bad register kind"),
    })
}

fn hints<'a, L: Lang>(lang: &L, p: &Proto<L>, regs: &'a [L::Value]) -> translate::Hints<'a, L::Value> {
    translate::Hints {
        regs,
        header: None,
        widen_pcs: Vec::new(),
        int_pcs: Vec::new(),
        num_pcs: Vec::new(),
        num_regs: [0; 4],
        widen_regs: [0; 4],
        hole_regs: [0; 4],
        exit_pcs: Vec::new(),
        loose_pcs: Vec::new(),
        plain: translate::plain_regs(lang, p),
        speculate: !p.native_requested(),
        call_epoch: lang.jit_call_epoch() as usize,
        aot: true,
        slots: Vec::new(),
    }
}

/// Whether `imm` may be an address in this binary (near one of its helpers): such a constant
/// would not survive relocation.
fn near_code(imm: i64, code: &[usize]) -> bool {
    const SPAN: usize = 256 << 20;
    let v = imm as u64 as usize;
    code.iter().any(|&c| v.abs_diff(c) < SPAN)
}

/// Compile every prototype of `protos` (in the order the image's decoder yields them) for
/// `target`. `twin` is a second, independent decode of the same image: a prototype whose code
/// differs between the two embeds an address of its own and is left out.
pub fn compile<L: Lang>(lang: &L, protos: &[Rc<Proto<L>>], twin: &[Rc<Proto<L>>], target: &TargetSpec) -> Result<Compiled, String> {
    if protos.len() != twin.len() {
        return Err("prototype lists differ".into());
    }
    if !super::native::HAS_BACKEND || L::JIT.is_none() {
        return Err("the language has no native code generator".into());
    }
    let mut syms: Vec<(u32, Sym)> = Vec::new();
    let mut functions = Vec::new();
    let mut units = Vec::new();
    let mut skipped = Vec::new();
    for (i, (p, q)) in protos.iter().zip(twin).enumerate() {
        let regs = super::hint::entry_regs(p);
        let built = translate::build(p, &hints(lang, p, &regs)).and_then(|a| Ok((a, translate::build(q, &hints(lang, q, &regs))?)));
        let ((mut func, rest), (func2, rest2)) = match built {
            Ok(b) => b,
            Err(e) => {
                skipped.push((p.name.to_string(), e));
                continue;
            }
        };
        if rest.syms != rest2.syms || format!("{func}") != format!("{func2}") {
            skipped.push((p.name.to_string(), "the code embeds an address".into()));
            continue;
        }
        let code: Vec<usize> = rest.syms.iter().filter_map(|s| if let Sym::Code(a) = s { Some(*a) } else { None }).collect();
        if func.insts.iter().any(|d| matches!(d, InstData::Iconst { imm, .. } if near_code(*imm, &code))) {
            skipped.push((p.name.to_string(), "the code embeds an address of the binary".into()));
            continue;
        }
        let compiled = (|| {
            lumen_codegen::verify::verify(&func).map_err(|e| format!("verify: {e}"))?;
            lumen_codegen::opt::optimize(&mut func);
            lumen_codegen::verify::verify(&func).map_err(|e| format!("verify after optimize: {e}"))?;
            let base = syms.len() as u32;
            lumen_codegen::target_codegen::compile_aot(&func, target, None, |id| Some((GotKind::Helper, base + id)))
        })();
        match compiled {
            Ok(f) => {
                syms.extend(rest.syms.iter().map(|&s| (i as u32, s)));
                functions.push(f);
                units.push(Unit {
                    proto: i as u32,
                    sites: rest.sites,
                    osr: rest.osr,
                    guarded: rest.guarded,
                    read_guards: rest.read_guards,
                    entries: rest.entries,
                });
            }
            Err(e) => skipped.push((p.name.to_string(), e)),
        }
    }
    let base = anchor_addr();
    let mut w = Writer::new();
    w.u64_le(FORMAT);
    let mut check = Vec::new();
    w.usize(syms.len());
    for &(pi, s) in &syms {
        match s {
            Sym::Code(a) => {
                w.u8(0);
                w.iv(a as i64 - base as i64);
                // SAFETY: helpers and static tables of this binary are readable for this long.
                check.extend_from_slice(unsafe { std::slice::from_raw_parts(a as *const u8, CHECK_BYTES) });
            }
            Sym::Proto => {
                w.u8(1);
                w.uv(pi as u64);
            }
            Sym::Epoch => w.u8(2),
            Sym::Ic(n) => {
                w.u8(3);
                w.uv(pi as u64);
                w.uv(n as u64);
            }
            Sym::Site(n) => {
                w.u8(4);
                w.uv(pi as u64);
                w.uv(n as u64);
            }
        }
    }
    w.u64_le(fnv(&check));
    w.usize(units.len());
    for u in &units {
        w.uv(u.proto as u64);
        w.uv(u.sites as u64);
        w.usize(u.osr.len());
        u.osr.iter().for_each(|&x| w.uv(x as u64));
        w.usize(u.guarded.len());
        u.guarded.iter().for_each(|&x| w.uv(x as u64));
        w.usize(u.read_guards.len());
        for &(a, b, c) in &u.read_guards {
            w.uv(a as u64);
            w.uv(b as u64);
            w.uv(c as u64);
        }
        w.usize(u.entries.len());
        for e in &u.entries {
            w.usize(e.len());
            for &(r, k) in e {
                w.u8(r);
                w.u8(kind_tag(k));
            }
        }
    }
    Ok(Compiled { functions, meta: w.finish(), skipped })
}

enum Target {
    Code(usize),
    Proto(usize),
    Epoch,
    Ic(usize, usize),
    Site(usize, usize),
}

/// Install the native code of image `bytes` (a format-7 container whose metadata is `meta`)
/// into `protos`, decoded from the image's bytecode. The number of prototypes that got code;
/// an error (nothing installed) when the image is not for this build or does not load.
pub fn load<L: Lang>(lang: &mut L, protos: &[Rc<Proto<L>>], bytes: &[u8], meta: &[u8], lumen_version: [u8; 16], bytecode_fp: u64) -> Result<usize, String> {
    if !super::enabled(lang) {
        return Ok(0);
    }
    let target = &host_target(lumen_version, bytecode_fp).ok_or("no native code on this host")?;
    let mut r = Reader::new(meta);
    if r.u64_le()? != FORMAT {
        return Err("native image metadata from another format".into());
    }
    let base = anchor_addr();
    let mut check = Vec::new();
    let mut syms = Vec::new();
    let nproto = |r: &mut Reader<'_>| -> Result<usize, String> {
        let i = r.usize()?;
        if i >= protos.len() {
            return Err("prototype number out of range".into());
        }
        Ok(i)
    };
    for _ in 0..r.count()? {
        syms.push(match r.u8()? {
            0 => {
                let a = (base as i64).wrapping_add(r.iv()?) as usize;
                check.push(a);
                Target::Code(a)
            }
            1 => Target::Proto(nproto(&mut r)?),
            2 => Target::Epoch,
            3 => Target::Ic(nproto(&mut r)?, r.usize()?),
            4 => Target::Site(nproto(&mut r)?, r.usize()?),
            _ => return Err("bad native symbol".into()),
        });
    }
    let want = r.u64_le()?;
    let mut bytes_seen = Vec::with_capacity(check.len() * CHECK_BYTES);
    for &a in &check {
        // The offsets are this build's only when the hash below matches; until then they are
        // only read where this binary's own helpers would be, inside its image. A foreign image
        // could point anywhere, so offsets far from the anchor are refused first.
        if a.abs_diff(base) > 1 << 30 {
            return Err("native image from another build".into());
        }
        // SAFETY: within this binary's mapped image (checked above against its size bound).
        bytes_seen.extend_from_slice(unsafe { std::slice::from_raw_parts(a as *const u8, CHECK_BYTES) });
    }
    if fnv(&bytes_seen) != want {
        return Err("native image from another build".into());
    }
    struct Meta {
        proto: usize,
        sites: usize,
        osr: Vec<u32>,
        guarded: Vec<u32>,
        read_guards: Vec<(u32, u32, u32)>,
        entries: Vec<Vec<(u8, Kind)>>,
    }
    let mut units = Vec::new();
    for _ in 0..r.count()? {
        let proto = nproto(&mut r)?;
        let sites = r.usize()?;
        let osr = (0..r.count()?).map(|_| r.u32()).collect::<Result<_, _>>()?;
        let guarded = (0..r.count()?).map(|_| r.u32()).collect::<Result<_, _>>()?;
        let read_guards = (0..r.count()?).map(|_| Ok((r.u32()?, r.u32()?, r.u32()?))).collect::<Result<_, &'static str>>()?;
        let mut entries = Vec::new();
        for _ in 0..r.count()? {
            let e = (0..r.count()?).map(|_| Ok((r.u8()?, tag_kind(r.u8()?)?))).collect::<Result<_, &'static str>>()?;
            entries.push(e);
        }
        units.push(Meta { proto, sites, osr, guarded, read_guards, entries });
    }
    let mut sites: Vec<Vec<Box<[CallCell<L>; CALL_WAYS]>>> = units.iter().map(|u| (0..u.sites).map(|_| CallCell::<L>::site()).collect()).collect();
    let unit_of = |pi: usize| units.iter().position(|u| u.proto == pi);
    let epoch = lang.jit_call_epoch() as usize;
    let mut addrs = Vec::with_capacity(syms.len());
    for s in &syms {
        addrs.push(match *s {
            Target::Code(a) => Some(a),
            Target::Proto(pi) => Some(Rc::as_ptr(&protos[pi]) as usize),
            Target::Epoch => (epoch != 0).then_some(epoch),
            Target::Ic(pi, n) => (n < protos[pi].ic_count as usize).then(|| protos[pi].ic(n) as *const _ as *const u8 as usize),
            Target::Site(pi, n) => unit_of(pi).and_then(|u| sites[u].get_mut(n)).map(|c| c.as_ptr() as usize),
        });
    }
    #[cfg(any(windows, unix))]
    {
        let _ = lumen_os::native::install_host_backend();
    }
    let loaded = lumen_os::native::load(
        bytes,
        target,
        |_| Ok(()),
        |_, _, _| None,
        |kind, index, _, _| match kind {
            GotKind::Helper => addrs.get(index as usize).copied().flatten(),
            _ => None,
        },
    )?;
    if loaded.entry_count() != units.len() {
        return Err("native image function count differs from its metadata".into());
    }
    let keep = Rc::new(loaded);
    let mut installed = 0;
    for (fi, (u, cells)) in units.into_iter().zip(sites.drain(..)).enumerate() {
        let p = &protos[u.proto];
        if p.debug.locked() {
            continue;
        }
        let entry = keep.entry(fi).ok_or("missing native function")? as usize;
        super::place(
            p,
            Native {
                _keep: Box::new(keep.clone()),
                entry,
                trace: false,
                next_trace: Default::default(),
                osr: u.osr,
                loops: Vec::new(),
                guarded: u.guarded,
                read_guards: u.read_guards,
                fact_exits: Vec::new(),
                entries: u.entries,
                _cells: Box::new(cells),
            },
        );
        p.jit.compiles.set(p.jit.compiles.get().max(1));
        debug_assert_eq!(p.tier.fstate.get(), FS_CODE);
        installed += 1;
    }
    Ok(installed)
}

/// [`load`], reporting a failure under `LUMEN_VM_JIT_LOG` and leaving the prototypes to the
/// interpreter and the JIT.
pub fn install<L: Lang>(lang: &mut L, protos: &[Rc<Proto<L>>], bytes: &[u8], meta: &[u8], lumen_version: [u8; 16], bytecode_fp: u64) -> usize {
    match load(lang, protos, bytes, meta, lumen_version, bytecode_fp) {
        Ok(n) => n,
        Err(e) => {
            if super::log_enabled() {
                eprintln!("[vm-jit] native image not loaded: {e}");
            }
            0
        }
    }
}

/// `root` and its descendants, depth first: the order [`compile`] and [`load`] number them.
pub fn tree<L: Lang>(root: &Rc<Proto<L>>) -> Vec<Rc<Proto<L>>> {
    fn walk<L: Lang>(p: &Rc<Proto<L>>, out: &mut Vec<Rc<Proto<L>>>) {
        out.push(p.clone());
        for q in p.protos.iter() {
            walk(q, out);
        }
    }
    let mut out = Vec::new();
    walk(root, &mut out);
    out
}

/// A native image (format-7 container, `language`) holding bytecode image `bc` and the code of
/// `protos` (decoded from `bc`, `twin` a second decode; see [`compile`]); also the prototypes
/// left to the interpreter. `None` when no prototype compiled.
pub fn encode<L: Lang>(
    lang: &L,
    language: Language,
    lumen_version: [u8; 16],
    bytecode_fp: u64,
    bc: &[u8],
    protos: &[Rc<Proto<L>>],
    twin: &[Rc<Proto<L>>],
) -> Result<(Option<Vec<u8>>, Vec<(String, String)>), String> {
    let target = host_target(lumen_version, bytecode_fp).ok_or("no native code generator for this host")?;
    let c = compile(lang, protos, twin, &target)?;
    if c.functions.is_empty() {
        return Ok((None, c.skipped));
    }
    let mut w = Writer::new();
    w.bytes(bc);
    w.bytes(&c.meta);
    let image = aot_image::link(&c.functions)?.encode_native_with_imports(language, &target, &[], &w.finish(), None)?;
    Ok((Some(image), c.skipped))
}

/// The language, bytecode image and native metadata of a native image made by [`encode`].
pub fn parts(bytes: &[u8]) -> Result<(Language, &[u8], &[u8]), String> {
    let c = NativeContainer::parse(bytes)?;
    let section = |kind| c.sections.iter().find(|s| s.kind == kind).map(|s| s.data).ok_or("missing native section");
    let code_len = section(SEC_NATIVE_CODE)?.len();
    let data = native_data::NativeData::parse(section(SEC_NATIVE_DATA)?, code_len)?;
    let mut r = Reader::new(data.payload);
    let bc = r.bytes()?;
    let meta = r.bytes()?;
    Ok((c.language, bc, meta))
}