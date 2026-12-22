//! Bytecode images: a prototype tree serialized for ahead-of-time loading (AOT-BC), and read
//! back without the language's parser or compiler. The VM owns the prototype encoding (code
//! words, line table, IC slot count, frame shape, debug names, child prototypes); a language
//! supplies an [`ImageCodec`] for its constants and its [`Lang::ProtoData`]. The container
//! around the encoding is `lumen_common::aot::vm_image`.
//!
//! Decoding verifies every prototype like [`Builder::finish`](super::Builder::finish) does.
//! Extension instructions are the language's to trust: load images only from a trusted
//! producer (this engine build, a signed package).

use std::rc::Rc;

use lumen_common::aot::wire::{Reader, Writer};

use super::debug::{LocalVar, UpvalName};
use super::op::{Aux, Format, Op, EXT_BASE};
use super::proto::Parts;
use super::{Lang, Proto};
use crate::value::VALUE_LAYOUT;

/// Bumped when the prototype encoding below changes.
const FORMAT: u32 = 1;

/// A language's half of the image encoding: its constants and prototype data. A codec may keep
/// state across one image (a table of the objects constants refer to).
pub trait ImageCodec<L: Lang> {
    /// Identifies the language and the version of this codec's encoding (part of the
    /// fingerprint: images of another codec version do not load).
    fn version(&self) -> u64;
    fn encode_const(&mut self, w: &mut Writer, v: &L::Value) -> Result<(), String>;
    fn decode_const(&mut self, r: &mut Reader<'_>) -> Result<L::Value, String>;
    fn encode_data(&mut self, w: &mut Writer, d: &L::ProtoData) -> Result<(), String>;
    fn decode_data(&mut self, r: &mut Reader<'_>) -> Result<L::ProtoData, String>;
    /// Called with the decoded code words of a prototype before it is built, so that a codec can
    /// write numbers that only mean something in this process.
    fn link(&mut self, _code: &mut [u32]) -> Result<(), String> {
        Ok(())
    }
}

/// The fingerprint images of this build and `codec` carry: the prototype format, the core op
/// table, the value layout and the codec's version.
pub fn fingerprint<L: Lang>(codec: &dyn ImageCodec<L>) -> u64 {
    let mut h = Fnv::default();
    h.u64(FORMAT as u64);
    h.u64(VALUE_LAYOUT.size as u64);
    h.u64(VALUE_LAYOUT.payload_offset as u64);
    for b in 0..EXT_BASE {
        match Op::from_u8(b) {
            Some(op) => {
                let i = op.info();
                h.bytes(i.name.as_bytes());
                h.u64(match i.format {
                    Format::Abc => 1,
                    Format::Ad => 2,
                    Format::E => 3,
                });
                h.u64(match i.aux {
                    Aux::None => 1,
                    Aux::One => 2,
                    Aux::KeyIc => 3,
                });
                h.u64(i.flags as u64);
            }
            None => h.u64(0),
        }
    }
    h.u64(codec.version());
    h.0
}

struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Fnv(lumen_common::fasthash::FNV1A64_OFFSET)
    }
}

impl Fnv {
    /// Length-prefixed, so adjacent fields cannot run together.
    fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.0 = lumen_common::fasthash::fnv1a64(self.0, b);
    }
    fn u64(&mut self, v: u64) {
        self.0 = lumen_common::fasthash::fnv1a64(self.0, &v.to_le_bytes());
    }
}

/// Encode `p` and its children.
pub fn encode<L: Lang>(p: &Proto<L>, codec: &mut dyn ImageCodec<L>) -> Result<Vec<u8>, String> {
    let mut w = Writer::new();
    w.u32_le(FORMAT);
    encode_proto(&mut w, p, codec)?;
    Ok(w.finish())
}

fn encode_proto<L: Lang>(w: &mut Writer, p: &Proto<L>, codec: &mut dyn ImageCodec<L>) -> Result<(), String> {
    w.str(&p.name);
    w.u8(p.nparams);
    w.bool(p.vararg);
    w.bool(p.bind);
    w.u8(p.nupvals);
    w.uv(p.max_stack as u64);
    w.uv(p.ic_count as u64);
    w.usize(p.code.len());
    for pc in 0..p.code.len() {
        w.u32_le(p.debug.original(pc).unwrap_or(p.code[pc]));
    }
    w.usize(p.lines.len());
    for &(pc, line) in p.lines.iter() {
        w.uv(pc as u64);
        w.uv(line as u64);
    }
    w.usize(p.consts.len());
    for k in p.consts.iter() {
        codec.encode_const(w, k)?;
    }
    w.usize(p.debug.locals.len());
    for l in p.debug.locals.iter() {
        w.str(&l.name);
        w.uv(l.reg as u64);
        w.uv(l.start as u64);
        w.uv(l.end as u64);
        w.bool(l.cell);
    }
    w.usize(p.debug.upvals.len());
    for u in p.debug.upvals.iter() {
        w.str(&u.name);
        w.bool(u.cell);
    }
    codec.encode_data(w, &p.data)?;
    w.bool(p.native_requested());
    let guards = p.param_guards();
    w.usize(guards.len());
    for &m in guards.iter() {
        w.uv(m);
    }
    w.usize(p.protos.len());
    for c in p.protos.iter() {
        encode_proto(w, c, codec)?;
    }
    Ok(())
}

/// Decode an image's prototype tree.
pub fn decode<L: Lang>(bytes: &[u8], codec: &mut dyn ImageCodec<L>) -> Result<Rc<Proto<L>>, String> {
    let mut r = Reader::new(bytes);
    if r.u32_le()? != FORMAT {
        return Err("bytecode image format mismatch".into());
    }
    let p = decode_proto(&mut r, codec, 0)?;
    if !r.is_empty() {
        return Err("trailing bytes after the prototype tree".into());
    }
    Ok(p)
}

/// Nesting deeper than any compiler emits: rejected before it can exhaust the stack.
const MAX_DEPTH: usize = 200;

fn decode_proto<L: Lang>(r: &mut Reader<'_>, codec: &mut dyn ImageCodec<L>, depth: usize) -> Result<Rc<Proto<L>>, String> {
    if depth > MAX_DEPTH {
        return Err("prototypes nest too deeply".into());
    }
    let name: Rc<str> = r.str()?.into();
    let nparams = r.u8()?;
    let vararg = r.bool()?;
    let bind = r.bool()?;
    let nupvals = r.u8()?;
    let reserve = u16::try_from(r.uv()?).map_err(|_| "frame too large")?;
    let ics = r.u32()?;
    let n = r.count()?;
    let mut code: Vec<u32> = Vec::with_capacity(n);
    for _ in 0..n {
        code.push(r.u32_le()?);
    }
    let n = r.count()?;
    let mut lines = Vec::with_capacity(n);
    for _ in 0..n {
        lines.push((r.u32()?, r.u32()?));
    }
    let n = r.count()?;
    let mut consts = Vec::with_capacity(n);
    for _ in 0..n {
        consts.push(codec.decode_const(r)?);
    }
    let n = r.count()?;
    let mut locals = Vec::with_capacity(n);
    for _ in 0..n {
        locals.push(LocalVar {
            name: r.str()?.into(),
            reg: u16::try_from(r.uv()?).map_err(|_| "local register out of range")?,
            start: r.u32()?,
            end: r.u32()?,
            cell: r.bool()?,
        });
    }
    let n = r.count()?;
    let mut upval_names = Vec::with_capacity(n);
    for _ in 0..n {
        upval_names.push(UpvalName {
            name: r.str()?.into(),
            cell: r.bool()?,
        });
    }
    let data = codec.decode_data(r)?;
    codec.link(&mut code)?;
    let native = r.bool()?;
    let guards = (0..r.count()?).map(|_| r.uv()).collect::<Result<Vec<_>, _>>()?;
    let n = r.count()?;
    let mut protos = Vec::with_capacity(n);
    for _ in 0..n {
        protos.push(decode_proto(r, codec, depth + 1)?);
    }
    let p = Proto::from_parts(Parts {
        code,
        consts,
        protos,
        lines,
        ics,
        nparams,
        vararg,
        bind,
        nupvals,
        reserve,
        name,
        locals,
        upval_names,
        data,
    })
    .map_err(|e| e.to_string())?;
    if !guards.is_empty() {
        p.set_param_guards(guards);
    }
    if native {
        p.request_native();
    }
    Ok(Rc::new(p))
}
