//! Shared-format images of JS prototypes: a chunk's translated prototype through the shared
//! image codec (`lumen_vm::bytecode::image`) with JS's constants and translation tables, and a
//! unit's machine code through the shared JIT's ahead-of-time path
//! (`lumen_vm::bytecode::jit::aot`).
//!
//! An image is read back against the chunk it was made from: the extension instructions name JS
//! ops by pc, and a chunk's function templates are the unit's AST nodes, so the chunk (the
//! bytecode section's entry) stays the source of everything the interpreter needs and the
//! prototype image is its translation, stored after it (see `bytecode::serialize`). The native
//! image of a unit is stored after the unit's bytecode section.

use std::borrow::Cow;
use std::rc::Rc;
use std::sync::Arc;

use lumen_common::aot::wire::{Reader, Writer};
use lumen_common::aot::{version_bytes, Language};
use lumen_common::bytes::Bytes;
use lumen_vm::bytecode::image::{self, ImageCodec};
use lumen_vm::bytecode::jit::aot;
use lumen_vm::bytecode::{Closure, Proto};

use super::translate::{self, Data};
use super::JsLang;
use crate::bytecode::{prim_const, serialize, Chunk};
use crate::interpreter::Interp;
use crate::snapshot::SplitUnit;
use crate::value::Value;

/// Bumped when the translation (`translate`, the extension ops) changes in a way that makes
/// images made before it wrong.
const TRANSLATION: u64 = 2;

const CONST_TAGS: prim_const::Tags = prim_const::Tags {
    undefined: 0,
    empty: Some(1),
    null: 2,
    false_: 3,
    true_: 4,
    num: 5,
    str: 6,
    bigint: 7,
};

/// Strings are length-prefixed UTF-8, numbers are the little-endian bits.
struct ConstSink<'a>(&'a mut Writer);

impl prim_const::Sink for ConstSink<'_> {
    fn tag(&mut self, tag: u8) {
        self.0.u8(tag);
    }
    fn num(&mut self, n: f64) {
        self.0.f64(n);
    }
    fn str(&mut self, s: &str) {
        self.0.str(s);
    }
    fn sign(&mut self, negative: bool) {
        self.0.bool(negative);
    }
}

struct ConstSource<'a, 'b>(&'a mut Reader<'b>);

impl prim_const::Source for ConstSource<'_, '_> {
    fn tag(&mut self) -> Result<u8, String> {
        Ok(self.0.u8()?)
    }
    fn num(&mut self) -> Result<f64, String> {
        Ok(self.0.f64()?)
    }
    fn str(&mut self) -> Result<&str, String> {
        Ok(self.0.str()?)
    }
    fn sign(&mut self) -> Result<bool, String> {
        Ok(self.0.bool()?)
    }
}

/// The JS half of the image encoding: constants (the primitive literals of a chunk and the
/// translator's own) and [`Data`]. `chunk` is the chunk a decoded prototype belongs to.
pub(crate) struct JsCodec {
    chunk: *const Chunk,
}

impl ImageCodec<JsLang> for JsCodec {
    fn version(&self) -> u64 {
        let mut h = lumen_common::fasthash::FNV1A64_OFFSET;
        for part in [TRANSLATION, serialize::FINGERPRINT, translate::ext::APPEND_PROP as u64] {
            h = lumen_common::fasthash::fnv1a64(h, &part.to_le_bytes());
        }
        h
    }

    fn encode_const(&mut self, w: &mut Writer, v: &Value) -> Result<(), String> {
        prim_const::encode(&mut ConstSink(w), &CONST_TAGS, v)
    }

    fn decode_const(&mut self, r: &mut Reader<'_>) -> Result<Value, String> {
        prim_const::decode(&mut ConstSource(r), &CONST_TAGS)
    }

    fn encode_data(&mut self, w: &mut Writer, d: &Data) -> Result<(), String> {
        d.write(w);
        Ok(())
    }

    fn decode_data(&mut self, r: &mut Reader<'_>) -> Result<Data, String> {
        Data::read(r, self.chunk)
    }
}

/// The fingerprint images of this build carry.
pub(crate) fn fingerprint() -> u64 {
    image::fingerprint::<JsLang>(&JsCodec { chunk: std::ptr::null() })
}

fn lumen_version() -> [u8; 16] {
    version_bytes(crate::precompiled::LUMEN_VERSION)
}

/// What the bytecode section stores after `chunk`: the image fingerprint and the prototype
/// image, or nothing when the chunk does not translate.
pub(crate) fn trailer(chunk: &Chunk) -> Vec<u8> {
    let Ok(proto) = translate::translate(chunk) else {
        return Vec::new();
    };
    let Ok(bytes) = image::encode(&proto, &mut JsCodec { chunk }) else {
        return Vec::new();
    };
    let mut out = fingerprint().to_le_bytes().to_vec();
    out.extend_from_slice(&bytes);
    out
}

/// The prototype a [`trailer`] holds, `None` when there is none or it is from another build.
fn decode(chunk: *const Chunk, trailer: &[u8]) -> Result<Option<Rc<Proto<JsLang>>>, String> {
    if trailer.len() < 8 {
        return Ok(None);
    }
    let (head, bytes) = trailer.split_at(8);
    if u64::from_le_bytes(head.try_into().unwrap()) != fingerprint() {
        return Ok(None);
    }
    image::decode::<JsLang>(bytes, &mut JsCodec { chunk }).map(Some)
}

/// Give `chunk` the prototype of its `trailer` as its shared-loop function. An absent or
/// foreign image leaves the chunk to translate on first use; a malformed one is an error.
pub(crate) fn attach(chunk: &Rc<Chunk>, trailer: &[u8]) -> Result<(), String> {
    let Some(proto) = decode(Rc::as_ptr(chunk), trailer)? else {
        return Ok(());
    };
    if proto.nparams as usize != chunk.n_slots + 1 {
        return Err("prototype image does not match its chunk".into());
    }
    let _ = chunk.shared.set(Some(Box::new(Closure {
        proto,
        upvals: Box::new([]),
    })));
    Ok(())
}

/// [`attach`]'s checks without attaching.
pub(crate) fn validate(chunk: &Rc<Chunk>, trailer: &[u8]) -> Result<(), String> {
    match decode(Rc::as_ptr(chunk), trailer)? {
        Some(proto) if proto.nparams as usize != chunk.n_slots + 1 => Err("prototype image does not match its chunk".into()),
        _ => Ok(()),
    }
}

fn decode_chunks(ast: &Arc<[u8]>, bodies: &Arc<[u8]>, section: &Arc<[u8]>) -> Result<Vec<(usize, Rc<Chunk>)>, String> {
    let bodies = bodies.clone();
    let split = SplitUnit::new(
        Bytes::owned(ast.clone()),
        Rc::from(""),
        None,
        Box::new(move |start: usize, len: usize| {
            start
                .checked_add(len)
                .and_then(|end| bodies.get(start..end))
                .map(|b| Cow::Owned(b.to_vec()))
                .ok_or_else(|| "body out of range".to_string())
        }),
    )?;
    serialize::attach_unit(Bytes::owned(section.clone()), &split)?;
    serialize::unit_chunks(&split)
}

/// The shared-loop prototypes of the chunks that have one, by function index.
fn protos_of(chunks: &[(usize, Rc<Chunk>)]) -> Vec<(usize, Rc<Proto<JsLang>>)> {
    chunks
        .iter()
        .filter_map(|(idx, chunk)| super::closure(chunk).map(|c| (*idx, c.proto.clone())))
        .collect()
}

/// The native image of a unit (its AST and function bodies as the bundle encodes them, and its
/// bytecode `section`), to be stored after the section: the function indices it covers and the
/// shared JIT's AOT container (`lumen_vm::bytecode::jit::aot`). `None` when no prototype compiled.
pub(crate) fn native_tail(lang: &JsLang, ast: &Arc<[u8]>, bodies: &Arc<[u8]>, section: &Arc<[u8]>) -> Result<Option<Vec<u8>>, String> {
    let a = decode_chunks(ast, bodies, section)?;
    let b = decode_chunks(ast, bodies, section)?;
    let (pa, pb) = (protos_of(&a), protos_of(&b));
    if pa.iter().map(|p| p.0).ne(pb.iter().map(|p| p.0)) {
        return Err("two decodes of a unit disagree".into());
    }
    let first: Vec<_> = pa.iter().map(|p| p.1.clone()).collect();
    let twin: Vec<_> = pb.iter().map(|p| p.1.clone()).collect();
    let (image, skipped) = aot::encode(lang, Language::JavaScript, lumen_version(), fingerprint(), &[], &first, &twin)?;
    if std::env::var_os("LUMEN_VM_JIT_LOG").is_some() {
        for (name, why) in &skipped {
            eprintln!("[aot] {name}: interpreted ({why})");
        }
    }
    let Some(image) = image else {
        return Ok(None);
    };
    let mut w = Writer::new();
    w.usize(pa.len());
    for (idx, _) in &pa {
        w.usize(*idx);
    }
    w.bytes(&image);
    Ok(Some(w.finish()))
}

/// Install the machine code of a unit's `tail` (see [`native_tail`]) on the prototypes of its
/// chunks, which are decoded now; the number of prototypes that got code. `ast` is the unit's
/// decoded AST with its bytecode section attached.
pub(crate) fn install_native(i: &mut Interp, ast: &Rc<SplitUnit>, tail: &[u8]) -> Result<usize, String> {
    let mut r = Reader::new(tail);
    let n = r.count()?;
    let mut indices = Vec::with_capacity(n);
    for _ in 0..n {
        indices.push(r.usize()?);
    }
    let container = r.bytes()?;
    if !r.is_empty() {
        return Err("trailing bytes after the native image".into());
    }
    let (language, _, meta) = aot::parts(container)?;
    if language != Language::JavaScript {
        return Err("not a JavaScript native image".into());
    }
    let mut protos = Vec::with_capacity(indices.len());
    for idx in indices {
        let f = ast.function(idx)?;
        serialize::attach_now(&f);
        let Some(Some(chunk)) = f.code.get() else {
            return Err("a function of the native image has no chunk".into());
        };
        let Some(closure) = super::closure(chunk) else {
            return Err("a function of the native image does not translate".into());
        };
        protos.push(closure.proto.clone());
    }
    Ok(aot::install(JsLang::of(i), &protos, container, meta, lumen_version(), fingerprint()))
}
