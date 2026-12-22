//! Inline fast paths over the engine's object layouts, emitted as IR for the shared JIT (see
//! `Lang::JIT_ELEM` / `JIT_FIELD` in `super::super::lang`): element reads and writes on dense
//! arrays, `.length` of arrays and strings, and shape-guarded property loads, stores and
//! creations baked from a site's inline cache. Offsets are computed from the
//! Rust types (`offset_of!` / const asserts), never hand-written.
//!
//! Every emitter takes `v`, the [`PTR`]-typed *address of a `Value`* (a slot or a `frame.stack` entry, any
//! tag), and a `miss` block. It emits guards that branch to `miss` (with no arguments) whenever
//! the fast path does not apply, and returns with the builder positioned in a fresh block where
//! the fast path succeeded. The caller owns `miss` (creates it, emits the slow path there, and
//! seals it after the emitter returned). Emitters never call helpers, never allocate, never run
//! JS, and never change refcounts; they read (or overwrite trivially-droppable) memory only.
//!
//! # Layouts relied on
//!
//! Every address is [`PTR`]-typed and loaded with [`PTR_MEM`] (pointers are 32-bit on wasm32);
//! every offset and size comes from `offset_of!` / `size_of` or a probe on this target.
//!
//! - `Value::Obj(Gc)`: the payload word is the `ObjCell` address; the `Object` sits at
//!   `GC_VALUE_OFFSET`, with a `u16` borrow state in the box header (`GC_BORROW_OFFSET`). Reads
//!   require no live mutable borrow (state below `BORROW_MUT`), writes require no borrow at all
//!   (state == 0) — a borrow held across a JIT call anywhere up the
//!   stack only costs a miss, never an aliasing violation.
//! - `Object::exotic` is `repr(u8)` with declared discriminants; `Object::ic_plain` is a
//!   `Cell<bool>` byte, cleared on every object whose behavior lives in an interpreter side
//!   table (proxies, typed arrays, module namespaces), which is what lets the element paths skip
//!   `Interp::plain_for_elems`' namespace hash lookups.
//! - `Props` (`value::props::PropsLayout`): the `EntryVec` (pointer, `u32` len, `u32` cap),
//!   the `u32` shape id, `Option<Rc<Shape>>` (one nullable word; `len_slot` at a measured
//!   distance), and the nullable, tagged sidecar `DenseBuffers` pointer: the packed elements'
//!   pointer and `u32` length (in-box slots or a heap buffer alike), and the nullable classic
//!   storage box with the `Vec<u32>` slot map, the `Vec<f64>` numeric mirror and its flags.
//!   `Vec`'s field order is private to std and measured per element type (`vec_layout`).
//! - `Property`: NaN-boxed value word (`PACK_*` tags in the top 16 bits, numbers as raw f64
//!   bits with NaN canonicalized) plus a meta word whose low bits are the descriptor flags.
//! - `LStr`: pointer to a header with a `u32` UTF-8 byte length and a `u32` capacity whose top
//!   bit is the all-ASCII hint (byte length == UTF-16 length only when it is set).
//!
//! Typed arrays keep their element kind, offset and length in `Interp::typed_arrays` and their
//! bytes in `Interp::array_buffers`, both hash maps keyed by object / buffer pointer, so nothing
//! is reachable from the object itself. They have `ic_plain` clear, so every emitter here
//! misses on them, except the typed-array element emitters at the end of this section, which
//! look the view up in the element window (`builtins::typedarray`).

use super::{PTR, PTR_MEM, TAG_OBJ, TAG_STR, VALUE_PAYLOAD};
use crate::value::{
    Exotic, JsPack, Object, Property, MIRROR_ALL_I32, MIRROR_HOLE, MIRROR_OK, PACK_BIGINT,
    PACK_BOOL, PACK_EMPTY, PACK_NULL, PACK_OBJ, PACK_STR, PACK_SYM, PACK_UNDEFINED,
    PROPERTY_META_OFFSET, PROPERTY_PACKED_OFFSET, PROP_ACCESSOR, PROP_PLAIN, PROP_WRITABLE,
};
use lumen_codegen::{
    BinaryOp, Block, ConvOp, FloatCC, FunctionBuilder, IntCC, MemKind, Type, Value as IrValue,
};
use std::sync::OnceLock;

// Zero-extending load of a `u32` field into a pointer-typed (`PTR`) IR value.
#[cfg(target_pointer_width = "64")]
const PTR_U32: MemKind = MemKind::I64U32;
#[cfg(target_pointer_width = "32")]
const PTR_U32: MemKind = MemKind::I32;

const JS_PACK: lumen_vm::value::PackLayoutInfo = <JsPack as lumen_vm::value::PackSpec>::LAYOUT;
const PACK_PAYLOAD: u64 = JS_PACK.payload_mask;
const PACK_CANON_NAN: u64 = JS_PACK.canon_nan;
const _: () = assert!(
    PACK_PAYLOAD == 0x0000_ffff_ffff_ffff
        && PACK_CANON_NAN == 0x7ff8_0000_0000_0000
        && JS_PACK.tag_shift == 48
        && JS_PACK.word_size == 8
        && JS_PACK.hole == PACK_EMPTY
);

// The NaN-box tags, as the top 16 bits of a property's value word. Numbers are every word whose
// top 16 bits, sign masked off, lie below the first tag (`PACK_UNDEFINED`); the one negative
// tag (`PACK_OBJ`) masks onto that first tag, so `(top & 0x7fff) < TOP_UNDEFINED` is "Num".
const TOP_UNDEFINED: i64 = (PACK_UNDEFINED >> 48) as i64;
const TOP_EMPTY: i64 = (PACK_EMPTY >> 48) as i64;
const TOP_NULL: i64 = (PACK_NULL >> 48) as i64;
const TOP_BOOL: i64 = (PACK_BOOL >> 48) as i64;
const TOP_BIGINT: i64 = (PACK_BIGINT >> 48) as i64;
const TOP_SYM: i64 = (PACK_SYM >> 48) as i64;
const TOP_OBJ: i64 = (PACK_OBJ >> 48) as i64;

const _: () = {
    // Every tag sits at or above the number cut-off once the sign is masked off, and the
    // refcounted tags are exactly BIGINT..=SYM plus OBJ.
    assert!(TOP_UNDEFINED == 0x7ff9);
    assert!((TOP_OBJ & 0x7fff) == TOP_UNDEFINED);
    assert!(TOP_EMPTY > TOP_UNDEFINED && TOP_NULL > TOP_UNDEFINED && TOP_BOOL > TOP_UNDEFINED);
    assert!(TOP_BIGINT + 1 == (PACK_STR >> 48) as i64 && (PACK_STR >> 48) as i64 + 1 == TOP_SYM);
    assert!(TOP_SYM == 0x7fff);
    // The canonical NaN is itself a number word.
    assert!(((PACK_CANON_NAN >> 48) as i64 & 0x7fff) < TOP_UNDEFINED);
    assert!((MIRROR_HOLE >> 48) as i64 & 0x7fff < TOP_UNDEFINED);
};

/// Every offset the emitters use, measured once. Object / props offsets are relative to the
/// `Gc` handle word, `dense_*` to the sidecar `DenseBuffers`, `shape_len_slot` to the
/// `Rc<Shape>` handle word.
struct Layout {
    borrow: i32,
    exotic: i32,
    ic_plain: i32,
    entries_ptr: i32,
    entries_len: i32,
    entries_cap: i32,
    shape: i32,
    /// The `u32` capacity's slot-count bits.
    cap_slots: u32,
    shape_rc: i32,
    shape_len_slot: i32,
    /// From the `Rc<Shape>` handle word to its strong count.
    shape_strong: i32,
    /// `Props::proto_flag` and `Object::extensible` (bool bytes).
    proto_flag: i32,
    extensible: i32,
    elems: i32,
    /// Tag bits of the sidecar word (masked off before use).
    elems_tag: i64,
    /// Packed first-element pointer (null = not packed) / `u32` length, in the sidecar.
    packed_ptr: i32,
    packed_len: i32,
    /// The sidecar's nullable `Box<Classic>` word.
    classic: i32,
    /// Relative to the `Classic`: the `Vec<u32>` pointer / length words, the `Vec<f64>`
    /// mirror's, and the `u8` mirror flags.
    elems_ptr: i32,
    elems_len: i32,
    mirror_ptr: i32,
    mirror_len: i32,
    mirror_flags: i32,
    prop_size: i64,
    prop_packed: i32,
    prop_meta: i32,
    str_len: i32,
    str_cap: i32,
    /// `Object::proto` (`Option<Gc>`: a nullable handle word).
    proto: i32,
}

/// `(pointer word, length word)` byte offsets inside a `Vec<T>`, measured on a vector whose
/// pointer, length (1) and capacity (>= 4) are pairwise distinct. `None` if ambiguous.
pub(crate) fn vec_layout<T>(one: T) -> Option<(usize, usize)> {
    if std::mem::size_of::<Vec<T>>() != 3 * std::mem::size_of::<usize>() {
        return None;
    }
    let mut v = Vec::with_capacity(4);
    v.push(one);
    if v.capacity() < 2 {
        return None;
    }
    let words: [usize; 3] = unsafe { std::mem::transmute_copy(&v) };
    let find = |x: usize| {
        let mut hits = (0..3).filter(|&w| words[w] == x);
        match (hits.next(), hits.next()) {
            (Some(w), None) => Some(w * std::mem::size_of::<usize>()),
            _ => None,
        }
    };
    Some((find(v.as_ptr() as usize)?, find(1)?))
}

fn layout() -> Option<&'static Layout> {
    static LAYOUT: OnceLock<Option<Layout>> = OnceLock::new();
    LAYOUT
        .get_or_init(|| {
            let (obj, borrow) = (
                crate::value::GC_VALUE_OFFSET,
                crate::value::GC_BORROW_OFFSET,
            );
            let p = crate::value::jit_props_layout()?;
            let (u32_ptr, u32_len) = vec_layout::<u32>(7)?;
            let (f64_ptr, f64_len) = vec_layout::<f64>(7.0)?;
            let props = obj + std::mem::offset_of!(Object, props);
            let i = |x: usize| i32::try_from(x).ok();
            Some(Layout {
                borrow: i(borrow)?,
                exotic: i(obj + std::mem::offset_of!(Object, exotic))?,
                ic_plain: i(obj + std::mem::offset_of!(Object, ic_plain))?,
                entries_ptr: i(props + p.entries_ptr)?,
                entries_len: i(props + p.entries_len)?,
                entries_cap: i(props + p.entries_cap)?,
                shape: i(props + p.shape)?,
                shape_rc: i(props + p.shape_rc)?,
                shape_len_slot: i(p.shape_len_slot)?,
                shape_strong: i(p.shape_strong)?,
                cap_slots: p.cap_slots,
                proto_flag: i(props + p.proto_flag)?,
                extensible: i(obj + std::mem::offset_of!(Object, extensible))?,
                elems: i(props + p.elems)?,
                elems_tag: p.elems_tag as i64,
                packed_ptr: i(p.packed_ptr)?,
                packed_len: i(p.packed_len)?,
                classic: i(p.dense_classic)?,
                elems_ptr: i(p.classic_elems + u32_ptr)?,
                elems_len: i(p.classic_elems + u32_len)?,
                mirror_ptr: i(p.classic_mirror + f64_ptr)?,
                mirror_len: i(p.classic_mirror + f64_len)?,
                mirror_flags: i(p.classic_mirror_flags)?,
                prop_size: std::mem::size_of::<Property>() as i64,
                prop_packed: i(PROPERTY_PACKED_OFFSET)?,
                prop_meta: i(PROPERTY_META_OFFSET)?,
                str_len: i(crate::lstr::LSTR_LEN_OFFSET)?,
                str_cap: i(crate::lstr::LSTR_CAP_OFFSET)?,
                proto: i(obj + std::mem::offset_of!(Object, proto))?,
            })
        })
        .as_ref()
}

// ----- IR helpers ------------------------------------------------------------------------------

/// Bytes per packed element: one NaN-boxed word.
const ELEM_SIZE: i64 = std::mem::size_of::<crate::value::PackedValue>() as i64;

/// Continue in a fresh block when `ok` (I32) is non-zero, else branch to `miss`.
pub(crate) fn guard(fb: &mut FunctionBuilder, ok: IrValue, miss: Block) {
    let next = fb.create_block();
    fb.brif(ok, next, &[], miss, &[]);
    fb.seal_block(next);
    fb.switch_to_block(next);
}

fn cmp_imm(fb: &mut FunctionBuilder, cc: IntCC, ty: Type, a: IrValue, imm: i64) -> IrValue {
    let b = fb.iconst(ty, imm);
    fb.icmp(cc, a, b)
}

fn bin_imm(fb: &mut FunctionBuilder, op: BinaryOp, ty: Type, a: IrValue, imm: i64) -> IrValue {
    let b = fb.iconst(ty, imm);
    fb.binary(op, a, b)
}

/// `base + i * size` (all `PTR`).
fn scaled(fb: &mut FunctionBuilder, base: IrValue, i: IrValue, size: i64) -> IrValue {
    let off = if size > 0 && size & (size - 1) == 0 {
        bin_imm(fb, BinaryOp::Ishl, PTR, i, size.trailing_zeros() as i64)
    } else {
        bin_imm(fb, BinaryOp::Imul, PTR, i, size)
    };
    fb.binary(BinaryOp::Iadd, base, off)
}

/// The integer `x` (I32 or I64) when F64 `v` is `x` converted, so `v` is an integer.
pub(crate) fn int_source(fb: &FunctionBuilder, v: IrValue) -> Option<IrValue> {
    let f = &*fb.func;
    match f.values[f.resolve(v).index()].def {
        lumen_codegen::ValueDef::Result(inst, 0) => match f.inst(inst) {
            lumen_codegen::InstData::Convert {
                op: ConvOp::FromSint,
                arg,
                ..
            } => Some(*arg),
            _ => None,
        },
        _ => None,
    }
}

/// No layout: jump to `miss` and continue in an unreachable block (the caller keeps emitting
/// its hit path there; nothing reaches it).
fn always_miss(fb: &mut FunctionBuilder, miss: Block) {
    fb.jump(miss, &[]);
    let dead = fb.create_block();
    fb.seal_block(dead);
    fb.switch_to_block(dead);
}

/// Guard `v` holds an object whose cell is not mutably borrowed (`write`: not borrowed at all)
/// and return its `Gc` handle word.
///
/// Loads of an object's own header fields and of its element storage's are `stable` (see
/// `MemFlags`): the object's tag and the storage pointers they are reached through make them
/// valid. Loads at an index (a slot map entry, a property's meta word) are not.
fn object(fb: &mut FunctionBuilder, l: &Layout, v: IrValue, miss: Block, write: bool) -> IrValue {
    let tag = fb.load(MemKind::I32U8, v, 0);
    let is_obj = cmp_imm(fb, IntCC::Eq, Type::I32, tag, TAG_OBJ as i64);
    guard(fb, is_obj, miss);
    let gc = fb.load(PTR_MEM, v, VALUE_PAYLOAD);
    let flag = fb.load_with(MemKind::I32U16, gc, l.borrow, super::mem::obj().stable());
    let free = if write {
        cmp_imm(fb, IntCC::Eq, Type::I32, flag, 0)
    } else {
        cmp_imm(
            fb,
            IntCC::Ult,
            Type::I32,
            flag,
            crate::value::BORROW_MUT as i64,
        )
    };
    guard(fb, free, miss);
    gc
}

/// Guard the object's `exotic` byte is `kind` and its `ic_plain` byte is set.
fn exotic_is(fb: &mut FunctionBuilder, l: &Layout, gc: IrValue, kinds: &[Exotic], miss: Block) {
    let ex = fb.load_with(MemKind::I32U8, gc, l.exotic, super::mem::obj().stable());
    let mut ok = None;
    for &k in kinds {
        let c = cmp_imm(fb, IntCC::Eq, Type::I32, ex, k as u8 as i64);
        ok = Some(match ok {
            None => c,
            Some(prev) => fb.binary(BinaryOp::Bor, prev, c),
        });
    }
    // `ic_plain` is a bool byte: exactly 0 or 1.
    let plain = fb.load_with(MemKind::I32U8, gc, l.ic_plain, super::mem::obj().stable());
    let ok = fb.binary(BinaryOp::Band, ok.expect("at least one kind"), plain);
    guard(fb, ok, miss);
}

/// The F64 `index` as a `PTR` element number: guard it is integral (a round trip through the
/// integer reproduces it; NaN and saturated values fail). Negative values stay negative and fail
/// every unsigned bounds check later, which also caps them below 2^32 like `fast_get_elem`'s
/// range test.
fn index_ptr(fb: &mut FunctionBuilder, index: IrValue, miss: Block) -> IrValue {
    if let Some(x) = int_source(fb, index) {
        let ty = fb.func.value_type(x);
        return if ty == PTR {
            x
        } else if PTR == Type::I64 {
            fb.convert(ConvOp::Sext, PTR, x)
        } else {
            // Beyond 32 bits no element exists: such an index misses.
            let low = fb.convert(ConvOp::Wrap, PTR, x);
            let back = fb.convert(ConvOp::Sext, Type::I64, low);
            let same = fb.icmp(IntCC::Eq, back, x);
            guard(fb, same, miss);
            low
        };
    }
    let i = fb.convert(ConvOp::ToSintSat, PTR, index);
    let back = fb.convert(ConvOp::FromSint, Type::F64, i);
    let exact = fb.fcmp(FloatCC::Eq, back, index);
    guard(fb, exact, miss);
    i
}

/// I32 1 when the NaN-boxed word `bits` is a number.
pub(crate) fn is_num_bits(fb: &mut FunctionBuilder, bits: IrValue) -> IrValue {
    let top = bin_imm(fb, BinaryOp::Ushr, Type::I64, bits, 48);
    let top = bin_imm(fb, BinaryOp::Band, Type::I64, top, 0x7fff);
    cmp_imm(fb, IntCC::Ult, Type::I64, top, TOP_UNDEFINED)
}

/// The sidecar `DenseBuffers` pointer, guarded non-null (no sidecar = no elements), with its
/// tag bits masked off.
fn dense(fb: &mut FunctionBuilder, l: &Layout, gc: IrValue, miss: Block) -> IrValue {
    let d = fb.load_with(PTR_MEM, gc, l.elems, super::mem::obj().stable());
    let present = cmp_imm(fb, IntCC::Ne, PTR, d, 0);
    guard(fb, present, miss);
    bin_imm(fb, BinaryOp::Band, PTR, d, !l.elems_tag)
}

/// Own dense element `i` — `Props::get_index`'s lookup: packed storage, else the classic
/// `elems` slot map into `entries`. Misses when the element is not in the dense storage (out
/// of range, a classic hole, a sparse "far" key); a packed hole is an `Empty` word. With
/// `owned`, the `entries` route also requires an owned (mutable, not copy-on-write shared)
/// entry block. Returns `(address of the NaN-boxed value word, descriptor meta word, I32 1 if
/// it lives in entries / 0 if packed)`: a packed element is a plain data property.
fn element_prop(
    fb: &mut FunctionBuilder,
    l: &Layout,
    gc: IrValue,
    d: IrValue,
    i: IrValue,
    miss: Block,
    owned: bool,
) -> (IrValue, IrValue, IrValue) {
    let join = fb.create_block();
    let word = fb.append_block_param(join, PTR);
    let meta = fb.append_block_param(join, PTR);
    let in_entries = fb.append_block_param(join, Type::I32);

    let packed = fb.create_block();
    let classic = fb.create_block();
    let base = fb.load_with(PTR_MEM, d, l.packed_ptr, super::mem::dense().stable());
    let is_packed = cmp_imm(fb, IntCC::Ne, PTR, base, 0);
    fb.brif(is_packed, packed, &[], classic, &[]);
    fb.seal_block(packed);
    fb.seal_block(classic);

    // Packed (in-box slots or a heap buffer), indexed directly.
    fb.switch_to_block(packed);
    let len = fb.load_with(PTR_U32, d, l.packed_len, super::mem::dense().stable());
    let inb = fb.icmp(IntCC::Ult, i, len);
    guard(fb, inb, miss);
    let p = scaled(fb, base, i, ELEM_SIZE);
    let plain = fb.iconst(PTR, PROP_PLAIN as i64);
    let zero = fb.iconst(Type::I32, 0);
    fb.jump(join, &[p, plain, zero]);

    // Classic: `elems[i]` is the entries slot, or `NO_SLOT` for a hole.
    fb.switch_to_block(classic);
    let c = fb.load_with(PTR_MEM, d, l.classic, super::mem::dense().stable());
    let has = cmp_imm(fb, IntCC::Ne, PTR, c, 0);
    guard(fb, has, miss);
    if owned {
        let cap = fb.load_with(PTR_U32, gc, l.entries_cap, super::mem::obj().stable());
        let is_owned = cmp_imm(fb, IntCC::Ne, PTR, cap, 0);
        guard(fb, is_owned, miss);
    }
    let elen = fb.load_with(PTR_MEM, c, l.elems_len, super::mem::dense().stable());
    let inb = fb.icmp(IntCC::Ult, i, elen);
    guard(fb, inb, miss);
    let eptr = fb.load_with(PTR_MEM, c, l.elems_ptr, super::mem::dense().stable());
    let at = scaled(fb, eptr, i, 4);
    let slot = fb.load_with(PTR_U32, at, 0, super::mem::dense());
    // Also rejects `NO_SLOT` (u32::MAX), which is never below a u32 entry count.
    let nent = fb.load_with(PTR_U32, gc, l.entries_len, super::mem::obj().stable());
    let inb = fb.icmp(IntCC::Ult, slot, nent);
    guard(fb, inb, miss);
    let base = fb.load_with(PTR_MEM, gc, l.entries_ptr, super::mem::obj().stable());
    let p = scaled(fb, base, slot, l.prop_size);
    let m = fb.load_with(PTR_MEM, p, l.prop_meta, super::mem::obj());
    let w = bin_imm(fb, BinaryOp::Iadd, PTR, p, l.prop_packed as i64);
    let one = fb.iconst(Type::I32, 1);
    fb.jump(join, &[w, m, one]);

    fb.seal_block(join);
    fb.switch_to_block(join);
    (word, meta, in_entries)
}

/// Guard `prop` is a data property (no accessor) holding a number; return it as F64.
fn data_num(fb: &mut FunctionBuilder, l: &Layout, prop: IrValue, miss: Block) -> IrValue {
    let meta = fb.load_with(PTR_MEM, prop, l.prop_meta, super::mem::obj());
    let word = bin_imm(fb, BinaryOp::Iadd, PTR, prop, l.prop_packed as i64);
    meta_word_num(fb, word, meta, miss)
}

/// [`data_num`] for the value word at `word` with descriptor `meta` (see [`element_prop`]).
fn meta_word_num(fb: &mut FunctionBuilder, word: IrValue, meta: IrValue, miss: Block) -> IrValue {
    let acc = bin_imm(fb, BinaryOp::Band, PTR, meta, PROP_ACCESSOR as i64);
    let data = cmp_imm(fb, IntCC::Eq, PTR, acc, 0);
    guard(fb, data, miss);
    let bits = fb.load_with(MemKind::I64, word, 0, super::mem::val());
    let num = is_num_bits(fb, bits);
    guard(fb, num, miss);
    fb.load_with(MemKind::F64, word, 0, super::mem::val())
}

// ----- emitters --------------------------------------------------------------------------------

/// `v[index]`'s NaN-boxed word for a dense element of a plain array or ordinary object that
/// is a data property holding anything but a hole (`index` F64, guarded integral).
/// The word is borrowed from the element: nothing is retained.
pub(crate) fn elem_get_word(
    fb: &mut FunctionBuilder,
    v: IrValue,
    index: IrValue,
    miss: Block,
) -> IrValue {
    let Some(l) = layout() else {
        always_miss(fb, miss);
        return fb.iconst(Type::I64, 0);
    };
    let gc = object(fb, l, v, miss, false);
    exotic_is(fb, l, gc, &[Exotic::None, Exotic::Array], miss);
    let i = index_ptr(fb, index, miss);
    let d = dense(fb, l, gc, miss);
    let (word, meta, _) = element_prop(fb, l, gc, d, i, miss, false);
    let acc = bin_imm(fb, BinaryOp::Band, PTR, meta, PROP_ACCESSOR as i64);
    let data = cmp_imm(fb, IntCC::Eq, PTR, acc, 0);
    guard(fb, data, miss);
    let bits = fb.load_with(MemKind::I64, word, 0, super::mem::val());
    let top = bin_imm(fb, BinaryOp::Ushr, Type::I64, bits, 48);
    let hole = cmp_imm(fb, IntCC::Ne, Type::I64, top, TOP_EMPTY);
    guard(fb, hole, miss);
    bits
}

/// `v[index] = n` (n F64) overwriting an existing dense `Array` element that currently holds a
/// trivially-droppable value, or storing into a numeric typed array (with the typed array's
/// conversion). Misses on anything else (including appends, frozen arrays, holes).
///
/// `Props::set_index_value`'s overwrite, inline: the element must exist as a writable data
/// property holding a non-refcounted, non-`Empty` value; an `entries`-backed element also
/// updates the numeric mirror (and clears `MIRROR_ALL_I32` for a non-int32 value) while the
/// mirror is on. Every guard precedes the first store. Typed arrays always miss.
pub(crate) fn elem_set_num(
    fb: &mut FunctionBuilder,
    v: IrValue,
    index: IrValue,
    n: IrValue,
    miss: Block,
) {
    let Some(l) = layout() else {
        always_miss(fb, miss);
        return;
    };
    let gc = object(fb, l, v, miss, true);
    exotic_is(fb, l, gc, &[Exotic::None, Exotic::Array], miss);
    let i = index_ptr(fb, index, miss);
    let d = dense(fb, l, gc, miss);
    let (word, meta, in_entries) = element_prop(fb, l, gc, d, i, miss, true);

    // Writable data property.
    let attrs = bin_imm(
        fb,
        BinaryOp::Band,
        PTR,
        meta,
        (PROP_ACCESSOR | PROP_WRITABLE) as i64,
    );
    let writable = cmp_imm(fb, IntCC::Eq, PTR, attrs, PROP_WRITABLE as i64);
    guard(fb, writable, miss);

    // The old value needs no drop and is not a packed hole (`Empty`).
    let old = fb.load_with(MemKind::I64, word, 0, super::mem::val());
    let top = bin_imm(fb, BinaryOp::Ushr, Type::I64, old, 48);
    let empty = cmp_imm(fb, IntCC::Eq, Type::I64, top, TOP_EMPTY);
    let ge = cmp_imm(fb, IntCC::Uge, Type::I64, top, TOP_BIGINT);
    let le = cmp_imm(fb, IntCC::Ule, Type::I64, top, TOP_SYM);
    let rc_prim = fb.binary(BinaryOp::Band, ge, le);
    let obj = cmp_imm(fb, IntCC::Eq, Type::I64, top, TOP_OBJ);
    let bad = fb.binary(BinaryOp::Bor, empty, rc_prim);
    let bad = fb.binary(BinaryOp::Bor, bad, obj);
    let droppable = cmp_imm(fb, IntCC::Eq, Type::I32, bad, 0);
    guard(fb, droppable, miss);

    // Mirror maintenance applies to `entries`-backed elements (which imply classic storage)
    // while the mirror is on (packed storage has no mirror; `set_index_value` doesn't touch it
    // there either).
    let classic = fb.create_block();
    let mirror = fb.create_block();
    let store = fb.create_block();
    fb.brif(in_entries, classic, &[], store, &[]);
    fb.seal_block(classic);

    fb.switch_to_block(classic);
    let c = fb.load_with(PTR_MEM, d, l.classic, super::mem::dense());
    let flags = fb.load_with(MemKind::I32U8, c, l.mirror_flags, super::mem::dense());
    let on = bin_imm(fb, BinaryOp::Band, Type::I32, flags, MIRROR_OK as i64);
    fb.brif(on, mirror, &[], store, &[]);
    fb.seal_block(mirror);

    fb.switch_to_block(mirror);
    // The hole sentinel is never mirrored as data (the interpreter invalidates instead).
    let nbits = fb.convert(ConvOp::Bitcast, Type::I64, n);
    let hole = fb.iconst(Type::I64, MIRROR_HOLE as i64);
    let not_hole = fb.icmp(IntCC::Ne, nbits, hole);
    guard(fb, not_hole, miss);
    // Lockstep (`mirror.len() == elems.len()`) holds whenever the flag does; guard anyway.
    let mlen = fb.load_with(PTR_MEM, c, l.mirror_len, super::mem::dense());
    let inb = fb.icmp(IntCC::Ult, i, mlen);
    guard(fb, inb, miss);
    let mptr = fb.load_with(PTR_MEM, c, l.mirror_ptr, super::mem::dense());
    let at = scaled(fb, mptr, i, 8);
    fb.store_with(MemKind::F64, at, n, 0, super::mem::val());
    // `f64_exact_i32`: bit-identical through an i32 round trip (excludes -0.0 and NaN).
    let as_i32 = fb.convert(ConvOp::ToSintSat, Type::I32, n);
    let back = fb.convert(ConvOp::FromSint, Type::F64, as_i32);
    let back_bits = fb.convert(ConvOp::Bitcast, Type::I64, back);
    let exact = fb.icmp(IntCC::Eq, back_bits, nbits);
    let cleared = bin_imm(
        fb,
        BinaryOp::Band,
        Type::I32,
        flags,
        !(MIRROR_ALL_I32 as i64),
    );
    // The flag changes at most once per array: its store stays off the hot path, so a loop
    // storing numbers writes no storage bookkeeping (and keeps its array guards hoistable).
    let same = fb.icmp(IntCC::Eq, cleared, flags);
    let keep = fb.binary(BinaryOp::Bor, exact, same);
    let clear = fb.create_block();
    fb.brif(keep, store, &[], clear, &[]);
    fb.seal_block(clear);
    fb.switch_to_block(clear);
    fb.mark_cold();
    fb.store_with(MemKind::I32U8, c, cleared, l.mirror_flags, super::mem::dense());
    fb.jump(store, &[]);
    fb.seal_block(store);

    // The entry: `PackedValue::pack(Num(n))` — raw bits, NaN canonicalized.
    fb.switch_to_block(store);
    let nbits = fb.convert(ConvOp::Bitcast, Type::I64, n);
    let is_nan = fb.fcmp(FloatCC::Ne, n, n);
    let canon = fb.iconst(Type::I64, PACK_CANON_NAN as i64);
    let packed = fb.select(is_nan, canon, nbits);
    fb.store_with(MemKind::I64, word, packed, 0, super::mem::val());
}

// ----- typed arrays ----------------------------------------------------------------------------
//
// Typed arrays are found through the element window (`builtins::typedarray::TaWin`): a
// direct-mapped table at a fixed address per thread, filled by the interpreter's element paths.
// The emitters below embed that address, so AOT code never uses them (`ElemSpec::get_native`).

/// Offsets into a window entry and into the byte store it names.
struct TaGeo {
    entry_size: i64,
    obj: i32,
    store: i32,
    off: i32,
    end: i32,
    len: i32,
    code: i32,
    s_ptr: i32,
    s_len: i32,
    s_borrow: i32,
    s_lends: i32,
    s_flags: i32,
    blocked: i64,
}

fn ta_geo() -> Option<TaGeo> {
    use crate::builtins::typedarray::TaWin;
    use std::mem::{offset_of, size_of};
    let s = lumen_common::buffer::NATIVE_LAYOUT;
    let i = |x: usize| i32::try_from(x).ok();
    Some(TaGeo {
        entry_size: size_of::<TaWin>() as i64,
        obj: i(offset_of!(TaWin, obj))?,
        store: i(offset_of!(TaWin, store))?,
        off: i(offset_of!(TaWin, off))?,
        end: i(offset_of!(TaWin, end))?,
        len: i(offset_of!(TaWin, len))?,
        code: i(offset_of!(TaWin, code))?,
        s_ptr: i(s.ptr)?,
        s_len: i(s.len)?,
        s_borrow: i(s.borrow)?,
        s_lends: i(s.lends)?,
        s_flags: i(s.flags)?,
        blocked: s.write_blocked as i64,
    })
}

/// The element kinds of the window in the order compiled code tests them (`win_code`): the
/// code, the access, and how a number is converted for a store.
#[derive(Clone, Copy)]
enum TaElem {
    U8,
    F64,
    I32,
    I8,
    U8Clamped,
    I16,
    U16,
    U32,
    F32,
}

const TA_ELEMS: [TaElem; 9] = [
    TaElem::U8,
    TaElem::F64,
    TaElem::I32,
    TaElem::I8,
    TaElem::U8Clamped,
    TaElem::I16,
    TaElem::U16,
    TaElem::U32,
    TaElem::F32,
];

const _: () = {
    assert!(crate::builtins::typedarray::TA_WIN_SLOTS.is_power_of_two());
};

impl TaElem {
    fn size_shift(self) -> i64 {
        match self {
            TaElem::U8 | TaElem::I8 | TaElem::U8Clamped => 0,
            TaElem::I16 | TaElem::U16 => 1,
            TaElem::I32 | TaElem::U32 | TaElem::F32 => 2,
            TaElem::F64 => 3,
        }
    }
}

/// Guard that the typed array in the value at `v` has a window entry the number `index` is
/// inside, and that its store is long enough and not lent; returns `(entry, element number,
/// store)`. Nothing is written.
fn ta_entry(
    fb: &mut FunctionBuilder,
    g: &TaGeo,
    v: IrValue,
    index: IrValue,
    miss: Block,
) -> (IrValue, IrValue, IrValue) {
    let tag = fb.load(MemKind::I32U8, v, 0);
    let is_obj = cmp_imm(fb, IntCC::Eq, Type::I32, tag, TAG_OBJ as i64);
    guard(fb, is_obj, miss);
    let gc = fb.load(PTR_MEM, v, VALUE_PAYLOAD);
    let i = index_ptr(fb, index, miss);
    let a = bin_imm(fb, BinaryOp::Ushr, PTR, gc, 4);
    let b = bin_imm(fb, BinaryOp::Ushr, PTR, gc, 8);
    let h = fb.binary(BinaryOp::Bxor, a, b);
    let h = bin_imm(
        fb,
        BinaryOp::Band,
        PTR,
        h,
        crate::builtins::typedarray::TA_WIN_SLOTS as i64 - 1,
    );
    let base = fb.iconst(PTR, crate::builtins::typedarray::win_addr() as i64);
    let entry = scaled(fb, base, h, g.entry_size);
    let obj = fb.load_with(PTR_MEM, entry, g.obj, super::mem::taw());
    let same = fb.icmp(IntCC::Eq, obj, gc);
    guard(fb, same, miss);
    let len = fb.load_with(PTR_MEM, entry, g.len, super::mem::taw());
    let inb = fb.icmp(IntCC::Ult, i, len);
    guard(fb, inb, miss);
    let store = fb.load_with(PTR_MEM, entry, g.store, super::mem::taw());
    let end = fb.load_with(PTR_MEM, entry, g.end, super::mem::taw());
    let slen = fb.load_with(PTR_MEM, store, g.s_len, super::mem::tst());
    let long = fb.icmp(IntCC::Uge, slen, end);
    guard(fb, long, miss);
    let lends = fb.load_with(MemKind::I32, store, g.s_lends, super::mem::tst());
    let free = cmp_imm(fb, IntCC::Eq, Type::I32, lends, 0);
    guard(fb, free, miss);
    (entry, i, store)
}

/// The address of element `i` (a `PTR` element number) for the entry and store from
/// [`ta_entry`], without the element size: the first byte of the view.
fn ta_base(fb: &mut FunctionBuilder, g: &TaGeo, entry: IrValue, store: IrValue) -> IrValue {
    let ptr = fb.load_with(PTR_MEM, store, g.s_ptr, super::mem::tst());
    let off = fb.load_with(PTR_MEM, entry, g.off, super::mem::taw());
    fb.binary(BinaryOp::Iadd, ptr, off)
}

/// Branch on the entry's element code: calls `arm` once per kind, in a block of its own, and
/// leaves the builder where the arms rejoin (an arm falls through by returning; it must end its
/// block with a jump to the `done` block it is given). The last kind needs no test.
fn ta_dispatch(
    fb: &mut FunctionBuilder,
    g: &TaGeo,
    entry: IrValue,
    done: Block,
    mut arm: impl FnMut(&mut FunctionBuilder, TaElem),
) {
    let code = fb.load_with(MemKind::I32U8, entry, g.code, super::mem::taw());
    for (c, kind) in TA_ELEMS.iter().enumerate() {
        if c + 1 == TA_ELEMS.len() {
            arm(fb, *kind);
            break;
        }
        let hit = fb.create_block();
        let next = fb.create_block();
        let is = cmp_imm(fb, IntCC::Eq, Type::I32, code, c as i64);
        fb.brif(is, hit, &[], next, &[]);
        fb.seal_block(hit);
        fb.seal_block(next);
        fb.switch_to_block(hit);
        arm(fb, *kind);
        fb.switch_to_block(next);
    }
    fb.seal_block(done);
    fb.switch_to_block(done);
}

/// The NaN-boxed word of element `i` of the typed array at `v` (see [`ta_entry`]). Misses on
/// anything the window does not hold, an index outside the view, a store that is lent or being
/// written, or a non-number `index`.
fn ta_get_word(
    fb: &mut FunctionBuilder,
    g: &TaGeo,
    v: IrValue,
    index: IrValue,
    miss: Block,
) -> IrValue {
    let (entry, i, store) = ta_entry(fb, g, v, index, miss);
    let borrow = fb.load_with(MemKind::I32, store, g.s_borrow, super::mem::tst());
    let readable = cmp_imm(fb, IntCC::Sge, Type::I32, borrow, 0);
    guard(fb, readable, miss);
    let base = ta_base(fb, g, entry, store);
    let done = fb.create_block();
    let word = fb.append_block_param(done, Type::I64);
    ta_dispatch(fb, g, entry, done, |fb, kind| {
        let at = scaled(fb, base, i, 1i64 << kind.size_shift());
        let flags = super::mem::tab();
        let w = match kind {
            TaElem::F64 => {
                let f = fb.load_with(MemKind::F64, at, 0, flags);
                num_word(fb, f)
            }
            TaElem::F32 => {
                let f = fb.load_with(MemKind::F32, at, 0, flags);
                let f = fb.convert(ConvOp::Promote, Type::F64, f);
                num_word(fb, f)
            }
            TaElem::U32 => {
                let x = fb.load_with(MemKind::I64U32, at, 0, flags);
                let f = fb.convert(ConvOp::FromSint, Type::F64, x);
                fb.convert(ConvOp::Bitcast, Type::I64, f)
            }
            _ => {
                let k = match kind {
                    TaElem::U8 | TaElem::U8Clamped => MemKind::I32U8,
                    TaElem::I8 => MemKind::I32S8,
                    TaElem::I16 => MemKind::I32S16,
                    TaElem::U16 => MemKind::I32U16,
                    _ => MemKind::I32,
                };
                let x = fb.load_with(k, at, 0, flags);
                let f = fb.convert(ConvOp::FromSint, Type::F64, x);
                fb.convert(ConvOp::Bitcast, Type::I64, f)
            }
        };
        fb.jump(done, &[w]);
    });
    word
}

/// `v[index] = n` (n F64) for a typed array of the window: the number converted as the element
/// kind does (`ToInt32` wrapping, clamping, rounding to single precision) and stored in place.
/// Misses unless the store is quiet and writable (see `ByteStore::quiet_for_write`); every
/// guard precedes the store.
fn ta_set_num(fb: &mut FunctionBuilder, g: &TaGeo, v: IrValue, index: IrValue, n: IrValue, miss: Block) {
    let (entry, i, store) = ta_entry(fb, g, v, index, miss);
    let borrow = fb.load_with(MemKind::I32, store, g.s_borrow, super::mem::tst());
    let idle = cmp_imm(fb, IntCC::Eq, Type::I32, borrow, 0);
    guard(fb, idle, miss);
    let flags = fb.load_with(MemKind::I32U8, store, g.s_flags, super::mem::tst());
    let blocked = bin_imm(fb, BinaryOp::Band, Type::I32, flags, g.blocked);
    let open = cmp_imm(fb, IntCC::Eq, Type::I32, blocked, 0);
    guard(fb, open, miss);
    let base = ta_base(fb, g, entry, store);
    let done = fb.create_block();
    ta_dispatch(fb, g, entry, done, |fb, kind| {
        let at = scaled(fb, base, i, 1i64 << kind.size_shift());
        let flags = super::mem::tab();
        match kind {
            TaElem::F64 => fb.store_with(MemKind::F64, at, n, 0, flags),
            TaElem::F32 => {
                let f = fb.convert(ConvOp::Demote, Type::F32, n);
                fb.store_with(MemKind::F32, at, f, 0, flags);
            }
            TaElem::U8Clamped => {
                let zero = fb.f64const(0.0);
                let positive = fb.fcmp(FloatCC::Gt, n, zero);
                let x = fb.select(positive, n, zero);
                let top = fb.f64const(255.0);
                let below = fb.fcmp(FloatCC::Lt, x, top);
                let x = fb.select(below, x, top);
                let x = fb.unary(lumen_codegen::UnaryOp::Nearest, x);
                let x = fb.convert(ConvOp::ToSintSat, Type::I32, x);
                fb.store_with(MemKind::I32U8, at, x, 0, flags);
            }
            _ => {
                let k = match kind {
                    TaElem::U8 | TaElem::I8 => MemKind::I32U8,
                    TaElem::I16 | TaElem::U16 => MemKind::I32U16,
                    _ => MemKind::I32,
                };
                let x = fb.convert(ConvOp::ToJsInt32, Type::I32, n);
                fb.store_with(k, at, x, 0, flags);
            }
        }
        fb.jump(done, &[]);
    });
}

/// [`elem_get_word`], then typed arrays through the element window when the object is not a
/// plain array or object.
pub(crate) fn elem_get_word_native(
    fb: &mut FunctionBuilder,
    v: IrValue,
    index: IrValue,
    miss: Block,
) -> IrValue {
    let Some(g) = ta_geo() else {
        return elem_get_word(fb, v, index, miss);
    };
    let ta = fb.create_block();
    let bits = elem_get_word(fb, v, index, ta);
    let join = fb.create_block();
    let out = fb.append_block_param(join, Type::I64);
    fb.jump(join, &[bits]);
    fb.seal_block(ta);
    fb.switch_to_block(ta);
    let t = ta_get_word(fb, &g, v, index, miss);
    fb.jump(join, &[t]);
    fb.seal_block(join);
    fb.switch_to_block(join);
    out
}

/// [`elem_set_num`], then typed arrays through the element window.
pub(crate) fn elem_set_num_native(
    fb: &mut FunctionBuilder,
    v: IrValue,
    index: IrValue,
    n: IrValue,
    miss: Block,
) {
    let Some(g) = ta_geo() else {
        return elem_set_num(fb, v, index, n, miss);
    };
    let ta = fb.create_block();
    elem_set_num(fb, v, index, n, ta);
    let join = fb.create_block();
    fb.jump(join, &[]);
    fb.seal_block(ta);
    fb.switch_to_block(ta);
    ta_set_num(fb, &g, v, index, n, miss);
    fb.jump(join, &[]);
    fb.seal_block(join);
    fb.switch_to_block(join);
}

/// `v.length` for an `Array`, a string or a typed array, as F64. Misses otherwise.
pub(crate) fn length(fb: &mut FunctionBuilder, v: IrValue, miss: Block) -> IrValue {
    array_len_i64(fb, v, miss).1
}

/// Strings: the byte length when the all-ASCII hint is set (otherwise UTF-16 length differs
/// from the UTF-8 byte count: miss). Arrays (`Exotic::Array`, ic-plain): the own `length` data
/// property, found through the shape's `len_slot` memo like `Props::length_property`. Typed
/// arrays miss.
pub(crate) fn array_len_i64(
    fb: &mut FunctionBuilder,
    v: IrValue,
    miss: Block,
) -> (IrValue, IrValue) {
    let Some(l) = layout() else {
        always_miss(fb, miss);
        let n = fb.iconst(Type::I64, 0);
        let f = fb.f64const(0.0);
        return (n, f);
    };
    let done = fb.create_block();
    let count = fb.append_block_param(done, Type::I64);
    let len_f = fb.append_block_param(done, Type::F64);
    let string = fb.create_block();
    let other = fb.create_block();
    let tag = fb.load(MemKind::I32U8, v, 0);
    let is_str = cmp_imm(fb, IntCC::Eq, Type::I32, tag, TAG_STR as i64);
    fb.brif(is_str, string, &[], other, &[]);
    fb.seal_block(string);
    fb.seal_block(other);

    fb.switch_to_block(string);
    let hdr = fb.load(PTR_MEM, v, VALUE_PAYLOAD);
    let cap = fb.load_with(MemKind::I32, hdr, l.str_cap, super::mem::str());
    let ascii = bin_imm(
        fb,
        BinaryOp::Band,
        Type::I32,
        cap,
        crate::lstr::ASCII_HINT as i64,
    );
    let ascii = cmp_imm(fb, IntCC::Ne, Type::I32, ascii, 0);
    guard(fb, ascii, miss);
    let n = fb.load_with(MemKind::I64U32, hdr, l.str_len, super::mem::str());
    let f = fb.convert(ConvOp::FromSint, Type::F64, n);
    fb.jump(done, &[n, f]);

    fb.switch_to_block(other);
    let gc = object(fb, l, v, miss, false);
    // An ic-plain Array, or a split view (not ic-plain, but its map is an array map holding
    // the own `length` data property the same way; its elements are never read inline).
    let ex = fb.load_with(MemKind::I32U8, gc, l.exotic, super::mem::obj());
    let is_arr = cmp_imm(fb, IntCC::Eq, Type::I32, ex, Exotic::Array as u8 as i64);
    let plain = fb.load_with(MemKind::I32U8, gc, l.ic_plain, super::mem::obj());
    let arr_ok = fb.binary(BinaryOp::Band, is_arr, plain);
    let is_view = cmp_imm(fb, IntCC::Eq, Type::I32, ex, Exotic::SplitView as u8 as i64);
    let ok = fb.binary(BinaryOp::Bor, arr_ok, is_view);
    guard(fb, ok, miss);
    let shape = fb.load_with(PTR_MEM, gc, l.shape_rc, super::mem::obj());
    let has_shape = cmp_imm(fb, IntCC::Ne, PTR, shape, 0);
    guard(fb, has_shape, miss);
    // `NO_SLOT` (u32::MAX) is never below a u32 entry count.
    let slot = fb.load_with(PTR_U32, shape, l.shape_len_slot, super::mem::obj());
    let nent = fb.load_with(PTR_U32, gc, l.entries_len, super::mem::obj());
    let inb = fb.icmp(IntCC::Ult, slot, nent);
    guard(fb, inb, miss);
    let base = fb.load_with(PTR_MEM, gc, l.entries_ptr, super::mem::obj());
    let prop = scaled(fb, base, slot, l.prop_size);
    let f = data_num(fb, l, prop, miss);
    // An array length is a uint32; guard it anyway so the I64 is exact.
    let n = fb.convert(ConvOp::ToSintSat, Type::I64, f);
    let back = fb.convert(ConvOp::FromSint, Type::F64, n);
    let exact = fb.fcmp(FloatCC::Eq, back, f);
    guard(fb, exact, miss);
    fb.jump(done, &[n, f]);

    fb.seal_block(done);
    fb.switch_to_block(done);
    (count, len_f)
}

/// A snapshot of a property inline cache, taken at compile time from `chunk.caches[cache]`.
///
/// Own-property (`depth == 0`) states on ordinary receivers are baked as one `(receiver shape
/// id, entries slot)` pair per IC way. A shape id pins the ordered named-key list of an
/// `Exotic::None` map, so the slot is valid on every object of that shape (the interpreter's
/// `ic_shape_probe` relies on the same fact). Prototype hits (`depth` 1-3) are baked for reads
/// only, as the shapes of every level from the receiver to the holder: a match of each
/// intermediate level proves it still lacks the name.
#[derive(Default)]
pub(crate) struct PropIc {
    ways: Vec<(u32, u32)>,
    /// Prototype hits: `(shapes, receiver first and holder last; the holder's entry slot)`.
    proto: Vec<(Vec<u32>, u32)>,
    /// Cached absences (`IC_ABSENT`): the shapes of every level of a prototype chain (receiver
    /// first, ending in `null`) on which the name is missing — the read is `undefined`. Only
    /// reads use these.
    absent: Vec<(Vec<u32>, bool)>,
}

impl PropIc {
    /// Whether some way resolves to an own data property (what writers and lenders use).
    pub(crate) fn has_own(&self) -> bool {
        !self.ways.is_empty()
    }
}

/// The [`PropIc`] of a site's cache cells.
pub(crate) fn prop_ic_cells(cells: &[std::cell::Cell<crate::bytecode::IcState>]) -> Option<PropIc> {
    let mut ic = PropIc::default();
    for c in cells {
        ic.add(&c.get());
    }
    ic.nonempty()
}

/// The NaN-boxed word of `v.<prop>` via the baked IC: a borrowed data property.
pub(crate) fn prop_word(fb: &mut FunctionBuilder, v: IrValue, ic: &PropIc, miss: Block) -> IrValue {
    let Some(l) = layout() else {
        always_miss(fb, miss);
        return fb.iconst(Type::I64, 0);
    };
    prop_word_l(fb, l, v, ic, miss)
}

impl PropIc {
    fn nonempty(self) -> Option<PropIc> {
        (!self.ways.is_empty() || !self.proto.is_empty() || !self.absent.is_empty()).then_some(self)
    }

    fn add(&mut self, st: &crate::bytecode::IcState) {
        let (ways, proto, absent) = (&mut self.ways, &mut self.proto, &mut self.absent);
        // Exactly 0-3: no `IC_ARR_KEYCHK` (array holder) or `IC_GETTER`, and not EMPTY /
        // ABSENT / CREATE.
        let mids = match st.depth {
            1 => Some(0),
            2 if st.mid_ok & 1 != 0 => Some(1),
            3 if st.mid_ok & 3 == 3 => Some(2),
            _ => None,
        };
        if st.depth == 0 && !ways.iter().any(|&(s, _)| s == st.recv_shape) {
            ways.push((st.recv_shape, st.slot));
        } else if let Some(m) = mids {
            let mut chain = vec![st.recv_shape];
            chain.extend_from_slice(&[st.mid_shape, st.mid2_shape][..m]);
            chain.push(st.holder_shape);
            if !proto.iter().any(|(c, _)| c[0] == st.recv_shape) {
                proto.push((chain, st.slot));
            }
        } else if st.depth == crate::bytecode::IC_ABSENT && (1..=4).contains(&st.slot) {
            let levels = [st.recv_shape, st.mid_shape, st.mid2_shape, st.holder_shape];
            let exotic = st.mid_ok & crate::bytecode::IC_ABSENT_EXOTIC != 0;
            let chain = (levels[..st.slot as usize].to_vec(), exotic);
            if !absent.contains(&chain) {
                absent.push(chain);
            }
        }
    }
}

/// The NaN-boxed word of `v.<prop>` via the baked IC: guard `v` is an object with one of the
/// IC's shapes and the entry a data property.
fn prop_word_l(
    fb: &mut FunctionBuilder,
    l: &Layout,
    v: IrValue,
    ic: &PropIc,
    miss: Block,
) -> IrValue {
    const PLAIN: &[Exotic] = &[Exotic::None];
    const NAMED: &[Exotic] = &[Exotic::None, Exotic::Array, Exotic::StrWrap];
    // An absence cached over an Array / String wrapper admits those receivers; own-slot ways
    // still demand an ordinary one.
    let relaxed = ic.absent.iter().any(|&(_, x)| x);
    let gc = object(fb, l, v, miss, false);
    exotic_is(fb, l, gc, if relaxed { NAMED } else { PLAIN }, miss);
    let shape = fb.load_with(MemKind::I32, gc, l.shape, super::mem::obj());
    let nent = fb.load_with(PTR_U32, gc, l.entries_len, super::mem::obj());

    let got = fb.create_block();
    let bits = fb.append_block_param(got, Type::I64);
    for &(recv_shape, slot) in &ic.ways {
        let Some(off) = (slot as i64)
            .checked_mul(l.prop_size)
            .and_then(|o| i32::try_from(o).ok())
        else {
            continue;
        };
        let hit = fb.create_block();
        let next = fb.create_block();
        let same = cmp_imm(fb, IntCC::Eq, Type::I32, shape, recv_shape as i32 as i64);
        fb.brif(same, hit, &[], next, &[]);
        fb.seal_block(hit);
        fb.seal_block(next);

        fb.switch_to_block(hit);
        if relaxed {
            exotic_is(fb, l, gc, PLAIN, miss);
        }
        let inb = cmp_imm(fb, IntCC::Ugt, PTR, nent, slot as i64);
        guard(fb, inb, miss);
        let base = fb.load_with(PTR_MEM, gc, l.entries_ptr, super::mem::obj());
        let meta = fb.load_with(PTR_MEM, base, off + l.prop_meta, super::mem::obj());
        let acc = bin_imm(fb, BinaryOp::Band, PTR, meta, PROP_ACCESSOR as i64);
        let data = cmp_imm(fb, IntCC::Eq, PTR, acc, 0);
        guard(fb, data, miss);
        let b = fb.load_with(MemKind::I64, base, off + l.prop_packed, super::mem::val());
        fb.jump(got, &[b]);

        fb.switch_to_block(next);
    }
    // A prototype hit: every level from the receiver to the holder still has the shape the fill
    // saw, and the holder's entry is a data property.
    for (chain, slot) in &ic.proto {
        let Some(off) = (*slot as i64)
            .checked_mul(l.prop_size)
            .and_then(|o| i32::try_from(o).ok())
        else {
            continue;
        };
        let hit = fb.create_block();
        let next = fb.create_block();
        let same = cmp_imm(fb, IntCC::Eq, Type::I32, shape, chain[0] as i32 as i64);
        fb.brif(same, hit, &[], next, &[]);
        fb.seal_block(hit);
        fb.seal_block(next);

        fb.switch_to_block(hit);
        if relaxed {
            exotic_is(fb, l, gc, PLAIN, miss);
        }
        let mut cur = gc;
        for &level in &chain[1..] {
            cur = proto_hop(fb, l, cur, level, PLAIN, miss);
        }
        let n = fb.load_with(PTR_U32, cur, l.entries_len, super::mem::obj());
        let inb = cmp_imm(fb, IntCC::Ugt, PTR, n, *slot as i64);
        guard(fb, inb, miss);
        let base = fb.load_with(PTR_MEM, cur, l.entries_ptr, super::mem::obj());
        let meta = fb.load_with(PTR_MEM, base, off + l.prop_meta, super::mem::obj());
        let acc = bin_imm(fb, BinaryOp::Band, PTR, meta, PROP_ACCESSOR as i64);
        let data = cmp_imm(fb, IntCC::Eq, PTR, acc, 0);
        guard(fb, data, miss);
        let b = fb.load_with(MemKind::I64, base, off + l.prop_packed, super::mem::val());
        fb.jump(got, &[b]);

        fb.switch_to_block(next);
    }
    // A cached absence: the receiver and every prototype up to `null` still have the shapes the
    // fill saw (each proves the name is still missing there), so the read is `undefined`.
    for (chain, exotic) in &ic.absent {
        let kinds = if *exotic { NAMED } else { PLAIN };
        let hit = fb.create_block();
        let next = fb.create_block();
        let same = cmp_imm(fb, IntCC::Eq, Type::I32, shape, chain[0] as i32 as i64);
        fb.brif(same, hit, &[], next, &[]);
        fb.seal_block(hit);
        fb.seal_block(next);

        fb.switch_to_block(hit);
        if relaxed && !*exotic {
            exotic_is(fb, l, gc, PLAIN, miss);
        }
        let mut cur = gc;
        for &level in &chain[1..] {
            cur = proto_hop(fb, l, cur, level, kinds, miss);
        }
        let end = fb.load_with(PTR_MEM, cur, l.proto, super::mem::obj());
        let none = cmp_imm(fb, IntCC::Eq, PTR, end, 0);
        guard(fb, none, miss);
        let undef = fb.iconst(Type::I64, PACK_UNDEFINED as i64);
        fb.jump(got, &[undef]);

        fb.switch_to_block(next);
    }
    fb.jump(miss, &[]);
    fb.seal_block(got);
    fb.switch_to_block(got);
    bits
}

/// The prototype of the object at `gc`: present, not mutably borrowed, one of `kinds`, ic-plain
/// and of shape `shape`; misses otherwise.
fn proto_hop(
    fb: &mut FunctionBuilder,
    l: &Layout,
    gc: IrValue,
    shape: u32,
    kinds: &[Exotic],
    miss: Block,
) -> IrValue {
    let p = fb.load_with(PTR_MEM, gc, l.proto, super::mem::obj());
    let some = cmp_imm(fb, IntCC::Ne, PTR, p, 0);
    guard(fb, some, miss);
    let flag = fb.load_with(MemKind::I32U16, p, l.borrow, super::mem::obj());
    let free = cmp_imm(
        fb,
        IntCC::Ult,
        Type::I32,
        flag,
        crate::value::BORROW_MUT as i64,
    );
    guard(fb, free, miss);
    exotic_is(fb, l, p, kinds, miss);
    let sh = fb.load_with(MemKind::I32, p, l.shape, super::mem::obj());
    let ok = cmp_imm(fb, IntCC::Eq, Type::I32, sh, shape as i32 as i64);
    guard(fb, ok, miss);
    p
}

/// A property-creation way of a set IC (`IC_CREATE`), baked for an inline append: objects of
/// shared shape `recv` gain the name at entry `slot` (the shape's key count) and move to the
/// shared child shape `child` (`child_rc`: its `Rc` handle word, held by the shape table
/// forever). The rest of the fill's proof (the receiver's prototype and the proto epoch) is
/// re-read from the way's cache cell `cell` on every use, so a refill keeps the code valid.
pub(crate) struct CreateWay {
    cell: usize,
    recv: u32,
    child: u32,
    slot: u32,
    child_rc: usize,
}

/// The creation ways (see [`CreateWay`]) of a set site's cache cells.
pub(crate) fn create_ways<'a>(
    cells: impl Iterator<Item = &'a std::cell::Cell<crate::bytecode::IcState>>,
) -> Vec<CreateWay> {
    let mut ways: Vec<CreateWay> = Vec::new();
    for cell in cells {
        let st = cell.get();
        if st.depth != crate::bytecode::IC_CREATE || ways.iter().any(|w| w.recv == st.recv_shape) {
            continue;
        }
        let (Some((_, n)), Some((child_rc, m))) = (
            crate::value::jit_shared_shape(st.recv_shape),
            crate::value::jit_shared_shape(st.holder_shape),
        ) else {
            continue;
        };
        if m != n + 1 {
            continue;
        }
        ways.push(CreateWay {
            cell: cell as *const _ as usize,
            recv: st.recv_shape,
            child: st.holder_shape,
            slot: n,
            child_rc,
        });
    }
    ways
}

/// `v.<prop> = word` creating the property through one of the baked creation `ways`
/// (`Interp::try_ic_set`'s creation hit and `Props::append_new`, inline): `v` an unborrowed,
/// extensible, ic-plain ordinary object that is no prototype, of a way's receiver shape, whose
/// prototype and the proto epoch are the way's, with no element entries and a free entry slot.
/// The entry is appended as a plain data property holding `word` (the NaN-boxed value, whose
/// reference moves in) and the object moves to the child shape. Every guard precedes the first
/// store.
pub(crate) fn prop_create(
    fb: &mut FunctionBuilder,
    v: IrValue,
    ways: &[CreateWay],
    word: IrValue,
    miss: Block,
) {
    use crate::bytecode::IcState;
    use std::mem::offset_of;
    let Some(l) = layout() else {
        always_miss(fb, miss);
        return;
    };
    let plain_meta = {
        let p = Property::plain(crate::value::Value::Undefined);
        let at = (&p as *const Property as *const u8).wrapping_add(PROPERTY_META_OFFSET);
        unsafe { (at as *const usize).read_unaligned() }
    };
    let gc = object(fb, l, v, miss, true);
    exotic_is(fb, l, gc, &[Exotic::None], miss);
    let ext = fb.load_with(MemKind::I32U8, gc, l.extensible, super::mem::obj());
    let pf = fb.load_with(MemKind::I32U8, gc, l.proto_flag, super::mem::obj());
    let not_proto = cmp_imm(fb, IntCC::Eq, Type::I32, pf, 0);
    let ok = fb.binary(BinaryOp::Band, not_proto, ext);
    guard(fb, ok, miss);
    let shape = fb.load_with(MemKind::I32, gc, l.shape, super::mem::obj());
    let len = fb.load_with(MemKind::I32, gc, l.entries_len, super::mem::obj());
    let cap = fb.load_with(MemKind::I32, gc, l.entries_cap, super::mem::obj());
    let cap = bin_imm(
        fb,
        BinaryOp::Band,
        Type::I32,
        cap,
        l.cap_slots as i32 as i64,
    );
    // The prototype as the fill records it (`Gc::as_ptr`, 0 for none).
    let proto = fb.load_with(PTR_MEM, gc, l.proto, super::mem::obj());
    let z = fb.iconst(PTR, 0);
    let epa = fb.iconst(PTR, crate::value::proto_epoch_addr() as i64);
    let epoch = fb.load_with(MemKind::I32, epa, 0, super::mem::ics());
    let o = |x: usize| x as i32;

    let done = fb.create_block();
    for w in ways {
        let Some(off) = (w.slot as i64)
            .checked_mul(l.prop_size)
            .and_then(|o| i32::try_from(o).ok())
        else {
            continue;
        };
        let hit = fb.create_block();
        let next = fb.create_block();
        let same = cmp_imm(fb, IntCC::Eq, Type::I32, shape, w.recv as i32 as i64);
        fb.brif(same, hit, &[], next, &[]);
        fb.seal_block(hit);
        fb.seal_block(next);

        fb.switch_to_block(hit);
        // The way still records this creation, for this prototype, at this epoch.
        let c = fb.iconst(PTR, w.cell as i64);
        let depth = fb.load_with(MemKind::I32U8, c, o(offset_of!(IcState, depth)), super::mem::ics());
        let ok = cmp_imm(
            fb,
            IntCC::Eq,
            Type::I32,
            depth,
            crate::bytecode::IC_CREATE as i64,
        );
        let rs = fb.load_with(MemKind::I32, c, o(offset_of!(IcState, recv_shape)), super::mem::ics());
        let ok2 = cmp_imm(fb, IntCC::Eq, Type::I32, rs, w.recv as i32 as i64);
        let ok = fb.binary(BinaryOp::Band, ok, ok2);
        let hs = fb.load_with(MemKind::I32, c, o(offset_of!(IcState, holder_shape)), super::mem::ics());
        let ok2 = cmp_imm(fb, IntCC::Eq, Type::I32, hs, w.child as i32 as i64);
        let ok = fb.binary(BinaryOp::Band, ok, ok2);
        let ce = fb.load_with(MemKind::I32, c, o(offset_of!(IcState, mid_shape)), super::mem::ics());
        let ok2 = fb.icmp(IntCC::Eq, ce, epoch);
        let ok = fb.binary(BinaryOp::Band, ok, ok2);
        guard(fb, ok, miss);
        // The prototype pointer, split into `slot` (low half) and `mid2_shape` (high half,
        // 0 with 4-byte pointers): compared at pointer width.
        let pp = if PTR == Type::I64 {
            let lo = fb.load_with(MemKind::I64U32, c, o(offset_of!(IcState, slot)), super::mem::ics());
            let hi = fb.load_with(MemKind::I64U32, c, o(offset_of!(IcState, mid2_shape)), super::mem::ics());
            let hi = bin_imm(fb, BinaryOp::Ishl, Type::I64, hi, 32);
            fb.binary(BinaryOp::Bor, hi, lo)
        } else {
            fb.load_with(MemKind::I32, c, o(offset_of!(IcState, slot)), super::mem::ics())
        };
        let ok = fb.icmp(IntCC::Eq, pp, proto);
        guard(fb, ok, miss);
        // No element entries after the named prefix, and room for one more.
        let ok = cmp_imm(fb, IntCC::Eq, Type::I32, len, w.slot as i64);
        let ok2 = cmp_imm(fb, IntCC::Ugt, Type::I32, cap, w.slot as i64);
        let ok = fb.binary(BinaryOp::Band, ok, ok2);
        guard(fb, ok, miss);

        let base = fb.load_with(PTR_MEM, gc, l.entries_ptr, super::mem::obj());
        fb.store_with(MemKind::I64, base, word, off + l.prop_packed, super::mem::val());
        let meta = fb.iconst(PTR, plain_meta as i64);
        fb.store_with(PTR_MEM, base, meta, off + l.prop_meta, super::mem::obj());
        let n = fb.iconst(Type::I32, w.slot as i64 + 1);
        fb.store_with(MemKind::I32, gc, n, l.entries_len, super::mem::obj());
        let id = fb.iconst(Type::I32, w.child as i32 as i64);
        fb.store_with(MemKind::I32, gc, id, l.shape, super::mem::obj());
        // Release the old shape (a shared one: the table keeps it alive), take the child.
        let old = fb.load_with(PTR_MEM, gc, l.shape_rc, super::mem::obj());
        let some = fb.icmp(IntCC::Ne, old, z);
        let rel = fb.create_block();
        let set = fb.create_block();
        fb.brif(some, rel, &[], set, &[]);
        fb.seal_block(rel);
        fb.switch_to_block(rel);
        let s = fb.load_with(PTR_MEM, old, l.shape_strong, super::mem::rc());
        let s = bin_imm(fb, BinaryOp::Isub, PTR, s, 1);
        fb.store_with(PTR_MEM, old, s, l.shape_strong, super::mem::rc());
        fb.jump(set, &[]);
        fb.seal_block(set);
        fb.switch_to_block(set);
        let child = fb.iconst(PTR, w.child_rc as i64);
        let s = fb.load_with(PTR_MEM, child, l.shape_strong, super::mem::rc());
        let s = bin_imm(fb, BinaryOp::Iadd, PTR, s, 1);
        fb.store_with(PTR_MEM, child, s, l.shape_strong, super::mem::rc());
        fb.store_with(PTR_MEM, gc, child, l.shape_rc, super::mem::obj());
        fb.jump(done, &[]);

        fb.switch_to_block(next);
    }
    fb.jump(miss, &[]);
    fb.seal_block(done);
    fb.switch_to_block(done);
}

/// The `Property` a store `v.<prop> = x` of a number, a boolean or nil through the baked IC
/// overwrites ([`prop_put_plain`]): an existing own writable data property of an ordinary object holding a
/// trivially-droppable value. Misses otherwise (setters, frozen / non-writable, shared
/// copy-on-write entries, new properties...).
pub(crate) fn prop_plain_ref(fb: &mut FunctionBuilder, v: IrValue, ic: &PropIc, miss: Block) -> IrValue {
    let Some(l) = layout() else {
        always_miss(fb, miss);
        return fb.iconst(PTR, 0);
    };
    let prop = prop_ref_l(fb, l, v, ic, miss);
    let old = fb.load_with(MemKind::I64, prop, l.prop_packed, super::mem::val());
    let top = bin_imm(fb, BinaryOp::Ushr, Type::I64, old, 48);
    let empty = cmp_imm(fb, IntCC::Eq, Type::I64, top, TOP_EMPTY);
    let ge = cmp_imm(fb, IntCC::Uge, Type::I64, top, TOP_BIGINT);
    let le = cmp_imm(fb, IntCC::Ule, Type::I64, top, TOP_SYM);
    let rc_prim = fb.binary(BinaryOp::Band, ge, le);
    let obj = cmp_imm(fb, IntCC::Eq, Type::I64, top, TOP_OBJ);
    let bad = fb.binary(BinaryOp::Bor, empty, rc_prim);
    let bad = fb.binary(BinaryOp::Bor, bad, obj);
    let droppable = cmp_imm(fb, IntCC::Eq, Type::I32, bad, 0);
    guard(fb, droppable, miss);
    prop
}

/// How a binding's value is read: environment memory, valid once the cache that names the
/// binding was checked against its scope.
pub(crate) fn binding_flags() -> lumen_codegen::ir::MemFlags {
    super::mem::scope().stable()
}

/// The alias class of property and element value words.
pub(crate) const VALUE_CLASS: lumen_codegen::ir::AliasClass = super::mem::VAL;

/// The address of the value word of `v`'s own writable data property through the baked IC.
pub(crate) fn prop_word_ref(fb: &mut FunctionBuilder, v: IrValue, ic: &PropIc, miss: Block) -> IrValue {
    let Some(l) = layout() else {
        always_miss(fb, miss);
        return fb.iconst(PTR, 0);
    };
    let prop = prop_ref_l(fb, l, v, ic, miss);
    let o = fb.iconst(PTR, l.prop_packed as i64);
    fb.binary(BinaryOp::Iadd, prop, o)
}

fn prop_ref_l(
    fb: &mut FunctionBuilder,
    l: &Layout,
    v: IrValue,
    ic: &PropIc,
    miss: Block,
) -> IrValue {
    let gc = object(fb, l, v, miss, true);
    exotic_is(fb, l, gc, &[Exotic::None], miss);
    let cap = fb.load_with(PTR_U32, gc, l.entries_cap, super::mem::obj());
    let owned = cmp_imm(fb, IntCC::Ne, PTR, cap, 0);
    guard(fb, owned, miss);
    let shape = fb.load_with(MemKind::I32, gc, l.shape, super::mem::obj());
    let nent = fb.load_with(PTR_U32, gc, l.entries_len, super::mem::obj());

    let got = fb.create_block();
    let prop = fb.append_block_param(got, PTR);
    for &(recv_shape, slot) in &ic.ways {
        let hit = fb.create_block();
        let next = fb.create_block();
        let same = cmp_imm(fb, IntCC::Eq, Type::I32, shape, recv_shape as i32 as i64);
        fb.brif(same, hit, &[], next, &[]);
        fb.seal_block(hit);
        fb.seal_block(next);

        fb.switch_to_block(hit);
        let inb = cmp_imm(fb, IntCC::Ugt, PTR, nent, slot as i64);
        guard(fb, inb, miss);
        let base = fb.load_with(PTR_MEM, gc, l.entries_ptr, super::mem::obj());
        let sl = fb.iconst(PTR, slot as i64);
        let p = scaled(fb, base, sl, l.prop_size);
        fb.jump(got, &[p]);

        fb.switch_to_block(next);
    }
    fb.jump(miss, &[]);
    fb.seal_block(got);

    fb.switch_to_block(got);
    let meta = fb.load_with(PTR_MEM, prop, l.prop_meta, super::mem::obj());
    let attrs = bin_imm(
        fb,
        BinaryOp::Band,
        PTR,
        meta,
        (PROP_ACCESSOR | PROP_WRITABLE) as i64,
    );
    let writable = cmp_imm(fb, IntCC::Eq, PTR, attrs, PROP_WRITABLE as i64);
    guard(fb, writable, miss);
    prop
}

/// Store the packed `word` into the `Property` at `prop`; neither it nor the old value needs a
/// drop.
pub(crate) fn prop_put_plain(fb: &mut FunctionBuilder, prop: IrValue, word: IrValue) {
    if let Some(l) = layout() {
        fb.store_with(MemKind::I64, prop, word, l.prop_packed, super::mem::val());
    }
}

/// The address of data entry `slot` (a `PTR` entry number) of the object at `gc` (a live `Gc`
/// box address), validated as a cached global name is: not borrowed at all (the address is
/// written through), an ordinary plain object whose shape id is `shape` (I32), the entry in
/// bounds and not an accessor. Misses on anything else.
pub(crate) fn gc_data_entry(
    fb: &mut FunctionBuilder,
    gc: IrValue,
    shape: IrValue,
    slot: IrValue,
    miss: Block,
) -> IrValue {
    let Some(l) = layout() else {
        always_miss(fb, miss);
        return fb.iconst(PTR, 0);
    };
    let flag = fb.load_with(MemKind::I32U16, gc, l.borrow, super::mem::obj());
    let free = cmp_imm(fb, IntCC::Eq, Type::I32, flag, 0);
    guard(fb, free, miss);
    exotic_is(fb, l, gc, &[Exotic::None], miss);
    let sh = fb.load_with(MemKind::I32, gc, l.shape, super::mem::obj());
    let same = fb.icmp(IntCC::Eq, sh, shape);
    guard(fb, same, miss);
    let nent = fb.load_with(PTR_U32, gc, l.entries_len, super::mem::obj());
    let inb = fb.icmp(IntCC::Ugt, nent, slot);
    guard(fb, inb, miss);
    let base = fb.load_with(PTR_MEM, gc, l.entries_ptr, super::mem::obj());
    let p = scaled(fb, base, slot, l.prop_size);
    let meta = fb.load_with(PTR_MEM, p, l.prop_meta, super::mem::obj());
    let acc = bin_imm(fb, BinaryOp::Band, PTR, meta, PROP_ACCESSOR as i64);
    let data = cmp_imm(fb, IntCC::Eq, PTR, acc, 0);
    guard(fb, data, miss);
    p
}

// ----- entries ---------------------------------------------------------------------------------

/// The byte offset of entry `slot`, when representable.
fn entry_off(l: &Layout, slot: u32) -> Option<i32> {
    (slot as i64)
        .checked_mul(l.prop_size)
        .and_then(|o| i32::try_from(o).ok())
}

/// The NaN-boxed word of entry `slot` of the entry block at `base`; misses on an accessor.
pub(crate) fn entry_word(
    fb: &mut FunctionBuilder,
    base: IrValue,
    slot: u32,
    miss: Block,
) -> IrValue {
    let Some((l, off)) = layout().and_then(|l| Some((l, entry_off(l, slot)?))) else {
        always_miss(fb, miss);
        return fb.iconst(Type::I64, 0);
    };
    let meta = fb.load_with(PTR_MEM, base, off + l.prop_meta, super::mem::obj());
    let acc = bin_imm(fb, BinaryOp::Band, PTR, meta, PROP_ACCESSOR as i64);
    let data = cmp_imm(fb, IntCC::Eq, PTR, acc, 0);
    guard(fb, data, miss);
    fb.load_with(MemKind::I64, base, off + l.prop_packed, super::mem::val())
}

/// The NaN-boxed word of the number `n` (F64; NaN canonicalized as `PackedValue` stores it).
pub(crate) fn num_word(fb: &mut FunctionBuilder, n: IrValue) -> IrValue {
    let nbits = fb.convert(ConvOp::Bitcast, Type::I64, n);
    let is_nan = fb.fcmp(FloatCC::Ne, n, n);
    let canon = fb.iconst(Type::I64, PACK_CANON_NAN as i64);
    fb.select(is_nan, canon, nbits)
}
