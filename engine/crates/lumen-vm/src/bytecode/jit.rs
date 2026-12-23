//! The shared JIT front end: a prototype of the shared register bytecode compiles to
//! `lumen-codegen` IR (one native function per prototype, with an entry at pc 0 and one at every
//! loop header), and the dispatch loop's tier hooks enter it at function entry or by on-stack
//! replacement at a loop header. Every language on the loop gets it by describing its values in a
//! [`JitSpec`] (`Lang::JIT`).
//!
//! # Contract
//!
//! **Native signature.** `extern "C-unwind" fn(frame: *mut Frame<L>) -> u64`, where [`Frame`] is
//! `exec::JitFrame` with a [`Ctx`] (the language and thread) as the interpreter state, the
//! prototype as the code unit and a [`Tail`]. `frame.resume` selects the entry: 0 is pc 0,
//! `k` the `k`-th loop header of `Native::osr`.
//!
//! **Registers.** The frame's registers stay where the interpreter keeps them
//! (`frame.slots`, reloaded after every helper call: a helper may grow the stack). A register
//! whose writes all produce numbers (or all booleans) lives unboxed in an SSA variable; its slot
//! then holds a trivially droppable value. Every other register lives in its slot and is read
//! and written there, with the language's reference counting. Unboxed registers live at an
//! entry are guarded there (`EXIT_ENTRY_FAIL` before anything ran on a mismatch); numeric ops on
//! boxed operands guard the operand kinds and exit to the interpreter at the op's pc
//! (speculation; `DEOPT_LIMIT` exits at one pc widen it to the generic path on recompile).
//!
//! **Exits** return `exec::tier::exit(pc, kind)` after writing every unboxed register back:
//! `EXIT_RESUME` (continue interpreting at `pc`), `EXIT_RETURN` (run the `Return` at `pc`),
//! `EXIT_THROW` (throw `frame.exception` at `pc`; `tail.raised == 0` when it came out of a
//! bytecode callee) and `EXIT_ENTRY_FAIL`.
//!
//! **Helpers** are `extern "C"` functions generic over the language ([`helpers`]): they take the
//! frame and the op's pc, run the interpreter's semantics for that op through the language's
//! hooks, and return a status (`STATUS_OK`, `STATUS_THROW` with the exception in
//! `frame.exception`, or [`STATUS_DEOPT`]: nothing was done, continue in the interpreter at the
//! op). Calls that are not direct (below) run callees through a nested dispatch loop; on
//! coroutine threads (a callee may yield) and when the native stack runs low they deopt instead,
//! and the interpreter makes the call in its own loop.
//!
//! **Not compiled** (exits to the interpreter): `TailCall`, `Varargs`, `Yield`, and extension
//! ops unless `Lang::jit_ext` lowers them to a helper call. Languages with integers
//! (`Lang::HAS_INT`) compile when their spec names the integer tag ([`JitSpec::int_tag`]).
//!
//! **Calls** to a closure whose prototype has native code ([`JitSpec::call`]) push the callee's
//! frame inline and call its code on a frame of the thread's slab ([`Slab`]); a callee that
//! returns what its caller wants pops its own frame (`EXIT_DONE`). A callee that exits any other
//! way stays innermost: its callers exit after it and the interpreter continues them in order.

pub mod aot;
mod analyze;
mod helpers;
mod hint;
mod layout;
mod trace;
mod translate;

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

pub use hint::{compile_now, supported};
use super::insn::{a_of, b_of};
use super::op::{flags, ArithOp, CmpOp, Op};
use super::thread::Thread;
use super::{Insn, Lang, Proto};
use crate::exec::native;
use crate::exec::tier::{
    exit_kind, exit_pc, note_deopt, CompileSlot, Starvation, EXIT_ENTRY_FAIL, EXIT_RESUME, FIRST_LOOP_HEAT, LOOP_HEAT,
    EXIT_RETURN, EXIT_THROW, FN_CALLS_PER_OP, FS_CODE, FS_COLD, FS_COMPILING, FS_DEAD,
    FS_PENDING, MAX_COMPILES, MAX_ENTRY_FAILS, STARVED_BACKOFF,
};
use crate::exec::{JitFrame, SAFEPOINT_BUDGET};
use crate::value::{PackLayoutInfo, PackSpec, Packed, VALUE_LAYOUT};

/// A helper status: nothing was done; continue in the interpreter at the op's pc.
pub const STATUS_DEOPT: u32 = 2;
/// A helper status: a native the op called yielded; the thread suspends (the first yielded value
/// in `frame.exception`, the rest in `Thread::out`).
pub const STATUS_SUSPEND: u32 = 3;

/// An exit kind of the shared JIT: the frame returned in native code (results placed, frame
/// popped) to a caller that wants exactly the values it returned.
pub(super) const EXIT_DONE: u64 = 4;
const _: () = assert!(EXIT_DONE != EXIT_RESUME && EXIT_DONE != EXIT_THROW && EXIT_DONE != EXIT_RETURN && EXIT_DONE != EXIT_ENTRY_FAIL);
/// An exit kind of the shared JIT: a native called at `pc` yielded; the thread suspends with the
/// value in `frame.exception` (the frame's pc is past the call).
pub(super) const EXIT_SUSPEND: u64 = 5;
const _: () = assert!(EXIT_SUSPEND != EXIT_RESUME && EXIT_SUSPEND != EXIT_THROW && EXIT_SUSPEND != EXIT_RETURN && EXIT_SUSPEND != EXIT_ENTRY_FAIL);

/// Frames of the per-thread slab native code calls native code on ([`Slab`]).
const SLAB_FRAMES: usize = 128;

/// Truthiness of the values of one tag ([`JitSpec::truth`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Truth {
    True,
    False,
    /// The `bool` payload.
    Bool,
    /// A number: true unless it is zero (NaN is true).
    Nonzero,
    /// A number: true unless it is zero or NaN.
    NonzeroNotNan,
    /// Ask `Lang::truthy` (and `Lang::truthy_slow`) through a helper.
    Slow,
}

/// Handles native code may count inline ([`JitSpec::rc`]): the strong count of the object a
/// handle payload points to is the `u64` (`wide`) or `u32` at `offset`; a `sticky` count stays
/// at its maximum. The last reference is always released by a helper (`Drop` runs in Rust).
#[derive(Clone, Copy, Debug)]
pub struct RcSpec {
    /// Tags (bit `t`) whose payload is such a handle.
    pub tags: u64,
    pub offset: i32,
    pub wide: bool,
    pub sticky: bool,
}

/// What the shared JIT needs to know about a language's values (`Lang::JIT`). Values follow the
/// layout contract of `value` (`VALUE_LAYOUT`): the tag byte, a number's `f64` and a handle's
/// pointer at the payload offset, a `bool` at `bool_offset`. Every tag is below 64.
#[derive(Clone, Copy, Debug)]
pub struct JitSpec {
    /// The tag of numbers: `Lang::num` is `Some` exactly for it, and `Lang::from_num` makes it.
    pub num_tag: u8,
    /// The tag of `Default::default()`, which `LoadNil` writes and `Lang::is_nil` tests.
    pub nil_tag: u8,
    /// Tags (bit `t`) whose values have no drop glue and copy as bits (`Lang::trivial`).
    pub trivial: u64,
    /// Truthiness by tag; tags past the end are [`Truth::Slow`].
    pub truth: &'static [Truth],
    /// Operators `Lang::arith_num` computes as plain IEEE arithmetic (always `Some`): inlined.
    /// The others call `Lang::arith_num` through a helper.
    pub ieee: &'static [ArithOp],
    /// Inline reference counting, if the language's handles allow it.
    pub rc: Option<RcSpec>,
    /// Cells native code reads inline, if their layout allows it.
    pub cell: Option<CellSpec>,
    /// Function values native code calls directly, if their layout allows it.
    pub call: Option<CallSpec>,
    /// The tag of integers (only with `Lang::HAS_INT`; `None` leaves such languages
    /// interpreted): `Lang::int` is `Some` exactly for it, with the `i64` at the payload offset;
    /// `Lang::from_int` makes it; `Lang::arith_int` of `Add`, `Sub` and `Mul` is the integer result
    /// whenever it does not overflow; `Truth::Nonzero` for the tag tests the integer.
    pub int_tag: Option<u8>,
    /// Numbers with integral values live as integers in native code where that pays (a language
    /// without an integer tag, `int_tag` `None`): integer constants, the results of
    /// [`ExtJit::Int32`] and of `Add`, `Sub`, `Mul` and `Neg` on them, and registers that held
    /// such numbers when the code was compiled. Such a register holds an exact integer of
    /// magnitude at most 2^53 (never negative zero) and is written back as a number; arithmetic
    /// leaving that range resumes the interpreter, and its pc computes in numbers afterwards.
    pub num_ints: bool,
    /// Integer division native code does inline (with [`JitSpec::int_tag`]).
    pub int_div: Option<IntDivSpec>,
    /// What `Lang::arith_num` of `Mod` computes, if native code can do it inline.
    pub float_mod: Option<FloatMod>,
    /// Float vectors held inline in the value, whose arithmetic native code does as SIMD.
    pub vector: Option<VecSpec>,
}

/// What `Lang::equals` (the `JumpIfEq` / `JumpIfNe` test) decides from two values' tags and
/// payload words alone ([`Lang::JIT_EQ`]); native code compares such pairs inline and leaves
/// every other pair to the helper. Bit `t` of a set stands for tag `t`.
#[derive(Clone, Copy, Debug)]
pub struct EqSpec {
    /// Two values of one such tag are equal exactly when their payloads are: as numbers for
    /// the number tag, the boolean byte for the boolean tag, the payload word otherwise.
    pub identity: u64,
    /// Two values of one such tag are always equal (the payload means nothing).
    pub unit: u64,
    /// A value of such a tag never equals a value of another tag.
    pub distinct: u64,
}

/// The integer a number is, if native code keeps it as one ([`JitSpec::num_ints`]).
pub(crate) fn num_int(x: f64) -> Option<i64> {
    const MAX: f64 = (1u64 << 53) as f64;
    (x.trunc() == x && x.abs() <= MAX && x.to_bits() != (-0.0f64).to_bits()).then_some(x as i64)
}

/// How a quotient of integers is rounded ([`IntDivSpec`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntRound {
    /// Toward zero: the remainder takes the dividend's sign (C, GDScript).
    Trunc,
    /// Toward negative infinity: the remainder takes the divisor's sign (Python).
    Floor,
}

/// Integer division ([`JitSpec::int_div`]): for integer operands and a nonzero divisor,
/// `Lang::arith_int` of `Mod` is the remainder and of `div` the quotient, both rounded per
/// `round`, whenever the quotient does not overflow. `MIN / -1` always leaves native code;
/// `MIN % -1` does under `checked_rem` and is 0 otherwise.
#[derive(Clone, Copy, Debug)]
pub struct IntDivSpec {
    /// The operator that divides integers to an integer (`Div` or `IDiv`).
    pub div: ArithOp,
    pub round: IntRound,
    /// `Lang::arith_int` does not compute `MIN % -1` (the language raises an overflow).
    pub checked_rem: bool,
}

impl IntDivSpec {
    /// Whether `op` (`Mod`, `ModK`, ...) is integer division or remainder under this spec.
    pub fn covers(&self, op: Op) -> bool {
        ArithOp::of(op).is_some_and(|a| a == ArithOp::Mod || a == self.div)
    }
}

/// The float remainder `Lang::arith_num` computes for `Mod` ([`JitSpec::float_mod`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatMod {
    /// C `fmod` (JavaScript `%`): the result takes the dividend's sign, a zero divisor, an
    /// infinite dividend or a NaN gives NaN, and an infinite divisor gives the dividend. Native
    /// code computes it inline for integral operands within 2^53 and calls the helper otherwise.
    Fmod,
    /// `a - floor(a / b) * b` in IEEE arithmetic (Luau `%`), with no special cases.
    Floored,
}

/// Inline float vectors ([`JitSpec::vector`]): a value with tag `tag` is four `f32` lanes over its
/// 16 bytes, the lanes in `lanes` (bit `k` for bytes `4k..4k+4`) holding its components and the
/// others the tag word (rewritten as `tag` followed by zero bytes). For the operators in `lanewise`,
/// `Lang::arith` of two such vectors is the vector of the component-wise `f32` results; for those
/// in `scaled`, a vector and a number (either order) give the vector of each component combined
/// with the number rounded to `f32`; `Neg` (when `neg`) negates each component. No metamethod
/// is consulted for these. The language's values are 16 bytes.
#[derive(Clone, Copy, Debug)]
pub struct VecSpec {
    pub tag: u8,
    pub lanes: u8,
    pub lanewise: &'static [ArithOp],
    pub scaled: &'static [ArithOp],
    pub neg: bool,
}

/// Function values whose compiled callees native code calls directly ([`JitSpec::call`]): values
/// with tag `tag` whose handle points to an object with a `Closure<L>` at `closure()` bytes
/// past the handle's pointer, if the byte at `kind.0()` past it equals `kind.1` (every value of
/// the tag without `kind`). `Lang::callee` returns that closure for exactly those values.
#[derive(Clone, Copy, Debug)]
pub struct CallSpec {
    pub tag: u8,
    pub kind: Option<(fn() -> i32, u8)>,
    pub closure: fn() -> i32,
}

/// Cells (`Lang::new_cell`) whose value native code reads in place ([`JitSpec::cell`]):
/// `Lang::cell_get` of a value with tag `tag` is a clone of the value at its handle payload plus
/// `offset()` (a function: it may have to measure a layout Rust does not fix).
#[derive(Clone, Copy, Debug)]
pub struct CellSpec {
    pub tag: u8,
    pub offset: fn() -> i32,
}

/// Tables native code indexes inline (`Lang::JIT_TABLE`): `GetIndex` / `SetIndex` with a key in
/// the array part and `Len`, each behind guards that fall back to the op's helper (the
/// interpreter's semantics) when one fails. Offsets are from a table value's handle pointer;
/// they are functions because a language may have to measure a layout Rust does not fix.
#[derive(Clone, Copy, Debug)]
pub struct TableSpec {
    /// The tag of table values (a handle payload).
    pub tag: u8,
    /// The `u16` borrow state of the handle's box (`heap::GcBox::BORROW_OFFSET`: 0 free,
    /// `heap::BORROW_MUT` borrowed mutably): inline reads need it below `BORROW_MUT`, inline
    /// writes need it free.
    pub borrow: Option<fn() -> i32>,
    /// Fields that must be zero for an inline write (a metatable, a frozen flag).
    pub write_ok: &'static [Zero],
    /// Fields that must be zero for an inline read that finds no element to give the empty
    /// value (no metatable, so no `__index`). A read that finds an element returns it whatever
    /// these hold.
    pub miss_ok: &'static [Zero],
    pub array: Option<ArraySpec>,
    pub len: Option<LenSpec>,
    pub field: Option<FieldSpec>,
}

/// `GetField` / `SetField` of a table through the site's inline cache ([`TableSpec::field`]).
/// The table's entries are a vector of `entry_size`-byte entries (its data pointer word at
/// `entries()`, its `usize` length at `count()`), each with a key value at `key` and a value at
/// `val`. The site's first cache cell (`Lang::Ic`, a `u32`) holds `k + 1` once entry `k` was
/// found to hold the constant key; native code takes entry `k` when its key is bit for bit the
/// constant (tag and handle word; constants with counted handles only). A miss runs the helper,
/// which refreshes the cell.
#[derive(Clone, Copy, Debug)]
pub struct FieldSpec {
    pub entries: fn() -> i32,
    pub count: fn() -> i32,
    pub entry_size: i32,
    pub key: i32,
    pub val: i32,
    /// Fields an inline write zeroes (caches of what the table holds, such as known-absent
    /// metamethods).
    pub write_clear: &'static [Zero],
}

/// Where a `Vec` keeps its data pointer and its length (offsets of words, measured: Rust does
/// not fix the layout), for [`FieldSpec`] offsets.
pub fn vec_layout() -> (i32, i32) {
    let mut v: Vec<u64> = Vec::with_capacity(7);
    v.extend([1, 2, 3]);
    let p = v.as_ptr() as usize;
    // SAFETY: a `Vec` is three words.
    let words: [usize; 3] = unsafe { std::mem::transmute_copy(&v) };
    let at = |x: usize| (words.iter().position(|&w| w == x).expect("vec layout") * std::mem::size_of::<usize>()) as i32;
    (at(p), at(3))
}

/// A field a guard requires to be zero ([`TableSpec`]).
#[derive(Clone, Copy, Debug)]
pub struct Zero {
    pub offset: fn() -> i32,
    pub width: Width,
}

/// The width of a [`Zero`] field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    U8,
    U32,
    U64,
}

/// The array part of a table ([`TableSpec::array`]): a `table::PackedVec` of NaN-boxed words at
/// `vec()`; element `k` holds key `base + k` (an integer, or a number with an integral value).
/// Inside its length every key reads and writes the element: an absent element is the hole
/// word (and writing the empty value writes it).
#[derive(Clone, Copy, Debug)]
pub struct ArraySpec {
    pub vec: fn() -> i32,
    pub base: i64,
    pub words: PackFns,
}

/// A NaN-boxed word encoding (`value::PackSpec`) as native code uses it: the layout it converts
/// inline (numbers, the hole, booleans and counted handles whose `by_tag` word is their own),
/// and leaf functions for the rest. Build it with [`PackFns::of`].
#[derive(Clone, Copy, Debug)]
pub struct PackFns {
    pub layout: PackLayoutInfo,
    /// The word of a clone of the value at the pointer.
    pub pack: unsafe extern "C-unwind" fn(*const u8) -> u64,
    /// Write a clone of the value a word holds to the (uninitialized) value at the pointer.
    pub unpack: unsafe extern "C-unwind" fn(u64, *mut u8),
    /// Release whatever a word owns.
    pub release: unsafe extern "C-unwind" fn(u64),
}

unsafe extern "C-unwind" fn pack_word<P: PackSpec>(v: *const u8) -> u64
where
    P::Value: Clone,
{
    let p = std::mem::ManuallyDrop::new(Packed::<P>::pack((*(v as *const P::Value)).clone()));
    p.bits()
}

unsafe extern "C-unwind" fn unpack_word<P: PackSpec>(bits: u64, out: *mut u8) {
    let p = std::mem::ManuallyDrop::new(Packed::<P>::from_bits(bits));
    std::ptr::write(out as *mut P::Value, p.unpack());
}

unsafe extern "C-unwind" fn release_word<P: PackSpec>(bits: u64) {
    drop(Packed::<P>::from_bits(bits));
}

impl PackFns {
    /// The functions of encoding `P`, whose values are the language's values.
    pub const fn of<P: PackSpec>() -> PackFns
    where
        P::Value: Clone,
    {
        PackFns {
            layout: P::LAYOUT,
            pack: pack_word::<P>,
            unpack: unpack_word::<P>,
            release: release_word::<P>,
        }
    }
}


/// Element access whose fast path a language emits as IR itself (`Lang::JIT_ELEM`), for
/// element storage the generic [`ArraySpec`] does not describe. `GetIndex` / `SetIndex` whose
/// key is a number call the emitters; every guard they emit branches to `miss` (the op's helper
/// runs the interpreter's semantics), and nothing is written before the last guard.
#[derive(Clone, Copy)]
pub struct ElemSpec {
    /// `get(fb, obj, index, miss)`: `obj` the address of the indexed value (any tag), `index` an
    /// `F64`; returns the element's word in the encoding `words` (borrowed: nothing retained).
    pub get: ElemGetFn,
    /// `set_num(fb, obj, index, n, miss)`: overwrite the element with the number `n` (`F64`).
    pub set_num: Option<ElemSetFn>,
    /// `get` for code that runs in this process only: it may embed addresses of the running
    /// process's memory (for example a table of element views). Used instead of `get` unless
    /// the code is compiled ahead of time.
    pub get_native: Option<ElemGetFn>,
    /// `set_num` for code that runs in this process only (see `get_native`).
    pub set_num_native: Option<ElemSetFn>,
    pub words: PackFns,
}

/// An emitter of [`ElemSpec::get`].
pub type ElemGetFn = for<'f> fn(&mut lumen_codegen::FunctionBuilder<'f>, lumen_codegen::Value, lumen_codegen::Value, lumen_codegen::Block) -> lumen_codegen::Value;

/// An emitter of [`ElemSpec::set_num`].
pub type ElemSetFn = for<'f> fn(
    &mut lumen_codegen::FunctionBuilder<'f>,
    lumen_codegen::Value,
    lumen_codegen::Value,
    lumen_codegen::Value,
    lumen_codegen::Block,
);

impl ElemSpec {
    /// The read emitter for code compiled ahead of time (`aot`) or for this process.
    pub fn get_fn(&self, aot: bool) -> ElemGetFn {
        match self.get_native {
            Some(native) if !aot => native,
            _ => self.get,
        }
    }

    /// The store emitter for code compiled ahead of time (`aot`) or for this process.
    pub fn set_num_fn(&self, aot: bool) -> Option<ElemSetFn> {
        match self.set_num_native {
            Some(native) if !aot => Some(native),
            _ => self.set_num,
        }
    }
}

/// Field access (`GetField` / `SetField`) a language emits as IR from the site's inline cache
/// (`Lang::JIT_FIELD`), for objects the generic [`TableSpec`] does not describe.
#[derive(Clone, Copy)]
pub struct IcFieldSpec<I: 'static> {
    /// `get(fb, cells, obj, miss)`: `cells` the site's cache cells (see [`FieldSet`]), `obj` the
    /// address of the receiver value (any tag). `Some` word (encoding `words`, borrowed: nothing
    /// retained) of the field the cells resolve at compile time, every guard branching to `miss`
    /// and nothing written before the last; `None`, emitting nothing, when they resolve nothing
    /// to inline.
    pub get: for<'f> fn(
        &mut lumen_codegen::FunctionBuilder<'f>,
        *const std::cell::Cell<I>,
        lumen_codegen::Value,
        lumen_codegen::Block,
    ) -> Option<lumen_codegen::Value>,
    pub words: PackFns,
    /// Fields read as a number computed from the receiver (JS `length`), see [`FieldNum`].
    pub num: Option<FieldNum>,
    /// `SetField` stores, see [`FieldSet`].
    pub set: Option<FieldSet<I>>,
}

/// Memory holding a value that a language finds from a site's inline cache and native code
/// reads or overwrites in place (`Lang::JIT_SLOT_FIELD` for `GetField` / `SetField`,
/// `Lang::JIT_SLOT_GLOBAL` for `GetGlobal`). Emitters get `cells` (the site's
/// [`IC_WAYS`](crate::bytecode::IC_WAYS) cells), `name` (the address of the key constant) and
/// `obj` (a field op's receiver value address, any tag; a global op's: the running closure's
/// upvalue array); every guard branches to `miss` (the op's helper runs). They return the
/// address of the value, or `None`, emitting nothing, when the cells resolve nothing to inline.
#[derive(Clone, Copy)]
pub struct SlotSpec<I: 'static> {
    pub layout: SlotLayout,
    /// The alias class of the memory the emitters address (`AliasClass::HEAP` when they use
    /// no finer classes): a word store to it then leaves what they read of the object's
    /// structure known.
    pub class: lumen_codegen::ir::AliasClass,
    /// The value a read copies (borrowed).
    pub get: Option<SlotFn<I>>,
    /// The existing value a store overwrites. A [`SlotLayout::Value`] store takes the helper
    /// when the release of the old value would drop it (its last reference); a
    /// [`SlotLayout::Word`] store releases it through the encoding's `release`. An emitter may
    /// write only what stays correct when the helper then runs the op (a version tag reset).
    pub set: Option<SlotFn<I>>,
}

/// How the memory a [`SlotSpec`] emitter finds holds its value.
#[derive(Clone, Copy)]
pub enum SlotLayout {
    /// One word of this NaN-boxed encoding (8 bytes).
    Word(PackFns),
    /// A `Lang::Value` (16 bytes: the tag byte, the payload at 8).
    Value,
}

/// An emitter of [`SlotSpec`]: `(fb, cells, name, obj, miss) -> address`.
pub type SlotFn<I> = for<'f> fn(
    &mut lumen_codegen::FunctionBuilder<'f>,
    *const std::cell::Cell<I>,
    *const u8,
    lumen_codegen::Value,
    lumen_codegen::Block,
) -> Option<lumen_codegen::Value>;

/// `SetField` stores a language emits from the site's cache cells (`cells`: the site's
/// [`IC_WAYS`](crate::bytecode::IC_WAYS) consecutive cells), into `obj` (the address of the
/// receiver value, any tag). Every guard branches to `miss`, nothing is written before the last,
/// and an emitter that finds nothing in the cells it can store through emits nothing and returns
/// `None` or `false`. Between a store through `plain_ref` and `create` a store of any value over
/// an existing field goes through `Lang::JIT_SLOT_FIELD`'s `set` (a [`SlotSpec`]).
#[derive(Clone, Copy)]
pub struct FieldSet<I: 'static> {
    /// `plain_ref(fb, cells, obj, miss)`: where an existing field whose value needs no release
    /// is held, for `plain_put`; emits reads only. While nothing but `plain_put` writes, the
    /// address stays good and is the field of no other key constant and no element.
    pub plain_ref: for<'f> fn(
        &mut lumen_codegen::FunctionBuilder<'f>,
        *const std::cell::Cell<I>,
        lumen_codegen::Value,
        lumen_codegen::Block,
    ) -> Option<lumen_codegen::Value>,
    /// `plain_put(fb, at, word)`: overwrite the field `plain_ref` found with `word` (encoding
    /// [`IcFieldSpec::words`]), a value that needs no release either.
    pub plain_put: for<'f> fn(&mut lumen_codegen::FunctionBuilder<'f>, lumen_codegen::Value, lumen_codegen::Value),
    /// `create(fb, cells, obj, word, miss)`: add the field as the cells' creation states
    /// record, holding `word` (encoding [`IcFieldSpec::words`]; its reference moves in).
    pub create: for<'f> fn(
        &mut lumen_codegen::FunctionBuilder<'f>,
        *const std::cell::Cell<I>,
        lumen_codegen::Value,
        lumen_codegen::Value,
        lumen_codegen::Block,
    ) -> bool,
}

/// A `GetField` key whose value the language computes as a number from the receiver's layout
/// (an array's or a string's `length`).
#[derive(Clone, Copy)]
pub struct FieldNum {
    /// `key(proto, k)`: whether constant `k` of the prototype (`*const Proto<L>`) is such a key.
    pub key: fn(*const u8, usize) -> bool,
    /// `get(fb, obj, miss)`: the `F64` value for the receiver at address `obj` (any tag), every
    /// guard branching to `miss`.
    pub get: for<'f> fn(&mut lumen_codegen::FunctionBuilder<'f>, lumen_codegen::Value, lumen_codegen::Block) -> lumen_codegen::Value,
}

/// One way of the cache of a direct call site in native code (a site has [`CALL_WAYS`]): a
/// callee value it resolved (its handle word, pinned by a clone so the word cannot come to
/// name another object), that callee's closure and what the language keeps per site
/// ([`Lang::jit_bind`]). A call whose callee has a cached word skips the resolve; any other
/// value binds a way (`h_bind`).
#[repr(C)]
pub struct CallCell<L: Lang> {
    /// The cached callee's handle word (0: nothing bound).
    pub(super) key: u64,
    pub(super) closure: *const super::Closure<L>,
    /// `*Lang::jit_call_epoch()` when the cell was bound.
    pub(super) epoch: u32,
    /// In a site's first way: binds of the site so far; past [`CALL_REBINDS`] a way only moves
    /// on to another closure of its prototype (a megamorphic site resolves the other callees
    /// each call). In the second: the way to look at first for such a move.
    pub(super) rebinds: u32,
    pub(super) words: [u64; CALL_WORDS],
    pub(super) pin: L::Value,
}

/// Words a language keeps per bound call site ([`Lang::jit_bind`]).
pub const CALL_WORDS: usize = 4;
/// Rebinds after which a call site stops caching its callee.
pub(super) const CALL_REBINDS: u32 = 16;

/// Ways of a call site's cache.
pub(super) const CALL_WAYS: usize = 4;

impl<L: Lang> CallCell<L> {
    /// The unbound ways of one site.
    pub(super) fn site() -> Box<[Self; CALL_WAYS]> {
        Box::new(std::array::from_fn(|_| CallCell {
            key: 0,
            closure: std::ptr::null(),
            epoch: 0,
            rebinds: 0,
            words: [0; CALL_WORDS],
            pin: Default::default(),
        }))
    }
}

/// The fast forms of a language's frame hooks for direct calls from native code
/// (`Lang::JIT_FRAME`): leaf functions that do the common case and decline the rest.
#[derive(Clone, Copy, Debug)]
pub struct FrameLeaves {
    /// `enter(lang, words, regs, nargs) -> u32` for the frame native code just pushed at a
    /// bound call site (`words`: the site's [`Lang::jit_bind`] words, `regs`: the frame's
    /// register 0, the function value in the register below it, `nargs` arguments passed).
    /// 0: it did all of `Lang::frame_enter`, and gave the parameters the call did not pass
    /// the empty value. Nonzero: it changed nothing and the generic entry runs. It must not
    /// run code, throw or move the register stack.
    pub enter: unsafe extern "C-unwind" fn(*mut u8, *const u64, *mut u8, u32) -> u32,
    /// `leave(lang, regs, ret) -> u32` for the innermost frame about to return in native code
    /// (`regs`: its register 0; `ret`: the register holding its first result, which the leaf
    /// may rewrite, or null when there is none or it is an unboxed number or boolean). 0: it
    /// did all of `Lang::frame_leave`. Nonzero: it changed nothing and the interpreter
    /// finishes the return.
    pub leave: unsafe extern "C-unwind" fn(*mut u8, *mut u8, *mut u8) -> u32,
    /// `(word, mask)`: a callee may run in place of its call (`Lang::CALL_FEEDBACK`) only at a
    /// site whose bound word `word` has a bit of `mask` set. `None`: never.
    pub inline: Option<(usize, u64)>,
}

/// What a callee's register holds at entry (`Lang::jit_entry_reg`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryReg {
    /// The call's argument of this index.
    Arg(usize),
    /// The value in the register below the function (`Lang::CALL_RECEIVER`).
    Receiver,
    /// That value when it has this tag; a call with another receiver is made for real.
    ReceiverTagged(u8),
    /// The language's nil (`JitSpec::nil_tag`).
    Nil,
    /// Anything else: a callee reading it is not run in place.
    Unknown,
}

/// `Len` of a table whose `ok` fields are zero ([`TableSpec::len`]): `len(handle)` (it runs
/// with the borrow guard passed), or a negative value to take the helper.
#[derive(Clone, Copy, Debug)]
pub struct LenSpec {
    pub ok: &'static [Zero],
    pub len: unsafe extern "C-unwind" fn(*const u8) -> i64,
}

impl JitSpec {
    fn truth_of(&self, tag: u8) -> Truth {
        self.truth.get(tag as usize).copied().unwrap_or(Truth::Slow)
    }

    fn is_ieee(&self, op: ArithOp) -> bool {
        self.ieee.contains(&op)
    }

    /// Whether integer operands of arithmetic `op` give an integer native code computes inline
    /// (overflow and a zero divisor deopt).
    pub(crate) fn int_op(&self, op: Op) -> bool {
        self.int_tag.is_some()
            && (matches!(op, Op::Add | Op::Sub | Op::Mul | Op::AddK | Op::SubK | Op::MulK)
                || self.int_div.is_some_and(|d| d.covers(op)))
    }
}

/// Whether and when prototypes compile (`Lang::jit_mode`). `LUMEN_VM_JIT` selects it for
/// languages that keep the default: `0` / `off`, `eager` (compile at the first entry or
/// backedge), `leaf-loops`, `traces`, `background` (compile on the background thread), anything else `On`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitMode {
    Off,
    /// Compile hot prototypes (call and backedge counters), synchronously.
    On,
    /// Compile every prototype at its first entry or loop backedge.
    Eager,
    /// As `On`, compiling on the background thread.
    Background,
    /// Compile only after a hot backedge in a leaf prototype. Useful when each
    /// compilation instantiates a separate WebAssembly module on the main thread.
    /// Explicit requests for native code still take precedence.
    LeafLoops,
    /// Compile regions around hot backedges and frequently called computational
    /// methods, including fixed-arity calls. A trace has only a header entry.
    /// Unsupported operations and edges out of the region resume in the interpreter.
    Traces,
}

/// [`JitMode::set_process_default`]'s choice: 0 none, else 1 + the mode's index.
static PROCESS_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// [`JitMode::process_eager`]'s answer: 0 unknown, 1 no, 2 yes.
static EAGER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// See [`set_patience`].
static PATIENCE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

/// Let code get `times` as hot as usual before it is compiled. A web page runs a lot of code for a
/// short time, which rarely returns what its compilation took.
pub fn set_patience(times: u32) {
    PATIENCE.store(times.max(1), Ordering::Relaxed);
    // The first look at compiling a function comes far later than this.
    FEEDBACK_FROM.store(if times > 1 { crate::exec::tier::CALL_MASK + 1 } else { 0 }, Ordering::Relaxed);
}

/// The calls or loop turns after which the interpreter records what the compiler wants to know.
static FEEDBACK_FROM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[inline(always)]
pub(super) fn feedback_from() -> u32 {
    FEEDBACK_FROM.load(Ordering::Relaxed)
}

fn patience() -> u32 {
    PATIENCE.load(Ordering::Relaxed)
}

impl JitMode {
    /// What [`JitMode::from_env`] returns from now on, in place of `LUMEN_VM_JIT`; `None` goes
    /// back to the variable. For embedders without a process environment (wasm32) and
    /// benchmarks that compare the tiers.
    pub fn set_process_default(mode: Option<JitMode>) {
        let v = match mode {
            None => 0,
            Some(JitMode::Off) => 1,
            Some(JitMode::On) => 2,
            Some(JitMode::Eager) => 3,
            Some(JitMode::Background) => 4,
            Some(JitMode::LeafLoops) => 5,
            Some(JitMode::Traces) => 6,
        };
        PROCESS_MODE.store(v, Ordering::Relaxed);
        EAGER.store(0, Ordering::Relaxed);
    }

    /// Whether [`from_env`](Self::from_env) is `Eager`, without a call once that is known.
    #[inline(always)]
    pub fn process_eager() -> bool {
        match EAGER.load(Ordering::Relaxed) {
            0 => Self::find_eager(),
            known => known == 2,
        }
    }

    #[cold]
    #[inline(never)]
    fn find_eager() -> bool {
        let eager = Self::from_env() == JitMode::Eager;
        EAGER.store(1 + eager as u8, Ordering::Relaxed);
        eager
    }

    /// The mode `LUMEN_VM_JIT` asks for (read once), unless an embedder chose one with
    /// [`JitMode::set_process_default`].
    pub fn from_env() -> JitMode {
        match PROCESS_MODE.load(Ordering::Relaxed) {
            1 => return JitMode::Off,
            2 => return JitMode::On,
            3 => return JitMode::Eager,
            4 => return JitMode::Background,
            5 => return JitMode::LeafLoops,
            6 => return JitMode::Traces,
            _ => {}
        }
        static MODE: OnceLock<JitMode> = OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("LUMEN_VM_JIT").as_deref() {
            Ok("0" | "off") => JitMode::Off,
            Ok("eager") => JitMode::Eager,
            Ok("background") => JitMode::Background,
            Ok("leaf-loops") => JitMode::LeafLoops,
            Ok("traces") => JitMode::Traces,
            _ => JitMode::On,
        })
    }
}

/// A checked address in a tagged slot. The optional header describes an
/// inline allocation with a non-null type pointer and flags that must be clear.
#[derive(Clone, Copy, Debug)]
pub struct MemoryBase {
    pub reg: u8,
    pub tag: u8,
    /// The tag of 64-bit integers that are addresses just as well.
    pub integer: Option<u8>,
    pub offset: i32,
    pub header: Option<(i32, i32, u32)>,
}

/// A value at a fixed address ([`Lang::jit_slot`]).
#[derive(Clone, Copy, Debug)]
pub struct FixedSlot {
    pub addr: usize,
    /// Stored to rather than loaded.
    pub store: bool,
    /// The one tag the value has while the instruction is a plain copy, for a trivial value.
    pub tag: Option<u8>,
    /// A tag (of a counted value) that stands for the variable having moved elsewhere.
    pub moved: u8,
}

/// How a trivial value is stored in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemWidth {
    /// A 32-bit integer payload, narrowed in memory.
    I8,
    U8,
    I16,
    U16,
    /// Four bytes, an integer or a float.
    Word,
    /// Eight bytes.
    Wide,
    /// A pointer in the low part of eight bytes.
    Pointer,
    /// An unsigned four-byte count with a 64-bit payload (loads only).
    Length,
}

/// The layout of one-dimensional arrays, as offsets from the handle's target.
#[derive(Clone, Copy, Debug)]
pub struct ArrayLayout {
    /// The unsigned 32-bit length.
    pub len: i32,
    /// The elements, or a pointer to them when the flag is set.
    pub data: i32,
    pub outside: (i32, u32),
    /// The type pointer, and in what it points at the 16-bit element size.
    pub size: (i32, i32),
}

/// What an element instruction does with the element it addresses.
#[derive(Clone, Copy, Debug)]
pub enum ElementOp {
    /// Its address; the element size comes from the array's type.
    Address { dst: u8, tag: u8 },
    Load { dst: u8, tag: u8, width: MemWidth },
    /// A counted handle, see [`MemoryOp::LoadHandle`].
    LoadHandle { dst: u8, tag: u8, bias: i32 },
    Store { src: u8, tag: u8, width: MemWidth },
}

/// Memory operations without a write barrier. When a guard fails, the instruction's own leaf or
/// helper runs instead, before any register or memory changed.
#[derive(Clone, Copy, Debug)]
pub enum MemoryOp {
    /// `body`: where the header's flags are set, the object has only its header in place and
    /// behind that, aligned to 8, a pointer to the rest. The size of the header is the byte at
    /// `body.0` of the type, counted from `body.1`.
    Address { base: MemoryBase, dst: u8, tag: u8, body: Option<(i32, i32)> },
    Load { base: MemoryBase, dst: u8, tag: u8, width: MemWidth },
    /// A counted handle stored as its target's address plus `bias`, or zero for nil.
    LoadHandle { base: MemoryBase, dst: u8, tag: u8, bias: i32 },
    Store { base: MemoryBase, src: u8, tag: u8, width: MemWidth },
    Copy { dst: MemoryBase, src: Option<MemoryBase>, bytes: u8 },
    /// Whether the 32-bit word at `through.1` of what the pointer at `through.0` points at is
    /// `word`, as 1 or 0.
    Is { base: MemoryBase, through: (i32, i32), word: u32, dst: u8, tag: u8 },
    /// Element `R(index)`, an integer of tag `index.1`, of the array at `array`.
    Element { array: MemoryBase, index: (u8, u8), layout: ArrayLayout, op: ElementOp },
}

/// How wide an integer is and how it extends. A payload holds the narrow ones as 32 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntWidth {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    /// A host pointer, zero-extended.
    Pointer,
}

#[derive(Clone, Copy, Debug)]
pub struct IntOperand {
    pub tag: u8,
    /// See [`MemoryBase::integer`].
    pub integer: Option<u8>,
    pub width: IntWidth,
}

pub use super::math::F32Op;

/// A leaf operation on boxed scalars. Conversions and unary operations read B, the others
/// B and C, and all write only A. Comparisons produce i32 zero or one.
#[derive(Clone, Copy, Debug)]
pub enum ScalarOp {
    /// Round a signed or unsigned integer to the nearest single-precision value.
    I32ToF32 { unsigned: bool },
    /// Truncate with saturation at the integer bounds and convert NaN to zero.
    F32ToI32 { unsigned: bool },
    /// IEEE comparison of two single-precision values, optionally inverting the result (including
    /// on NaN).
    F32Compare { op: CmpOp, negate: bool },
    /// A comparison (`Eq` to `GeUn`) of integers of any width, as the wider one.
    IntCompare { op: I32Op, x: IntOperand, y: IntOperand },
    F32 { op: F32Op },
    /// An unsigned comparison of the addresses of two handles, each of a tag in `tags` or of
    /// `nil`, which counts as zero.
    HandleCompare { op: I32Op, tags: u64, nil: u8 },
    /// A wrapping operation (`Add` to `Mul`, `And`, `Or`, `Xor`) on integers of any width.
    Int { op: I32Op, x: IntOperand, y: IntOperand, to: IntOperand },
    /// An integer extended as `from` says and cut to `to`.
    IntConvert { from: IntOperand, to: IntOperand },
}

/// How native code runs an extension instruction (`Lang::jit_ext`).
#[derive(Clone, Copy, Debug)]
pub enum ExtJit {
    /// Exit to the interpreter at the instruction.
    Deopt,
    /// Call `Lang::ext` through a helper. Every register it writes is in `writes` (`(first,
    /// count)`), it never suspends, and it only continues at the next instruction or at
    /// `branch`.
    Call {
        writes: Option<(u8, u8)>,
        branch: Option<usize>,
    },
    /// `R(dst) = op(ToInt32(R(x)), ToInt32(R(y)))` (ECMAScript semantics: shift counts modulo
    /// 32, `UShr` an unsigned result) when both operands are numbers; otherwise the op runs
    /// like `Call { writes: Some((dst, 1)), branch: None }`. When either operand is a number the
    /// result is a number (or the op throws).
    Int32 { op: Int32Op, dst: u8, x: u8, y: u8 },
    /// `R(dst) = R(x) == R(y)` (`!=` when `negate`), a boolean: a value whose tag is in `alike`
    /// equals exactly the values whose tags are in it; two values of one tag in `identity` are
    /// equal when their payloads are (numbers as IEEE doubles, booleans as booleans, others as
    /// words). Anything else runs like `Call { writes: Some((dst, 1)), branch: None }`. The result
    /// is always a boolean (or the op throws).
    Equal { dst: u8, x: u8, y: u8, negate: bool, identity: u64, alike: u64 },
    /// No effect when the tag of `R(reg)` is in `tags`; otherwise runs like
    /// `Call { writes, branch: None }`.
    Pass { reg: u8, tags: u64, writes: Option<(u8, u8)> },
    /// `R(reg)` becomes the language's nil (`JitSpec::nil_tag`), releasing what it held (a
    /// discarded temporary): inline for trivial values and counted handles with a reference
    /// left; otherwise the op runs like `Call { writes: Some((reg, 1)), branch: None }`. It reads
    /// no register. After the inline clear `poll` (when given) says whether work the language
    /// deferred to its next safe point is waiting (nonzero): the op then runs as well.
    Clear { reg: u8, poll: Option<unsafe extern "C-unwind" fn() -> u32> },
    /// Try `leaf` first, a cheap fast path without the helper's set-up; when it returns
    /// nonzero the op runs like `Call { writes, branch: None }`. See [`ExtLeaf`].
    Leaf { writes: Option<(u8, u8)>, leaf: ExtLeaf },
    /// Try `Lang::ext_fast_state`, then the op runs like `Call { writes, branch: None }`. For an op
    /// of two words.
    State { writes: Option<(u8, u8)> },
    /// [`ExtJit::Leaf`] for an op that may branch: `leaf` returns 0 having done the op and
    /// continuing, 2 having done it and taking the branch; when it declines, the op runs like
    /// `Call { writes, branch: Some(branch) }`. The op does nothing and continues when a
    /// register of `idle` holds a number.
    LeafBranch { writes: Option<(u8, u8)>, leaf: ExtLeaf, branch: usize, idle: Option<(u8, u8)> },
    /// [`ExtJit::Leaf`] whose result the language can also read inline from its own caches
    /// (see [`ExtRead`]): the inline read first, then the leaf, then the helper.
    LeafRead { writes: Option<(u8, u8)>, leaf: ExtLeaf, read: ExtRead },
    /// `R(dst) = op(R(x), R(y))` on the language's integers (`JitSpec::int_tag`, 64-bit) when
    /// both operands are integers (a shift count outside `0..64` takes the helper); otherwise
    /// the op runs like `Call { writes: Some((dst, 1)), branch: None }`. When both operands are
    /// integers the result is an integer (or the op throws).
    Int64 { op: Int64Op, dst: u8, x: u8, y: u8 },
    /// `R(dst) = R(src)` (a copy, as `Op::Move`) unless the tag of `R(src)` is in `deny` (a hole
    /// the op rejects); then the op runs like `Call { writes: Some((dst, 1)), branch: None }`.
    Move { dst: u8, src: u8, deny: u64 },
    /// `R(dst) = R(src)` as a number, an integer converted, when it is one of them; otherwise
    /// the op runs like `Call { writes: Some((dst, 1)), branch: None }`. The result is always a
    /// number (or the op throws).
    ToNum { dst: u8, src: u8 },
    /// [`ExtJit::Call`] of an op that moves `R(reg)` into a place the language can also write
    /// inline (see [`ExtStore`]), leaving its nil in the register: the inline store first, then
    /// the helper.
    Store { reg: u8, store: ExtStore },
    /// `R(dst) = op(R(x), R(y))` on the language's 32-bit integers (`Lang::JIT_I32`) when both
    /// registers hold one; the result is one as well. Otherwise `leaf` first when given (see
    /// [`ExtLeaf`]), then the op runs like `Call { writes: Some((dst, 1)), branch: None }`.
    I32 { op: I32Op, dst: u8, x: u8, y: u8, leaf: Option<ExtLeaf> },
}

/// The operation of an [`ExtJit::I32`] on two 32-bit integers. Arithmetic wraps, shift counts
/// are taken modulo 32, and a compare gives 1 or 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum I32Op {
    Add,
    Sub,
    Mul,
    /// Signed quotient, truncated; a zero divisor or `MIN / -1` takes the slow path.
    Div,
    /// Signed remainder (the dividend's sign); a zero divisor or `MIN % -1` takes the slow path.
    Rem,
    /// Unsigned quotient; a zero divisor takes the slow path.
    DivUn,
    /// Unsigned remainder; a zero divisor takes the slow path.
    RemUn,
    And,
    Or,
    Xor,
    Shl,
    /// Arithmetic.
    Shr,
    /// Logical.
    ShrUn,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    LtUn,
    LeUn,
    GtUn,
    GeUn,
}

/// The operation of an [`ExtJit::Int64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Int64Op {
    And,
    Or,
    Xor,
    Shl,
    /// Arithmetic.
    Shr,
    /// `R(x)` cut to a width and extended again; `y` is `x`.
    Narrow(IntWidth),
}

/// The inline store of an [`ExtJit::Store`].
#[derive(Clone, Copy)]
pub struct ExtStore {
    /// `slot(fb, lang, proto, pc, miss)`: the address of the VM value the op overwrites, every
    /// guard branching to `miss` and nothing written; `None`, emitting nothing, when the op has
    /// nothing to inline. Native code releases the old value inline, taking the helper instead when
    /// that would drop it.
    pub slot: for<'f> fn(
        &mut lumen_codegen::FunctionBuilder<'f>,
        lumen_codegen::Value,
        *const u8,
        usize,
        lumen_codegen::Block,
    ) -> Option<lumen_codegen::Value>,
    /// How accesses through `slot`'s address are flagged.
    pub flags: lumen_codegen::ir::MemFlags,
    /// Tried when the inline store misses or there is none, before the helper (see
    /// [`ExtLeaf`]): the whole op, or nothing.
    pub leaf: Option<ExtLeaf>,
}

impl std::fmt::Debug for ExtStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtStore").finish_non_exhaustive()
    }
}

/// The inline read of an [`ExtJit::LeafRead`]: the op writes one value to `R(reg)` and the
/// language's nil (`JitSpec::nil_tag`) to the other registers of its `writes`.
#[derive(Clone, Copy)]
pub struct ExtRead {
    /// `get(fb, lang, proto, pc, miss)`: `lang` the `*mut L` value, `proto` the `*const
    /// Proto<L>`. `Some` word (encoding `words`, borrowed) of the value, every guard branching to
    /// `miss` and nothing written; `None`, emitting nothing, when the op has nothing to inline.
    pub get: for<'f> fn(
        &mut lumen_codegen::FunctionBuilder<'f>,
        lumen_codegen::Value,
        *const u8,
        usize,
        lumen_codegen::Block,
    ) -> Option<lumen_codegen::Value>,
    pub words: PackFns,
    /// `slot(fb, lang, proto, pc, miss)`, tried before `get`: the address of the value where it
    /// lives as a VM value (a binding, say), borrowed, under the same contract.
    pub slot: Option<
        for<'f> fn(
            &mut lumen_codegen::FunctionBuilder<'f>,
            lumen_codegen::Value,
            *const u8,
            usize,
            lumen_codegen::Block,
        ) -> Option<lumen_codegen::Value>,
    >,
    /// How loads through `slot`'s address are flagged (`MemFlags::new(AliasClass::HEAP)` when the
    /// language has nothing finer).
    pub slot_flags: lumen_codegen::ir::MemFlags,
    pub reg: u8,
}

impl std::fmt::Debug for ExtRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtRead").field("reg", &self.reg).finish_non_exhaustive()
    }
}

/// `leaf(lang, proto, pc, regs) -> u32`: the fast path of the extension op at `pc` of `proto`
/// (a `*mut L`, a `*const Proto<L>`, the frame's register 0 as `*mut L::Value`). It returns 0
/// when it did the op (writing only registers in the op's `writes`, reading only those
/// `Lang::jit_ext_reads` names), nonzero to decline having changed nothing. It must not
/// throw, collect, grow the stack or otherwise touch the thread's slots beyond its `writes`.
///
/// Native code calls the op's helper right after a leaf declines, for the same instruction and
/// with nothing in between, so a language may let a leaf decline after doing work its helper
/// then finishes (raising an error the leaf parked, say). A leaf may also run code that leaves
/// the thread alone (on threads of its own, without a collection that needs this thread's
/// slots): native code writes back every register the instruction uses before the call, the
/// visible ones included (`Lang::JIT_FRAME_VISIBLE`), and treats the call as writing any
/// memory.
pub type ExtLeaf = unsafe extern "C-unwind" fn(*mut u8, *const u8, u32, *mut u8) -> u32;

/// The operation of an [`ExtJit::Int32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Int32Op {
    And,
    Or,
    Xor,
    Shl,
    Shr,
    UShr,
}

/// The interpreter state a frame's helpers reach: the language and the thread.
pub struct Ctx<L: Lang> {
    pub(super) lang: *mut L,
    pub(super) th: *mut Thread<L>,
}

/// The shared JIT's part of a [`Frame`].
#[repr(C)]
pub struct Tail {
    /// Operands and result of `Lang::arith_num` calls.
    pub scratch: [f64; 2],
    /// The running closure's upvalues.
    pub upvals: *const u8,
    /// 0 when the exception of an `EXIT_THROW` came out of a bytecode callee (it passed this
    /// frame rather than being raised by its op).
    pub raised: u64,
}

/// The frame native code runs against.
pub type Frame<L> = JitFrame<<L as Lang>::Value, Ctx<L>, Proto<L>, Tail>;

fn blank_frame<L: Lang>() -> Frame<L> {
    JitFrame {
        exception: Default::default(),
        budget: SAFEPOINT_BUDGET,
        slots: std::ptr::null_mut(),
        exit_depth: 0,
        consts: std::ptr::null(),
        exit_hset: 0,
        stack: std::ptr::null_mut(),
        canon: 0,
        interp: std::ptr::null_mut(),
        resume: 0,
        chunk: std::ptr::null(),
        pad2: 0,
        tail: Tail {
            scratch: [0.0; 2],
            upvals: std::ptr::null(),
            raised: 1,
        },
    }
}

/// A thread's frames for native code called directly from native code: `top` is the next free
/// one (a direct call takes it and gives it back when the callee returns), `end` the end of
/// the buffer; both are null until a native run allocates it. A free frame's `exception` is
/// the empty value.
pub(super) struct Slab<L: Lang> {
    pub(super) top: *mut Frame<L>,
    pub(super) end: *mut Frame<L>,
    buf: Vec<Frame<L>>,
}

impl<L: Lang> Default for Slab<L> {
    fn default() -> Self {
        Slab {
            top: std::ptr::null_mut(),
            end: std::ptr::null_mut(),
            buf: Vec::new(),
        }
    }
}

impl<L: Lang> Slab<L> {
    #[inline(always)]
    fn ensure(&mut self) {
        if self.top.is_null() {
            self.alloc();
        }
    }

    #[cold]
    fn alloc(&mut self) {
        self.buf = (0..SLAB_FRAMES).map(|_| blank_frame::<L>()).collect();
        self.top = self.buf.as_mut_ptr();
        // SAFETY: one past the end of the buffer.
        self.end = unsafe { self.top.add(self.buf.len()) };
    }
}

/// Header offsets: equal for every language (the value is 16 bytes with 8-byte alignment).
mod off {
    use super::Tail;
    use crate::exec::JitFrame;
    use std::mem::offset_of;

    #[repr(C, align(8))]
    struct V16([u8; 16]);
    type F = JitFrame<V16, (), (), Tail>;

    pub(super) const EXCEPTION: i32 = offset_of!(F, exception) as i32;
    pub(super) const SLOTS: i32 = offset_of!(F, slots) as i32;
    pub(super) const CONSTS: i32 = offset_of!(F, consts) as i32;
    pub(super) const RESUME: i32 = offset_of!(F, resume) as i32;
    const TAIL: usize = offset_of!(F, tail);
    pub(super) const SCRATCH: i32 = (TAIL + offset_of!(Tail, scratch)) as i32;
    pub(super) const UPVALS: i32 = (TAIL + offset_of!(Tail, upvals)) as i32;
    pub(super) const RAISED: i32 = (TAIL + offset_of!(Tail, raised)) as i32;
    const _: () = assert!(EXCEPTION == 0);
}

const _: () = assert!(VALUE_LAYOUT.size == 16 && VALUE_LAYOUT.tag_offset == 0);

/// One compiled prototype.
pub(super) struct Native {
    _keep: Box<dyn std::any::Any>,
    entry: usize,
    /// An OSR-only region, with no function entry or direct-call target.
    trace: bool,
    /// Another independent trace of this prototype. The compile budget bounds
    /// the chain. Whole functions and AOT images never use this link.
    next_trace: std::cell::OnceCell<Rc<Native>>,
    /// Loop header pcs: entry `k` (`frame.resume`) is `osr[k - 1]`.
    osr: Vec<u32>,
    /// `(header, last backedge)` of the loops with an entry.
    loops: Vec<(u32, u32)>,
    /// Pcs of speculation guards (their resume exits count toward widening), sorted.
    guarded: Vec<u32>,
    /// `(exit pc, read pc)`: exits after typed reads, counted toward widening the read.
    read_guards: Vec<(u32, u32, u32)>,
    /// Pcs where the code leaves because a slow path did not produce what the code behind it
    /// was compiled for, sorted.
    fact_exits: Vec<u32>,
    /// Per entry: the unboxed registers live there and their kinds.
    entries: Vec<Vec<(u8, analyze::Kind)>>,
    /// The call-site caches the code reads (dropped with it).
    _cells: Box<dyn std::any::Any>,
}

impl Native {
    fn osr_entry(&self, pc: usize) -> u32 {
        if self.trace {
            let mut n = self;
            let mut index = 1;
            loop {
                if n.osr[0] as usize == pc {
                    return index;
                }
                let Some(next) = n.next_trace.get() else { return 0 };
                n = next;
                index += 1;
            }
        }
        self.osr
            .iter()
            .position(|&h| h as usize == pc)
            .map_or(0, |k| k as u32 + 1)
    }

    /// Whether `pc` is in a loop native code enters.
    fn osr_covers(&self, pc: usize) -> bool {
        self.loops.iter().any(|&(h, b)| (h as usize..=b as usize).contains(&pc))
    }
}

/// A compile in flight on the background thread.
struct Pending {
    slot: Arc<CompileSlot<Result<native::Payload, String>>>,
    rest: translate::Rest,
    generation: u32,
}

/// Per-prototype JIT state (`Proto::jit`).
#[derive(Default)]
pub struct ProtoJit {
    native: RefCell<Option<Rc<Native>>>,
    compiles: Cell<u32>,
    entry_fails: Cell<u32>,
    deopts: RefCell<Vec<(u32, u32)>>,
    /// Pcs whose speculation failed too often: they take the generic path.
    widen_pcs: RefCell<Vec<u32>>,
    /// Arithmetic pcs (and the reads feeding them) whose number guards failed on integers:
    /// they speculate on integers instead (languages with `JitSpec::int_tag`).
    int_pcs: RefCell<Vec<u32>>,
    /// Arithmetic pcs whose integers left the range native code keeps (`JitSpec::num_ints`):
    /// they compute in numbers.
    num_pcs: RefCell<Vec<u32>>,
    /// Registers whose entry values were not the integers the code assumed: numbers there.
    num_regs: Cell<[u64; 4]>,
    /// Registers that stay boxed (their entry guards failed).
    widen_regs: Cell<[u64; 4]>,
    /// Registers that held a denied tag when a loop was entered: their checked moves check.
    hole_regs: Cell<[u64; 4]>,
    /// Pcs that left native code `DEOPT_LIMIT` times without a speculation to widen there (a
    /// helper that deopts, an op native code does not run): their loops stay interpreted, so a
    /// loop does not pay a native entry and exit per iteration.
    exit_pcs: RefCell<Vec<u32>>,
    /// [`Native::fact_exits`] taken too often: the code behind them assumes nothing.
    loose_pcs: RefCell<Vec<u32>>,
    starved: Cell<Starvation>,
    pending: RefCell<Option<Pending>>,
    /// The entry native code calls directly (0: none; vararg prototypes are never called
    /// directly) and the constants it runs against.
    pub(super) dentry: Cell<usize>,
    pub(super) dconsts: Cell<usize>,
    /// Code replaced or retired. Native activations do not hold a reference to code they called
    /// directly, so it is kept until the prototype dies (at most `MAX_COMPILES` per prototype).
    old: RefCell<Vec<Rc<Native>>>,
    hint: hint::Hint,
    /// Cached across backedges. A policy rejection is not a permanent tier failure:
    /// a host can still request native code or change its compilation policy.
    leaf: std::cell::OnceCell<bool>,
    /// Static method eligibility, checked only after the call threshold.
    hot_method: std::cell::OnceCell<bool>,
    /// Last hot header with no path back to itself through supported operations.
    trace_miss: Cell<Option<u32>>,
    /// `Lang::KIND_FEEDBACK`: per code word, the kinds ([`FB_NUM`] / [`FB_OTHER`]) the
    /// instruction ending there produced in the interpreter.
    fb: Box<[Cell<u8>]>,
    /// `Lang::CALL_FEEDBACK`: per code word, the prototype the call instruction ending there
    /// entered in the interpreter (0: none yet, [`CALLEE_MANY`]: more than one), allocated at
    /// the first call; `callee_keep` holds a weak reference to each one recorded.
    callees: std::cell::OnceCell<Box<[Cell<usize>]>>,
    callee_keep: RefCell<Vec<(u32, std::rc::Weak<dyn std::any::Any>)>>,
    /// The math functions called ([`Lang::math_call`]), at the sites `callees` holds the payload
    /// of one value for.
    math: RefCell<Vec<MathSite>>,
    words: u32,
}

const CALLEE_MANY: usize = 1;

/// A call site that called one math function.
#[derive(Clone)]
pub(super) struct MathSite {
    last: u32,
    pub(super) call: super::MathCall,
    /// Tag and payload word of the called value, and of the argument `call.at` names.
    pub(super) words: [(u8, u64); 2],
    /// Those values, so that the words stay theirs.
    pub(super) pin: Rc<dyn std::any::Any>,
}

/// The tag and the payload word of a value.
fn words_of<V: crate::value::VmValue>(v: &V) -> (u8, u64) {
    let p = std::ptr::from_ref(v).cast::<u8>();
    // SAFETY: the layout contract of `VmValue`. The payload is read pointer-wide: on 32-bit hosts
    // the upper half of a handle's is padding.
    unsafe { (*p, *p.add(VALUE_LAYOUT.payload_offset).cast::<usize>() as u64) }
}

/// Feedback bits: the instruction produced a number / a value of another kind.
pub(super) const FB_NUM: u8 = 1;
pub(super) const FB_OTHER: u8 = 2;

impl ProtoJit {
    /// What a compile of the prototype starts from now, entered with registers `regs` (at loop
    /// header `header`, if any).
    fn hints<'a, V>(&self, regs: &'a [V], header: Option<usize>, call_epoch: usize) -> translate::Hints<'a, V> {
        translate::Hints {
            regs,
            header,
            widen_pcs: self.widen_pcs.borrow().clone(),
            int_pcs: self.int_pcs.borrow().clone(),
            num_pcs: self.num_pcs.borrow().clone(),
            num_regs: self.num_regs.get(),
            widen_regs: self.widen_regs.get(),
            hole_regs: self.hole_regs.get(),
            exit_pcs: self.exit_pcs.borrow().clone(),
            loose_pcs: self.loose_pcs.borrow().clone(),
            plain: Vec::new(),
            speculate: !self.hint.eager.get(),
            call_epoch,
            aot: false,
            slots: Vec::new(),
        }
    }

    /// The JIT state of a prototype of `words` code words.
    pub(super) fn new<L: Lang>(words: usize) -> ProtoJit {
        ProtoJit {
            fb: if L::KIND_FEEDBACK { vec![Cell::new(0); words].into() } else { Box::default() },
            words: words as u32,
            ..ProtoJit::default()
        }
    }

    /// The kind feedback of every code word (empty without [`Lang::KIND_FEEDBACK`]).
    #[inline(always)]
    pub(super) fn kinds(&self) -> &[Cell<u8>] {
        &self.fb
    }

    /// The kind feedback of the instruction whose last word is at `last`.
    #[inline(always)]
    pub(super) fn feedback(&self, last: usize) -> u8 {
        self.fb.get(last).map_or(0, Cell::get)
    }

    /// Record that the instruction whose last word is at `last` produced `v`.
    #[inline(always)]
    pub(super) fn note_kind<L: Lang>(&self, last: usize, v: &L::Value) {
        let (Some(spec), Some(c)) = (L::JIT, self.fb.get(last)) else { return };
        // SAFETY: every value starts with its tag byte (the layout contract).
        let tag = unsafe { *(v as *const L::Value as *const u8) };
        c.set(c.get() | if tag == spec.num_tag { FB_NUM } else { FB_OTHER });
    }

    /// Record that the call instruction whose last word is at `last` entered `callee`.
    #[inline(always)]
    pub(super) fn note_callee<L: Lang>(&self, last: usize, callee: &Rc<super::Proto<L>>) {
        let ptr = Rc::as_ptr(callee) as usize;
        if self.callees.get().and_then(|t| t.get(last)).is_some_and(|c| c.get() == ptr) {
            return;
        }
        self.note_callee_slow(last, ptr, Rc::downgrade(callee) as std::rc::Weak<dyn std::any::Any>);
    }

    #[cold]
    #[inline(never)]
    fn note_callee_slow(&self, last: usize, ptr: usize, weak: std::rc::Weak<dyn std::any::Any>) {
        let table = self.callees.get_or_init(|| vec![Cell::new(0); self.words as usize].into());
        let Some(c) = table.get(last) else { return };
        if c.get() == 0 {
            c.set(ptr);
            self.callee_keep.borrow_mut().push((last as u32, weak));
        } else {
            c.set(CALLEE_MANY);
        }
    }

    /// Record that the call instruction whose last word is at `last` called `f` with `args`, which
    /// is math function `call`.
    #[inline]
    pub(super) fn note_math<L: Lang>(&self, last: usize, call: &super::MathCall, f: &L::Value, args: &[L::Value]) {
        let at = if call.at == 0 { f } else { &args[call.at as usize - 1] };
        let word = words_of(at).1 as usize;
        if self.callees.get().and_then(|t| t.get(last)).is_some_and(|c| c.get() == word) {
            return;
        }
        self.note_math_slow::<L>(last, call, f, at, word);
    }

    #[cold]
    #[inline(never)]
    fn note_math_slow<L: Lang>(&self, last: usize, call: &super::MathCall, f: &L::Value, at: &L::Value, word: usize) {
        let table = self.callees.get_or_init(|| vec![Cell::new(0); self.words as usize].into());
        let Some(c) = table.get(last) else { return };
        if c.get() != 0 {
            c.set(CALLEE_MANY);
            return;
        }
        c.set(word);
        self.math.borrow_mut().push(MathSite {
            last: last as u32,
            call: *call,
            words: [words_of(f), words_of(at)],
            pin: Rc::new([f.clone(), at.clone()]),
        });
    }

    /// The math function every call so far of the instruction whose last word is at `last` ran.
    pub(super) fn math_at(&self, last: usize) -> Option<MathSite> {
        if self.callees.get()?.get(last)?.get() <= CALLEE_MANY {
            return None;
        }
        self.math.borrow().iter().find(|m| m.last as usize == last).cloned()
    }

    /// The one prototype the call instruction whose last word is at `last` entered.
    pub(super) fn callee_at<L: Lang>(&self, last: usize) -> Option<Rc<super::Proto<L>>> {
        let ptr = self.callees.get()?.get(last)?.get();
        if ptr <= CALLEE_MANY {
            return None;
        }
        let keep = self.callee_keep.borrow();
        let (_, weak) = keep.iter().find(|(l, _)| *l as usize == last)?;
        let rc = weak.upgrade()?.downcast::<super::Proto<L>>().ok()?;
        (Rc::as_ptr(&rc) as usize == ptr).then_some(rc)
    }

    /// Whether native code is installed.
    pub fn has_code(&self) -> bool {
        self.native.borrow().is_some()
    }

    /// Whether there is an OSR-only trace at this loop header.
    pub fn has_trace(&self, pc: usize) -> bool {
        self.native.borrow().as_ref().is_some_and(|n| n.trace && n.osr_entry(pc) != 0)
    }

    /// Compiles so far.
    pub fn compiles(&self) -> u32 {
        self.compiles.get()
    }
}

fn log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    LOG_SINK.get().is_some() || *ON.get_or_init(|| std::env::var_os("LUMEN_VM_JIT_LOG").is_some())
}

static LOG_SINK: OnceLock<fn(&str)> = OnceLock::new();

/// Send the JIT's log (what `LUMEN_VM_JIT_LOG` prints to stderr) to `f` instead, and turn it on
/// (first call wins). For embedders without a process environment or stderr (wasm32).
pub fn set_log_sink(f: fn(&str)) {
    let _ = LOG_SINK.set(f);
}

/// Log `msg` when the log is on.
pub(super) fn log_with(msg: impl FnOnce() -> String) {
    if log_enabled() {
        log(format_args!("{}", msg()));
    }
}

fn log(msg: std::fmt::Arguments<'_>) {
    match LOG_SINK.get() {
        Some(f) => f(&format!("[vm-jit] {msg}")),
        None => eprintln!("[vm-jit] {msg}"),
    }
}

#[inline(always)]
fn enabled<L: Lang>(lang: &L) -> bool {
    L::JIT.is_some_and(|s| !L::HAS_INT || s.int_tag.is_some()) && native::has_backend() && lang.jit_mode() != JitMode::Off
}

/// The frame entry counter of `p` fired (the frame is pushed, at pc 0): whether to run its
/// native code now, compiling it first when it is due.
#[cold]
#[inline(never)]
pub(super) fn on_entry<L: Lang>(lang: &mut L, th: &mut Thread<L>, p: &Proto<L>) -> bool {
    let st = p.tier.fstate.get();
    if st != FS_CODE {
        lang.hot_entry(p);
        if L::INLINE_CALLS && p.inlined.is_none() {
            // Every call looks again while its calls are counted.
            match inline_calls(lang, th, p) {
                Calls::Wait => {
                    p.tier.fstate.set(FS_PENDING);
                    return false;
                }
                Calls::Counted => p.tier.fstate.set(FS_COLD),
                Calls::Known => {}
            }
        }
    }
    let st = p.tier.fstate.get();
    if !enabled(lang) {
        return false;
    }
    match st {
        FS_CODE => return true,
        FS_DEAD => return false,
        FS_COMPILING => {
            poll(p);
            return p.tier.fstate.get() == FS_CODE;
        }
        _ => {}
    }
    let mode = lang.jit_mode();
    let calls = p.tier.calls.get();
    let hot = calls >= FN_CALLS_PER_OP.saturating_mul(p.code.len() as u32).saturating_mul(patience());
    let due = match mode {
        JitMode::Traces => calls >= METHOD_CALLS
            && (!p.tier.has_code.get() || p.inlined.is_some())
            && (th.frames.len() > 1 || p.code.len() > super::run::SHORT_ENTRY)
            && *p.jit.hot_method.get_or_init(|| method_candidate(p)),
        JitMode::LeafLoops => false,
        JitMode::Eager => true,
        _ => st == FS_PENDING || hot,
    };
    if due || p.jit.hint.eager.get() {
        compile(lang, th, p, None);
    }
    p.tier.fstate.get() == FS_CODE
}

/// What is known about the calls a prototype makes.
#[derive(PartialEq, Eq)]
enum Calls {
    /// They are being counted: it is too early to compile it.
    Wait,
    /// That ended now.
    Counted,
    Known,
}

/// The innermost frame entered the hot prototype `p`: later calls of its function run the version
/// with its warm callees in place, if there is one.
fn inline_calls<L: Lang>(lang: &mut L, th: &mut Thread<L>, p: &Proto<L>) -> Calls {
    let eager = lang.jit_mode() == JitMode::Eager || p.jit.hint.eager.get();
    if !eager && p.wait_for_calls() {
        return Calls::Wait;
    }
    let calls = if p.tried_inlining() || p.tier.fstate.get() != FS_PENDING { Calls::Known } else { Calls::Counted };
    let Some(f) = th.frames.last() else { return calls };
    // SAFETY: the closure lives while its frame does.
    let c = unsafe { &*f.closure };
    let Some(proto) = c.proto.better(lang) else { return calls };
    if log_enabled() && proto.tier.calls.get() == c.proto.tier.calls.get() {
        log(format_args!("{}: {} words with its callees in place, {} before", proto.name, proto.code.len(), c.proto.code.len()));
    }
    let better = super::Closure { proto, upvals: c.upvals.clone() };
    lang.set_better(&th.stack[f.func as usize].clone(), better);
    calls
}

/// A shorter spliced prototype runs in the interpreter for less than entering native code costs.
const SPLICED_WORDS: usize = 128;

/// Whether a spliced prototype compiles as a whole: its callees are part of it, so what is left
/// of its calls and helpers no longer outweighs the work between them. An exception handler's
/// code runs in the interpreter, so what it does is no obstacle.
fn spliced_candidate<L: Lang>(p: &Proto<L>) -> bool {
    if p.inlined.is_none() || p.vararg || p.bind {
        return false;
    }
    let mut seen = vec![false; p.code.len()];
    let mut work = vec![0];
    while let Some(pc) = work.pop() {
        if pc >= seen.len() || std::mem::replace(&mut seen[pc], true) {
            continue;
        }
        let i = insn_at(p, pc);
        if i.is_ext() && matches!(L::jit_ext(&i), ExtJit::Deopt) {
            return false;
        }
        work.extend(analyze::flow(p, pc, &i).0);
    }
    true
}

// Crossing a module boundary on every call is more expensive than entering
// once for many loop iterations. Require several independent call-counter
// periods. Long, computation-heavy methods can repay compilation earlier
// than the generic per-word call threshold would allow.
const METHOD_CALLS: u32 = 4_096;

/// Estimate useful inline work separately from expensive runtime crossings.
/// Cheap accessors stay interpreted. Loops use their own OSR policy, even
/// when their containing function is called frequently.
fn method_candidate<L: Lang>(p: &Proto<L>) -> bool {
    if log_enabled() {
        let mut targets = Vec::new();
        // Diagnostic hints only. Track constants across argument setup,
        // never across an arbitrary operation that could replace the callee.
        let mut constants = [None::<usize>; 256];
        for (pc, i) in p.insns() {
            match i.op() {
                Some(Op::LoadK) => constants[i.a()] = Some(i.du()),
                Some(Op::LoadKX) => constants[i.a()] = Some(i.aux as usize),
                Some(Op::Move | Op::LoadInt) => constants[i.a()] = None,
                Some(Op::Call) => {
                    let name = match constants[i.a()].and_then(|k| p.consts.get(k)).map(L::callee) {
                        Some(super::Callee::Closure(c)) => c.proto.name.as_ref(),
                        Some(super::Callee::Native) => "<native>",
                        Some(super::Callee::Other) => "<unresolved>",
                        None => "<dynamic>",
                    };
                    targets.push(format!("{pc}={name}"));
                    constants.fill(None);
                }
                _ => constants.fill(None),
            }
        }
        log(format_args!("{}: {} words, predicted call targets [{}]", p.name, p.code.len(), targets.join(", ")));
    }
    if p.inlined.is_some() {
        return p.code.len() >= SPLICED_WORDS && spliced_candidate(p);
    }
    if p.vararg || p.bind || p.code.len() > 512 {
        return false;
    }
    let mut work = 0;
    let mut helpers = 0;
    let mut memory = 0;
    let mut calls = 0;
    for (pc, i) in p.insns() {
        // Front ends can also encode a cycle with a conditional or long jump.
        if i.target(pc).is_some_and(|target| target <= pc) {
            return false;
        }
        match i.op() {
            Some(Op::Call) if i.b() != 0 && i.c() != 0 && L::jit_helper(Op::Call) => calls += 1,
            Some(op) if ArithOp::of(op).is_some() || CmpOp::of(op).is_some() || op == Op::Neg => work += 1,
            Some(Op::Nop | Op::Move | Op::LoadNil | Op::LoadBool | Op::LoadInt | Op::LoadK | Op::LoadKX
                | Op::GetUpval | Op::Not | Op::Jump | Op::JumpX | Op::JumpIf | Op::JumpIfNot | Op::Return) => {}
            Some(_) => return false,
            None if L::jit_memory(&i).is_some() => memory += 1,
            None => match L::jit_ext(&i) {
                ExtJit::I32 { .. } | ExtJit::Int32 { .. } | ExtJit::Int64 { .. }
                | ExtJit::Equal { .. } | ExtJit::ToNum { .. } => work += 1,
                ExtJit::Pass { .. } | ExtJit::Clear { .. } | ExtJit::Move { .. } => {}
                ExtJit::Leaf { .. } | ExtJit::State { .. } | ExtJit::LeafRead { .. } | ExtJit::Store { .. } => helpers += 1,
                ExtJit::Call { branch: None, .. } => helpers += 2,
                ExtJit::LeafBranch { .. } | ExtJit::Call { .. } | ExtJit::Deopt => return false,
            },
        }
    }
    // Entering an interpreted callee requires a nested dispatch loop. Only
    // expand the compilation budget when there is enough local computation
    // to pay for these transitions. Helper-heavy glue stays interpreted.
    let budget = if calls == 0 {
        if p.code.len() > 128 {
            return false;
        }
        5
    } else {
        16 + 3 * calls
    };
    // Even a leaf helper crosses the module boundary. A full runtime
    // helper also synchronizes the frame and is counted twice above.
    work + memory >= budget + 3 * helpers
}

/// The compiler emits the whole prototype, including code outside the hot
/// loop. Reject calls (including generic iterators), interpreter exits and
/// extensions that always need a VM helper. Inlined operations with a guarded
/// slow path are eligible. Use decoded instructions, not auxiliary words.
fn leaf<L: Lang>(p: &Proto<L>) -> bool {
    *p.jit.leaf.get_or_init(|| {
        p.insns().all(|(_, i)| leaf_op::<L>(&i))
    })
}

fn leaf_op<L: Lang>(i: &Insn) -> bool {
    match i.op() {
        Some(op) => !op.has(flags::CALL)
            && !matches!(op, Op::Varargs | Op::Yield | Op::MoveFrom | Op::MoveTo),
        None => !matches!(L::jit_ext(i), ExtJit::Call { .. } | ExtJit::Deopt),
    }
}

/// A backedge counter of `p` fired with the frame at loop header `pc`: the native entry to take
/// there (0: keep interpreting), compiling first when due.
#[cold]
#[inline(never)]
pub(super) fn on_backedge<L: Lang>(lang: &mut L, th: &mut Thread<L>, p: &Proto<L>, pc: usize) -> u32 {
    if !p.tier.has_code.get() {
        lang.hot_backedge(p, pc);
        if L::INLINE_CALLS && p.inlined.is_none() && inline_calls(lang, th, p) == Calls::Wait {
            return 0;
        }
    }
    if !enabled(lang) {
        return 0;
    }
    match p.tier.fstate.get() {
        FS_DEAD => return 0,
        FS_COMPILING => poll(p),
        FS_CODE => {}
        // A trace has loop code but leaves the function tier cold.
        FS_COLD if p.tier.has_code.get() && lang.jit_mode() == JitMode::Traces => {
            let entry = p.jit.native.borrow().as_ref().map_or(0, |n| n.osr_entry(pc));
            // An installed trace requests a lookup on *every* backedge. Only
            // promote another region on a normal hotness tick, and reserve
            // one compilation for guard widening or a whole-function upgrade.
            if entry != 0 || p.jit.compiles.get() + 1 >= MAX_COMPILES
                || !crate::exec::tier::TierCounters::tick_boundary(p.tier.ticks.get())
            {
                return entry;
            }
            compile(lang, th, p, Some(pc));
        }
        _ => compile(lang, th, p, Some(pc)),
    }
    match &*p.jit.native.borrow() {
        Some(n) => n.osr_entry(pc),
        None => 0,
    }
}

/// How a run of native code ended.
pub(super) enum Outcome<V> {
    /// Continue interpreting the innermost frame at its pc (a callee native code called
    /// directly may be innermost now).
    Resume,
    /// Return `n` values from slot `src` out of the frame.
    Return(usize, usize),
    /// The frame returned in native code: its frame is popped and its caller's `count` values are
    /// at slot `func`.
    Returned(usize, usize),
    /// Throw at instruction `pc` of the innermost frame; `raised` unless it came out of a
    /// bytecode callee.
    Throw(V, usize, bool),
    /// A native called from native code yielded: suspend the thread with this value.
    Suspend(V),
}

/// Run the innermost frame's native code from entry `entry` (0: pc 0, `k`: the `k`-th loop
/// header, with the frame's pc saved there).
#[inline(never)]
pub(super) fn run<L: Lang>(lang: &mut L, th: &mut Thread<L>, entry: u32) -> Outcome<L::Value> {
    // SAFETY: called with a frame on the stack.
    let f = unsafe { *th.frames.last().unwrap_unchecked() };
    let depth = th.frames.len();
    let p: &Proto<L> = f.proto();
    let Some(mut native) = p.jit.native.borrow().clone() else {
        return Outcome::Resume;
    };
    // Trace indices select a payload. Each payload has exactly one local
    // entry, with its own register guards, exits and widening metadata.
    let entry = if native.trace {
        if entry == 0 {
            return Outcome::Resume;
        }
        for _ in 1..entry {
            let Some(next) = native.next_trace.get() else { return Outcome::Resume };
            native = next.clone();
        }
        1
    } else {
        entry
    };
    th.jit.ensure();
    let base = f.base as usize;
    let mut ctx = Ctx {
        lang: lang as *mut L,
        th: th as *mut Thread<L>,
    };
    let mut jf: Frame<L> = blank_frame::<L>();
    // SAFETY: the closure lives while its frame does; `enter` sized the stack to the frame's
    // extent.
    unsafe {
        jf.tail.upvals = (*f.closure).upvals.as_ptr() as *const u8;
        jf.slots = (*ctx.th).stack.as_mut_ptr().add(base);
    }
    jf.consts = p.consts.as_ptr();
    jf.interp = &mut ctx;
    jf.resume = entry as u64;
    jf.chunk = p;
    // SAFETY: the code was generated for this signature and `native` keeps it alive; helpers
    // reach the language and thread only through `ctx` while it runs.
    let word = unsafe {
        let code = std::mem::transmute::<usize, native::Entry<Frame<L>>>(native.entry);
        code(&mut jf)
    };
    let pc = exit_pc(word);
    let kind = exit_kind(word);
    if kind == EXIT_DONE {
        return Outcome::Returned(f.func as usize, f.want as usize);
    }
    if kind == EXIT_SUSPEND {
        return Outcome::Suspend(std::mem::take(&mut jf.exception));
    }
    // A callee called directly from native code that did not return is innermost now: it
    // exited and the interpreter continues it (its callers continue after it returns).
    // SAFETY: native code returns with at least its own frame on the stack.
    let inner = unsafe { *th.frames.last().unwrap_unchecked() };
    let ip: &Proto<L> = inner.proto();
    let code = if th.frames.len() == depth {
        Some(native.clone())
    } else {
        ip.jit.native.borrow().clone()
    };
    match kind {
        EXIT_RESUME => {
            // SAFETY: as above.
            unsafe { th.frames.last_mut().unwrap_unchecked().pc = pc as u32 };
            let at = code.as_ref().and_then(|n| {
                if n.guarded.binary_search(&(pc as u32)).is_ok() {
                    return Some((pc, pc));
                }
                let k = n.read_guards.partition_point(|&(e, ..)| (e as usize) < pc);
                n.read_guards.get(k).filter(|&&(e, ..)| e as usize == pc).map(|&(_, r, u)| (r as usize, u as usize))
            });
            // A typed read that saw a non-number also widens its reader, whose guards would fail next.
            if let Some((at, reader)) = at {
                if note_deopt(&mut ip.jit.deopts.borrow_mut(), at) {
                    let base = inner.base as usize;
                    if log_enabled() {
                        let op = ip.insn(at).and_then(|i| i.op());
                        log(format_args!("{}: guard at pc {at} ({op:?}, read by pc {reader}) keeps failing", ip.name));
                    }
                    if at == reader && left_ints(ip, th, base, at) {
                        ip.jit.num_pcs.borrow_mut().push(at as u32);
                        retire(ip, "integer range");
                    } else if saw_ints(ip, th, base, at, reader) {
                        ip.jit.int_pcs.borrow_mut().extend(int_pcs_of(ip, at, reader));
                        retire(ip, "integer operands");
                    } else {
                        let mut widen = ip.jit.widen_pcs.borrow_mut();
                        widen.extend([at as u32, reader as u32]);
                        if let Some(n) = &code {
                            widen.extend(vector_readers(ip, th, inner.base as usize, &n.guarded));
                        }
                        drop(widen);
                        retire(ip, "deopts");
                    }
                }
            } else if let Some(n) = code.as_ref().filter(|n| n.fact_exits.binary_search(&(pc as u32)).is_ok()) {
                if ip.jit.compiles.get() < MAX_COMPILES && note_deopt(&mut ip.jit.deopts.borrow_mut(), pc) {
                    if log_enabled() {
                        log(format_args!("{}: the slow path before pc {pc} keeps surprising native code", ip.name));
                    }
                    // One recompile for all that were seen.
                    let seen = ip.jit.deopts.borrow().iter().map(|&(at, _)| at).filter(|at| n.fact_exits.binary_search(at).is_ok()).collect::<Vec<_>>();
                    ip.jit.loose_pcs.borrow_mut().extend(seen);
                    retire(ip, "surprises");
                }
            } else if code.as_ref().is_some_and(|n| n.osr_covers(pc)) && note_deopt(&mut ip.jit.deopts.borrow_mut(), pc) {
                if log_enabled() {
                    let op = ip.insn(pc).and_then(|i| i.op());
                    log(format_args!("{}: native code keeps leaving its loop at pc {pc} ({op:?})", ip.name));
                }
                ip.jit.exit_pcs.borrow_mut().push(pc as u32);
                retire(ip, "exits in a loop");
            }
            Outcome::Resume
        }
        EXIT_RETURN => {
            let w = ip.code[pc];
            let src = inner.base as usize + a_of(w);
            let b = b_of(w);
            let n = if b != 0 { b - 1 } else { th.top.saturating_sub(src) };
            Outcome::Return(src, n)
        }
        EXIT_THROW => {
            let e = std::mem::take(&mut jf.exception);
            // SAFETY: as above.
            unsafe { th.frames.last_mut().unwrap_unchecked().pc = pc as u32 };
            Outcome::Throw(e, pc, jf.tail.raised != 0)
        }
        _ => {
            debug_assert_eq!(kind, EXIT_ENTRY_FAIL);
            if let Some(n) = code {
                let e = if th.frames.len() == depth { entry as usize } else { 0 };
                entry_failed::<L>(th, ip, &n, e, inner.base as usize);
            }
            Outcome::Resume
        }
    }
}

/// Whether a number guard at `at` (feeding arithmetic `reader`) failed on integers that integer
/// speculation would take, and has not tried that yet: the read's result or the arithmetic's
/// register operands are integers or numbers, at least one an integer.
/// Speculating arithmetic guards (among `guarded`) with an operand that holds an inline vector
/// ([`JitSpec::vector`]) now. Vectors flow through a loop's registers, so every such guard would
/// fail next; widening them together keeps the prototype from running out of recompiles one
/// guard at a time.
fn vector_readers<L: Lang>(p: &Proto<L>, th: &Thread<L>, base: usize, guarded: &[u32]) -> Vec<u32> {
    let Some(vs) = L::JIT.and_then(|s| s.vector) else { return Vec::new() };
    let is_vec = |r: usize| {
        th.stack.get(base + r).is_some_and(|v| {
            // SAFETY: values keep their tag byte at VALUE_TAG_OFFSET (the layout contract).
            unsafe { *(v as *const L::Value as *const u8).add(crate::value::VALUE_TAG_OFFSET) == vs.tag }
        })
    };
    guarded
        .iter()
        .copied()
        .filter(|&pc| {
            let Some(i) = p.insn(pc as usize) else { return false };
            let Some(op) = i.op() else { return false };
            if ArithOp::of(op).is_none() && op != Op::Neg {
                return false;
            }
            is_vec(i.b()) || (!analyze::is_k(op) && op != Op::Neg && is_vec(i.c()))
        })
        .collect()
}

/// The pcs that speculate on integers once the guard at `at` (feeding `reader`) saw them: both,
/// and every numeric `for` instruction of the same loop.
fn int_pcs_of<L: Lang>(p: &Proto<L>, at: usize, reader: usize) -> Vec<u32> {
    let mut v = vec![at as u32, reader as u32];
    let is_for = |i: &Insn| matches!(i.op(), Some(Op::ForNPrep | Op::ForNLoop));
    if let Some(i) = p.insn(reader).filter(is_for) {
        v.extend(p.insns().filter(|(_, j)| is_for(j) && j.a() == i.a()).map(|(pc, _)| pc as u32));
    }
    v
}

fn saw_ints<L: Lang>(p: &Proto<L>, th: &Thread<L>, base: usize, at: usize, reader: usize) -> bool {
    let Some(spec) = L::JIT else { return false };
    if !L::HAS_INT || spec.int_tag.is_none() || p.jit.int_pcs.borrow().contains(&(reader as u32)) {
        return false;
    }
    let Some(i) = p.insn(reader) else { return false };
    let reg = |r: usize| th.stack.get(base + r);
    if matches!(i.op(), Some(Op::ForNPrep | Op::ForNLoop)) {
        let int = |r: usize| reg(r).is_some_and(|v| L::int(v).is_some());
        return int(i.a()) && int(i.a() + 1);
    }
    let Some(op) = i.op().map(Op::untyped).filter(|&op| spec.int_op(op)) else { return false };
    let mut regs = vec![i.b()];
    if !analyze::is_k(op) {
        regs.push(i.c());
    }
    if at != reader {
        if let Some(r) = p.insn(at) {
            regs.push(r.a());
        }
    }
    let mut any = false;
    for r in regs {
        match reg(r) {
            Some(v) if L::int(v).is_some() => any = true,
            Some(v) if L::num(v).is_some() => {}
            // Not read yet (the typed read's reader): its other operand decides.
            Some(v) if at != reader && L::is_nil(v) => {}
            _ => return false,
        }
    }
    any
}

/// Whether the guard of arithmetic `at` failed on integers kept as such ([`JitSpec::num_ints`])
/// whose result is not one: its operands are numbers, and it has not computed in numbers yet.
fn left_ints<L: Lang>(p: &Proto<L>, th: &Thread<L>, base: usize, at: usize) -> bool {
    if !L::JIT.is_some_and(|s| s.num_ints) || p.jit.num_pcs.borrow().contains(&(at as u32)) {
        return false;
    }
    let Some(i) = p.insn(at) else { return false };
    let Some(op) = i.op() else { return false };
    if !matches!(op, Op::Add | Op::Sub | Op::Mul | Op::AddK | Op::SubK | Op::MulK | Op::Neg) {
        return false;
    }
    let num = |r: usize| th.stack.get(base + r).is_some_and(|v| L::num(v).is_some());
    num(i.b()) && (op == Op::Neg || analyze::is_k(op) || num(i.c()))
}

/// An entry guard failed: widen the registers whose values did not match, and recompile once
/// it keeps happening.
#[cold]
fn entry_failed<L: Lang>(th: &Thread<L>, p: &Proto<L>, native: &Native, entry: usize, base: usize) {
    let spec = L::JIT.expect("jit spec");
    let mut wide = p.jit.widen_regs.get();
    let mut nums = p.jit.num_regs.get();
    let list = native.entries.get(entry).map_or(&[][..], |v| &v[..]);
    let mut any = false;
    for &(r, kind) in list {
        let v = &th.stack[base + r as usize];
        if !analyze::holds::<L>(&spec, v, kind) {
            if log_enabled() {
                log(format_args!("{}: entry {entry}: R{r} is not {kind:?}", p.name));
            }
            // A number that is no integer stays unboxed, as a number.
            let set = if kind == analyze::Kind::Int && spec.num_ints && L::num(v).is_some() { &mut nums } else { &mut wide };
            set[r as usize / 64] |= 1 << (r % 64);
            any = true;
        }
    }
    if !any {
        let mut holes = p.jit.hole_regs.get();
        for (r, deny) in analyze::checked_regs(p) {
            if th.stack.get(base + r as usize).is_some_and(|v| analyze::denied::<L>(v, deny)) {
                holes[r as usize / 64] |= 1 << (r % 64);
                any = true;
            }
        }
        p.jit.hole_regs.set(holes);
    }
    if !any {
        // An integer outside the bounds its guard checks.
        for &(r, kind) in list {
            if kind == analyze::Kind::Int {
                nums[r as usize / 64] |= 1 << (r % 64);
            }
        }
    }
    p.jit.widen_regs.set(wide);
    p.jit.num_regs.set(nums);
    let n = p.jit.entry_fails.get() + 1;
    p.jit.entry_fails.set(n);
    if n >= MAX_ENTRY_FAILS {
        retire(p, "entry guards");
    }
}

/// Drop `p`'s native code (running activations keep their `Rc`) and let the tier state decide
/// whether it compiles again.
fn retire<L: Lang>(p: &Proto<L>, why: &str) {
    if log_enabled() {
        log(format_args!("retire {} ({why})", p.name));
    }
    p.jit.dentry.set(0);
    if let Some(old) = p.jit.native.replace(None) {
        p.jit.old.borrow_mut().push(old);
    }
    p.jit.entry_fails.set(0);
    p.jit.deopts.borrow_mut().clear();
    p.tier.has_code.set(false);
    p.tier.retired(p.jit.compiles.get(), false);
}

/// A debugger patched `p` or switches its entries to a twin: drop its native code and keep it
/// interpreted, its entries reaching the entry hook (`FS_PENDING`; compiles skip it).
pub(super) fn debug_lock<L: Lang>(p: &Proto<L>) {
    retire(p, "debugger");
    p.jit.pending.replace(None);
    p.tier.generation.set(p.tier.generation.get().wrapping_add(1));
    p.tier.fstate.set(FS_PENDING);
    for user in p.splice.users() {
        super::debug::leave_spliced(&user);
    }
}

/// The debugger is done with `p`.
pub(super) fn debug_unlock<L: Lang>(p: &Proto<L>) {
    p.tier.fstate.set(FS_COLD);
    for user in p.splice.users() {
        super::debug::resume_spliced(&user);
    }
}

/// A prototype longer than this waits for more heat before its first compile: [`LARGE_HEAT`]
/// calls and backedges per word above it. Compile time grows with the code, so a long function
/// has to run more to pay for it.
const LARGE_WORDS: usize = 256;
const LARGE_HEAT: usize = 16;

/// Translate `p` and compile it (here, or on the background thread). `header`: the loop header
/// whose backedge asked (its live registers' current values pick their kinds).
fn compile<L: Lang>(lang: &mut L, th: &mut Thread<L>, p: &Proto<L>, header: Option<usize>) {
    // SAFETY: called with `p`'s frame innermost.
    let f = unsafe { *th.frames.last().unwrap_unchecked() };
    compile_from(lang, p, &th.stack[f.base as usize..f.extent as usize], header);
}

thread_local! {
    /// When the [`Pause`] after the last compile ends.
    static PAUSED_UNTIL: Cell<Option<web_time::Instant>> = const { Cell::new(None) };
}

/// In the browser a compile holds up the thread that draws. The next one waits as long as this one
/// took, so units that become hot at once do not compile in one frame.
struct Pause(Option<web_time::Instant>);

impl Pause {
    fn active() -> bool {
        PAUSED_UNTIL.get().is_some_and(|t| web_time::Instant::now() < t)
    }

    /// The pause after the compile that starts now, which ends when this drops.
    fn after_this() -> Pause {
        Pause(cfg!(target_family = "wasm").then(web_time::Instant::now))
    }
}

impl Drop for Pause {
    fn drop(&mut self) {
        if let Some(start) = self.0 {
            let now = web_time::Instant::now();
            PAUSED_UNTIL.set(Some(now + (now - start)));
        }
    }
}

/// [`compile`] with the registers' current values given.
fn compile_from<L: Lang>(lang: &mut L, p: &Proto<L>, regs: &[L::Value], header: Option<usize>) {
    if p.debug.locked() {
        return;
    }
    let j = &p.jit;
    if j.compiles.get() >= MAX_COMPILES {
        p.tier.fstate.set(FS_DEAD);
        return;
    }
    let now = p.tier.calls.get().wrapping_add(p.tier.ticks.get());
    if !j.hint.eager.get() && j.compiles.get() == 0 && p.inlined.is_none() && (now as usize) < p.code.len().saturating_sub(LARGE_WORDS) * LARGE_HEAT * patience() as usize {
        return;
    }
    // The browser compiles the compiler too, the first time it runs: one loop has to be worth that.
    static USED: AtomicBool = AtomicBool::new(!cfg!(target_family = "wasm"));
    if !j.hint.eager.get() {
        let heat = if USED.load(Ordering::Relaxed) { LOOP_HEAT } else { FIRST_LOOP_HEAT };
        if header.is_some() && (now < heat.saturating_mul(patience()) || p.superseded()) || Pause::active() {
            return;
        }
    }
    let starved = j.starved.get();
    if starved.waits(now, lumen_os::jitmem::exec_freed_generation) {
        return;
    }
    let mode = lang.jit_mode();
    let region = 'region: {
        match mode {
            _ if j.hint.eager.get() => None,
            JitMode::LeafLoops if header.is_none() || !leaf(p) => return,
            JitMode::Traces if header.is_none() => {
                // Automatic function entries were filtered by on_entry.
                if log_enabled() {
                    log(format_args!("{}: hot method, {} calls, {} words", p.name, p.tier.calls.get(), p.code.len()));
                }
                None
            }
            JitMode::Traces => {
                let Some(pc) = header else { return };
                if j.trace_miss.get() == Some(pc as u32) {
                    return;
                }
                let region = trace::Region::select(p, pc, &j.exit_pcs.borrow());
                // A cycle that leaves out a part of the loop is a guess: take the whole loop. With a
                // second such loop the function is worth it, and what the first one left out counts
                // when the function is called often enough.
                let partial = region.as_ref().is_none_or(trace::Region::partial);
                let region = if partial && spliced_candidate(p) {
                    let whole = trace::Region::whole(p, pc, &j.exit_pcs.borrow());
                    if whole.is_none() || p.tier.has_code.get() {
                        if log_enabled() {
                            log(format_args!("{}: hot loop at pc {pc}, {} words", p.name, p.code.len()));
                        }
                        break 'region None;
                    }
                    whole
                } else {
                    region
                };
                let Some(region) = region else {
                    if log_enabled() {
                        log(format_args!("{}: no supported cycle at pc {pc}, {} words", p.name, p.code.len()));
                    }
                    j.trace_miss.set(Some(pc as u32));
                    return;
                };
                if log_enabled() {
                    let body = region.actions.iter().filter(|&&a| a == trace::Action::Emit).count();
                    let exits = region.actions.iter().filter(|&&a| a == trace::Action::Exit).count();
                    log(format_args!("{}: trace at pc {pc}, {body} instructions, {exits} side exits", p.name));
                }
                Some(region)
            }
            _ => None,
        }
    };
    let _pause = Pause::after_this();
    j.compiles.set(j.compiles.get() + 1);
    USED.store(true, Ordering::Relaxed);
    let mut hints = j.hints(regs, header, lang.jit_call_epoch() as usize);
    hints.slots = p.insns().filter(|(_, i)| i.is_ext()).filter_map(|(pc, i)| Some((pc, lang.jit_slot(&i)?))).collect();
    hints.plain = translate::plain_regs(lang, p);
    let built = match translate::build_region(p, &hints, region.as_ref()) {
        Ok(b) => b,
        Err(e) => {
            if log_enabled() {
                log(format_args!("{}: not compiled: {e}", p.name));
                if let Some(dir) = dump_target().filter(|d| d.is_dir()) {
                    let _ = std::fs::write(dir.join(format!("{}.failed.txt", p.name)), p.disassemble());
                }
            }
            p.tier.fstate.set(FS_DEAD);
            return;
        }
    };
    let (func, rest) = built;
    let cfg = native::config(16, None, native::wasm_host());
    if mode == JitMode::Background && !j.hint.eager.get() && native::worker::available() {
        let slot = Arc::new(CompileSlot::default());
        let s2 = slot.clone();
        let name = if dump_target().is_some() { p.name.to_string() } else { String::new() };
        let job: native::worker::Job = Box::new(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| generate(func, &cfg, &name)))
                .unwrap_or_else(|_| Err("background compile panicked".into()));
            s2.publish(r);
        });
        if let Err(job) = native::worker::send(job) {
            job();
        }
        j.pending.replace(Some(Pending {
            slot,
            rest,
            generation: p.tier.generation.get(),
        }));
        p.tier.fstate.set(FS_COMPILING);
        return;
    }
    let slot = CompileSlot::default();
    let name = if dump_target().is_some() { p.name.to_string() } else { String::new() };
    slot.publish(generate(func, &cfg, &name));
    let generated = slot.take().unwrap_or_else(|| Err("compile lost its result".into()));
    install(p, generated, rest, &cfg);
}

/// `LUMEN_VM_JIT_DUMP`: `1` prints each optimized function's IR to stderr; a directory path
/// writes `<n>.ir`, `<n>.bin` (host machine code, before linking) and `<n>.wasm` (the same IR
/// through the wasm backend) there, for `cargo run -p lumen-codegen --example jitdis`.
fn dump_target() -> Option<&'static std::path::Path> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("LUMEN_VM_JIT_DUMP").map(std::path::PathBuf::from))
        .as_deref()
}

/// The pure half of a compile.
fn generate(
    mut func: lumen_codegen::Function,
    cfg: &native::Config,
    name: &str,
) -> Result<native::Payload, String> {
    lumen_codegen::verify::verify(&func).map_err(|e| format!("verify: {e}\n{func}"))?;
    lumen_codegen::opt::optimize(&mut func);
    lumen_codegen::verify::verify(&func).map_err(|e| format!("verify after optimize: {e}"))?;
    let Some(dir) = dump_target().filter(|d| d.as_os_str() != "1") else {
        if dump_target().is_some() {
            eprintln!("; {name}\n{func}");
        }
        return native::generate(func, cfg);
    };
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(dir.join(format!("{n}.ir")), format!("; {name}\n{func}"));
    let wcfg = lumen_codegen::wasm::Config { ptr32: cfg!(target_pointer_width = "32") };
    if let Ok(w) = lumen_codegen::wasm::compile_module(std::slice::from_ref(&func), &wcfg, Some) {
        let _ = std::fs::write(dir.join(format!("{n}.wasm")), w);
    }
    let payload = native::generate(func, cfg)?;
    let _ = std::fs::write(dir.join(format!("{n}.bin")), native::code_bytes(&payload));
    Ok(payload)
}

/// A background compile finished: install it (when `p` was not reset meanwhile).
fn poll<L: Lang>(p: &Proto<L>) {
    let done = p.jit.pending.borrow().as_ref().is_some_and(|q| q.slot.is_done());
    if !done {
        return;
    }
    let Some(q) = p.jit.pending.replace(None) else {
        return;
    };
    if q.generation != p.tier.generation.get() {
        p.tier.fstate.set(FS_COLD);
        return;
    }
    let generated = q.slot.take().unwrap_or_else(|| Err("compile lost its result".into()));
    install(p, generated, q.rest, &native::config(16, None, native::wasm_host()));
}

fn install<L: Lang>(
    p: &Proto<L>,
    generated: Result<native::Payload, String>,
    rest: translate::Rest,
    cfg: &native::Config,
) {
    let loaded = generated.and_then(|payload| {
        let externs = &rest.externs;
        native::load(
            payload,
            cfg,
            &|id, _| externs.get(id as usize).copied(),
            &mut |_| false,
        )
    });
    match loaded {
        Ok(l) => {
            if log_enabled() {
                #[cfg(target_arch = "wasm32")]
                log(format_args!("{}: compiled at Wasm table slot {}, {} loop entries, {} words, heat {}", p.name, l.entry, rest.osr.len(), p.code.len(), p.tier.calls.get().wrapping_add(p.tier.ticks.get())));
                #[cfg(not(target_arch = "wasm32"))]
                log(format_args!("{}: {} bytes at {:p}, {} loop entries, {} words, heat {}", p.name, l.len, l.start, rest.osr.len(), p.code.len(), p.tier.calls.get().wrapping_add(p.tier.ticks.get())));
            }
            let mut s = p.jit.starved.get();
            s.clear();
            p.jit.starved.set(s);
            place(
                p,
                Native {
                    _keep: l.keep,
                    entry: l.entry,
                    trace: rest.trace,
                    next_trace: Default::default(),
                    osr: rest.osr,
                    loops: rest.loops,
                    guarded: rest.guarded,
                    read_guards: rest.read_guards,
                    fact_exits: rest.fact_exits,
                    entries: rest.entries,
                    _cells: rest.cells,
                },
            );
        }
        Err(e) if e == lumen_os::jitmem::EXEC_EXHAUSTED => {
            let mut s = p.jit.starved.get();
            let now = p.tier.calls.get().wrapping_add(p.tier.ticks.get());
            s.fail(now, STARVED_BACKOFF, lumen_os::jitmem::exec_freed_generation());
            p.jit.starved.set(s);
            p.jit.compiles.set(p.jit.compiles.get().saturating_sub(1));
            p.tier.fstate.set(FS_COLD);
        }
        Err(e) => {
            if log_enabled() {
                log(format_args!("{}: compile failed: {e}", p.name));
            }
            p.tier.fstate.set(FS_DEAD);
        }
    }
}

/// Make `code` the native code of `p`.
fn place<L: Lang>(p: &Proto<L>, code: Native) {
    let entry = code.entry;
    let trace = code.trace;
    if trace {
        let installed = p.jit.native.borrow();
        if let Some(mut node) = installed.as_ref().filter(|n| n.trace) {
            while let Some(next) = node.next_trace.get() {
                node = next;
            }
            let _ = node.next_trace.set(Rc::new(code));
            return;
        }
    }
    let loops = code.osr.iter().any(|&h| h != u32::MAX);
    let old = p.jit.native.replace(Some(Rc::new(code)));
    if let Some(old) = old {
        p.jit.old.borrow_mut().push(old);
    }
    if !trace && !p.vararg && !p.bind {
        p.jit.dconsts.set(p.consts.as_ptr() as usize);
        p.jit.dentry.set(entry);
    } else {
        p.jit.dentry.set(0);
    }
    p.jit.entry_fails.set(0);
    // OSR code cannot run from pc 0. Keep counting function calls so a later
    // request for eager compilation can upgrade it to a whole-function entry.
    p.tier.fstate.set(if trace { FS_COLD } else { FS_CODE });
    // Backward jumps look for a loop entry only when some loop has one.
    p.tier.has_code.set(loops);
}

/// The instruction at `pc` of `p` (verified code).
fn insn_at<L: Lang>(p: &Proto<L>, pc: usize) -> Insn {
    p.insn(pc).expect("verified instruction")
}
