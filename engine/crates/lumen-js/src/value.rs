//! Runtime values and the object model. Objects are `Gc` (`ObjCell`) ([`Gc`]); there is no
//! real garbage collector yet (reference counting, so cycles leak — acceptable for the test262
//! loop). Properties are stored in insertion order in a small map.

use crate::ast::Function;
use crate::interpreter::{Env, Interp};
use lumen_common::buffer::{self, ByteOrder, ElemKind};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

/// A handle to a heap object: [`lumen_vm::heap::Gc`] over the JS [`Object`] payload. Opaque on
/// purpose: every engine site goes through this API rather than the box directly, so the storage
/// underneath can move to a traced heap without touching call sites (see `docs/lumen-vm.md`).
pub type Gc = lumen_vm::heap::Gc<Object>;
/// A non-owning [`Gc`]: upgrades while the object is alive.
pub type WeakGc = lumen_vm::heap::WeakGc<Object>;
/// The object box: the 8-byte header (strong, weak with [`lumen_vm::heap::WEAK_FLAG`], borrow state)
/// followed by the [`Object`]. It doubles as the object's cell (`borrow` / `borrow_mut`).
pub type ObjCell = lumen_vm::heap::GcBox<Object>;
use ObjCell as GcBox;
/// A mutable borrow of an object, released on drop.
pub type RefMut<'a> = lumen_vm::heap::RefMut<'a, Object>;
pub(crate) use lumen_vm::heap::{BORROW_MUT, STRONG_STICKY, WEAK_MASK};

/// Byte offset from the stored handle word to the object.
pub(crate) const GC_VALUE_OFFSET: usize = ObjCell::VALUE_OFFSET;
/// Byte offset from the stored handle word to the strong count (a `u32`; the JIT's inline
/// retain / release: a handle whose count stays above zero needs nothing else).
pub(crate) const GC_STRONG_OFFSET: usize = ObjCell::STRONG_OFFSET;
/// The weak count's offset (a `u16` carrying [`lumen_vm::heap::WEAK_FLAG`]; the JIT's inline release
/// checks it).
pub(crate) const GC_WEAK_OFFSET: usize = ObjCell::WEAK_OFFSET;
/// The borrow state's offset (a `u16`: 0 free, [`BORROW_MUT`] mutably borrowed, else the
/// number of shared borrows).
pub(crate) const GC_BORROW_OFFSET: usize = ObjCell::BORROW_OFFSET;
// The JIT's generated code bakes these in.
const _: () = assert!(GC_STRONG_OFFSET == 0 && GC_WEAK_OFFSET == 4 && GC_BORROW_OFFSET == 6);
const _: () = assert!(GC_VALUE_OFFSET == 8);
const _: () = assert!(std::mem::size_of::<GcBox>() == 8 + std::mem::size_of::<Object>());
const _: () = assert!(BORROW_MUT == 0x8000 && STRONG_STICKY == u32::MAX && WEAK_MASK == 0x7fff);
const _: () = assert!(std::mem::size_of::<Gc>() == std::mem::size_of::<usize>());

/// Place a new object in `state`'s slab. An inline class's box is followed by its property
/// slots, which the object's map adopts as its entry storage when its entries fit.
#[inline(always)]
fn gc_alloc(state: &GcState, obj: Object, class: heap::SlotClass) -> Gc {
    let p = state.heap.alloc(class as usize);
    unsafe {
        p.write(ObjCell::new(obj));
        if class != heap::SlotClass::Plain {
            (*(*p).as_ptr())
                .props
                .entries
                .move_to_inline(heap::inline_props(p), class.inline_cap());
        }
        Gc::from_raw(p)
    }
}

/// Flag a function object `f` and its freshly made `.prototype` `p` (whose `constructor` is
/// `f`) as a pair the reference count can free without the cycle collector: when either drops
/// to its last strong reference, [`fn_pair_release`] checks whether that reference is the
/// other's back-pointer — `f.prototype` holds `p`'s only reference and `p.constructor` holds
/// `f`'s — and if so cuts `f.prototype`, which frees both. Anything else (a reassigned
/// `prototype` or `constructor`, a live instance, a borrowed cell) leaves the pair to the
/// collector exactly as before.
pub(crate) fn mark_fn_proto_pair(f: &Gc, p: &Gc) {
    f.set_flag();
    p.set_flag();
}

/// The boxed object a data property's value refers to, without touching its count.
fn prop_obj_box(p: Option<PropRef<'_>>) -> Option<*mut GcBox> {
    let p = p?;
    if p.accessor() || p.packed.tag() != PACK_OBJ {
        return None;
    }
    Some(p.packed.payload() as *mut GcBox)
}

/// See [`mark_fn_proto_pair`]. `p` (flagged) just dropped to one strong reference. Only raw
/// pointers are taken while checking, so no count moves until the cut.
#[cold]
#[inline(never)]
unsafe fn fn_pair_release(p: *mut GcBox) {
    let unflag = |b: *mut GcBox| (*b).clear_flag();
    let Ok(pb) = (*p).try_borrow_mut() else {
        return;
    };
    let is_fn = matches!(pb.call, Callable::User(_));
    let (to_other, to_back) = if is_fn {
        ("prototype", "constructor")
    } else {
        ("constructor", "prototype")
    };
    let Some(q) = prop_obj_box(pb.props.get(to_other)) else {
        drop(pb);
        unflag(p);
        return;
    };
    drop(pb);
    if q == p || !(*q).flagged() {
        unflag(p);
        return;
    }
    let Ok(qb) = (*q).try_borrow_mut() else {
        return;
    };
    if prop_obj_box(qb.props.get(to_back)) != Some(p) {
        drop(qb);
        unflag(p);
        return;
    }
    drop(qb);
    // A closed island: each one's only strong reference is the other's back-pointer.
    if (*p).strong() != 1 || (*q).strong() != 1 {
        return;
    }
    let f = if is_fn { p } else { q };
    let cut = match (*f).try_borrow_mut() {
        Ok(mut fb) => fb.props.get_mut("prototype").map(|pr| pr.take_value()),
        Err(_) => None,
    };
    // Dropping the prototype frees it, and its `constructor` then frees the function.
    drop(cut);
}

/// A native (Rust-implemented) function. It can only throw (via `Err`), never break/return/continue,
/// so a plain `Result<Value, Value>` (Err = the thrown value) is the whole contract.
pub type NativeFn = fn(&mut Interp, Value, &[Value]) -> Result<Value, Value>;

/// A native function that carries captured state, unlike the bare-`fn` [`NativeFn`]. The embedder
/// uses this to wrap host callbacks that need associated data a function pointer can't hold — e.g.
/// an N-API C callback together with its `void*` and module handle.
pub type NativeClosure = dyn Fn(&mut Interp, Value, &[Value]) -> Result<Value, Value>;

// The store-forwarding-friendly `Value` word helpers (see `lumen_vm::value`).
pub(crate) use lumen_vm::value::from_words as value_from_words;
pub(crate) use lumen_vm::value::push as push_value;

/// The engine value. A primitive representation with fixed discriminants gives it a *defined*
/// layout: tag byte at offset 0, payload at offset 8. Tags 0..=4 are the trivially-copyable
/// variants (no refcount).
///
/// 64-bit hosts use `repr(u8)`, which puts a `Bool` at byte 1. 32-bit hosts use `repr(C, u8)`,
/// whose payload union is aligned like `f64` (8), so 4-byte handles also sit at byte 8 (and a
/// `Bool` with them) instead of at their own alignment, byte 4. JIT code then addresses every
/// payload at `VALUE_PAYLOAD` on both widths. Bytes 12..16 of a handle are padding: read a
/// handle pointer-wide.
#[cfg_attr(target_pointer_width = "64", repr(u8))]
#[cfg_attr(not(target_pointer_width = "64"), repr(C, u8))]
pub enum Value {
    Undefined = 0,
    /// The spec's EMPTY completion marker: produced only by *statement* evaluation (declarations
    /// and other value-less statements) so completion values thread per UpdateEmpty. Never a JS
    /// value — every engine boundary converts it to `Undefined` before a value escapes.
    Empty = 1,
    Null = 2,
    Bool(bool) = 3,
    Num(f64) = 4,
    /// BigInt, approximated with `i128` (exact within ±2^127; tests beyond that range fail rather
    /// than implementing arbitrary precision).
    BigInt(crate::bigint::JsBigInt) = 5,
    Str(crate::lstr::LStr) = 6,
    Sym(Rc<SymbolData>) = 7,
    Obj(Gc) = 8,
}

/// `Undefined`, as a store of the whole value: `take` and the interpreter's register clearing
/// store it, and storing only its tag stalls the next read as in `clone` below.
impl Default for Value {
    #[inline(always)]
    fn default() -> Value {
        // SAFETY: tag 0 is `Undefined`, which has no payload.
        unsafe { value_from_words(0, 0) }
    }
}

/// Bump the payload's refcount, then copy the whole 16-byte value in one move. The derived
/// clone writes the tag byte and the payload separately, and the next full-width load of the
/// copy (a push onto the VM stack, then a pop) stalls on store forwarding.
impl Clone for Value {
    #[inline(always)]
    fn clone(&self) -> Value {
        // SAFETY: the copy below owns the count.
        unsafe { self.retain() };
        // SAFETY: every payload's `clone` is a refcount increment returning the same pointer
        // (`JsBigInt`/`Sym` are `Rc`, `LStr` and `Gc` bump their header), so a bitwise copy is
        // exactly the clone, and the increment above is the one it owns.
        unsafe { std::ptr::read(self) }
    }
}

/// Objects and strings, by tag: the handles whose `u32` count, saturating at `u32::MAX`, is the
/// first word of what they point to.
const COUNTED: u32 = 1 << 8 | 1 << 6;
const _: () = assert!(GC_STRONG_OFFSET == 0 && crate::lstr::LSTR_STRONG_OFFSET == 0);

/// The strong count in the first eight bytes of what a counted handle points to, and an object's
/// [`lumen_vm::heap::WEAK_FLAG`] as 0 or 1.
#[inline(always)]
fn split_header(header: u64) -> (u32, u32) {
    const _: () = assert!(GC_WEAK_OFFSET == 4 && cfg!(target_endian = "little"));
    (header as u32, (header >> 47) as u32 & 1)
}

impl Value {
    #[inline(always)]
    pub(crate) fn tag(&self) -> u8 {
        // SAFETY: every value starts with its tag byte (see `Value`).
        unsafe { *(self as *const Value as *const u8) }
    }

    /// Whether the value holds a count (every tag above the number's is a handle).
    #[inline(always)]
    pub(crate) fn is_handle(&self) -> bool {
        self.tag() > 4
    }

    /// Add the count that a bitwise copy of the value owns.
    ///
    /// # Safety
    /// Such a copy is made, or the count is never given back.
    #[inline(always)]
    unsafe fn retain(&self) {
        if !self.is_handle() {
            return;
        }
        let tag = self.tag();
        if COUNTED >> tag & 1 != 0 {
            let count = &*(Self::payload_word(self).assume_init() as usize as *const std::cell::Cell<u32>);
            let n = count.get();
            count.set(n + (n != u32::MAX) as u32);
        } else {
            self.retain_rare();
        }
    }

    #[inline(never)]
    unsafe fn retain_rare(&self) {
        match self {
            Value::BigInt(b) => std::mem::forget(b.clone()),
            Value::Sym(s) => std::mem::forget(s.clone()),
            _ => unreachable!("counted in place"),
        }
    }

    /// Drop the handle value of tag `tag` and payload `payload`: counting down in place when
    /// that is all there is to do.
    ///
    /// # Safety
    /// The words are those of a value the caller owns and gives up.
    #[inline(always)]
    unsafe fn release_words(tag: u8, payload: u64) {
        if !Self::release_words_quick(tag, payload) {
            Self::drop_words(tag as u64, payload);
        }
    }

    /// [`release_words`](Self::release_words) when counting down in place is all there is to do;
    /// `false` having changed nothing otherwise.
    ///
    /// # Safety
    /// As for `release_words`.
    #[inline(always)]
    unsafe fn release_words_quick(tag: u8, payload: u64) -> bool {
        if COUNTED >> tag & 1 == 0 {
            return false;
        }
        // The count and the flag at once: every handle's header has at least eight bytes.
        let header = payload as usize as *const u64;
        let (count, flag) = split_header(*header);
        // Not the last count, nor a saturated one, nor the last but one of a flagged object, which
        // then has work to do (see `GcPayload::last_but_one`). That bit is one of a string's
        // length, and only sends some strings the long way.
        if count.wrapping_sub(2 + flag) < u32::MAX - 3 {
            (*(header as *const std::cell::Cell<u32>)).set(count - 1);
            return true;
        }
        false
    }

    /// Give up the value in `*slot` when that takes no call: the slot is then to be overwritten.
    ///
    /// # Safety
    /// `slot` points to an initialized value.
    #[inline(always)]
    pub(crate) unsafe fn release_quick(slot: *mut Value) -> bool {
        let tag = (*slot).tag();
        tag <= 4 || Self::release_words_quick(tag, Self::payload_word(slot).assume_init())
    }

    /// [`copy`](Self::copy) when that takes no call; `false` having changed nothing otherwise.
    ///
    /// # Safety
    /// As for `copy`.
    #[inline(always)]
    pub(crate) unsafe fn copy_quick(dst: *mut Value, src: *const Value) -> bool {
        let tag = (*src).tag();
        if tag > 4 {
            if COUNTED >> tag & 1 == 0 {
                return false;
            }
            // Before the release: the two values may be the same handle.
            (*src).retain();
            if !Self::release_quick(dst) {
                let count = &*(Self::payload_word(src).assume_init() as usize as *const std::cell::Cell<u32>);
                let n = count.get();
                count.set(n - (n != u32::MAX) as u32);
                return false;
            }
        } else if !Self::release_quick(dst) {
            return false;
        }
        std::ptr::copy(src, dst, 1);
        true
    }

    /// [`unpack_to`](Self::unpack_to) when that takes no call; `false` having changed nothing
    /// otherwise.
    ///
    /// # Safety
    /// As for `unpack_to`.
    #[inline(always)]
    pub(crate) unsafe fn unpack_quick(w: &PackedValue, dst: *mut Value) -> bool {
        let tag = w.tag();
        let (t, payload) = if tag == PACK_OBJ || tag == PACK_STR {
            // The word is held by an object besides `dst`: releasing `dst` first cannot be the
            // last of it.
            if !Self::release_quick(dst) {
                return false;
            }
            let count = &*(w.payload() as usize as *const std::cell::Cell<u32>);
            let n = count.get();
            count.set(n + (n != u32::MAX) as u32);
            crate::bytecode::vm_regs::write_words(dst, if tag == PACK_OBJ { 8 } else { 6 }, w.payload());
            return true;
        } else if tag.wrapping_sub(PACK_UNDEFINED) > PACK_SYM - PACK_UNDEFINED {
            (4, w.bits())
        } else if tag <= PACK_BOOL {
            // As in `unpack_to`.
            ((tag - PACK_UNDEFINED) >> 48 | w.payload() << 8, 0)
        } else {
            return false;
        };
        if !Self::release_quick(dst) {
            return false;
        }
        crate::bytecode::vm_regs::write_words(dst, t, payload);
        true
    }

    #[inline(never)]
    unsafe fn drop_words(tag: u64, payload: u64) {
        drop(value_from_words::<Value>(tag, payload));
    }

    /// The payload word of a value (at byte 8, see `Value`): initialized for a handle or a
    /// number, maybe not for the others.
    #[inline(always)]
    unsafe fn payload_word(slot: *const Value) -> std::mem::MaybeUninit<u64> {
        *((slot as *const u8).add(8) as *const std::mem::MaybeUninit<u64>)
    }

    /// Drop `*slot`, which holds a handle.
    ///
    /// # Safety
    /// `slot` points to an initialized value, which is overwritten without being dropped next.
    #[inline(always)]
    pub(crate) unsafe fn release(slot: *mut Value) {
        Self::release_words((*slot).tag(), Self::payload_word(slot).assume_init());
    }

    /// `*dst = v`, the old value dropped after the store, so that nothing has to be kept over
    /// that call.
    ///
    /// # Safety
    /// `dst` points to an initialized value.
    #[inline(always)]
    pub(crate) unsafe fn store(dst: *mut Value, v: Value) {
        let (tag, payload) = ((*dst).tag(), Self::payload_word(dst));
        std::ptr::write(dst, v);
        if tag > 4 {
            Self::release_words(tag, payload.assume_init());
        }
    }

    /// `*dst = (*src).clone()`. They may be the same.
    ///
    /// # Safety
    /// Both point to initialized values.
    #[inline(always)]
    pub(crate) unsafe fn copy(dst: *mut Value, src: *const Value) {
        (*src).retain();
        Self::store(dst, std::ptr::read(src));
    }

    /// `*dst = w.unpack()`, in one store.
    ///
    /// # Safety
    /// `dst` points to an initialized value.
    #[inline(always)]
    pub(crate) unsafe fn unpack_to(w: &PackedValue, dst: *mut Value) {
        let tag = w.tag();
        // The words, not a `Value`: the compiler takes one apart that crosses branches, and
        // stores it byte by byte.
        let (t, payload) = if tag == PACK_OBJ {
            let v: Value = value_from_words(8, w.payload());
            std::mem::forget(v.clone());
            std::mem::forget(v);
            (8, w.payload())
        } else if tag == PACK_STR {
            let v: Value = value_from_words(6, w.payload());
            std::mem::forget(v.clone());
            std::mem::forget(v);
            (6, w.payload())
        } else if tag.wrapping_sub(PACK_UNDEFINED) > PACK_SYM - PACK_UNDEFINED {
            (4, w.bits())
        } else if tag <= PACK_BOOL {
            // `undefined`, empty, `null` and the booleans: packed tags in the order of the value
            // tags 0..=3, with a payload (the bool, at `VALUE_BOOL_OFFSET`) for the last only.
            const _: () = assert!(PACK_BOOL - PACK_UNDEFINED == 3 << 48 && PACK_NULL - PACK_UNDEFINED == 2 << 48);
            ((tag - PACK_UNDEFINED) >> 48 | w.payload() << 8, 0)
        } else {
            return Self::unpack_rare(w, dst);
        };
        let (old, word) = ((*dst).tag(), Self::payload_word(dst));
        crate::bytecode::vm_regs::write_words(dst, t, payload);
        if old > 4 {
            Self::release_words(old, word.assume_init());
        }
    }

    #[inline(never)]
    unsafe fn unpack_rare(w: &PackedValue, dst: *mut Value) {
        *dst = w.unpack();
    }
}

// SAFETY: see `Value`: 16 bytes, tag byte at 0, payloads at 8 (a `Bool` at
// `VALUE_BOOL_OFFSET`), every handle one counted pointer, `Undefined` = 0.
unsafe impl lumen_vm::value::VmValue for Value {
    const BOOL_TAG: u8 = 3;
}
lumen_vm::assert_value_layout!(Value, num: Value::Num(-1.5), bool: Value::Bool(true));

// NaN-boxed storage used for long-lived property values. Execution still uses the ergonomic
// `Value` enum while the migration is staged; packing at the heap boundary cuts each ordinary
// property by eight bytes without coupling the experiment to every interpreter pattern match.
pub(crate) type PackedValue = lumen_vm::value::Packed<JsPack>;

pub(crate) const PACK_UNDEFINED: u64 = 0x7ff9_0000_0000_0000;
pub(crate) const PACK_EMPTY: u64 = 0x7ffa_0000_0000_0000;
pub(crate) const PACK_NULL: u64 = 0x7ffb_0000_0000_0000;
pub(crate) const PACK_BOOL: u64 = 0x7ffc_0000_0000_0000;
pub(crate) const PACK_BIGINT: u64 = 0x7ffd_0000_0000_0000;
pub(crate) const PACK_STR: u64 = 0x7ffe_0000_0000_0000;
pub(crate) const PACK_SYM: u64 = 0x7fff_0000_0000_0000;
pub(crate) const PACK_OBJ: u64 = 0xfff9_0000_0000_0000;

lumen_vm::pack_spec! {
    /// The NaN-box tag table of [`Value`].
    pub(crate) enum JsPack for Value {
        hole: PACK_EMPTY,
        immediates: {
            Undefined = 0 => PACK_UNDEFINED,
            Empty = 1 => PACK_EMPTY,
            Null = 2 => PACK_NULL,
        },
        bool: Bool = 3 => PACK_BOOL,
        number: Num = 4,
        handles: {
            BigInt(crate::bigint::JsBigInt) = 5 => PACK_BIGINT,
            Str(crate::lstr::LStr) = 6 => PACK_STR,
            Sym(Rc<SymbolData>) = 7 => PACK_SYM,
            Obj(Gc) = 8 => PACK_OBJ,
        },
        is_handle: |bits| {
            // PACK_BIGINT/STR/SYM are 0x7ffd..=0x7fff in the top 16 bits; PACK_OBJ is 0xfff9.
            let top = bits >> 48;
            ((PACK_BIGINT >> 48)..=(PACK_SYM >> 48)).contains(&top) || top == PACK_OBJ >> 48
        },
    }
}

/// Object queries on a packed word.
pub(crate) trait JsPacked {
    /// The object this holds, as [`Gc::as_ptr`] gives it (no refcount traffic).
    fn obj_ptr(&self) -> Option<*const ObjCell>;
    /// Whether this holds exactly the object `g` (no refcount traffic).
    fn is_obj(&self, g: &Gc) -> bool;
    /// The string held, borrowed (no refcount traffic).
    fn as_lstr(&self) -> Option<std::mem::ManuallyDrop<crate::lstr::LStr>>;
}

impl JsPacked for PackedValue {
    #[inline(always)]
    fn obj_ptr(&self) -> Option<*const ObjCell> {
        // SAFETY: an object payload is a live `Gc` word; the handle is only borrowed.
        unsafe { self.handle::<Gc>(PACK_OBJ) }.map(|g| Gc::as_ptr(&g))
    }

    #[inline(always)]
    fn is_obj(&self, g: &Gc) -> bool {
        self.holds_word(PACK_OBJ, unsafe { std::mem::transmute_copy::<Gc, usize>(g) } as u64)
    }

    #[inline(always)]
    fn as_lstr(&self) -> Option<std::mem::ManuallyDrop<crate::lstr::LStr>> {
        // SAFETY: a string payload is a live `LStr` word; the handle is only borrowed.
        unsafe { self.handle::<crate::lstr::LStr>(PACK_STR) }
    }
}

/// A borrowed view of a property as [`Property`]: either an entry itself or a packed element
/// word dressed as the plain data property it stands for. Nothing is counted or released;
/// cloning through the `Deref` yields an owned `Property` as usual.
pub(crate) struct PropRef<'a>(
    std::mem::ManuallyDrop<Property>,
    std::marker::PhantomData<&'a Property>,
);

impl<'a> PropRef<'a> {
    #[inline(always)]
    pub(crate) fn of(p: &'a Property) -> PropRef<'a> {
        // SAFETY: a bitwise copy that is never dropped, borrowed no longer than `p`.
        PropRef(
            std::mem::ManuallyDrop::new(unsafe { std::ptr::read(p) }),
            std::marker::PhantomData,
        )
    }

    /// The plain data element held in packed word `w`.
    #[inline(always)]
    pub(crate) fn elem(w: &'a PackedValue) -> PropRef<'a> {
        PropRef(
            std::mem::ManuallyDrop::new(Property {
                // SAFETY: a bitwise copy that is never dropped, borrowed no longer than `w`.
                packed: unsafe { PackedValue::from_bits(w.bits()) },
                meta: PROP_PLAIN,
            }),
            std::marker::PhantomData,
        )
    }
}

impl std::ops::Deref for PropRef<'_> {
    type Target = Property;
    #[inline(always)]
    fn deref(&self) -> &Property {
        &self.0
    }
}
#[cfg(test)]
mod packed_value_tests {
    use super::*;

    #[test]
    fn packed_value_is_one_word_and_round_trips_scalars() {
        assert_eq!(std::mem::size_of::<PackedValue>(), 8);
        assert!(matches!(
            PackedValue::pack(Value::Undefined).into_value(),
            Value::Undefined
        ));
        assert!(matches!(
            PackedValue::pack(Value::Empty).into_value(),
            Value::Empty
        ));
        assert!(matches!(
            PackedValue::pack(Value::Null).into_value(),
            Value::Null
        ));
        assert!(matches!(
            PackedValue::pack(Value::Bool(false)).into_value(),
            Value::Bool(false)
        ));
        assert!(matches!(
            PackedValue::pack(Value::Bool(true)).into_value(),
            Value::Bool(true)
        ));
        for n in [0.0f64, -0.0, 42.5, f64::INFINITY, f64::NAN] {
            let Value::Num(out) = PackedValue::pack(Value::Num(n)).into_value() else {
                panic!("number changed kind")
            };
            assert!(n.is_nan() && out.is_nan() || n.to_bits() == out.to_bits());
        }
    }

    #[test]
    fn borrow_state_tracks_guards() {
        let obj = Object::new(None);
        {
            let _a = obj.borrow();
            let _b = obj.borrow();
            assert!(obj.try_borrow_mut().is_err());
            assert!(obj.try_borrow().is_ok());
        }
        {
            let _w = obj.borrow_mut();
            assert!(obj.try_borrow().is_err());
            assert!(obj.try_borrow_mut().is_err());
        }
        assert!(obj.try_borrow_mut().is_ok());
    }

    #[test]
    fn packed_value_moves_reference_ownership_without_a_bump() {
        let obj = Object::new(None);
        let before = Gc::strong_count(&obj);
        let packed = PackedValue::pack(Value::Obj(obj.clone()));
        assert_eq!(Gc::strong_count(&obj), before + 1);
        let out = packed.into_value();
        assert_eq!(Gc::strong_count(&obj), before + 1);
        drop(out);
        assert_eq!(Gc::strong_count(&obj), before);
    }
}

/// A unique Symbol. Identity is the `id` (every `Symbol()` call gets a fresh one); `description` is
/// the optional label. Well-known symbols (`Symbol.iterator`, …) are just pre-allocated instances.
pub struct SymbolData {
    pub id: u64,
    pub description: Option<Rc<str>>,
}

impl Value {
    pub fn str(s: impl Into<crate::lstr::LStr>) -> Value {
        Value::Str(s.into())
    }
    pub fn from_string(s: String) -> Value {
        Value::Str(s.into())
    }
    /// `bytes` as a string in one copy, when they are valid UTF-8 that needs no re-spelling
    /// (`None`: decode them the long way).
    pub fn from_valid_utf8(bytes: &[u8]) -> Option<Value> {
        crate::lstr::plain_utf8(bytes).map(Value::str)
    }
    /// A string read straight into its own storage (see [`crate::lstr::LStr::from_utf8_reader`]).
    pub fn from_utf8_reader<E>(
        size_hint: usize,
        read: impl FnMut(&mut [u8]) -> Result<usize, E>,
    ) -> Result<Value, E> {
        crate::lstr::LStr::from_utf8_reader(size_hint, read).map(Value::Str)
    }
    /// A BigInt from an `i64` (for the embedder's 64-bit integer bridge, e.g. wasm i64).
    pub fn bigint_from_i64(v: i64) -> Value {
        Value::BigInt(crate::bigint::JsBigInt::from(v))
    }
    /// A BigInt from a `u64` (for the embedder's 64-bit bridge, e.g. an unsigned FFI return).
    pub fn bigint_from_u64(v: u64) -> Value {
        Value::BigInt(crate::bigint::JsBigInt::from_u64(v))
    }
    /// A BigInt from an `i128` (an FFI `int64_t` widened to preserve its sign).
    pub fn bigint_from_i128(v: i128) -> Value {
        Value::BigInt(crate::bigint::JsBigInt::from_i128(v))
    }
    /// Read a BigInt as an `i64` (wrapping past ±2^63), for the embedder's 64-bit bridge. `None`
    /// when the value isn't a BigInt.
    pub fn bigint_as_i64(&self) -> Option<i64> {
        match self {
            Value::BigInt(b) => Some(b.to_i128_wrapping() as i64),
            _ => None,
        }
    }
    /// Exact little-endian magnitude words and sign for the native BigInt bridge.
    pub fn bigint_words(&self) -> Option<(bool, &[u64])> {
        match self {
            Value::BigInt(value) => Some(value.words()),
            _ => None,
        }
    }
    pub fn as_obj(&self) -> Option<&Gc> {
        match self {
            Value::Obj(o) => Some(o),
            _ => None,
        }
    }
    /// Stable identity for a live object in this realm. Native hosts can use
    /// this to associate opaque capabilities with object handles without
    /// reading user-visible properties.
    pub fn object_identity(&self) -> Option<usize> {
        self.as_obj().map(|object| Gc::as_ptr(object) as usize)
    }
    /// The number, if this is a `Number` (an embedder convenience for reading op arguments).
    pub fn as_num_opt(&self) -> Option<f64> {
        match self {
            Value::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn is_callable(&self) -> bool {
        matches!(self, Value::Obj(o) if o.borrow().call.is_fn())
    }
    pub fn type_of(&self) -> &'static str {
        match self {
            Value::Undefined | Value::Empty => "undefined",
            Value::Null => "object",
            Value::Bool(_) => "boolean",
            Value::Num(_) => "number",
            Value::BigInt(_) => "bigint",
            Value::Str(_) => "string",
            Value::Sym(_) => "symbol",
            Value::Obj(o) => {
                if !o.borrow().call.is_fn() {
                    "object"
                } else {
                    "function"
                }
            }
        }
    }
}

/// How an object can be called. Most objects are not callable (`None`).
#[derive(Clone)]
pub enum Callable {
    None,
    Native(NativeFn),
    /// A native function carrying captured state (see [`NativeClosure`]).
    NativeData(Rc<NativeCallable>),
    /// An interpreted function: its AST plus the lexical environment it closed over.
    User(Box<UserCallable>),
    /// The result of `Function.prototype.bind`.
    Bound(Box<BoundCallable>),
    /// A ShadowRealm wrapped function: `target` is a callable inside the sub-realm identified by
    /// `realm` (its pointer). Calls marshal primitive args in and the primitive result out.
    WrappedShadow(Rc<WrappedShadowCallable>),
    /// The inverse: a function living *inside* a ShadowRealm whose `target` is a callable of the
    /// host realm. `realm` is this sub-realm's key in the host's map and `parent` is the host
    /// interpreter's stable address (hosts are either the engine root or boxed sub-realms, both
    /// pinned in memory while any of their sub-realm objects exist).
    WrappedCross(Box<WrappedCrossCallable>),
    /// An auto-accessor's synthesized getter: reads the private backing field (brand-checked) off
    /// the receiver.
    AccessorGet(Rc<Rc<str>>),
    /// An auto-accessor's synthesized setter: writes the private backing field (brand-checked).
    AccessorSet(Rc<Rc<str>>),
    /// A decorator `context.access.get`: returns `args[0][name]`.
    PropGet(Rc<Rc<str>>),
    /// A decorator `context.access.set`: performs `args[0][name] = args[1]`.
    PropSet(Rc<Rc<str>>),
    /// Not callable: a promise's internal slots (see `eval::promise_fast`).
    Promise(Box<crate::eval::promise_fast::PromiseSlot>),
    /// A promise resolving function (`true`: resolve, `false`: reject); the pair shares the
    /// cell, which holds the promise and the [[AlreadyResolved]] flag.
    Resolver(Rc<crate::eval::promise_fast::ResolverCell>, bool),
    /// Not callable: a lazy split result's source string and piece offsets (see
    /// [`Exotic::SplitView`]).
    SplitView(Rc<crate::split_view::SplitView>),
    /// Not callable: the text of a Segments object (see `intl::segmenter`).
    #[cfg(feature = "intl")]
    Segments(Rc<crate::intl::segmenter::Segments>),
    /// Not callable: the text of a Segment Iterator, and which segment is next.
    #[cfg(feature = "intl")]
    SegmentIterator(Rc<crate::intl::segmenter::Segments>, Cell<u32>),
}

/// Cold payloads boxed out of [`Callable`], so every non-callable ordinary object does not pay
/// for the largest function variants inline.
#[derive(Clone)]
pub struct BoundCallable {
    pub(crate) target: Gc,
    pub(crate) this: Value,
    pub(crate) args: Vec<Value>,
}

pub struct NativeCallable {
    pub(crate) func: Rc<NativeClosure>,
}

#[derive(Clone)]
pub struct UserCallable {
    pub(crate) func: Rc<Function>,
    pub(crate) env: Env,
    /// The shared-loop closure a call enters directly, once resolved (null: not yet, or not
    /// direct). See `bytecode::shared::direct_closure`.
    pub(crate) direct: std::cell::Cell<*const u8>,
}

#[derive(Clone)]
pub struct WrappedShadowCallable {
    pub(crate) realm: usize,
    pub(crate) target: Box<Value>,
}

#[derive(Clone)]
pub struct WrappedCrossCallable {
    pub(crate) realm: usize,
    pub(crate) parent: usize,
    pub(crate) target: Box<Value>,
}

impl Callable {
    /// Whether this is a function behavior (neither `None` nor a non-callable slot variant).
    #[inline]
    pub(crate) fn is_fn(&self) -> bool {
        #[cfg(feature = "intl")]
        if matches!(self, Callable::Segments(_) | Callable::SegmentIterator(..)) {
            return false;
        }
        !matches!(
            self,
            Callable::None | Callable::Promise(_) | Callable::SplitView(_)
        )
    }

    pub(crate) fn user(func: Rc<Function>, env: Env) -> Callable {
        let _mem = crate::memstats::enter_refining(crate::memstats::Cat::Functions);
        Callable::User(Box::new(UserCallable {
            func,
            env,
            direct: std::cell::Cell::new(std::ptr::null()),
        }))
    }

    pub(crate) fn wrapped_shadow(realm: usize, target: Value) -> Callable {
        Callable::WrappedShadow(Rc::new(WrappedShadowCallable {
            realm,
            target: Box::new(target),
        }))
    }

    pub(crate) fn bound(target: Gc, this: Value, args: Vec<Value>) -> Callable {
        Callable::Bound(Box::new(BoundCallable { target, this, args }))
    }

    pub(crate) fn wrapped_cross(realm: usize, parent: usize, target: Value) -> Callable {
        Callable::WrappedCross(Box::new(WrappedCrossCallable {
            realm,
            parent,
            target: Box::new(target),
        }))
    }
}

/// Exotic internal-slot kind of a built-in object. A primitive wrapper's [[NumberData]] /
/// [[StringData]] / ... and an error's captured stack live in one hidden own entry
/// ([`EXOTIC_SLOT`]; private-keyed, so no reflection sees it), which keeps the tag one byte.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Exotic {
    None,
    Array,
    BoolWrap,
    NumWrap,
    StrWrap,
    SymWrap,
    BigIntWrap,
    /// An error object. Its slot carries the raw call-stack trace captured at construction
    /// (`undefined` when none), which the `stack` getter formats on first read (see
    /// `interpreter::stack_trace`). name/message live as ordinary properties, and the tag lets
    /// `Error.prototype.toString` / the test262 runner recognise an error cheaply.
    Error,
    /// An `arguments` exotic object (mapped index/parameter aliasing lives in
    /// `Interp::mapped_arguments`).
    Arguments,
    /// A lazy `String.prototype.split` result (see [`crate::split_view`]): an Array from the
    /// outside whose elements are sliced out of the source string on read. Its state lives in
    /// `call` ([`Callable::SplitView`]); its props hold only `length`. `ic_plain` is false and
    /// every `Exotic::Array` fast path misses it; any mutation or direct-props consumer first
    /// materializes it in place into an ordinary `Exotic::Array`.
    SplitView,
    /// A Date object. Its [[DateValue]] is stored in the common hidden exotic payload slot.
    Date,
    /// An object with a [`crate::embed::HostProxy`] that reads named properties the way
    /// [`Interp::read_prototype_first`](crate::interpreter::Interp::read_prototype_first) says.
    /// Its `ic_plain` is false.
    #[cfg_attr(not(feature = "embed"), allow(dead_code))]
    HostNamed,
}

impl Exotic {
    /// The spec's IsArray for a non-proxy object: an Array exotic object, including a lazy split
    /// view (which is one from the outside).
    #[inline]
    pub(crate) fn is_array(self) -> bool {
        matches!(self, Exotic::Array | Exotic::SplitView)
    }
}

/// The hidden own entry holding an exotic object's internal-slot value (see [`Exotic`]).
pub(crate) const EXOTIC_SLOT: &str = "#\u{0}exotic";

// `Object::drop_in_box` leaves the exotic tag (and the other plain fields) undropped.
const _: () = assert!(!std::mem::needs_drop::<Exotic>());

/// 72 bytes (96 allocated with the `Rc<RefCell<_>>` header).
pub struct Object {
    pub(crate) proto: Option<Gc>,
    pub(crate) props: Props,
    pub(crate) call: Callable,
    pub(crate) exotic: Exotic,
    pub(crate) extensible: bool,
    /// `false` for objects whose behavior lives in an interpreter side table — proxies, typed
    /// arrays, module namespaces — which the `exotic` tag can't reveal. Inline property/element
    /// caches check this byte on the receiver and take the checked path when clear, so ONE proxy
    /// existing somewhere doesn't disable the caches for every plain object in the program.
    pub(crate) ic_plain: Cell<bool>,
    /// The construct-time prototype handed to instances (`F.prototype`), cached for `new`.
    pub(crate) is_constructor: bool,
    /// The collector's scratch word (see [`lumen_vm::heap::GcScratch`]), kept in the padding
    /// after the flag bytes rather than in the box header.
    gc_internal: lumen_vm::heap::GcScratch,
}

impl Object {
    /// Fast teardown of a dying object whose property entries live in its box's inline slots
    /// and that has no call behavior — every literal, `new` instance, iterator result and small
    /// array: drops exactly the fields that own something (entries, element sidecar, shape,
    /// prototype) without the generic drop glue's per-field calls and `Callable` dispatch.
    /// Returns `false`, touching nothing, for any other object (the caller then runs the
    /// ordinary drop). Every other `Object` / `Props` field is plain data.
    ///
    /// # Safety
    /// `this` is a dying object's cell contents (strong count zero), dropped exactly once.
    #[inline(always)]
    pub(crate) unsafe fn drop_in_box(this: *mut Object) -> bool {
        let o = &mut *this;
        if !matches!(o.call, Callable::None) || !o.props.entries.drop_inline_entries() {
            return false;
        }
        if o.props.elems.is_present() {
            std::ptr::drop_in_place(std::ptr::addr_of_mut!(o.props.elems));
        }
        std::ptr::drop_in_place(std::ptr::addr_of_mut!(o.props.shape_rc));
        std::ptr::drop_in_place(std::ptr::addr_of_mut!(o.proto));
        true
    }

    /// Give this object an exotic kind together with its internal-slot value.
    pub(crate) fn set_exotic(&mut self, exotic: Exotic, payload: Option<Value>) {
        self.exotic = exotic;
        if let Some(v) = payload {
            self.props
                .insert(EXOTIC_SLOT, Property::data(v, false, false, false));
        }
    }

    /// The internal-slot value of a wrapper / error object (see [`Exotic`]).
    pub(crate) fn exotic_payload(&self) -> Option<Value> {
        match self.exotic {
            Exotic::None | Exotic::Array | Exotic::Arguments | Exotic::SplitView => None,
            _ => self.props.get(EXOTIC_SLOT).map(|p| p.value()),
        }
    }

    /// [[DateValue]] of a genuine Date object. A same-named public property is never a brand.
    pub(crate) fn date_value(&self) -> Option<f64> {
        if self.exotic != Exotic::Date {
            return None;
        }
        match self.exotic_payload() {
            Some(Value::Num(milliseconds)) => Some(milliseconds),
            _ => None,
        }
    }

    /// Update [[DateValue]] without changing the object's brand or prototype.
    pub(crate) fn set_date_value(&mut self, milliseconds: f64) {
        debug_assert_eq!(self.exotic, Exotic::Date);
        self.props.insert(
            EXOTIC_SLOT,
            Property::data(Value::Num(milliseconds), false, false, false),
        );
    }

    /// [[StringData]] of a String wrapper.
    pub(crate) fn str_wrap(&self) -> Option<crate::lstr::LStr> {
        if self.exotic != Exotic::StrWrap {
            return None;
        }
        match self.exotic_payload() {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }

    /// [[NumberData]] of a Number wrapper.
    pub(crate) fn num_wrap(&self) -> Option<f64> {
        if self.exotic != Exotic::NumWrap {
            return None;
        }
        match self.exotic_payload() {
            Some(Value::Num(n)) => Some(n),
            _ => None,
        }
    }

    /// [[BooleanData]] of a Boolean wrapper.
    pub(crate) fn bool_wrap(&self) -> Option<bool> {
        if self.exotic != Exotic::BoolWrap {
            return None;
        }
        match self.exotic_payload() {
            Some(Value::Bool(b)) => Some(b),
            _ => None,
        }
    }

    /// [[SymbolData]] of a Symbol wrapper.
    pub(crate) fn sym_wrap(&self) -> Option<Rc<SymbolData>> {
        if self.exotic != Exotic::SymWrap {
            return None;
        }
        match self.exotic_payload() {
            Some(Value::Sym(s)) => Some(s),
            _ => None,
        }
    }

    /// [[BigIntData]] of a BigInt wrapper.
    pub(crate) fn bigint_wrap(&self) -> Option<crate::bigint::JsBigInt> {
        if self.exotic != Exotic::BigIntWrap {
            return None;
        }
        match self.exotic_payload() {
            Some(Value::BigInt(n)) => Some(n),
            _ => None,
        }
    }

    pub(crate) fn new(proto: Option<Gc>) -> Gc {
        Self::new_with_capacity(proto, 0)
    }

    /// Allocate an ordinary object's named-property vector at its known final size. Constructor
    /// chunks derive a conservative straight-line field count, replacing the usual 1 → 2 → 4
    /// growth sequence with one exact allocation. The hint lives on shared code, not instances.
    ///
    /// Up to [`heap::INLINE_PROPS`] properties live in slots trailing the object's own box
    /// (one allocation per small object, and its fields on the object's cache lines).
    #[inline]
    pub(crate) fn new_with_capacity(proto: Option<Gc>, property_capacity: usize) -> Gc {
        if property_capacity <= heap::INLINE_PROPS_WIDE {
            let class = heap::SlotClass::inline_for(property_capacity);
            Self::alloc_in(proto, Props::new(), Exotic::None, class)
        } else {
            Self::new_with_parts(proto, Props::with_capacity(property_capacity), Exotic::None)
        }
    }

    /// A plain-data object instantiated from a compiler-proved literal template (see
    /// [`Props::instantiate_plain`]), its values written straight into the object's inline
    /// slots when they fit.
    #[inline]
    pub(crate) fn new_from_template<I>(proto: Option<Gc>, template: &Props, values: I) -> Gc
    where
        I: ExactSizeIterator<Item = Value>,
    {
        if template.fast_template(heap::INLINE_PROPS_WIDE) && values.len() == template.entries.len()
        {
            return Self::alloc_from_template_iter(template, proto, values);
        }
        if values.len() <= heap::INLINE_PROPS && template.can_instantiate_inline() {
            let obj = Self::alloc_in(
                proto,
                template.instantiate_shell(),
                Exotic::None,
                heap::SlotClass::inline_for(values.len()),
            );
            obj.borrow_mut().props.fill_plain(values);
            obj
        } else {
            Self::new_with_parts(proto, template.instantiate_plain(values), Exotic::None)
        }
    }

    /// **Fast allocation entry (JIT-callable).** A plain-data object instantiated from a
    /// literal / constructor template: `template`'s shape, `proto`, and the `n` values at `vals`
    /// as its writable/enumerable/configurable data properties, in shape order — one slab pop
    /// and direct stores into the box, with no `RefCell` borrow, no iterator and no re-checks.
    ///
    /// Ownership: `proto` is consumed (pass a clone); the `n` values are *moved* out of `vals`
    /// (the slots are left logically uninitialized — the caller must not drop them again, e.g.
    /// overwrite them without dropping, or forget them).
    ///
    /// # Safety
    /// `template.fast_template(heap::INLINE_PROPS_WIDE)` must hold (check it once, when the
    /// template is created or the site is compiled — a template never changes after that), `n`
    /// must equal the template's entry count, and `vals` must point at `n` initialized values.
    /// Must run on the thread that owns the current heap state, like every allocation.
    #[inline]
    #[allow(dead_code)] // JIT-facing entry; the JIT may not call it yet
    pub(crate) unsafe fn alloc_from_template(
        template: &Props,
        proto: Option<Gc>,
        vals: *mut Value,
        n: usize,
    ) -> Gc {
        debug_assert!(template.fast_template(heap::INLINE_PROPS_WIDE));
        debug_assert_eq!(n, template.entries.len());
        Self::alloc_from_template_iter(template, proto, (0..n).map(|k| std::ptr::read(vals.add(k))))
    }

    /// [`Object::alloc_from_template`] over an exact-size iterator (the interpreter's form).
    /// Safe: the preconditions are checked (cheaply) here.
    #[inline]
    pub(crate) fn alloc_from_template_iter<I>(template: &Props, proto: Option<Gc>, values: I) -> Gc
    where
        I: ExactSizeIterator<Item = Value>,
    {
        let n = template.entries.len();
        assert!(template.fast_template(heap::INLINE_PROPS_WIDE) && values.len() == n);
        let class = heap::SlotClass::inline_for(n);
        with_gc_state(|state| unsafe {
            let p = state.heap.alloc(class as usize);
            let slots = heap::inline_props(p);
            // Values first (moved in, no refcount traffic), then the header over them. A
            // panicking iterator could only leak the slot, never expose a half-built box: the
            // slot is not marked in use (weak word) until the header write.
            let mut k = 0;
            for v in values.take(n) {
                slots.add(k).write(Property {
                    packed: PackedValue::pack(v),
                    meta: PROP_WRITABLE | PROP_ENUMERABLE | PROP_CONFIGURABLE,
                });
                k += 1;
            }
            debug_assert_eq!(k, n);
            p.write(ObjCell::new(Object {
                proto,
                props: template.instantiate_inline_raw(slots, k, class.inline_cap()),
                call: Callable::None,
                exotic: Exotic::None,
                extensible: true,
                ic_plain: Cell::new(true),
                is_constructor: false,
                gc_internal: lumen_vm::heap::GcScratch::new(),
            }));
            Gc::from_raw(p)
        })
    }

    /// **Fast allocation entry (JIT-callable).** A fresh packed Array of the `n` values at
    /// `vals`, on `proto` (consumed; pass a clone of the realm's `Array.prototype`). With
    /// `n <= heap::ARRAY_SLOTS_MAX` (4) the array is one slab box: `length` in its inline
    /// slot and the elements in its in-box element slots, all direct stores. Longer arrays
    /// take the general path. The values are *moved* out of `vals`, as in
    /// [`Object::alloc_from_template`].
    ///
    /// # Safety
    /// `vals` must point at `n` initialized values, which the caller must not drop again.
    #[inline]
    #[allow(dead_code)] // JIT-facing entry; the JIT may not call it yet
    pub(crate) unsafe fn alloc_array(proto: Option<Gc>, vals: *mut Value, n: usize) -> Gc {
        Self::new_array_from_iter(proto, (0..n).map(|k| std::ptr::read(vals.add(k))))
    }

    /// The one-box array of [`Object::alloc_array`] over an exact-size iterator of at most
    /// [`heap::ARRAY_SLOTS_MAX`] values.
    #[inline]
    fn alloc_array_iter(proto: Option<Gc>, values: impl ExactSizeIterator<Item = Value>) -> Gc {
        let len = values.len();
        assert!(len <= heap::ARRAY_SLOTS_MAX);
        let shape = props::array_length_shape();
        with_gc_state(|state| unsafe {
            let class = heap::SlotClass::array_for(len);
            let p = state.heap.alloc(class as usize);
            let named = heap::inline_props(p);
            named.write(array_length(len));
            let elems = props::DenseStorage::write_in_box(
                heap::inline_dense(p),
                class.array_slots(),
                values,
            );
            p.write(ObjCell::new(Object {
                proto,
                props: Props::array_inline_raw(shape, named, heap::ARRAY_NAMED, elems),
                call: Callable::None,
                exotic: Exotic::Array,
                extensible: true,
                ic_plain: Cell::new(true),
                is_constructor: false,
                gc_internal: lumen_vm::heap::GcScratch::new(),
            }));
            Gc::from_raw(p)
        })
    }

    /// A fresh Array holding `values` as packed elements.
    #[inline]
    pub(crate) fn new_array_from_iter(
        proto: Option<Gc>,
        values: impl ExactSizeIterator<Item = Value>,
    ) -> Gc {
        let len = values.len();
        if len <= heap::ARRAY_SLOTS_MAX {
            return Self::alloc_array_iter(proto, values);
        }
        Self::new_array_parts(
            proto,
            Props::array_shell(),
            len,
            [array_length(len)],
            |d, slot, k| unsafe { d.adopt_in_box(slot, k, values) },
        )
    }

    /// [`Object::new_array_from_iter`] over an owned vector.
    #[inline]
    pub(crate) fn new_array_from_vec(proto: Option<Gc>, values: Vec<Value>) -> Gc {
        if values.len() <= heap::ARRAY_SLOTS_MAX {
            return Self::new_array_from_iter(proto, values.into_iter());
        }
        let len = values.len();
        let packed: Vec<PackedValue> = values.into_iter().map(PackedValue::pack).collect();
        Self::new_array_parts(
            proto,
            Props::array_shell(),
            len,
            [array_length(len)],
            |d, slot, _| unsafe { d.install_in_box(slot, props::PackedVec::from(packed)) },
        )
    }

    /// A new plain Array holding a copy of `src`'s packed plain elements `start..end`, or `None`
    /// when that run isn't all plain data elements in packed storage.
    pub(crate) fn slice_packed(src: &Object, start: usize, end: usize, proto: Gc) -> Option<Gc> {
        let run = src.props.clone_packed_run(start, end)?;
        Some(Self::new_array_from_packed(Some(proto), run))
    }

    /// A plain Array owning `packed` (plain data elements) as its storage, with no per-element
    /// conversion: the copy form of [`Object::new_array_from_vec`] for runs cloned straight out
    /// of another array's packed storage.
    fn new_array_from_packed(proto: Option<Gc>, packed: props::PackedVec) -> Gc {
        let len = packed.len();
        if len <= heap::ARRAY_SLOTS_MAX {
            return Self::new_array_from_iter(
                proto,
                packed
                    .iter()
                    .map(PackedValue::unpack)
                    .collect::<Vec<_>>()
                    .into_iter(),
            );
        }
        Self::new_array_parts(
            proto,
            Props::array_shell(),
            len,
            [array_length(len)],
            |d, slot, _| unsafe { d.install_in_box(slot, packed) },
        )
    }

    /// The `RegExp.prototype.exec` match array: packed captures plus the `index`, `input` and
    /// `groups` data properties, built directly in its final shape.
    pub(crate) fn new_exec_result(
        proto: Option<Gc>,
        values: impl ExactSizeIterator<Item = Value>,
        index: Value,
        input: Value,
        groups: Value,
    ) -> Gc {
        let len = values.len();
        let named = [
            array_length(len),
            Property::plain(index),
            Property::plain(input),
            Property::plain(groups),
        ];
        Self::new_array_parts(
            proto,
            Props::exec_result_shell(),
            len,
            named,
            |d, slot, k| unsafe { d.adopt_in_box(slot, k, values) },
        )
    }

    /// An Array around a shell map (see [`Props::array_shell`]): its named entries (in shape
    /// order) go into the box's inline slot (more spill to the heap) and `fill` installs its
    /// `len` elements in the box's sidecar area (followed by the given number of element
    /// slots), so a small array is one heap block.
    #[inline(always)]
    fn new_array_parts<const N: usize>(
        proto: Option<Gc>,
        shell: Props,
        len: usize,
        named: [Property; N],
        fill: impl FnOnce(&mut props::DenseStorage, *mut props::DenseBuffers, usize),
    ) -> Gc {
        let class = heap::SlotClass::array_for(len);
        let obj = Self::alloc_in(proto, shell, Exotic::Array, class);
        let bx = Gc::as_ptr(&obj) as *mut GcBox;
        {
            let mut b = obj.borrow_mut();
            b.props.entries.extend_exact(named.into_iter());
            // An array-class box: its sidecar area is unused until now.
            fill(
                &mut b.props.elems,
                heap::inline_dense(bx),
                class.array_slots(),
            );
        }
        obj
    }

    /// An object whose small named map copies `template` (descriptors included) into the box's
    /// inline slots — e.g. a RegExp's `lastIndex` — instead of cloning an entry buffer.
    #[inline]
    pub(crate) fn new_inline_copy(proto: Option<Gc>, template: &Props) -> Gc {
        let n = template.entries.len();
        if n > heap::INLINE_PROPS || !template.can_instantiate_inline() {
            return Self::new_with_parts(proto, template.clone(), Exotic::None);
        }
        let obj = Self::alloc_in(
            proto,
            template.instantiate_shell(),
            Exotic::None,
            heap::SlotClass::inline_for(n),
        );
        obj.borrow_mut()
            .props
            .entries
            .extend_exact(template.entries.iter().cloned());
        obj
    }

    /// An object with no own properties that is about to receive a whole map by assignment
    /// (a function object taking its template map): no inline slots, which it would never use.
    #[inline]
    pub(crate) fn new_bare(proto: Option<Gc>) -> Gc {
        Self::new_with_parts(proto, Props::new(), Exotic::None)
    }

    /// Allocate an object around an already-finalized property map. Literal fast paths can build
    /// the map from moved stack values before allocation, avoiding an empty map plus RefCell
    /// replacement on every object.
    #[inline]
    pub(crate) fn new_with_parts(proto: Option<Gc>, props: Props, exotic: Exotic) -> Gc {
        Self::alloc_in(proto, props, exotic, heap::SlotClass::Plain)
    }

    #[inline(always)]
    fn alloc_in(proto: Option<Gc>, props: Props, exotic: Exotic, class: heap::SlotClass) -> Gc {
        with_gc_state(|state| {
            gc_alloc(
                state,
                Object {
                    proto,
                    props,
                    call: Callable::None,
                    exotic,
                    extensible: true,
                    ic_plain: Cell::new(true),
                        is_constructor: false,
                    gc_internal: lumen_vm::heap::GcScratch::new(),
                },
                class,
            )
        })
    }
}

// The GC is a refcount-based cycle collector (lumen has no tracing GC). Every heap object lives
// in its interpreter's slab (`lumen_vm::heap::Heap`), which the collector walks to enumerate
// objects; the live count is maintained via Object::new / Drop. `Interp::gc_collect` reclaims
// objects referenced only by other (also-unreachable) objects — see `lumen_vm::collect`.

/// One interpreter's heap bookkeeping: the object registry, the live count, and the scope
/// registry (every `Scope` weakly, so the collector can see env-involving cycles).
///
/// A state belongs to the thread that created it, but it is *not* thread-local in the strict
/// sense: a coroutine body runs on a pooled worker thread (see `coroutine.rs`) and must allocate
/// into, and tombstone out of, the registry of the interpreter that spawned it — otherwise an
/// object born on the worker is invisible to the driver's collector, and an object dropped on the
/// worker tombstones a slot in the wrong registry, leaving the driver's slot dangling. The
/// coroutine's strict ping-pong handoff is what makes sharing the (non-`Sync`) cells sound: at any
/// instant exactly one of the threads that can reach this state is running.
pub(crate) struct GcState {
    /// The object slab and its counters (live objects, slab size, coroutine time), the latter
    /// shared with [`HeapStats`] handles.
    pub(crate) heap: lumen_vm::heap::Heap<Object>,
    scopes: RefCell<Vec<std::rc::Weak<RefCell<crate::interpreter::Scope>>>>,
    /// Every function the parser gave a lazy body, weakly: the collector's flush pass releases
    /// the bodies that went cold (see `Function::release_cold_body`). Dead entries are pruned by
    /// that pass; a `Weak` pins only the node's allocation, never a body.
    lazy_fns: RefCell<Vec<std::rc::Weak<crate::ast::Function>>>,
    /// `lazy_fns` length past which a registration prunes dead entries first.
    lazy_fns_next: Cell<usize>,
    /// Source bytes of the lazy bodies materialised since the last flush pass.
    body_bytes_since_flush: Cell<usize>,
    /// The object-shape transition tree for this heap (see [`props::ShapeTable`]): objects flow
    /// between the driver and its coroutine workers, so their shapes must resolve on either.
    pub(in crate::value) shapes: RefCell<props::ShapeTable>,
    /// See [`scope_epoch`]. Lives here, not in its own thread-local, because coroutine workers
    /// run on their driver's heap state.
    scope_epoch: Cell<u64>,
    /// The last serial handed to a new scope (see [`register_scope`]).
    scope_serial: Cell<u64>,
}

#[cfg(test)]
#[path = "value/heap_transfer_tests.rs"]
mod heap_transfer_tests;

// See the type-level comment: exclusivity comes from the coroutine handoff, not from these cells.
unsafe impl Send for GcState {}
unsafe impl Sync for GcState {}

impl GcState {
    pub(crate) fn new() -> Arc<GcState> {
        Arc::new(GcState {
            // SAFETY: the heap is placed in its `Arc` before it allocates.
            heap: unsafe { lumen_vm::heap::Heap::new() },
            scopes: RefCell::new(Vec::new()),
            lazy_fns: RefCell::new(Vec::new()),
            lazy_fns_next: Cell::new(LAZY_FNS_PRUNE_MIN),
            body_bytes_since_flush: Cell::new(0),
            shapes: RefCell::new(props::ShapeTable::new()),
            scope_epoch: Cell::new(0),
            scope_serial: Cell::new(0),
        })
    }

    /// Requires exclusive ownership of `other`; no realm may run on either
    /// heap until all side tables and prototypes have also been installed.
    #[cfg(feature = "parallel")]
    pub(crate) fn absorb(&self, other: &GcState) {
        let mut shapes = std::collections::HashMap::new();
        other.heap.for_each_live(|pointer| unsafe {
            (*(*pointer).as_ptr()).props.remap_shape(&mut shapes);
        });
        self.heap.absorb(&other.heap);
        self.scopes
            .borrow_mut()
            .append(&mut other.scopes.borrow_mut());
        self.lazy_fns
            .borrow_mut()
            .append(&mut other.lazy_fns.borrow_mut());
    }
}

lumen_vm::thread_state! {
    /// The state this thread allocates into. A driver thread owns its own; a coroutine worker
    /// points at its driver's for the duration of the job (`enter_gc_state`).
    struct GcTls: GcState = GcState::new();
}

#[inline(always)]
pub(in crate::value) fn with_gc_state<R>(f: impl FnOnce(&GcState) -> R) -> R {
    GcTls::with(f)
}

/// Run `f` on this thread's object heap (the collector's entry).
pub(crate) fn with_gc_heap<R>(f: impl FnOnce(&lumen_vm::heap::Heap<Object>) -> R) -> R {
    GcTls::with(|state| f(&state.heap))
}

/// Whether this thread's heap state is still reachable (false during thread-local teardown).
pub(crate) fn gc_state_alive() -> bool {
    GcTls::alive()
}

/// A handle to the state the current thread allocates into, for handing to a coroutine worker.
pub(crate) fn gc_state_handle() -> Arc<GcState> {
    GcTls::handle()
}

/// Make `state` the current thread's heap state, returning the previous one so the caller can
/// restore it. Only called at quiescent points (between coroutine jobs), when no object on this
/// thread is being allocated or dropped.
pub(crate) fn enter_gc_state(state: Arc<GcState>) -> Arc<GcState> {
    GcTls::swap(state)
}

/// Counts `elapsed` as coroutine time of the heap the calling thread runs on.
pub(crate) fn note_coroutine_time(elapsed: std::time::Duration) {
    let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
    with_gc_state(|state| state.heap.counters().add_coroutine_nanos(nanos));
}

/// A cheap, thread-safe view of one realm's heap: take it on the realm's own thread with
/// [`HeapStats::current`], then read it from anywhere (it derefs to
/// [`lumen_vm::heap::HeapStats`]: live objects, slab bytes, coroutine time). Every read is a few
/// relaxed atomic loads.
///
/// What it counts: objects in the realm's slab (including those allocated by its coroutine
/// bodies, which run on the realm's heap) and the slab chunks holding them. Not counted: strings,
/// element and property buffers past a box's inline slots, bytecode and native buffers, which
/// come from the process allocator, and the heaps of worker threads and child realms.
#[derive(Clone)]
pub struct HeapStats(lumen_vm::heap::HeapStats);

impl HeapStats {
    /// The heap the calling thread allocates into.
    pub fn current() -> HeapStats {
        HeapStats(with_gc_state(|state| state.heap.stats()))
    }
}

impl std::ops::Deref for HeapStats {
    type Target = lumen_vm::heap::HeapStats;
    fn deref(&self) -> &lumen_vm::heap::HeapStats {
        &self.0
    }
}

/// Number of live heap objects right now.
pub fn live_objects() -> i64 {
    with_gc_state(|state| state.heap.live_objects())
}

/// Visit every currently-live heap object in place. `f` must not allocate, free or drop a
/// handle to heap objects (cloning and dropping a clone it made is fine only while another
/// owner exists).
pub(crate) fn gc_for_each_live(f: impl FnMut(&Gc)) {
    with_gc_state(|state| state.heap.for_each_live_gc(f))
}

/// Strong handles to every currently-live heap object. Taking a handle only increments counts,
/// so no object can disappear mid-walk.
pub fn gc_snapshot() -> Vec<Gc> {
    with_gc_state(|state| state.heap.snapshot())
}

/// Whether a collection that freed a lot may drain the allocator's thread cache now: at most
/// once a second, so a program producing cyclic garbage continuously keeps its warm cache.
pub(crate) fn gc_allocator_trim_due() -> bool {
    thread_local! {
        static LAST: Cell<Option<std::time::Instant>> = const { Cell::new(None) };
    }
    once_a_second(&LAST)
}

fn once_a_second(last: &'static std::thread::LocalKey<Cell<Option<std::time::Instant>>>) -> bool {
    let now = std::time::Instant::now();
    last.with(|l| match l.get() {
        Some(t) if now.duration_since(t) < std::time::Duration::from_secs(1) => false,
        _ => {
            l.set(Some(now));
            true
        }
    })
}

/// A disposed-realm boundary will not immediately refill its empty parcel chunks.
pub(crate) fn gc_trim_quiescent_heap() {
    with_gc_state(|state| state.heap.trim(1));
}

/// Bytes returned by [`gc_release_unused_heap`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapRelease {
    /// Property and element buffer capacity given back by compacting live objects.
    pub slack_bytes: usize,
    /// Slab memory handed back to the system: empty chunks and whole free pages.
    pub slab_bytes: usize,
}

/// Shrink the heap-owned property and element buffers of every live object to their lengths.
/// Objects that are currently borrowed are skipped. Call only at a quiescent point. Returns the
/// bytes given back.
pub(crate) fn gc_compact_storage() -> usize {
    let mut bytes = 0;
    gc_for_each_live(|o| {
        if let Ok(mut obj) = o.try_borrow_mut() {
            bytes += obj.props.release_slack();
        }
    });
    bytes
}

/// For a host at a quiescent point after a collection: compact live objects' buffers, then hand
/// empty slab chunks and the free pages inside sparse ones back to the system.
pub(crate) fn gc_release_unused_heap() -> HeapRelease {
    let slack_bytes = gc_compact_storage();
    let slab_bytes = with_gc_state(|state| state.heap.release_unused());
    HeapRelease { slack_bytes, slab_bytes }
}

/// Slab memory currently handed back page by page (see `Heap::released_bytes`).
#[cfg(test)]
pub(crate) fn gc_released_slab_bytes() -> usize {
    with_gc_state(|state| state.heap.released_bytes())
}

/// Return empty slab chunks to the system once objects dying by reference count (no sweep,
/// e.g. a big array dropped) have left more than [`SPARE_CHUNKS`] of them empty for a while
/// (see `Heap::trim_if_emptied`). Polled from the interpreter's safe points.
#[inline]
pub(crate) fn gc_trim_emptied() {
    if with_gc_state(|state| state.heap.trim_if_emptied(SPARE_CHUNKS)) {
        #[cfg(not(target_arch = "wasm32"))]
        crate::fastalloc::release_free_pages();
    }
}

use lumen_vm::heap::SPARE_CHUNKS;

/// Make a pending purge of empty slab chunks due now.
#[cfg(test)]
pub(crate) fn gc_expire_purge_delay() {
    with_gc_state(|state| state.heap.expire_purge_delay());
}

/// Slab chunks currently mapped for this thread's heap.
#[cfg(test)]
pub(crate) fn gc_heap_chunks() -> usize {
    with_gc_state(|state| state.heap.chunk_count())
}

pub(crate) fn register_scope(e: &crate::interpreter::Env) {
    let serial = with_gc_state(|state| {
        state.scopes.borrow_mut().push(Rc::downgrade(e));
        let serial = state.scope_serial.get() + 1;
        state.scope_serial.set(serial);
        serial
    });
    e.borrow_mut().serial = serial;
}

/// The name-cache epoch: bumped by every structural mutation (insert/remove/clear) of a binding
/// map some cached name resolution walked through (see `VarMap::observe`). While it holds, a
/// cached environment's chain resolves every cached name to the same binding at the same
/// address. Creating a scope never bumps it: no cached chain can contain a scope that did not
/// exist when the entry was filled, and the scope serial rules out address reuse.
#[inline]
pub(crate) fn scope_epoch() -> u64 {
    with_gc_state(|state| state.scope_epoch.get())
}

#[inline]
pub(crate) fn bump_scope_epoch() {
    with_gc_state(|state| state.scope_epoch.set(state.scope_epoch.get() + 1));
}

/// Registered scope entries (live + not-yet-purged dead weaks).
pub(crate) fn scope_registry_len() -> usize {
    with_gc_state(|state| state.scopes.borrow().len())
}

/// Purge dead weak entries, returning the live count. A dead `Weak` still pins its `RcBox`
/// allocation, so an interpreter that churns through scopes without allocating many objects
/// (which is what arms the main GC) must prune on scope volume too — see `Interp::gc_check`.
pub(crate) fn scope_registry_prune() -> usize {
    with_gc_state(|state| {
        let mut reg = state.scopes.borrow_mut();
        reg.retain(|w| w.strong_count() > 0);
        reg.len()
    })
}

/// Purge dead entries, then run `f` on the registry (in registration, i.e. serial, order): every
/// entry's scope is alive for as long as nothing releases a handle.
pub(crate) fn scope_registry_with<R>(
    f: impl FnOnce(&[std::rc::Weak<RefCell<crate::interpreter::Scope>>]) -> R,
) -> R {
    with_gc_state(|state| {
        let mut reg = state.scopes.borrow_mut();
        reg.retain(|w| w.strong_count() > 0);
        f(&reg)
    })
}

/// Run `f` on the registry as left by the last [`scope_registry_with`], with no purge: valid
/// only while no scope has been released since.
pub(crate) fn scope_registry_view<R>(
    f: impl FnOnce(&[std::rc::Weak<RefCell<crate::interpreter::Scope>>]) -> R,
) -> R {
    with_gc_state(|state| f(&state.scopes.borrow()))
}

/// The live scopes (purging dead weak entries as it goes).
pub(crate) fn scope_snapshot() -> Vec<crate::interpreter::Env> {
    with_gc_state(|state| {
        let mut reg = state.scopes.borrow_mut();
        let mut live = Vec::with_capacity(reg.len());
        reg.retain(|w| match w.upgrade() {
            Some(e) => {
                live.push(e);
                true
            }
            None => false,
        });
        live
    })
}

/// Floor for the registry size that triggers a prune on registration.
const LAZY_FNS_PRUNE_MIN: usize = 4096;

/// A dead `Weak` pins its node's allocation, and code that mints functions without allocating
/// many objects (`new Function` / `eval` in a loop) may never trigger the collection whose flush
/// pass prunes them: registration prunes too, once the registry doubled since the last prune.
pub(crate) fn register_lazy_function(f: &Rc<crate::ast::Function>) {
    with_gc_state(|state| {
        let mut reg = state.lazy_fns.borrow_mut();
        if reg.len() >= state.lazy_fns_next.get() {
            reg.retain(|w| w.strong_count() > 0);
            state
                .lazy_fns_next
                .set(reg.len().saturating_mul(2).max(LAZY_FNS_PRUNE_MIN));
        }
        reg.push(Rc::downgrade(f));
    });
}

/// Source bytes of materialised lazy bodies that make the next safe point flush cold bodies
/// without waiting for a collection: a startup burst of first calls (each module initialiser
/// parses its body) otherwise holds tens of megabytes of AST until the object count triggers one.
const BODY_FLUSH_BYTES: usize = 2 << 20;

pub(crate) fn note_body_materialised(source_bytes: usize) {
    with_gc_state(|state| {
        let n = state.body_bytes_since_flush.get().saturating_add(source_bytes);
        state.body_bytes_since_flush.set(n);
    });
}

#[cfg(test)]
pub(crate) fn body_bytes_since_flush() -> usize {
    with_gc_state(|state| state.body_bytes_since_flush.get())
}

pub(crate) fn cold_body_flush_due() -> bool {
    with_gc_state(|state| state.body_bytes_since_flush.get() >= BODY_FLUSH_BYTES)
}

/// Release every registered function's body that no read touched since the previous pass, and
/// drop the entries of functions that died. A flat pass over the registry with no allocation:
/// the registry is one `Weak` per lazily-parsed function in the program (~100k for a large
/// bundle), and each entry costs a strong-count check plus one flag test. Returns the number of
/// bodies released.
pub(crate) fn flush_cold_lazy_bodies() -> usize {
    flush_lazy_bodies(false)
}

/// Release every registered function's body now, whether or not it was read since the last pass.
pub(crate) fn release_all_lazy_bodies() -> usize {
    flush_lazy_bodies(true)
}

fn flush_lazy_bodies(all: bool) -> usize {
    with_gc_state(|state| {
        state.body_bytes_since_flush.set(0);
        let mut reg = state.lazy_fns.borrow_mut();
        let mut released = 0;
        // Functions register before the one enclosing them, so walking backwards releases a
        // parent first and its dead children are then pruned in the same pass.
        for w in reg.iter().rev() {
            if let Some(f) = w.upgrade() {
                let freed = if all { f.release_body() } else { f.release_cold_body() };
                if freed {
                    released += 1;
                }
            }
        }
        reg.retain(|w| w.strong_count() > 0);
        state
            .lazy_fns_next
            .set(reg.len().saturating_mul(2).max(LAZY_FNS_PRUNE_MIN));
        released
    })
}

pub(crate) fn lazy_function_registry_len() -> usize {
    with_gc_state(|state| state.lazy_fns.borrow().len())
}

/// The element type of a TypedArray.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TaKind {
    I8,
    U8,
    U8Clamped,
    I16,
    U16,
    I32,
    U32,
    F16,
    F32,
    F64,
    I64,
    U64,
}

impl TaKind {
    /// The shared element format (`lumen_common::buffer`) this array kind stores.
    #[inline(always)]
    pub(crate) fn elem(self) -> ElemKind {
        match self {
            TaKind::I8 => ElemKind::I8,
            TaKind::U8 => ElemKind::U8,
            TaKind::U8Clamped => ElemKind::U8Clamped,
            TaKind::I16 => ElemKind::I16,
            TaKind::U16 => ElemKind::U16,
            TaKind::I32 => ElemKind::I32,
            TaKind::U32 => ElemKind::U32,
            TaKind::F16 => ElemKind::F16,
            TaKind::F32 => ElemKind::F32,
            TaKind::F64 => ElemKind::F64,
            TaKind::I64 => ElemKind::I64,
            TaKind::U64 => ElemKind::U64,
        }
    }
    #[inline(always)]
    pub fn elsize(self) -> usize {
        self.elem().size()
    }
    /// Whether elements are BigInt (BigInt64Array / BigUint64Array) rather than Number.
    #[inline(always)]
    pub(crate) fn is_bigint(self) -> bool {
        self.elem().is_64bit_int()
    }
    /// Constructor / prototype name, e.g. "Int8Array".
    pub(crate) fn name(self) -> &'static str {
        match self {
            TaKind::I8 => "Int8Array",
            TaKind::U8 => "Uint8Array",
            TaKind::U8Clamped => "Uint8ClampedArray",
            TaKind::I16 => "Int16Array",
            TaKind::U16 => "Uint16Array",
            TaKind::I32 => "Int32Array",
            TaKind::U32 => "Uint32Array",
            TaKind::F16 => "Float16Array",
            TaKind::F32 => "Float32Array",
            TaKind::F64 => "Float64Array",
            TaKind::I64 => "BigInt64Array",
            TaKind::U64 => "BigUint64Array",
        }
    }
    /// Read one little-endian element from `b` as a Number.
    #[inline(always)]
    pub(crate) fn read(self, b: &[u8]) -> f64 {
        buffer::load_f64(self.elem(), b, ByteOrder::Little)
    }
    /// Read one little-endian element from `b` as an exact integer.
    #[inline]
    pub(crate) fn read_int(self, b: &[u8]) -> i128 {
        buffer::load_int(self.elem(), b, ByteOrder::Little)
    }
    /// Store a Number into `out` (JS integer-conversion rules), little-endian.
    #[inline(always)]
    pub(crate) fn write(self, n: f64, out: &mut [u8]) {
        buffer::store_f64(self.elem(), n, out, ByteOrder::Little)
    }
    /// Store an integer (wrapping modulo 2^bits) into `out`, little-endian.
    #[inline]
    pub(crate) fn write_int(self, n: i128, out: &mut [u8]) {
        buffer::store_int_wrapping(self.elem(), n, out, ByteOrder::Little)
    }
}

/// A TypedArray view's internal state (the engine's `[[ViewedArrayBuffer]]`/`[[ByteOffset]]`/
/// `[[ArrayLength]]`/`[[TypedArrayName]]`). Stored in an `Interp` side table keyed by object ptr.
#[derive(Clone, Copy)]
pub struct TaInfo {
    /// Pointer of the backing ArrayBuffer object (key into `Interp::array_buffers`).
    pub buffer: usize,
    pub offset: usize,
    pub len: usize,
    pub kind: TaKind,
    /// Length-tracking view (created on a resizable buffer with no explicit length): its length is
    /// recomputed from the buffer's current size rather than fixed at `len`.
    pub track: bool,
}

impl Default for TaInfo {
    fn default() -> TaInfo {
        TaInfo { buffer: 0, offset: 0, len: 0, kind: TaKind::U8, track: false }
    }
}

/// How a property key relates to a TypedArray's integer-indexed exotic behavior.
pub enum TaIndex {
    /// A valid in-range element index.
    Element(usize),
    /// A canonical numeric key that isn't a valid index (inert: get→undefined, set/define→no-op,
    /// has→false, delete→true; never stored, never reaches the prototype).
    Exotic,
    /// An ordinary string/symbol key (handled by the normal property machinery).
    Ordinary,
}

/// A property descriptor. A data property uses `value`/`writable`; an accessor uses the boxed
/// getter/setter pair. The low bits of `meta` hold the four descriptor flags; its aligned upper
/// bits point to an accessor pair only for accessor properties. Thus ordinary properties are 32
/// bytes and allocate no metadata.
pub struct Property {
    packed: PackedValue,
    meta: usize,
}

/// The boxed getter/setter pair of an accessor property, shared copy-on-write by the clones of
/// one property: a closure that copies its realm's legacy descriptor bumps `owners` instead of
/// allocating a new accessor box. Each owner holds its own strong reference to `get` / `set` (the box's values
/// stand for `owners` references), so the cycle collector, which counts one edge per property
/// (`gc_edges`), sees exactly the references that exist.
#[repr(align(16))]
pub(crate) struct Accessors {
    pub get: Option<Value>,
    pub set: Option<Value>,
    owners: std::cell::Cell<usize>,
}

impl Accessors {
    /// A fresh single-owner box (its address, flag bits clear).
    fn boxed(get: Option<Value>, set: Option<Value>) -> usize {
        let ptr = Box::into_raw(Box::new(Accessors {
            get,
            set,
            owners: std::cell::Cell::new(1),
        })) as usize;
        debug_assert_eq!(ptr & PROP_FLAG_MASK, 0);
        ptr
    }
}

pub(crate) const PROP_ACCESSOR: usize = 1;
pub(crate) const PROP_WRITABLE: usize = 2;
pub(crate) const PROP_ENUMERABLE: usize = 4;
pub(crate) const PROP_CONFIGURABLE: usize = 8;
const PROP_FLAG_MASK: usize = 15;
/// A writable, enumerable, configurable data property (what every packed element is).
pub(crate) const PROP_PLAIN: usize = PROP_WRITABLE | PROP_ENUMERABLE | PROP_CONFIGURABLE;

impl Clone for Property {
    #[inline]
    fn clone(&self) -> Self {
        let flags = self.meta & PROP_FLAG_MASK;
        let ptr = self.meta & !PROP_FLAG_MASK;
        let meta = if ptr == 0 {
            flags
        } else {
            // Share the box: one more owner, and this owner's references (see `Accessors`).
            let acc = unsafe { &*(ptr as *const Accessors) };
            acc.owners.set(acc.owners.get() + 1);
            std::mem::forget(acc.get.clone());
            std::mem::forget(acc.set.clone());
            self.meta
        };
        Property {
            packed: self.packed.clone(),
            meta,
        }
    }
}

impl Drop for Property {
    #[inline(always)]
    fn drop(&mut self) {
        let ptr = self.meta & !PROP_FLAG_MASK;
        if ptr != 0 {
            // A closure's shared template accessors: leave the box inline (see `Accessors`).
            let acc = unsafe { &*(ptr as *const Accessors) };
            let n = acc.owners.get();
            if n > 1 {
                acc.owners.set(n - 1);
                unsafe {
                    drop(std::ptr::read(&acc.get));
                    drop(std::ptr::read(&acc.set));
                }
            } else {
                unsafe { drop_accessors(ptr) };
            }
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn drop_accessors(ptr: usize) {
    let acc = ptr as *mut Accessors;
    let n = (*acc).owners.get();
    if n > 1 {
        // Leave the shared box: drop this owner's references (the others keep theirs).
        (*acc).owners.set(n - 1);
        drop(std::ptr::read(&(*acc).get));
        drop(std::ptr::read(&(*acc).set));
    } else {
        drop(Box::from_raw(acc));
    }
}

impl Property {
    #[inline]
    pub(crate) fn data(
        value: Value,
        writable: bool,
        enumerable: bool,
        configurable: bool,
    ) -> Property {
        let meta = ((writable as usize) * PROP_WRITABLE) | ((enumerable as usize) * PROP_ENUMERABLE) | ((configurable as usize) * PROP_CONFIGURABLE);
        Property {
            packed: PackedValue::pack(value),
            meta,
        }
    }
    /// An accessor property (`accessor: true`, value `Undefined`, not writable).
    pub(crate) fn accessor_prop(
        get: Option<Value>,
        set: Option<Value>,
        enumerable: bool,
        configurable: bool,
    ) -> Property {
        let flags = PROP_ACCESSOR | ((enumerable as usize) * PROP_ENUMERABLE) | ((configurable as usize) * PROP_CONFIGURABLE);
        let ptr = Accessors::boxed(get, set);
        Property {
            packed: PackedValue::pack(Value::Undefined),
            meta: ptr | flags,
        }
    }
    #[inline]
    fn accessors(&self) -> Option<&Accessors> {
        let ptr = self.meta & !PROP_FLAG_MASK;
        (ptr != 0).then(|| unsafe { &*(ptr as *const Accessors) })
    }
    #[inline]
    fn accessors_mut(&mut self) -> Option<&mut Accessors> {
        let ptr = self.meta & !PROP_FLAG_MASK;
        if ptr == 0 {
            return None;
        }
        let acc = unsafe { &*(ptr as *const Accessors) };
        if acc.owners.get() > 1 {
            // Copy on write: detach this property from the shared box.
            let own = Accessors::boxed(acc.get.clone(), acc.set.clone());
            unsafe { drop_accessors(ptr) };
            self.meta = own | (self.meta & PROP_FLAG_MASK);
        }
        let ptr = self.meta & !PROP_FLAG_MASK;
        Some(unsafe { &mut *(ptr as *mut Accessors) })
    }
    #[inline]
    pub(crate) fn accessor(&self) -> bool {
        self.meta & PROP_ACCESSOR != 0
    }
    #[inline]
    pub(crate) fn writable(&self) -> bool {
        self.meta & PROP_WRITABLE != 0
    }
    #[inline]
    pub(crate) fn enumerable(&self) -> bool {
        self.meta & PROP_ENUMERABLE != 0
    }
    #[inline]
    pub(crate) fn configurable(&self) -> bool {
        self.meta & PROP_CONFIGURABLE != 0
    }
    fn set_flag(&mut self, flag: usize, value: bool) {
        if value {
            self.meta |= flag;
        } else {
            self.meta &= !flag;
        }
    }
    pub(crate) fn set_accessor(&mut self, value: bool) {
        if !value {
            self.clear_accessors();
        }
        self.set_flag(PROP_ACCESSOR, value);
    }
    pub(crate) fn set_writable(&mut self, value: bool) {
        self.set_flag(PROP_WRITABLE, value);
    }
    pub(crate) fn set_enumerable(&mut self, value: bool) {
        self.set_flag(PROP_ENUMERABLE, value);
    }
    pub(crate) fn set_configurable(&mut self, value: bool) {
        self.set_flag(PROP_CONFIGURABLE, value);
    }
    pub(crate) fn into_value(mut self) -> Value {
        self.take_value()
    }
    #[inline]
    pub(crate) fn value(&self) -> Value {
        self.packed.unpack()
    }
    /// `*dst = self.value()` when that takes no call; `false` having changed nothing otherwise.
    ///
    /// # Safety
    /// `dst` points to an initialized value.
    #[inline(always)]
    pub(crate) unsafe fn value_quick(&self, dst: *mut Value) -> bool {
        Value::unpack_quick(&self.packed, dst)
    }

    /// `*dst = self.value()`.
    ///
    /// # Safety
    /// `dst` points to an initialized value.
    #[inline(always)]
    pub(crate) unsafe fn value_to(&self, dst: *mut Value) {
        Value::unpack_to(&self.packed, dst);
    }
    /// `self.set_value((*v).clone())` when that takes no call; `false` having changed nothing
    /// otherwise.
    ///
    /// # Safety
    /// `v` points to an initialized value.
    #[inline(always)]
    pub(crate) unsafe fn set_quick(&mut self, v: *const Value) -> bool {
        let tag = (*v).tag();
        if tag > 4 && COUNTED >> tag & 1 == 0 {
            return false;
        }
        let old = self.packed.tag();
        let released = if old == PACK_OBJ {
            Value::release_words_quick(8, self.packed.payload())
        } else if old == PACK_STR {
            Value::release_words_quick(6, self.packed.payload())
        } else {
            old != PACK_BIGINT && old != PACK_SYM
        };
        if released {
            (*v).retain();
            std::ptr::write(&mut self.packed, PackedValue::pack(std::ptr::read(v)));
        }
        released
    }
    /// The number held by a data property, if any (no clone).
    #[inline]
    pub(crate) fn num_value(&self) -> Option<f64> {
        if self.accessor() {
            None
        } else {
            self.packed.as_num()
        }
    }
    /// Whether this is a writable, enumerable, configurable data property.
    #[inline]
    pub(crate) fn is_plain(&self) -> bool {
        self.meta == PROP_WRITABLE | PROP_ENUMERABLE | PROP_CONFIGURABLE
    }
    /// Whether this data property holds exactly the object `g` (no clone).
    #[inline]
    pub(crate) fn holds_obj(&self, g: &Gc) -> bool {
        !self.accessor() && self.packed.is_obj(g)
    }
    /// Whether this data property holds the object behind `w`.
    #[inline]
    pub(crate) fn holds_weak(&self, w: &WeakGc) -> bool {
        !self.accessor() && self.packed.obj_ptr().is_some_and(|p| std::ptr::eq(p, w.as_ptr()))
    }
    /// Whether this is a data property holding a native function whose code is `f`.
    pub(crate) fn is_native_method(&self, f: NativeFn) -> bool {
        !self.accessor()
            && matches!(self.value(), Value::Obj(o)
                if o.try_borrow().is_ok_and(|b| matches!(b.call, Callable::Native(g) if g as usize == f as usize)))
    }
    /// Whether this data property holds the object at `p` (no clone).
    #[inline]
    pub(crate) fn holds_obj_ptr(&self, p: *const ObjCell) -> bool {
        !self.accessor() && self.packed.obj_ptr() == Some(p)
    }
    /// The packed element word of a plain data property (holes included), or the property
    /// back when it needs its descriptor bits.
    #[inline]
    pub(crate) fn into_elem(self) -> Result<PackedValue, Property> {
        if self.meta != PROP_PLAIN {
            return Err(self);
        }
        let me = std::mem::ManuallyDrop::new(self);
        // SAFETY: the word's handle moves out of the forgotten property.
        Ok(unsafe { PackedValue::from_bits(me.packed.bits()) })
    }

    /// The plain data property for packed element word `w`.
    #[inline]
    pub(crate) fn from_elem(w: PackedValue) -> Property {
        Property {
            packed: w,
            meta: PROP_PLAIN,
        }
    }
    /// Overwrite a data property that holds a number with the number `n` (no drop needed).
    #[inline]
    pub(crate) fn set_num_over_num(&mut self, n: f64) {
        debug_assert!(self.packed.as_num().is_some() && !n.is_nan());
        // SAFETY: a non-NaN number word holds no handle.
        self.packed = unsafe { PackedValue::from_bits(n.to_bits()) };
    }
    #[inline]
    pub(crate) fn set_value(&mut self, value: Value) {
        self.packed = PackedValue::pack(value);
    }
    #[inline]
    pub(crate) fn replace_value(&mut self, value: Value) -> Value {
        let old = std::mem::replace(&mut self.packed, PackedValue::pack(value));
        old.into_value()
    }
    #[inline]
    pub(crate) fn take_value(&mut self) -> Value {
        self.replace_value(Value::Undefined)
    }
    #[inline]
    pub(crate) fn getter(&self) -> Option<&Value> {
        self.accessors().and_then(|a| a.get.as_ref())
    }
    #[inline]
    pub(crate) fn setter(&self) -> Option<&Value> {
        self.accessors().and_then(|a| a.set.as_ref())
    }
    pub(crate) fn set_getter(&mut self, g: Option<Value>) {
        if let Some(a) = self.accessors_mut() {
            a.get = g;
        } else if let Some(g) = g {
            let flags = self.meta & PROP_FLAG_MASK;
            self.meta = Accessors::boxed(Some(g), None) | flags;
        }
    }
    pub(crate) fn set_setter(&mut self, s: Option<Value>) {
        if let Some(a) = self.accessors_mut() {
            a.set = s;
        } else if let Some(s) = s {
            let flags = self.meta & PROP_FLAG_MASK;
            self.meta = Accessors::boxed(None, Some(s)) | flags;
        }
    }
    /// Drop the accessor pair (used when a define converts an accessor back to a data property).
    pub(crate) fn clear_accessors(&mut self) {
        let ptr = self.meta & !PROP_FLAG_MASK;
        if ptr != 0 {
            unsafe { drop_accessors(ptr) };
            self.meta &= PROP_FLAG_MASK;
        }
    }
    /// A default plain data property: writable, enumerable, configurable.
    #[inline]
    pub(crate) fn plain(value: Value) -> Property {
        Property::data(value, true, true, true)
    }
    /// A non-enumerable method/builtin property: writable + configurable, not enumerable.
    pub(crate) fn builtin(value: Value) -> Property {
        Property::data(value, true, false, true)
    }
}

pub(crate) mod gc_edges;
mod heap;
pub(crate) mod memwalk;
pub(crate) use heap::CLASS_NAMES as SLOT_CLASS_NAMES;
mod props;
pub(crate) use props::FnMaps;
pub use props::Props;
pub(crate) use props::{bump_proto_epoch, fn_key, proto_epoch, shape_table_census};

/// Shared shapes alive in the shape table (for the memory report).
pub(crate) fn shape_count() -> usize {
    shape_table_census().shapes
}
#[cfg(feature = "jit")]
pub(crate) use props::{MIRROR_ALL_I32, MIRROR_HOLE, MIRROR_OK, jit_props_layout, jit_shared_shape, proto_epoch_addr};
pub(crate) use props::{intern_key, key_value};

/// A canonical array-index property key (`"0"`, `"42"` — decimal, no leading zeros, fits u32).
#[inline(always)]
pub(crate) fn canonical_index(k: &str) -> Option<u32> {
    let bytes = k.as_bytes();
    let &first = bytes.first()?;
    // Named properties dominate. Reject them after one byte instead of setting up the full
    // iterator/parser path; this function sits in every generic property lookup.
    if !first.is_ascii_digit() {
        return None;
    }
    if first == b'0' {
        return (bytes.len() == 1).then_some(0);
    }
    if !bytes[1..].iter().all(u8::is_ascii_digit) {
        return None;
    }
    k.parse::<u32>().ok().filter(|&n| n != u32::MAX)
}

/// Convenience: define a plain own data property by key/value.
pub fn set_data(obj: &Gc, key: &str, value: Value) {
    obj.borrow_mut().props.insert(key, Property::plain(value));
}

/// Convenience: define a non-enumerable builtin property by key/value.
pub fn set_builtin(obj: &Gc, key: &str, value: Value) {
    obj.borrow_mut().props.insert(key, Property::builtin(value));
}

// ----- layout facts for the JIT's inline reads (`bytecode::shared::emit::layout`) ------------

/// Byte offset of a [`Property`]'s NaN-boxed value word.
#[cfg(feature = "jit")]
pub(crate) const PROPERTY_PACKED_OFFSET: usize = std::mem::offset_of!(Property, packed);
/// Byte offset of a [`Property`]'s flag / accessor-pointer word.
#[cfg(feature = "jit")]
pub(crate) const PROPERTY_META_OFFSET: usize = std::mem::offset_of!(Property, meta);

/// An Array's own `length` data property (writable, non-enumerable, non-configurable).
#[inline]
fn array_length(len: usize) -> Property {
    Property::data(Value::Num(len as f64), true, false, false)
}
