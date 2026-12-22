//! The value layout contract every language's `Value` enum follows, and 8-byte NaN-boxed slots
//! ([`Packed`]) generic over a per-language tag table ([`PackSpec`]). See docs/lumen-vm.md.
//!
//! # Layout contract
//!
//! A language's `Value` is 16 bytes: the tag byte at offset 0 and every payload at offset 8. On
//! 64-bit hosts that is `repr(u8)` with fixed discriminants (a `bool` then sits at byte 1); 32-bit
//! hosts use `repr(C, u8)`, whose payload union is aligned like `f64`, so 4-byte handles (and a
//! `bool`) also sit at byte 8. Handles are one pointer wide and refcounted, so cloning one is a
//! count increment that returns the same pointer. Bytes 12..16 of a handle on a 32-bit host are
//! padding: read handles pointer-wide.
//!
//! A language states this with `unsafe impl VmValue` and checks it at compile time with
//! [`assert_value_layout!`](crate::assert_value_layout).
//!
//! # Packing
//!
//! A packed word is a number's raw bits (every NaN canonicalised to [`CANON_NAN`]) or a tag in
//! the top 16 bits over a 48-bit payload: nothing for an immediate, the `bool` in bit 0, or a
//! handle's address. A language lists its tags once with [`pack_spec!`](crate::pack_spec).

use std::marker::PhantomData;
use std::mem::{ManuallyDrop, MaybeUninit};

/// Size of every language's `Value`.
pub const VALUE_SIZE: usize = 16;
/// Offset of the tag byte in a `Value`.
pub const VALUE_TAG_OFFSET: usize = 0;
/// Offset of the f64 / handle payload in a `Value`.
pub const VALUE_PAYLOAD_OFFSET: usize = 8;
/// Offset of a `bool` payload's byte: byte 1 under 64-bit hosts' `repr(u8)`, the payload byte
/// under 32-bit hosts' `repr(C, u8)`.
#[cfg(target_pointer_width = "64")]
pub const VALUE_BOOL_OFFSET: usize = 1;
/// Offset of a `bool` payload's byte: byte 1 under 64-bit hosts' `repr(u8)`, the payload byte
/// under 32-bit hosts' `repr(C, u8)`.
#[cfg(not(target_pointer_width = "64"))]
pub const VALUE_BOOL_OFFSET: usize = 8;

/// The payload bits of a packed word.
pub const PAYLOAD_MASK: u64 = 0x0000_ffff_ffff_ffff;
/// The one NaN a packed number can hold.
pub const CANON_NAN: u64 = 0x7ff8_0000_0000_0000;
/// A packed tag is the word's top 16 bits.
pub const TAG_SHIFT: u32 = 48;

/// The `Value` layout as a JIT front end reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueLayoutInfo {
    pub size: usize,
    pub tag_offset: usize,
    pub payload_offset: usize,
    pub bool_offset: usize,
    /// Bytes of a handle payload (a pointer).
    pub handle_size: usize,
}

/// The layout every language's `Value` has on this target.
pub const VALUE_LAYOUT: ValueLayoutInfo = ValueLayoutInfo {
    size: VALUE_SIZE,
    tag_offset: VALUE_TAG_OFFSET,
    payload_offset: VALUE_PAYLOAD_OFFSET,
    bool_offset: VALUE_BOOL_OFFSET,
    handle_size: std::mem::size_of::<usize>(),
};

/// A language's packed-word encoding as a JIT front end reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackLayoutInfo {
    /// Bytes of a packed word.
    pub word_size: usize,
    pub payload_mask: u64,
    pub tag_shift: u32,
    pub canon_nan: u64,
    /// The word of an absent slot.
    pub hole: u64,
    /// Packed tag bits indexed by `Value` tag; 0 at the number tag.
    pub by_tag: &'static [u64],
    pub bool_tag: u8,
    pub num_tag: u8,
}

/// A language's `Value` enum following the layout contract (see the module docs).
///
/// # Safety
/// The type is 16 bytes with the tag byte at offset 0 and every payload at offset 8 (a `bool` at
/// [`VALUE_BOOL_OFFSET`]); every handle payload is one pointer wide and its clone is a count
/// increment returning the same pointer; tag 0 is a variant without payload that needs no drop.
pub unsafe trait VmValue: Sized {
    /// The tag of the `bool` variant.
    const BOOL_TAG: u8;
    /// The offset of a `bool`'s byte: [`VALUE_BOOL_OFFSET`], or 1 for a `repr(u8)` type on a
    /// 32-bit host (its handles then need 8-byte alignment, see `heap::GcPayload::HandleAlign`).
    const BOOL_OFFSET: usize = VALUE_BOOL_OFFSET;
}

/// Compile-time checks of the layout contract for a `Value` type: its size and alignment, a
/// number's payload at offset 8 and a `bool`'s byte at [`VALUE_BOOL_OFFSET`].
///
/// ```ignore
/// lumen_vm::assert_value_layout!(Value, num: Value::Num(-1.5), bool: Value::Bool(true));
/// ```
#[macro_export]
macro_rules! assert_value_layout {
    ($V:ty, num: $num:expr, bool: $bool:expr $(,)?) => {
        const _: () = {
            assert!(::std::mem::size_of::<$V>() == $crate::value::VALUE_SIZE);
            assert!(::std::mem::align_of::<$V>() == 8);
            // SAFETY: `$V` is 16 bytes (checked above); the probes only read initialised bytes.
            let (num, bool): ($V, $V) = ($num, $bool);
            let n = unsafe { ::std::mem::transmute::<$V, [::std::mem::MaybeUninit<u8>; 16]>(num) };
            let b = unsafe { ::std::mem::transmute::<$V, [::std::mem::MaybeUninit<u8>; 16]>(bool) };
            assert!($crate::value::probe_num(&n) == (-1.5f64).to_bits());
            let (tag, set) = $crate::value::probe_bool(&b, <$V as $crate::value::VmValue>::BOOL_OFFSET);
            assert!(tag == <$V as $crate::value::VmValue>::BOOL_TAG && set);
        };
    };
}

/// The payload word of a `Value` probe holding the number `-1.5` (see [`assert_value_layout!`]).
#[doc(hidden)]
pub const fn probe_num(bytes: &[MaybeUninit<u8>; 16]) -> u64 {
    let mut w = 0u64;
    let mut i = 0;
    while i < 8 {
        // SAFETY: a number's payload bytes are initialised.
        w |= (unsafe { bytes[VALUE_PAYLOAD_OFFSET + i].assume_init() } as u64) << (8 * i);
        i += 1;
    }
    w
}

/// The tag and `bool` of a `Value` probe holding `true` (see [`assert_value_layout!`]).
#[doc(hidden)]
pub const fn probe_bool(bytes: &[MaybeUninit<u8>; 16], offset: usize) -> (u8, bool) {
    // SAFETY: the tag byte and a bool's byte are initialised.
    unsafe {
        (
            bytes[VALUE_TAG_OFFSET].assume_init(),
            bytes[offset].assume_init() == 1,
        )
    }
}

/// A `Value` from its two words: the tag byte (plus a `bool` payload in byte 1) and the payload
/// (a handle's pointer zero-extended, or a number's bits).
///
/// # Safety
/// `tag`/`payload` must spell a valid `V` whose payload handle (if any) the caller owns.
#[inline(always)]
pub unsafe fn from_words<V: VmValue>(tag: u64, payload: u64) -> V {
    const { assert!(cfg!(target_endian = "little") && std::mem::size_of::<V>() == VALUE_SIZE) };
    // 32-bit hosts keep a `bool` at byte 8 with every other payload.
    #[cfg(target_pointer_width = "32")]
    let (tag, payload) = if tag & 0xff == V::BOOL_TAG as u64 {
        (V::BOOL_TAG as u64, (tag >> 8) & 1)
    } else {
        (tag, payload)
    };
    // One vector register: wherever the value is then stored (a returned `Value`, a push), it
    // is one 16-byte store. Two word stores make the next full-width load miss forwarding.
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::_mm_set_epi64x;
        std::mem::transmute_copy::<std::arch::x86_64::__m128i, V>(&_mm_set_epi64x(
            payload as i64,
            tag as i64,
        ))
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::mem::transmute_copy::<[u64; 2], V>(&[tag, payload])
}

/// Move the `Value` out of `*p` (leaving tag 0) with two word loads. JIT code stores a value's
/// tag and payload separately, and a single 16-byte reload of such a slot can't be
/// store-forwarded (see [`push`]); two 8-byte loads can.
///
/// # Safety
/// `p` must point to a valid, owned `V`.
#[inline(always)]
pub unsafe fn take_words<V: VmValue>(p: *mut V) -> V {
    const { assert!(std::mem::size_of::<V>() == VALUE_SIZE) };
    let w = p as *mut u64;
    let (tag, payload) = (
        std::ptr::read_volatile(w),
        std::ptr::read_volatile(w.add(1)),
    );
    std::ptr::write_volatile(w, 0);
    // Raw words, not `from_words`: on 32-bit hosts a `bool` is already at byte 8.
    std::mem::transmute_copy::<[u64; 2], V>(&[tag, payload])
}

/// `out.push(v)` as one full-width store. `Vec::push` keeps the value in a stack temporary
/// across its grow check and then copies it with one 16-byte load, which can't be forwarded
/// from the separate tag and payload stores that built it: every push stalls for the stores to
/// retire (about 7 ns). Moving the bits out first lets them stay in registers.
#[inline(always)]
pub fn push<V: VmValue>(out: &mut Vec<V>, v: V) {
    const { assert!(std::mem::size_of::<V>() == VALUE_SIZE) };
    // SAFETY: `V` is 16 bytes; the bits keep the value's ownership and are written back below.
    let bits: MaybeUninit<[u64; 2]> =
        unsafe { std::mem::transmute_copy::<V, MaybeUninit<[u64; 2]>>(&ManuallyDrop::new(v)) };
    if out.len() == out.capacity() {
        grow(out);
    }
    unsafe {
        let n = out.len();
        out.as_mut_ptr()
            .add(n)
            .cast::<MaybeUninit<[u64; 2]>>()
            .write(bits);
        out.set_len(n + 1);
    }
}

#[cold]
#[inline(never)]
fn grow<V>(out: &mut Vec<V>) {
    out.reserve(1);
}

/// A language's NaN-box tag table. Implement it with [`pack_spec!`](crate::pack_spec), which
/// writes every method below from the table.
///
/// # Safety
/// Every tag is a NaN pattern with an empty payload above [`CANON_NAN`] (so no number word is a
/// tag); `pack` moves a value's handle into its word and the other methods treat a handle word
/// as owning exactly that one reference.
pub unsafe trait PackSpec: Sized + 'static {
    type Value: VmValue;
    /// The word of an absent slot (a hole).
    const HOLE: u64;
    /// The encoding, for the JIT.
    const LAYOUT: PackLayoutInfo;

    /// The word for `value`, taking ownership of its handle.
    fn pack(value: Self::Value) -> u64;
    /// Whether `tag` (a word's bits above the payload) is one of the table's tags.
    fn is_tag(tag: u64) -> bool;
    /// Whether `bits` holds a counted handle.
    fn is_handle(bits: u64) -> bool;
    /// The `Value` words of `bits`, the handle's ownership moving to them.
    fn value_words(bits: u64) -> (u64, u64);
    /// The `Value` words of `bits` with the handle cloned for them.
    ///
    /// # Safety
    /// `bits` is a live word.
    unsafe fn clone_value_words(bits: u64) -> (u64, u64);
    /// One more reference to the handle in `bits`, if it holds one.
    ///
    /// # Safety
    /// `bits` is a live word.
    unsafe fn clone_handle(bits: u64);
    /// Release the handle in `bits`, if it holds one.
    ///
    /// # Safety
    /// `bits` owns its handle, which is not used again.
    unsafe fn drop_handle(bits: u64);
}

/// The packed word of the number `v` (NaN canonicalised).
#[inline(always)]
pub fn num_word(v: f64) -> u64 {
    if v.is_nan() {
        CANON_NAN
    } else {
        v.to_bits()
    }
}

/// The payload word of a one-pointer handle, taking ownership of it. Every handle is one pointer
/// (on 32-bit hosts it may be 8 bytes with the pointer first, see heap::GcPayload::HandleAlign)
/// and its address fits the 48-bit payload (user-space pointers on every supported target).
///
/// # Safety
/// `T` is a one-pointer handle.
#[inline(always)]
pub unsafe fn into_word<T>(value: T) -> u64 {
    const { assert!(handle_sized::<T>()) };
    let word = std::mem::transmute_copy::<T, usize>(&ManuallyDrop::new(value)) as u64;
    debug_assert_eq!(
        word & !PAYLOAD_MASK,
        0,
        "pointer does not fit NaN-box payload"
    );
    word
}

/// The payload of `bits` as a `T` the caller takes ownership of.
///
/// # Safety
/// `bits` holds a `T` handle.
#[inline(always)]
pub unsafe fn read_word<T>(bits: u64) -> T {
    const { assert!(handle_sized::<T>()) };
    let word = (bits & PAYLOAD_MASK) as usize;
    if std::mem::size_of::<T>() == std::mem::size_of::<usize>() {
        return std::mem::transmute_copy::<usize, T>(&word);
    }
    let mut out = std::mem::MaybeUninit::<T>::zeroed();
    out.as_mut_ptr().cast::<usize>().write(word);
    out.assume_init()
}

const fn handle_sized<T>() -> bool {
    let n = std::mem::size_of::<T>();
    n == std::mem::size_of::<usize>() || (cfg!(not(target_pointer_width = "64")) && n == 8)
}

/// A clone of the `T` handle in `bits`.
///
/// # Safety
/// `bits` holds a live `T` handle.
#[inline(always)]
pub unsafe fn clone_word<T: Clone>(bits: u64) -> T {
    let value = ManuallyDrop::new(read_word::<T>(bits));
    T::clone(&value)
}

/// The `T` handle in `bits` after a refcount increment, as its bit pattern (owned by the caller).
///
/// # Safety
/// `bits` holds a live `T` handle.
#[inline(always)]
pub unsafe fn clone_bits<T: Clone>(bits: u64) -> u64 {
    let value = ManuallyDrop::new(clone_word::<T>(bits));
    std::mem::transmute_copy::<T, usize>(&value) as u64
}

/// Release the `T` handle in `bits`.
///
/// # Safety
/// `bits` owns a `T` handle, which is not used again.
#[inline(always)]
pub unsafe fn drop_word<T>(bits: u64) {
    drop(read_word::<T>(bits));
}

/// Whether `tags` is a valid tag set: NaN patterns with an empty payload above [`CANON_NAN`],
/// pairwise distinct.
pub const fn valid_tags(tags: &[u64]) -> bool {
    let mut i = 0;
    while i < tags.len() {
        let t = tags[i];
        if t & PAYLOAD_MASK != 0 || (t >> TAG_SHIFT) & 0x7fff <= CANON_NAN >> TAG_SHIFT {
            return false;
        }
        let mut j = i + 1;
        while j < tags.len() {
            if tags[j] == t {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// Packed tags indexed by `Value` tag (0 where none), from `(value tag, packed tag)` pairs.
#[doc(hidden)]
pub const fn tags_by_value_tag<const N: usize>(pairs: &[(u8, u64)]) -> [u64; N] {
    let mut out = [0u64; N];
    let mut i = 0;
    while i < pairs.len() {
        out[pairs[i].0 as usize] = pairs[i].1;
        i += 1;
    }
    out
}

/// One more than the largest `Value` tag in `tags`.
#[doc(hidden)]
pub const fn tag_count(tags: &[u8]) -> usize {
    let mut n = 0;
    let mut i = 0;
    while i < tags.len() {
        if tags[i] as usize >= n {
            n = tags[i] as usize + 1;
        }
        i += 1;
    }
    n
}

/// Declare a language's NaN-box tag table: an uninhabited marker type implementing
/// [`PackSpec`] for its `Value` enum. Every variant appears exactly once (the generated
/// matches are exhaustive), with its `Value` tag and, except for the number, its packed tag
/// (a constant path, used as a match pattern).
///
/// ```ignore
/// lumen_vm::pack_spec! {
///     pub(crate) enum JsPack for Value {
///         hole: PACK_EMPTY,
///         immediates: { Undefined = 0 => PACK_UNDEFINED, Empty = 1 => PACK_EMPTY },
///         bool: Bool = 3 => PACK_BOOL,
///         number: Num = 4,
///         handles: { Str(LStr) = 6 => PACK_STR, Obj(Gc) = 8 => PACK_OBJ },
///         // Optional: a faster test equivalent to "the tag is a handle tag".
///         is_handle: |bits| { ... },
///     }
/// }
/// ```
#[macro_export]
macro_rules! pack_spec {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident for $V:ident {
            hole: $hole:path,
            immediates: { $( $imm:ident = $imm_tag:literal => $imm_pack:path ),* $(,)? },
            bool: $bool:ident = $bool_tag:literal => $bool_pack:path,
            number: $num:ident = $num_tag:literal,
            handles: { $( $h:ident($T:ty) = $h_tag:literal => $h_pack:path ),* $(,)? }
            $(, is_handle: |$b:ident| $is_handle:block )?
            $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis enum $name {}

        impl $name {
            const TAG_COUNT: usize =
                $crate::value::tag_count(&[$($imm_tag,)* $bool_tag, $num_tag, $($h_tag,)*]);
            /// Packed tags indexed by `Value` tag (0 at the number tag).
            $vis const BY_TAG: [u64; $name::TAG_COUNT] = $crate::value::tags_by_value_tag(&[
                $(($imm_tag, $imm_pack),)* ($bool_tag, $bool_pack), $(($h_tag, $h_pack),)*
            ]);
        }

        const _: () = {
            assert!($crate::value::valid_tags(&[$($imm_pack,)* $bool_pack, $($h_pack,)*]));
            assert!($bool_tag == <$V as $crate::value::VmValue>::BOOL_TAG);
            assert!(
                $name::TAG_COUNT == [$($imm_tag,)* $bool_tag, $num_tag, $($h_tag,)*].len(),
                "Value tags must be dense from 0"
            );
        };

        unsafe impl $crate::value::PackSpec for $name {
            type Value = $V;
            const HOLE: u64 = $hole;
            const LAYOUT: $crate::value::PackLayoutInfo = $crate::value::PackLayoutInfo {
                word_size: 8,
                payload_mask: $crate::value::PAYLOAD_MASK,
                tag_shift: $crate::value::TAG_SHIFT,
                canon_nan: $crate::value::CANON_NAN,
                hole: $hole,
                by_tag: &$name::BY_TAG,
                bool_tag: $bool_tag,
                num_tag: $num_tag,
            };

            #[inline(always)]
            fn pack(value: $V) -> u64 {
                match value {
                    $( $V::$imm => $imm_pack, )*
                    $V::$bool(v) => $bool_pack | v as u64,
                    $V::$num(v) => $crate::value::num_word(v),
                    $( $V::$h(v) => $h_pack | unsafe { $crate::value::into_word::<$T>(v) }, )*
                }
            }

            #[inline(always)]
            fn is_tag(tag: u64) -> bool {
                matches!(tag, $($imm_pack |)* $bool_pack $(| $h_pack)*)
            }

            #[inline(always)]
            #[allow(unreachable_code)]
            fn is_handle(bits: u64) -> bool {
                $( let $b = bits; return $is_handle; )?
                matches!(bits & !$crate::value::PAYLOAD_MASK, $($h_pack)|*)
            }

            #[inline(always)]
            fn value_words(bits: u64) -> (u64, u64) {
                match bits & !$crate::value::PAYLOAD_MASK {
                    $( $imm_pack => ($imm_tag, 0), )*
                    $bool_pack => ($bool_tag | (bits & 1) << 8, 0),
                    $( $h_pack => ($h_tag, bits & $crate::value::PAYLOAD_MASK), )*
                    _ => ($num_tag, bits),
                }
            }

            #[inline(always)]
            unsafe fn clone_value_words(bits: u64) -> (u64, u64) {
                match bits & !$crate::value::PAYLOAD_MASK {
                    $( $imm_pack => ($imm_tag, 0), )*
                    $bool_pack => ($bool_tag | (bits & 1) << 8, 0),
                    $( $h_pack => ($h_tag, unsafe { $crate::value::clone_bits::<$T>(bits) }), )*
                    _ => ($num_tag, bits),
                }
            }

            #[inline(always)]
            unsafe fn clone_handle(bits: u64) {
                match bits & !$crate::value::PAYLOAD_MASK {
                    $( $h_pack => ::std::mem::forget(unsafe {
                        $crate::value::clone_word::<$T>(bits)
                    }), )*
                    _ => {}
                }
            }

            #[inline(always)]
            unsafe fn drop_handle(bits: u64) {
                match bits & !$crate::value::PAYLOAD_MASK {
                    $( $h_pack => unsafe { $crate::value::drop_word::<$T>(bits) }, )*
                    _ => {}
                }
            }
        }
    };
}

/// An 8-byte NaN-boxed value: a number's bits or a tagged immediate / handle (see [`PackSpec`]).
/// It owns its handle: dropping the word releases it, cloning counts a reference.
#[repr(transparent)]
pub struct Packed<P: PackSpec>(u64, PhantomData<fn() -> P>);

impl<P: PackSpec> Packed<P> {
    /// The word `bits`, taking over the handle it holds.
    ///
    /// # Safety
    /// `bits` is a valid word for `P` that owns its handle (or holds none).
    #[inline(always)]
    pub const unsafe fn from_bits(bits: u64) -> Self {
        Packed(bits, PhantomData)
    }

    #[inline(always)]
    pub fn pack(value: P::Value) -> Self {
        Packed(P::pack(value), PhantomData)
    }

    /// The bits above the payload (a tag, or a number's top bits).
    #[inline(always)]
    pub fn tag(&self) -> u64 {
        self.0 & !PAYLOAD_MASK
    }

    #[inline(always)]
    pub fn payload(&self) -> u64 {
        self.0 & PAYLOAD_MASK
    }

    #[inline(always)]
    pub fn bits(&self) -> u64 {
        self.0
    }

    /// The number held, if any (no handle is touched).
    #[inline(always)]
    pub fn as_num(&self) -> Option<f64> {
        if P::is_tag(self.tag()) {
            None
        } else {
            Some(f64::from_bits(self.0))
        }
    }

    /// The handle held under `tag`, borrowed (no refcount traffic).
    ///
    /// # Safety
    /// `tag` is a handle tag of `P` whose handles are `T`s.
    #[inline(always)]
    pub unsafe fn handle<T>(&self, tag: u64) -> Option<ManuallyDrop<T>> {
        (self.tag() == tag).then(|| ManuallyDrop::new(read_word::<T>(self.0)))
    }

    /// Whether this holds exactly the handle word `word` under `tag` (no refcount traffic).
    #[inline(always)]
    pub fn holds_word(&self, tag: u64, word: u64) -> bool {
        self.tag() == tag && self.0 & PAYLOAD_MASK == word
    }

    /// The value, its handle cloned.
    #[inline(always)]
    pub fn unpack(&self) -> P::Value {
        // Built as two words and converted at once: a per-variant enum construction stores
        // the tag byte and the payload separately into a temporary, and the 16-byte copy out
        // of it then stalls on store forwarding (see `push`).
        // SAFETY: the words spell a valid value (see `PackSpec`) owning the cloned handle.
        unsafe {
            let (tag, payload) = P::clone_value_words(self.0);
            from_words(tag, payload)
        }
    }

    /// Consume the packed owner without a refcount round trip. Handle payload bits become the
    /// returned value's ownership; `ManuallyDrop` keeps this word from releasing them.
    #[inline(always)]
    pub fn into_value(self) -> P::Value {
        let this = ManuallyDrop::new(self);
        let (tag, payload) = P::value_words(this.0);
        // SAFETY: as `unpack`; the payload's ownership moves out of `this`.
        unsafe { from_words(tag, payload) }
    }

    /// Whether this is the hole word.
    #[inline(always)]
    pub fn is_hole(&self) -> bool {
        self.0 == P::HOLE
    }

    /// Whether dropping this word releases a handle.
    #[inline(always)]
    pub fn needs_drop(&self) -> bool {
        P::is_handle(self.0)
    }

    /// The word `pack` would produce for `value`, leaving `value` the owner of its handle.
    #[inline(always)]
    pub fn bits_of(value: &P::Value) -> u64 {
        // SAFETY: `pack` moves the bitwise copy's handle into the word without a refcount
        // change, and `ManuallyDrop` keeps that duplicate from being released.
        ManuallyDrop::new(Self::pack(unsafe { std::ptr::read(value) })).0
    }

    /// A `Value` view of this slot that borrows its handle rather than counting a reference.
    #[inline(always)]
    pub fn get(&self) -> PackedRef<'_, P> {
        PackedRef(
            ManuallyDrop::new(Packed::<P>(self.0, PhantomData).into_value()),
            PhantomData,
        )
    }

    #[inline]
    fn drop_ref(&mut self) {
        // SAFETY: this word owns its handle and is being dropped.
        unsafe { P::drop_handle(self.0) }
    }
}

impl<P: PackSpec> Clone for Packed<P> {
    /// The same bits, after the payload handle's refcount increment (if it has one).
    #[inline(always)]
    fn clone(&self) -> Self {
        // SAFETY: the word is live.
        unsafe { P::clone_handle(self.0) };
        Packed(self.0, PhantomData)
    }
}

impl<P: PackSpec> Drop for Packed<P> {
    #[inline(always)]
    fn drop(&mut self) {
        if !P::is_handle(self.0) {
            return;
        }
        self.drop_ref();
    }
}

/// See [`Packed::get`]. Cloning through the `Deref` counts a reference as usual.
pub struct PackedRef<'a, P: PackSpec>(ManuallyDrop<P::Value>, PhantomData<&'a Packed<P>>);

impl<P: PackSpec> std::ops::Deref for PackedRef<'_, P> {
    type Target = P::Value;
    #[inline(always)]
    fn deref(&self) -> &P::Value {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[derive(Clone, Debug, Default)]
    #[cfg_attr(target_pointer_width = "64", repr(u8))]
    #[cfg_attr(not(target_pointer_width = "64"), repr(C, u8))]
    enum Toy {
        #[default]
        Nil = 0,
        Hole = 1,
        Bool(bool) = 2,
        Num(f64) = 3,
        Str(Rc<String>) = 4,
        Obj(Rc<Vec<i32>>) = 5,
    }

    unsafe impl VmValue for Toy {
        const BOOL_TAG: u8 = 2;
    }

    crate::assert_value_layout!(Toy, num: Toy::Num(-1.5), bool: Toy::Bool(true));

    const T_NIL: u64 = 0x7ff9_0000_0000_0000;
    const T_HOLE: u64 = 0x7ffa_0000_0000_0000;
    const T_BOOL: u64 = 0x7ffb_0000_0000_0000;
    const T_STR: u64 = 0x7ffc_0000_0000_0000;
    const T_OBJ: u64 = 0xfffa_0000_0000_0000;

    crate::pack_spec! {
        enum ToyPack for Toy {
            hole: T_HOLE,
            immediates: { Nil = 0 => T_NIL, Hole = 1 => T_HOLE },
            bool: Bool = 2 => T_BOOL,
            number: Num = 3,
            handles: { Str(Rc<String>) = 4 => T_STR, Obj(Rc<Vec<i32>>) = 5 => T_OBJ },
        }
    }

    // The same table with a hand-written handle test.
    crate::pack_spec! {
        enum ToyFast for Toy {
            hole: T_HOLE,
            immediates: { Nil = 0 => T_NIL, Hole = 1 => T_HOLE },
            bool: Bool = 2 => T_BOOL,
            number: Num = 3,
            handles: { Str(Rc<String>) = 4 => T_STR, Obj(Rc<Vec<i32>>) = 5 => T_OBJ },
            is_handle: |bits| { bits >> 48 == T_STR >> 48 || bits >> 48 == T_OBJ >> 48 },
        }
    }

    type P = Packed<ToyPack>;

    fn same(a: &Toy, b: &Toy) -> bool {
        match (a, b) {
            (Toy::Nil, Toy::Nil) | (Toy::Hole, Toy::Hole) => true,
            (Toy::Bool(x), Toy::Bool(y)) => x == y,
            (Toy::Num(x), Toy::Num(y)) => x.to_bits() == y.to_bits(),
            (Toy::Str(x), Toy::Str(y)) => Rc::ptr_eq(x, y),
            (Toy::Obj(x), Toy::Obj(y)) => Rc::ptr_eq(x, y),
            _ => false,
        }
    }

    fn samples(s: &Rc<String>, o: &Rc<Vec<i32>>) -> Vec<Toy> {
        vec![
            Toy::Nil,
            Toy::Hole,
            Toy::Bool(false),
            Toy::Bool(true),
            Toy::Num(0.0),
            Toy::Num(-0.0),
            Toy::Num(42.5),
            Toy::Num(f64::INFINITY),
            Toy::Num(f64::NEG_INFINITY),
            Toy::Num(f64::MIN_POSITIVE),
            Toy::Str(s.clone()),
            Toy::Obj(o.clone()),
        ]
    }

    fn round_trips<S: PackSpec<Value = Toy>>() {
        let s = Rc::new("s".to_string());
        let o = Rc::new(vec![1, 2]);
        assert_eq!(std::mem::size_of::<Packed<S>>(), 8);
        for v in samples(&s, &o) {
            let p = Packed::<S>::pack(v.clone());
            assert!(same(&p.unpack(), &v));
            assert!(same(&p.get(), &v));
            assert_eq!(Packed::<S>::bits_of(&v), p.bits());
            assert_eq!(p.needs_drop(), matches!(v, Toy::Str(_) | Toy::Obj(_)));
            assert_eq!(p.is_hole(), matches!(v, Toy::Hole));
            match v {
                Toy::Num(n) => assert_eq!(p.as_num().map(f64::to_bits), Some(n.to_bits())),
                _ => assert_eq!(p.as_num(), None),
            }
            assert!(same(&p.into_value(), &v));
        }
        assert_eq!(Rc::strong_count(&s), 1);
        assert_eq!(Rc::strong_count(&o), 1);
    }

    #[test]
    fn every_tag_round_trips() {
        round_trips::<ToyPack>();
        round_trips::<ToyFast>();
    }

    #[test]
    fn tag_words() {
        assert_eq!(P::pack(Toy::Nil).bits(), T_NIL);
        assert_eq!(P::pack(Toy::Hole).bits(), T_HOLE);
        assert_eq!(P::pack(Toy::Bool(true)).bits(), T_BOOL | 1);
        assert_eq!(P::pack(Toy::Bool(false)).bits(), T_BOOL);
        let o = Rc::new(vec![]);
        let p = P::pack(Toy::Obj(o.clone()));
        assert_eq!(p.tag(), T_OBJ);
        let word = unsafe { std::mem::transmute_copy::<Rc<Vec<i32>>, usize>(&o) } as u64;
        assert_eq!(p.payload(), word);
        assert!(p.holds_word(T_OBJ, word));
        assert!(!p.holds_word(T_STR, word));
        let h = unsafe { p.handle::<Rc<Vec<i32>>>(T_OBJ) }.unwrap();
        assert!(Rc::ptr_eq(&h, &o));
        assert!(unsafe { p.handle::<Rc<String>>(T_STR) }.is_none());
        assert_eq!(Rc::strong_count(&o), 2);
    }

    #[test]
    fn nan_is_canonical() {
        for n in [
            f64::NAN,
            -f64::NAN,
            f64::from_bits(0x7ff0_0000_0000_0001),
            f64::from_bits(0xfff9_0000_0000_0000),
            f64::from_bits(0x7ffc_dead_beef_0001),
            f64::from_bits(0xffff_ffff_ffff_ffff),
        ] {
            let p = P::pack(Toy::Num(n));
            assert_eq!(p.bits(), CANON_NAN);
            assert!(!p.needs_drop());
            assert!(p.as_num().unwrap().is_nan());
            assert!(matches!(p.into_value(), Toy::Num(x) if x.to_bits() == CANON_NAN));
        }
        assert_eq!(P::pack(Toy::Num(-0.0)).bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn handle_counts() {
        let s = Rc::new("x".to_string());
        let p = P::pack(Toy::Str(s.clone()));
        assert_eq!(Rc::strong_count(&s), 2);
        let q = p.clone();
        assert_eq!(Rc::strong_count(&s), 3);
        let v = q.unpack();
        assert_eq!(Rc::strong_count(&s), 4);
        {
            let view = q.get();
            assert!(matches!(&*view, Toy::Str(x) if Rc::ptr_eq(x, &s)));
            assert_eq!(Rc::strong_count(&s), 4);
        }
        assert_eq!(Rc::strong_count(&s), 4);
        let w = q.into_value();
        assert_eq!(Rc::strong_count(&s), 4);
        drop((v, w));
        assert_eq!(Rc::strong_count(&s), 2);
        let bits = P::bits_of(&Toy::Str(s.clone()));
        assert_eq!(bits, p.bits());
        assert_eq!(Rc::strong_count(&s), 2);
        drop(p);
        assert_eq!(Rc::strong_count(&s), 1);
        let r = unsafe { P::from_bits(P::pack(Toy::Str(s.clone())).into_bits_for_test()) };
        assert_eq!(Rc::strong_count(&s), 2);
        drop(r);
        assert_eq!(Rc::strong_count(&s), 1);
    }

    impl<S: PackSpec> Packed<S> {
        fn into_bits_for_test(self) -> u64 {
            ManuallyDrop::new(self).0
        }
    }

    #[test]
    fn word_helpers() {
        let s = Rc::new("w".to_string());
        let v: Toy = unsafe { from_words(4, into_word(s.clone())) };
        assert!(matches!(&v, Toy::Str(x) if Rc::ptr_eq(x, &s)));
        let b: Toy = unsafe { from_words(2 | 1 << 8, 0) };
        assert!(matches!(b, Toy::Bool(true)));
        let n: Toy = unsafe { from_words(3, 2.5f64.to_bits()) };
        assert!(matches!(n, Toy::Num(x) if x == 2.5));
        let mut out = Vec::new();
        push(&mut out, v);
        push(&mut out, b);
        for i in 0..20 {
            push(&mut out, Toy::Num(i as f64));
        }
        assert_eq!(out.len(), 22);
        assert_eq!(Rc::strong_count(&s), 2);
        let taken = unsafe { take_words(&mut out[0]) };
        assert!(matches!(out[0], Toy::Nil));
        assert!(matches!(&taken, Toy::Str(x) if Rc::ptr_eq(x, &s)));
        let t = unsafe { take_words(&mut out[1]) };
        assert!(matches!(t, Toy::Bool(true)));
        drop((taken, out));
        assert_eq!(Rc::strong_count(&s), 1);
    }

    #[test]
    fn layout_info() {
        let l = <ToyPack as PackSpec>::LAYOUT;
        assert_eq!(l.by_tag, &[T_NIL, T_HOLE, T_BOOL, 0, T_STR, T_OBJ]);
        assert_eq!((l.bool_tag, l.num_tag, l.hole), (2, 3, T_HOLE));
        assert_eq!(
            (l.payload_mask, l.canon_nan, l.word_size),
            (PAYLOAD_MASK, CANON_NAN, 8)
        );
        assert_eq!(VALUE_LAYOUT.size, std::mem::size_of::<Toy>());
        assert!(valid_tags(&[T_NIL, T_HOLE, T_BOOL, T_STR, T_OBJ]));
        assert!(!valid_tags(&[CANON_NAN]));
        assert!(!valid_tags(&[0x7ff0_0000_0000_0000]));
        assert!(!valid_tags(&[T_NIL, T_NIL]));
        assert!(!valid_tags(&[T_NIL | 1]));
        assert!(!valid_tags(&[0xfff8_0000_0000_0000]));
    }
}
