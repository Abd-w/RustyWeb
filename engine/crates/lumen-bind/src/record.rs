//! Records (plain objects / dicts) and zero-copy typed views of byte buffers.
//!
//! Embedders that bind C-style APIs pass small structs (a `Vec3`, a transform) and bulk arrays of
//! them (vertex data, transform batches). [`RecordHost`] lets a declaration read a struct from a
//! script record field by field, without building an intermediate tree, and return one as a
//! record; [`View`] / [`ViewMut`] borrow a byte buffer as `&[T]` / `&mut [T]` of a [`Pod`] type
//! (a `Float32Array` as `&[f32]`, an `ArrayBuffer` as `&[MyStruct]`) without copying.
//!
//! Host implementations: JS in `lumen` (`JsHost`: objects with camelCase keys, plain objects as
//! results). Python (`lumen-py`) is not implemented yet; it would read `dict` items (or
//! attributes) under the snake_case name, classify by type (`bytes`/`bytearray`/`memoryview` as
//! [`Kind::Bytes`], `list`/`tuple` as [`Kind::List`], `dict` as [`Kind::Record`]) and build a
//! `dict` (or a `types.SimpleNamespace`) for results.

use std::borrow::Cow;

use crate::convert::FromArg;
use crate::desc::Slot;
use crate::host::Host;
use crate::types::RecordDesc;
use lumen_common::native::NativeError;

/// What a script value is, for declarations that accept several shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `undefined` / `null` / `None`.
    None,
    Bool,
    Number,
    BigInt,
    Str,
    /// A byte buffer the host can lend as `&[u8]` (typed arrays, `ArrayBuffer`, `bytes`).
    Bytes,
    /// A sequence (`Array`, `list`, `tuple`).
    List,
    /// A record: a plain object / `dict`.
    Record,
    /// Anything else (functions, symbols, class instances the host does not read as records).
    Other,
}

/// A record field name in both spellings; each host uses its own convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field {
    /// Python (`base_color`).
    pub snake: &'static str,
    /// JS (`baseColor`).
    pub camel: &'static str,
}

impl Field {
    pub const fn new(snake: &'static str, camel: &'static str) -> Field {
        Field { snake, camel }
    }
}

/// Hosts that read and build records.
pub trait RecordHost: Host {
    /// Classifies `v` without running script code.
    fn kind(cx: &Self::Cx<'_>, v: &Self::Value) -> Kind;
    /// Field `name` of record `v`; `None` when absent (JS: `undefined`).
    fn field(cx: &Self::Cx<'_>, v: &Self::Value, name: Field, at: Slot) -> Result<Option<Self::Value>, Self::Error>;
    /// A new record with `names[i]` = `values[i]`.
    fn record(ctx: &mut Self::Ctx, names: &[Field], values: &[Self::Value]) -> Result<Self::Value, Self::Error>;
    /// Field `i` of `desc` (a `#[record]`) of record `v`; the default reads it by name.
    fn field_at(
        cx: &Self::Cx<'_>,
        v: &Self::Value,
        desc: &'static RecordDesc,
        i: usize,
        at: Slot,
    ) -> Result<Option<Self::Value>, Self::Error> {
        Self::field(cx, v, desc.fields[i].name, at)
    }
    /// A new record of `desc` (a `#[record]`) holding `values` in field order; the default
    /// builds it with [`RecordHost::record`].
    fn record_of(
        ctx: &mut Self::Ctx,
        desc: &'static RecordDesc,
        values: &[Self::Value],
    ) -> Result<Self::Value, Self::Error> {
        let names: Vec<Field> = desc.fields.iter().map(|f| f.name).collect();
        Self::record(ctx, &names, values)
    }
    /// A type error about the argument at `at`, worded like the host's own argument errors.
    fn arg_error(cx: &Self::Cx<'_>, at: Slot, what: &str) -> Self::Error {
        let message = match at.index() {
            Some(i) => format!("argument {}: {what}", i + 1),
            None => what.to_string(),
        };
        Self::with_ctx(cx, |ctx| Self::error(ctx, NativeError::type_error(message)))
    }
}

/// Plain data: every bit pattern of `size_of::<Self>()` bytes is a valid value, and the type has
/// no padding the host could observe.
///
/// # Safety
/// The type must be `Copy`, contain no references or pointers, and be valid for every bit
/// pattern (`#[repr(C)]` structs of such fields with no padding bytes qualify).
pub unsafe trait Pod: Copy + 'static {}

macro_rules! pod {
    ($($t:ty),*) => {$(
        // SAFETY: primitive numbers are valid for every bit pattern.
        unsafe impl Pod for $t {}
    )*};
}
pod!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

/// A read-only `[T]` view of a byte-buffer argument: borrowed in place when the buffer's address
/// suits `T`, copied once when it does not. The buffer's length must be a multiple of
/// `size_of::<T>()`.
pub struct View<'a, T: Pod>(Cow<'a, [T]>);

impl<T: Pod> std::ops::Deref for View<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T: Pod> View<'_, T> {
    /// Whether the view borrows the script's buffer (no copy was made).
    pub fn is_borrowed(&self) -> bool {
        matches!(self.0, Cow::Borrowed(_))
    }
}

/// `bytes` as `[T]`: borrowed when aligned, else copied. `None` when the length does not fit.
pub fn cast_slice<T: Pod>(bytes: &[u8]) -> Option<Cow<'_, [T]>> {
    let size = std::mem::size_of::<T>();
    if size == 0 || !bytes.len().is_multiple_of(size) {
        return None;
    }
    let n = bytes.len() / size;
    if (bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<T>()) {
        // SAFETY: aligned, `n * size` bytes in bounds, and `T: Pod` is valid for any bits.
        return Some(Cow::Borrowed(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), n) }));
    }
    let owned = (0..n)
        // SAFETY: in bounds; `read_unaligned` allows any address; `T: Pod`.
        .map(|i| unsafe { bytes.as_ptr().add(i * size).cast::<T>().read_unaligned() })
        .collect();
    Some(Cow::Owned(owned))
}

/// `bytes` as `&mut [T]` in place. `None` when the length or the address does not fit `T`.
pub fn cast_slice_mut<T: Pod>(bytes: &mut [u8]) -> Option<&mut [T]> {
    let size = std::mem::size_of::<T>();
    if size == 0 || !bytes.len().is_multiple_of(size) || !(bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return None;
    }
    // SAFETY: aligned, in bounds, exclusively borrowed, and `T: Pod` accepts any bits written.
    Some(unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<T>(), bytes.len() / size) })
}

fn size_error<H: RecordHost, T>(cx: &H::Cx<'_>, at: Slot, len: usize) -> H::Error {
    H::arg_error(
        cx,
        at,
        &format!(
            "must be a buffer of {}-byte elements ({} is {len} bytes)",
            std::mem::size_of::<T>(),
            std::any::type_name::<T>().rsplit("::").next().unwrap_or("T")
        ),
    )
}

impl<'a, H: RecordHost, T: Pod> FromArg<'a, H> for View<'a, T> {
    fn from_arg(cx: &'a H::Cx<'_>, v: &'a H::Value, at: Slot) -> Result<Self, H::Error> {
        let bytes = H::to_bytes(cx, v, at)?;
        cast_slice(bytes).map(View).ok_or_else(|| size_error::<H, T>(cx, at, bytes.len()))
    }

    fn reserve(cx: &'a H::Cx<'_>, v: &'a H::Value, at: Slot) -> Result<(), H::Error> {
        H::reserve_bytes(cx, v, at)
    }
}

/// A writable `[T]` view of a byte-buffer argument, always in place: writes are visible to the
/// script after the call. The buffer must be aligned for `T` and a whole number of elements.
pub struct ViewMut<'a, T: Pod>(&'a mut [T]);

impl<T: Pod> std::ops::Deref for ViewMut<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.0
    }
}

impl<T: Pod> std::ops::DerefMut for ViewMut<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.0
    }
}

impl<'a, H: RecordHost, T: Pod> FromArg<'a, H> for ViewMut<'a, T> {
    fn from_arg(cx: &'a H::Cx<'_>, v: &'a H::Value, at: Slot) -> Result<Self, H::Error> {
        let bytes = H::to_bytes_mut(cx, v, at)?;
        let len = bytes.len();
        cast_slice_mut(bytes).map(ViewMut).ok_or_else(|| size_error::<H, T>(cx, at, len))
    }

    fn reserve(cx: &'a H::Cx<'_>, v: &'a H::Value, at: Slot) -> Result<(), H::Error> {
        H::reserve_bytes(cx, v, at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_bytes_are_borrowed_and_misaligned_ones_copied() {
        let words: Vec<u32> = vec![1, 2, 3, 0x0403_0201];
        // SAFETY: four `u32`s are 16 initialised bytes.
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), 16) };
        let view = cast_slice::<f32>(bytes).unwrap();
        assert!(matches!(view, Cow::Borrowed(_)));
        assert_eq!(view.len(), 4);
        assert_eq!(view[0].to_bits(), 1);
        let odd = cast_slice::<u16>(&bytes[1..13]).unwrap();
        assert!(matches!(odd, Cow::Owned(_)), "address 1 is not u16-aligned");
        assert_eq!(odd[0], u16::from_le_bytes([bytes[1], bytes[2]]));
        assert!(cast_slice::<u32>(&bytes[..6]).is_none(), "6 bytes are not whole u32s");
    }

    #[test]
    fn mutable_views_write_in_place_or_refuse() {
        let mut words = [0u64; 2];
        // SAFETY: two `u64`s are 16 bytes, exclusively borrowed here.
        let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), 16) };
        cast_slice_mut::<f32>(bytes).unwrap()[1] = 1.0;
        assert!(cast_slice_mut::<f32>(&mut bytes[1..9]).is_none(), "misaligned");
        assert!(cast_slice_mut::<f64>(&mut bytes[..12]).is_none(), "not whole f64s");
        assert_eq!(words[0] >> 32, u64::from(1f32.to_bits()));
    }
}
