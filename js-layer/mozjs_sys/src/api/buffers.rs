//! ArrayBuffers and the views of them.
//!
//! Servo reads and writes a buffer through its address, which stays the same until a script
//! resizes, transfers or detaches the buffer.

use std::ffi::c_void;

use lumen_js::embed::{BufferMemory, BufferView, CloneBrand, TaKind, Value};

use crate::cells::object_value;
use crate::context::Cx;
use crate::jsapi::JS::{AutoRequireNoGC, Handle, Scalar};
use crate::jsapi::{JSContext, JSObject};

/// The memory of a buffer that is not detached.
unsafe fn memory(buffer: &Value) -> Option<BufferMemory> {
    Cx::current().engine().buffer_memory(buffer)
}

unsafe fn view(object: *mut JSObject) -> Option<BufferView> {
    Cx::current().engine().buffer_view(&object_value(object))
}

unsafe fn is_shared(buffer: &Value) -> bool {
    matches!(Cx::current().engine().clone_brand(buffer), CloneBrand::SharedArrayBuffer)
}

unsafe fn made(cx: Cx, result: Result<Value, Value>) -> *mut JSObject {
    cx.check(result).map_or(std::ptr::null_mut(), |object| cx.object(&object))
}

unsafe fn throw_null(cx: Cx, kind: &str, message: &str) -> *mut JSObject {
    cx.throw_error(kind, message);
    std::ptr::null_mut()
}

// ArrayBuffers

pub unsafe fn NewArrayBuffer(cx: *mut JSContext, length: usize) -> *mut JSObject {
    let cx = Cx::of(cx);
    if length > lumen_js::embed::MAX_BUFFER_BYTES {
        return throw_null(cx, "RangeError", "invalid array buffer length");
    }
    let buffer = cx.with(|ctx| ctx.make_array_buffer_from(vec![0; length]));
    cx.object(&buffer)
}

/// A buffer with the bytes at `contents`, which came from `StealArrayBufferContents` or `malloc`
/// and belong to the buffer from now on.
pub unsafe fn NewArrayBufferWithContents(cx: *mut JSContext, length: usize, contents: *mut c_void) -> *mut JSObject {
    let bytes = if length == 0 { Vec::new() } else { std::slice::from_raw_parts(contents as *const u8, length).to_vec() };
    libc::free(contents);
    let cx = Cx::of(cx);
    let buffer = cx.with(|ctx| ctx.make_array_buffer_from(bytes));
    cx.object(&buffer)
}

/// Detach a buffer and return its bytes, which the caller has to free. This is never null for a
/// buffer that could be detached.
pub unsafe fn StealArrayBufferContents(cx: *mut JSContext, buffer: Handle<*mut JSObject>) -> *mut c_void {
    let (cx, buffer) = (Cx::of(cx), object_value(*buffer));
    let taken = cx.with(|ctx| ctx.take_buffer_bytes(&buffer));
    let Some(bytes) = cx.check(taken) else { return std::ptr::null_mut() };
    let at = libc::malloc(bytes.len().max(1));
    assert!(!at.is_null(), "out of memory");
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
    at
}

pub unsafe fn DetachArrayBuffer(cx: *mut JSContext, buffer: Handle<*mut JSObject>) -> bool {
    if IsDetachedArrayBufferObject(*buffer) {
        return true;
    }
    let (cx, buffer) = (Cx::of(cx), object_value(*buffer));
    let taken = cx.with(|ctx| ctx.take_buffer_bytes(&buffer));
    cx.check(taken).is_some()
}

/// Only the memory of WebAssembly has such a key, and that is not here yet.
pub unsafe fn HasDefinedArrayBufferDetachKey(_cx: *mut JSContext, _buffer: Handle<*mut JSObject>, defined: *mut bool) -> bool {
    *defined = false;
    true
}

pub unsafe fn IsArrayBufferObject(object: *mut JSObject) -> bool {
    matches!(Cx::current().engine().clone_brand(&object_value(object)), CloneBrand::ArrayBuffer { .. })
}

pub unsafe fn IsDetachedArrayBufferObject(object: *mut JSObject) -> bool {
    matches!(Cx::current().engine().clone_brand(&object_value(object)), CloneBrand::ArrayBuffer { detached: true })
}

pub unsafe fn UnwrapArrayBuffer(object: *mut JSObject) -> *mut JSObject {
    if IsArrayBufferObject(object) { object } else { std::ptr::null_mut() }
}

pub unsafe fn GetArrayBufferByteLength(buffer: *mut JSObject) -> usize {
    memory(&object_value(buffer)).map_or(0, |memory| memory.length)
}

pub unsafe fn GetArrayBufferData(buffer: *mut JSObject, shared: *mut bool, _nogc: *const AutoRequireNoGC) -> *mut u8 {
    *shared = false;
    memory(&object_value(buffer)).map_or(std::ptr::null_mut(), |memory| memory.address)
}

pub unsafe fn GetArrayBufferLengthAndData(buffer: *mut JSObject, length: *mut usize, shared: *mut bool, data: *mut *mut u8) {
    let memory = memory(&object_value(buffer));
    *length = memory.map_or(0, |memory| memory.length);
    *data = memory.map_or(std::ptr::null_mut(), |memory| memory.address);
    *shared = false;
}

/// A new buffer with a part of `source`, which has to have it.
pub unsafe fn ArrayBufferClone(cx: *mut JSContext, source: Handle<*mut JSObject>, offset: usize, length: usize) -> *mut JSObject {
    let cx = Cx::of(cx);
    let Some(from) = memory(&object_value(*source)) else {
        return throw_null(cx, "TypeError", "the buffer is detached");
    };
    assert!(offset.checked_add(length).is_some_and(|end| end <= from.length), "a part of the buffer");
    let bytes = std::slice::from_raw_parts(from.address.add(offset), length).to_vec();
    let buffer = cx.with(|ctx| ctx.make_array_buffer_from(bytes));
    cx.object(&buffer)
}

/// Copy `count` bytes from one buffer to another. Both have to have them.
pub unsafe fn ArrayBufferCopyData(
    cx: *mut JSContext,
    to: Handle<*mut JSObject>,
    to_index: usize,
    from: Handle<*mut JSObject>,
    from_index: usize,
    count: usize,
) -> bool {
    let (Some(to), Some(from)) = (memory(&object_value(*to)), memory(&object_value(*from))) else {
        Cx::of(cx).throw_error("TypeError", "the buffer is detached");
        return false;
    };
    let fits = |start: usize, length| start.checked_add(count).is_some_and(|end| end <= length);
    assert!(fits(to_index, to.length) && fits(from_index, from.length), "parts of the buffers");
    std::ptr::copy(from.address.add(from_index), to.address.add(to_index), count);
    true
}

// Views of any kind

pub unsafe fn JS_IsArrayBufferViewObject(object: *mut JSObject) -> bool {
    view(object).is_some()
}

pub unsafe fn JS_IsTypedArrayObject(object: *mut JSObject) -> bool {
    view(object).is_some_and(|view| view.kind.is_some())
}

pub unsafe fn UnwrapArrayBufferView(object: *mut JSObject) -> *mut JSObject {
    if view(object).is_some() { object } else { std::ptr::null_mut() }
}

pub unsafe fn JS_GetArrayBufferViewByteLength(object: *mut JSObject) -> usize {
    view(object).map_or(0, |view| view.byte_length)
}

pub unsafe fn JS_GetArrayBufferViewByteOffset(object: *mut JSObject) -> usize {
    view(object).map_or(0, |view| view.byte_offset)
}

pub unsafe fn JS_GetArrayBufferViewType(object: *mut JSObject) -> Scalar::Type {
    use Scalar::Type;
    match view(object).and_then(|view| view.kind) {
        Some(TaKind::I8) => Type::Int8,
        Some(TaKind::U8) => Type::Uint8,
        Some(TaKind::U8Clamped) => Type::Uint8Clamped,
        Some(TaKind::I16) => Type::Int16,
        Some(TaKind::U16) => Type::Uint16,
        Some(TaKind::I32) => Type::Int32,
        Some(TaKind::U32) => Type::Uint32,
        Some(TaKind::F16) => Type::Float16,
        Some(TaKind::F32) => Type::Float32,
        Some(TaKind::F64) => Type::Float64,
        Some(TaKind::I64) => Type::BigInt64,
        Some(TaKind::U64) => Type::BigUint64,
        // A DataView.
        None => Type::MaxTypedArrayViewType,
    }
}

pub unsafe fn JS_GetArrayBufferViewBuffer(
    cx: *mut JSContext,
    object: Handle<*mut JSObject>,
    shared: *mut bool,
) -> *mut JSObject {
    let view = view(*object).expect("a view");
    *shared = is_shared(&view.buffer);
    Cx::of(cx).object(&view.buffer)
}

/// What a view shows: its length in elements of `size` bytes, its address, and whether other
/// threads share the memory.
unsafe fn contents(view: Option<BufferView>, size: usize) -> (usize, *mut u8, bool) {
    let Some(view) = view else { return (0, std::ptr::null_mut(), false) };
    match memory(&view.buffer) {
        Some(memory) => (view.byte_length / size, memory.address.add(view.byte_offset), memory.shared),
        None => (0, std::ptr::null_mut(), false),
    }
}

pub unsafe fn GetArrayBufferViewLengthAndData(object: *mut JSObject, length: *mut usize, shared: *mut bool, data: *mut *mut u8) {
    (*length, *data, *shared) = contents(view(object), 1);
}

pub unsafe fn JS_GetTypedArrayLength(object: *mut JSObject) -> usize {
    view(object).map_or(0, |view| view.byte_length / view.kind.map_or(1, |kind| kind.element_size()))
}

pub unsafe fn JS_GetTypedArraySharedness(object: *mut JSObject) -> bool {
    view(object).is_some_and(|view| is_shared(&view.buffer))
}

pub unsafe fn JS_NewDataView(cx: *mut JSContext, buffer: Handle<*mut JSObject>, offset: usize, length: usize) -> *mut JSObject {
    let (cx, buffer) = (Cx::of(cx), object_value(*buffer));
    let view = cx.with(|ctx| ctx.new_data_view_value(&buffer, offset, length));
    made(cx, view)
}

// Typed arrays of one kind

unsafe fn new_array(cx: *mut JSContext, kind: TaKind, length: usize) -> *mut JSObject {
    let cx = Cx::of(cx);
    let bytes = length.checked_mul(kind.element_size()).filter(|n| *n <= lumen_js::embed::MAX_BUFFER_BYTES);
    let Some(bytes) = bytes else {
        return throw_null(cx, "RangeError", "invalid typed array length");
    };
    let array = cx.with(|ctx| {
        let buffer = ctx.make_array_buffer_from(vec![0; bytes]);
        ctx.new_typed_array_view(kind, &buffer, 0, length)
    });
    made(cx, array)
}

/// A typed array over a part of `buffer`. A negative length means all from `offset`.
unsafe fn array_over(cx: *mut JSContext, kind: TaKind, buffer: *mut JSObject, offset: usize, length: i64) -> *mut JSObject {
    let (cx, buffer) = (Cx::of(cx), object_value(buffer));
    let length = usize::try_from(length).or_else(|_| {
        let rest = memory(&buffer).map_or(0, |memory| memory.length.saturating_sub(offset));
        if rest % kind.element_size() == 0 { Ok(rest / kind.element_size()) } else { Err(()) }
    });
    let Ok(length) = length else {
        return throw_null(cx, "RangeError", "the buffer's length does not fit the elements of the array");
    };
    let array = cx.with(|ctx| ctx.new_typed_array_view(kind, &buffer, offset, length));
    made(cx, array)
}

/// `object` if it is a typed array of `kind`, or null.
unsafe fn only(object: *mut JSObject, kind: TaKind) -> *mut JSObject {
    if view(object).is_some_and(|view| view.kind == Some(kind)) { object } else { std::ptr::null_mut() }
}

/// The address of a typed array of `kind`, or null for another object.
unsafe fn data<T>(object: *mut JSObject, kind: TaKind, shared: *mut bool) -> *mut T {
    let view = view(object).filter(|view| view.kind == Some(kind));
    let (_, data, is_shared) = contents(view, size_of::<T>());
    *shared = is_shared;
    data as *mut T
}

unsafe fn length_and_data<T>(object: *mut JSObject, length: *mut usize, shared: *mut bool, data: *mut *mut T) {
    let (count, address, is_shared) = contents(view(object), size_of::<T>());
    (*length, *data, *shared) = (count, address as *mut T, is_shared);
}

type Cxp = *mut JSContext;
type Object = *mut JSObject;
type Of = Handle<*mut JSObject>;
type NoGc = *const AutoRequireNoGC;

pub unsafe fn JS_NewInt8Array(cx: Cxp, length: usize) -> Object { new_array(cx, TaKind::I8, length) }
pub unsafe fn JS_NewInt8ArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::I8, *buffer, offset, length) }
pub unsafe fn UnwrapInt8Array(object: Object) -> Object { only(object, TaKind::I8) }
pub unsafe fn JS_GetInt8ArrayData(object: Object, shared: *mut bool, _nogc: NoGc) -> *mut i8 { data(object, TaKind::I8, shared) }
pub unsafe fn GetInt8ArrayLengthAndData(object: Object, length: *mut usize, shared: *mut bool, at: *mut *mut i8) { length_and_data(object, length, shared, at) }
pub unsafe fn JS_NewUint8Array(cx: Cxp, length: usize) -> Object { new_array(cx, TaKind::U8, length) }
pub unsafe fn JS_NewUint8ArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::U8, *buffer, offset, length) }
pub unsafe fn UnwrapUint8Array(object: Object) -> Object { only(object, TaKind::U8) }
pub unsafe fn JS_GetUint8ArrayData(object: Object, shared: *mut bool, _nogc: NoGc) -> *mut u8 { data(object, TaKind::U8, shared) }
pub unsafe fn GetUint8ArrayLengthAndData(object: Object, length: *mut usize, shared: *mut bool, at: *mut *mut u8) { length_and_data(object, length, shared, at) }
pub unsafe fn JS_NewUint8ClampedArray(cx: Cxp, length: usize) -> Object { new_array(cx, TaKind::U8Clamped, length) }
pub unsafe fn JS_NewUint8ClampedArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::U8Clamped, *buffer, offset, length) }
pub unsafe fn UnwrapUint8ClampedArray(object: Object) -> Object { only(object, TaKind::U8Clamped) }
pub unsafe fn JS_GetUint8ClampedArrayData(object: Object, shared: *mut bool, _nogc: NoGc) -> *mut u8 { data(object, TaKind::U8Clamped, shared) }
pub unsafe fn GetUint8ClampedArrayLengthAndData(object: Object, length: *mut usize, shared: *mut bool, at: *mut *mut u8) { length_and_data(object, length, shared, at) }
pub unsafe fn JS_NewInt16Array(cx: Cxp, length: usize) -> Object { new_array(cx, TaKind::I16, length) }
pub unsafe fn JS_NewInt16ArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::I16, *buffer, offset, length) }
pub unsafe fn UnwrapInt16Array(object: Object) -> Object { only(object, TaKind::I16) }
pub unsafe fn JS_GetInt16ArrayData(object: Object, shared: *mut bool, _nogc: NoGc) -> *mut i16 { data(object, TaKind::I16, shared) }
pub unsafe fn GetInt16ArrayLengthAndData(object: Object, length: *mut usize, shared: *mut bool, at: *mut *mut i16) { length_and_data(object, length, shared, at) }
pub unsafe fn JS_NewUint16Array(cx: Cxp, length: usize) -> Object { new_array(cx, TaKind::U16, length) }
pub unsafe fn JS_NewUint16ArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::U16, *buffer, offset, length) }
pub unsafe fn UnwrapUint16Array(object: Object) -> Object { only(object, TaKind::U16) }
pub unsafe fn JS_GetUint16ArrayData(object: Object, shared: *mut bool, _nogc: NoGc) -> *mut u16 { data(object, TaKind::U16, shared) }
pub unsafe fn GetUint16ArrayLengthAndData(object: Object, length: *mut usize, shared: *mut bool, at: *mut *mut u16) { length_and_data(object, length, shared, at) }
pub unsafe fn JS_NewInt32Array(cx: Cxp, length: usize) -> Object { new_array(cx, TaKind::I32, length) }
pub unsafe fn JS_NewInt32ArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::I32, *buffer, offset, length) }
pub unsafe fn UnwrapInt32Array(object: Object) -> Object { only(object, TaKind::I32) }
pub unsafe fn JS_GetInt32ArrayData(object: Object, shared: *mut bool, _nogc: NoGc) -> *mut i32 { data(object, TaKind::I32, shared) }
pub unsafe fn GetInt32ArrayLengthAndData(object: Object, length: *mut usize, shared: *mut bool, at: *mut *mut i32) { length_and_data(object, length, shared, at) }
pub unsafe fn JS_NewUint32Array(cx: Cxp, length: usize) -> Object { new_array(cx, TaKind::U32, length) }
pub unsafe fn JS_NewUint32ArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::U32, *buffer, offset, length) }
pub unsafe fn UnwrapUint32Array(object: Object) -> Object { only(object, TaKind::U32) }
pub unsafe fn JS_GetUint32ArrayData(object: Object, shared: *mut bool, _nogc: NoGc) -> *mut u32 { data(object, TaKind::U32, shared) }
pub unsafe fn GetUint32ArrayLengthAndData(object: Object, length: *mut usize, shared: *mut bool, at: *mut *mut u32) { length_and_data(object, length, shared, at) }
pub unsafe fn JS_NewFloat16ArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::F16, *buffer, offset, length) }
pub unsafe fn JS_NewFloat32Array(cx: Cxp, length: usize) -> Object { new_array(cx, TaKind::F32, length) }
pub unsafe fn JS_NewFloat32ArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::F32, *buffer, offset, length) }
pub unsafe fn UnwrapFloat32Array(object: Object) -> Object { only(object, TaKind::F32) }
pub unsafe fn JS_GetFloat32ArrayData(object: Object, shared: *mut bool, _nogc: NoGc) -> *mut f32 { data(object, TaKind::F32, shared) }
pub unsafe fn GetFloat32ArrayLengthAndData(object: Object, length: *mut usize, shared: *mut bool, at: *mut *mut f32) { length_and_data(object, length, shared, at) }
pub unsafe fn JS_NewFloat64Array(cx: Cxp, length: usize) -> Object { new_array(cx, TaKind::F64, length) }
pub unsafe fn JS_NewFloat64ArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::F64, *buffer, offset, length) }
pub unsafe fn UnwrapFloat64Array(object: Object) -> Object { only(object, TaKind::F64) }
pub unsafe fn JS_GetFloat64ArrayData(object: Object, shared: *mut bool, _nogc: NoGc) -> *mut f64 { data(object, TaKind::F64, shared) }
pub unsafe fn GetFloat64ArrayLengthAndData(object: Object, length: *mut usize, shared: *mut bool, at: *mut *mut f64) { length_and_data(object, length, shared, at) }
pub unsafe fn JS_NewBigInt64ArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::I64, *buffer, offset, length) }
pub unsafe fn JS_NewBigUint64ArrayWithBuffer(cx: Cxp, buffer: Of, offset: usize, length: i64) -> Object { array_over(cx, TaKind::U64, *buffer, offset, length) }
