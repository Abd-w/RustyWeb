//! Structured clone: a value as bytes, and back.
//!
//! The format is our own. It is a row of 64-bit words, each a tag and 32 bits of data, with raw
//! bytes after some of them. Servo writes and reads its own objects as such words too, with tags
//! from `USER` on. Every object that begins gets the next number, and one that comes again is
//! written as its number, so the two sides have to begin objects in the same order.
//!
//! IndexedDB keeps this on disk. A change to it needs a new `FORMAT`.

use std::collections::HashMap;
use std::ffi::{c_void, CStr};

use lumen_js::embed::{
    array_index, bigint_from_words, from_units, object_identity, units, CloneBrand, Descriptor, TaKind, Value,
};

use lumen_wasm::{Compiled, Options};

use crate::cells::{class_of, default_class, from_js, object_value};
use crate::context::Cx;
use crate::jsapi::{
    JSAutoStructuredCloneBuffer, JSContext, JSObject, JSStructuredCloneCallbacks, JSStructuredCloneData,
    JSStructuredCloneReader, JSStructuredCloneWriter, JS, JS_SCERR_DUP_TRANSFERABLE, JS_SCERR_SHMEM_TRANSFERABLE,
    JS_SCERR_TRANSFERABLE, JS_SCERR_TYPED_ARRAY_DETACHED, JS_SCERR_UNSUPPORTED_TYPE,
};

const FORMAT: u32 = 1;

const HEADER: u32 = 0xFFFF_0000;
/// Its data is the count of transferred objects, which come before the value.
const TRANSFERS: u32 = 0xFFFF_0001;
/// The bytes of a transferred buffer follow.
const TRANSFERRED_BUFFER: u32 = 0xFFFF_0002;
/// The words that Servo described its transferred object with follow.
const TRANSFERRED_OBJECT: u32 = 0xFFFF_0003;
const UNDEFINED: u32 = 0xFFFF_0004;
const NULL: u32 = 0xFFFF_0005;
const BOOLEAN: u32 = 0xFFFF_0006;
const INTEGER: u32 = 0xFFFF_0007;
/// The bits of the number are the next word.
const NUMBER: u32 = 0xFFFF_0008;
/// ASCII bytes follow.
const NARROW_STRING: u32 = 0xFFFF_0009;
/// UTF-16 units follow.
const WIDE_STRING: u32 = 0xFFFF_000A;
/// Its data is the count of 64-bit digits, doubled, plus one if it is negative.
const BIGINT: u32 = 0xFFFF_000B;
/// An object that came before. Its data is the object's number.
const AGAIN: u32 = 0xFFFF_000C;
const OBJECT: u32 = 0xFFFF_000D;
/// Its data is the length. Like for an object, keys and values follow, up to `END`.
const ARRAY: u32 = 0xFFFF_000E;
const END: u32 = 0xFFFF_000F;
/// The object for the primitive value that follows.
const BOXED: u32 = 0xFFFF_0010;
const DATE: u32 = 0xFFFF_0011;
/// The source and the flags follow.
const REGEXP: u32 = 0xFFFF_0012;
const MAP: u32 = 0xFFFF_0013;
const SET: u32 = 0xFFFF_0014;
/// The name follows, and then the message and the stack, each a string or undefined. Its data is 1
/// if the cause comes behind them, else 0.
const ERROR: u32 = 0xFFFF_0015;
/// The stack of an error of Servo's, which is the object that follows: Servo doesn't write it.
const STACK: u32 = 0xFFFF_001A;
/// The byte length, the limit plus one if there is one, and the bytes follow.
const BUFFER: u32 = 0xFFFF_0016;
/// Its data is the kind of array. The offset, the length and the buffer follow. The length is
/// `FOLLOWS` if it changes with the buffer.
const TYPED_ARRAY: u32 = 0xFFFF_0017;
const DATA_VIEW: u32 = 0xFFFF_0018;
/// Its data is the process. The module's number there, the length and its bytes follow, then how many
/// sets of built-in functions it has and their names, and whether its strings have a name and that.
const MODULE: u32 = 0xFFFF_0019;
const FOLLOWS: u64 = u64::MAX;
/// The first of Servo's tags.
const USER: u32 = 0xFFFF_8000;

/// The bytes of a `JSStructuredCloneData`: our part of it is where the original has its list.
unsafe fn bytes_of<'a>(data: *mut JSStructuredCloneData) -> &'a mut Vec<u8> {
    &mut **(&raw mut (*data).bufList_ as *mut *mut Vec<u8>)
}

pub unsafe fn NewJSAutoStructuredCloneBuffer(
    scope: JS::StructuredCloneScope,
    callbacks: *const JSStructuredCloneCallbacks,
) -> *mut JSAutoStructuredCloneBuffer {
    let buffer = Box::into_raw(Box::<JSAutoStructuredCloneBuffer>::new_uninit()) as *mut JSAutoStructuredCloneBuffer;
    std::ptr::write_bytes(buffer, 0, 1);
    let data = &raw mut (*buffer).data_;
    *(&raw mut (*data).bufList_ as *mut *mut Vec<u8>) = Box::into_raw(Box::default());
    (&raw mut (*data).scope_).write(scope);
    (&raw mut (*data).callbacks_).write(callbacks);
    buffer
}

/// Servo's `freeTransfer` does nothing, so what was transferred and never read needs no care here.
pub unsafe fn DeleteJSAutoStructuredCloneBuffer(buffer: *mut JSAutoStructuredCloneBuffer) {
    drop(Box::from_raw(bytes_of(&raw mut (*buffer).data_)));
    drop(Box::from_raw(buffer as *mut std::mem::MaybeUninit<JSAutoStructuredCloneBuffer>));
}

pub unsafe fn GetLengthOfJSStructuredCloneData(data: *mut JSStructuredCloneData) -> usize {
    bytes_of(data).len()
}

pub unsafe fn CopyJSStructuredCloneData(from: *mut JSStructuredCloneData, to: *mut u8) {
    let bytes = bytes_of(from);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len());
}

pub unsafe fn WriteBytesToJSStructuredCloneData(from: *const u8, length: usize, to: *mut JSStructuredCloneData) -> bool {
    if length != 0 {
        bytes_of(to).extend_from_slice(std::slice::from_raw_parts(from, length));
    }
    true
}

/// What stopped a clone.
enum Stop {
    /// The exception that is pending, or an error that Servo knows about.
    Reported,
    Thrown(Value),
    /// One of the `JS_SCERR_` codes.
    Error(u32),
    /// The bytes are not ours.
    Damaged,
}

impl From<Value> for Stop {
    fn from(thrown: Value) -> Stop {
        Stop::Thrown(thrown)
    }
}

/// Servo's part in a clone.
#[derive(Clone, Copy)]
struct Host {
    cx: Cx,
    callbacks: *const JSStructuredCloneCallbacks,
    closure: *mut c_void,
}

impl Host {
    unsafe fn callbacks(&self) -> Option<&JSStructuredCloneCallbacks> {
        self.callbacks.as_ref()
    }

    /// Tell Servo or the script why a clone failed.
    unsafe fn report(&self, stop: Stop) {
        let (code, message) = match stop {
            Stop::Reported => return,
            Stop::Thrown(thrown) => return self.cx.throw(&thrown),
            Stop::Damaged => return self.cx.throw_error("Error", "bad serialized structured data"),
            Stop::Error(code) => (code, message(code)),
        };
        match self.callbacks().and_then(|callbacks| callbacks.reportError) {
            Some(report) => report(self.cx.raw(), code, self.closure, message.as_ptr()),
            None => self.cx.throw_error("TypeError", message.to_str().unwrap()),
        }
    }
}

fn message(code: u32) -> &'static CStr {
    match code {
        JS_SCERR_TRANSFERABLE => c"invalid transferable array for structured clone",
        JS_SCERR_DUP_TRANSFERABLE => c"duplicate transferable for structured clone",
        JS_SCERR_TYPED_ARRAY_DETACHED => c"attempting to access detached ArrayBuffer",
        JS_SCERR_SHMEM_TRANSFERABLE => c"cannot transfer or clone shared memory here",
        _ => c"unsupported type for structured data",
    }
}

/// What `*mut JSStructuredCloneWriter` points to.
struct Writer {
    host: Host,
    out: Vec<u8>,
    /// The numbers of the objects that began.
    seen: HashMap<usize, u32>,
    /// Those objects. They have to stay, because a new one could get the address of another.
    objects: Vec<Value>,
}

/// A handle to `object`, which has to stay.
fn handle(object: &*mut JSObject) -> JS::HandleObject {
    JS::Handle { _phantom_0: std::marker::PhantomData, ptr: object }
}

/// The methods that can run script take a pointer, because Servo writes through its own.
impl Writer {
    fn pair(&mut self, tag: u32, data: u32) {
        self.word((tag as u64) << 32 | data as u64);
    }

    fn word(&mut self, word: u64) {
        self.out.extend_from_slice(&word.to_le_bytes());
    }

    fn string(&mut self, text: &str) {
        if text.is_ascii() {
            self.pair(NARROW_STRING, text.len() as u32);
            self.out.extend_from_slice(text.as_bytes());
        } else {
            let units = units(text);
            self.pair(WIDE_STRING, units.len() as u32);
            self.out.extend(units.iter().flat_map(|unit| unit.to_le_bytes()));
        }
    }

    /// Give `object` the next number.
    fn begin(&mut self, object: &Value) {
        self.seen.insert(object_identity(object), self.objects.len() as u32);
        self.objects.push(object.clone());
    }

    unsafe fn value(this: *mut Writer, value: &Value) -> Result<(), Stop> {
        let writer = &mut *this;
        match value {
            Value::Undefined | Value::Empty => writer.pair(UNDEFINED, 0),
            Value::Null => writer.pair(NULL, 0),
            Value::Bool(b) => writer.pair(BOOLEAN, *b as u32),
            Value::Num(n) if *n as i32 as f64 == *n && (*n != 0.0 || n.is_sign_positive()) => {
                writer.pair(INTEGER, *n as i32 as u32)
            }
            Value::Num(n) => {
                writer.pair(NUMBER, 0);
                writer.word(n.to_bits());
            }
            Value::Str(text) => writer.string(text),
            Value::BigInt(number) => {
                let (negative, words) = number.words();
                writer.pair(BIGINT, (words.len() as u32) << 1 | negative as u32);
                words.iter().for_each(|word| writer.word(*word));
            }
            Value::Sym(_) => return Err(Stop::Error(JS_SCERR_UNSUPPORTED_TYPE)),
            Value::Obj(_) => {
                if let Some(number) = writer.seen.get(&object_identity(value)) {
                    let number = *number;
                    writer.pair(AGAIN, number);
                } else {
                    writer.begin(value);
                    return Writer::object(this, value);
                }
            }
        }
        Ok(())
    }

    /// Write an object that began.
    unsafe fn object(this: *mut Writer, object: &Value) -> Result<(), Stop> {
        let cx = (*this).host.cx;
        cx.with(|ctx| ctx.check_native_stack_for_host())?;
        let brand = cx.engine().clone_brand(object);
        let writer = &mut *this;
        match brand {
            CloneBrand::Boolean(b) => {
                writer.pair(BOXED, 0);
                return Writer::value(this, &Value::Bool(b));
            }
            CloneBrand::Number(n) => {
                writer.pair(BOXED, 0);
                return Writer::value(this, &Value::Num(n));
            }
            CloneBrand::String(primitive) | CloneBrand::BigInt(primitive) => {
                writer.pair(BOXED, 0);
                return Writer::value(this, &primitive);
            }
            CloneBrand::Date(time) => {
                writer.pair(DATE, 0);
                writer.word(time.to_bits());
            }
            CloneBrand::RegExp { source, flags } => {
                writer.pair(REGEXP, 0);
                writer.string(&source);
                writer.string(&flags);
            }
            CloneBrand::Map | CloneBrand::Set => {
                let is_map = matches!(brand, CloneBrand::Map);
                // As of now: script that runs below can change it.
                let entries = cx.engine().collection_entries(object).unwrap_or_default();
                writer.pair(if is_map { MAP } else { SET }, entries.len() as u32);
                for (key, value) in entries {
                    Writer::value(this, &key)?;
                    if is_map {
                        Writer::value(this, &value)?;
                    }
                }
            }
            CloneBrand::Error if Writer::is_plain(cx, object) => return Writer::error(this, object),
            CloneBrand::ArrayBuffer { detached: true } => return Err(Stop::Error(JS_SCERR_TYPED_ARRAY_DETACHED)),
            CloneBrand::ArrayBuffer { .. } => {
                let limit = cx.engine().array_buffer_limit(object);
                let memory = cx.engine().buffer_memory(object).expect("an attached buffer");
                writer.pair(BUFFER, 0);
                writer.word(memory.length as u64);
                writer.word(limit.map_or(0, |limit| limit as u64 + 1));
                writer.out.extend_from_slice(std::slice::from_raw_parts(memory.address, memory.length));
            }
            // Both sides would have to be in one agent cluster, which Servo does not tell yet.
            CloneBrand::SharedArrayBuffer => return Err(Stop::Error(JS_SCERR_SHMEM_TRANSFERABLE)),
            CloneBrand::TypedArray { length: None, .. } | CloneBrand::DataView { byte_length: None, .. } => {
                return Err(Stop::Error(JS_SCERR_TYPED_ARRAY_DETACHED));
            }
            CloneBrand::TypedArray { kind, buffer, byte_offset, length: Some(length) } => {
                writer.pair(TYPED_ARRAY, kind.clone_code() as u32);
                writer.word(byte_offset as u64);
                writer.word(if cx.engine().view_follows_buffer(object) { FOLLOWS } else { length as u64 });
                return Writer::value(this, &buffer);
            }
            CloneBrand::DataView { buffer, byte_offset, byte_length: Some(length) } => {
                writer.pair(DATA_VIEW, 0);
                writer.word(byte_offset as u64);
                writer.word(if cx.engine().view_follows_buffer(object) { FOLLOWS } else { length as u64 });
                return Writer::value(this, &buffer);
            }
            CloneBrand::Array => {
                let length = cx.with(|ctx| ctx.reflect_get(object, &Value::str("length"), object))?;
                writer.pair(ARRAY, if let Value::Num(length) = length { length as u32 } else { 0 });
                return Writer::properties(this, object);
            }
            CloneBrand::Ordinary if lumen_wasm::module_of(cx.engine(), object).is_some() => {
                let module = lumen_wasm::module_of(cx.engine(), object).expect("a module");
                writer.pair(MODULE, std::process::id());
                writer.word(module.share());
                writer.word(module.bytes().len() as u64);
                writer.out.extend_from_slice(module.bytes());
                let options = module.options();
                writer.word(options.builtins.len() as u64);
                options.builtins.iter().for_each(|name| writer.string(name));
                writer.word(options.string_constants.iter().len() as u64);
                options.string_constants.iter().for_each(|name| writer.string(name));
            }
            CloneBrand::Ordinary if Writer::is_plain(cx, object) => {
                writer.pair(OBJECT, 0);
                return Writer::properties(this, object);
            }
            CloneBrand::Ordinary | CloneBrand::Error | CloneBrand::Uncloneable(_) => return Writer::host_object(this, object),
        }
        Ok(())
    }

    /// Whether `object`, which is nothing special to the engine, is not one of Servo's either.
    unsafe fn is_plain(cx: Cx, object: &Value) -> bool {
        (*cx.0).cells.known(object).is_none_or(|cell| class_of(cell) == default_class(object))
    }

    unsafe fn host_object(this: *mut Writer, object: &Value) -> Result<(), Stop> {
        let Host { cx, callbacks, closure } = (*this).host;
        let Some(write) = callbacks.as_ref().and_then(|callbacks| callbacks.write) else {
            return Err(Stop::Error(JS_SCERR_UNSUPPORTED_TYPE));
        };
        let stack = match (*cx.0).cells.known(object) {
            Some(cell) if super::is_error_class(cx, class_of(cell)) => Writer::stack(cx, object)?,
            _ => Value::Undefined,
        };
        if !matches!(stack, Value::Undefined) {
            (*this).pair(STACK, 0);
            Writer::value(this, &stack)?;
        }
        let (object, mut same_process) = (cx.object(object), false);
        if write(cx.raw(), this as *mut JSStructuredCloneWriter, handle(&object), &mut same_process, closure) {
            Ok(())
        } else if (*cx.0).exception.is_some() {
            Err(Stop::Reported)
        } else {
            Err(Stop::Error(JS_SCERR_UNSUPPORTED_TYPE))
        }
    }

    /// Write the enumerable properties whose keys are strings.
    unsafe fn properties(this: *mut Writer, object: &Value) -> Result<(), Stop> {
        let cx = (*this).host.cx;
        for key in cx.with(|ctx| ctx.enumerable_own_string_keys(object))? {
            // Reading the ones before can have removed it.
            if !cx.with(|ctx| ctx.has_own_property_value(object, &key))? {
                continue;
            }
            let value = cx.with(|ctx| ctx.reflect_get(object, &key, object))?;
            let Value::Str(name) = &key else { unreachable!("a string key") };
            match array_index(name).and_then(|index| i32::try_from(index).ok()) {
                Some(index) => (*this).pair(INTEGER, index as u32),
                None => (*this).string(name),
            }
            Writer::value(this, &value)?;
        }
        (*this).pair(END, 0);
        Ok(())
    }

    unsafe fn error(this: *mut Writer, error: &Value) -> Result<(), Stop> {
        let cx = (*this).host.cx;
        let name = cx.with(|ctx| ctx.reflect_get(error, &Value::str("name"), error))?;
        let name = match name {
            Value::Undefined => "Error".into(),
            name => cx.with(|ctx| ctx.coerce_string(&name))?,
        };
        let message = cx.with(|ctx| ctx.get_own(error, &Value::str("message")))?;
        let message = match message.and_then(|own| own.value) {
            Some(value) => Value::str(cx.with(|ctx| ctx.coerce_string(&value))?),
            None => Value::Undefined,
        };
        let stack = Writer::stack(cx, error)?;
        let cause = cx.with(|ctx| ctx.get_own(error, &Value::str("cause")))?.and_then(|own| own.value);
        (*this).pair(ERROR, cause.is_some() as u32);
        (*this).string(&name);
        Writer::value(this, &message)?;
        Writer::value(this, &stack)?;
        cause.map_or(Ok(()), |cause| Writer::value(this, &cause))
    }

    /// The stack of an error: a string, or undefined if it has none that is one.
    unsafe fn stack(cx: Cx, error: &Value) -> Result<Value, Stop> {
        let own = cx.with(|ctx| ctx.get_own(error, &Value::str("stack")))?;
        let stack = match own.and_then(|own| own.value) {
            Some(changed) => changed,
            None => cx.with(|ctx| ctx.error_stack_text(error))?,
        };
        Ok(if matches!(stack, Value::Str(_)) { stack } else { Value::Undefined })
    }

    /// The objects that `list` says to transfer, checked and numbered.
    unsafe fn transfers(this: *mut Writer, list: &Value) -> Result<Vec<Value>, Stop> {
        let Host { cx, callbacks, closure } = (*this).host;
        if matches!(list, Value::Undefined | Value::Null) {
            return Ok(Vec::new());
        }
        if !cx.with(|ctx| ctx.is_array_value(list))? {
            return Err(Stop::Error(JS_SCERR_TRANSFERABLE));
        }
        let mut objects = Vec::new();
        let opened = cx.with(|ctx| ctx.open_iterator(list))?;
        let (iterator, next) = opened.ok_or(Stop::Error(JS_SCERR_TRANSFERABLE))?;
        while let Some(object) = cx.with(|ctx| ctx.next_of_iterator(&iterator, &next))? {
            if !matches!(object, Value::Obj(_)) {
                return Err(Stop::Error(JS_SCERR_TRANSFERABLE));
            }
            match cx.engine().clone_brand(&object) {
                CloneBrand::ArrayBuffer { .. } => {}
                CloneBrand::SharedArrayBuffer => return Err(Stop::Error(JS_SCERR_SHMEM_TRANSFERABLE)),
                _ => {
                    let can = callbacks.as_ref().and_then(|callbacks| callbacks.canTransfer);
                    let can = can.ok_or(Stop::Error(JS_SCERR_TRANSFERABLE))?;
                    let (cell, mut same_process) = (cx.object(&object), false);
                    if !can(cx.raw(), handle(&cell), &mut same_process, closure) {
                        return Err(Stop::Error(JS_SCERR_TRANSFERABLE));
                    }
                }
            }
            if (*this).seen.contains_key(&object_identity(&object)) {
                return Err(Stop::Error(JS_SCERR_DUP_TRANSFERABLE));
            }
            (*this).begin(&object);
            objects.push(object);
        }
        Ok(objects)
    }

    /// Take `object` from its owner and write what the receiver needs.
    unsafe fn transfer(this: *mut Writer, object: &Value) -> Result<(), Stop> {
        let Host { cx, callbacks, closure } = (*this).host;
        if let CloneBrand::ArrayBuffer { detached } = cx.engine().clone_brand(object) {
            if detached {
                return Err(Stop::Error(JS_SCERR_TYPED_ARRAY_DETACHED));
            }
            let limit = cx.engine().array_buffer_limit(object);
            let bytes = cx.with(|ctx| ctx.take_buffer_bytes(object))?;
            let writer = &mut *this;
            writer.pair(TRANSFERRED_BUFFER, 0);
            writer.word(bytes.len() as u64);
            writer.word(limit.map_or(0, |limit| limit as u64 + 1));
            writer.out.extend_from_slice(&bytes);
            return Ok(());
        }
        let write = callbacks.as_ref().and_then(|callbacks| callbacks.writeTransfer);
        let write = write.ok_or(Stop::Error(JS_SCERR_TRANSFERABLE))?;
        let cell = cx.object(object);
        let (mut tag, mut ownership) = (0, JS::TransferableOwnership::SCTAG_TMO_UNFILLED);
        let (mut content, mut extra) = (std::ptr::null_mut(), 0);
        if !write(cx.raw(), handle(&cell), closure, &mut tag, &mut ownership, &mut content, &mut extra) {
            return Err(if (*cx.0).exception.is_some() { Stop::Reported } else { Stop::Error(JS_SCERR_TRANSFERABLE) });
        }
        // An address means nothing to another process, and Servo uses none.
        assert!(content.is_null(), "a transferred object is described by a number");
        let writer = &mut *this;
        writer.pair(TRANSFERRED_OBJECT, tag);
        writer.word(extra);
        Ok(())
    }

    unsafe fn run(this: *mut Writer, value: &Value, transferable: &Value) -> Result<(), Stop> {
        let transfers = Writer::transfers(this, transferable)?;
        Writer::value(this, value)?;
        // Objects change hands last, when nothing else can fail, but the reader needs them first.
        let body = std::mem::take(&mut (*this).out);
        (*this).pair(HEADER, FORMAT);
        (*this).pair(TRANSFERS, transfers.len() as u32);
        for object in &transfers {
            Writer::transfer(this, object)?;
        }
        (*this).out.extend_from_slice(&body);
        Ok(())
    }
}

pub unsafe fn JS_WriteStructuredClone(
    cx: *mut JSContext,
    value: JS::HandleValue,
    data: *mut JSStructuredCloneData,
    _scope: JS::StructuredCloneScope,
    _policy: *const JS::CloneDataPolicy,
    callbacks: *const JSStructuredCloneCallbacks,
    closure: *mut c_void,
    transferable: JS::HandleValue,
) -> bool {
    let host = Host { cx: Cx::of(cx), callbacks, closure };
    let mut writer = Writer { host, out: Vec::new(), seen: HashMap::new(), objects: Vec::new() };
    match Writer::run(&mut writer, &from_js(*value), &from_js(*transferable)) {
        Ok(()) => {
            *bytes_of(data) = writer.out;
            true
        }
        Err(stop) => {
            host.report(stop);
            false
        }
    }
}

pub unsafe fn JS_WriteUint32PairUnchecked(writer: *mut JSStructuredCloneWriter, tag: u32, data: u32) -> bool {
    (*(writer as *mut Writer)).pair(tag, data);
    true
}

pub unsafe fn JS_WriteBytes(writer: *mut JSStructuredCloneWriter, bytes: *const c_void, length: usize) -> bool {
    if length != 0 {
        (*(writer as *mut Writer)).out.extend_from_slice(std::slice::from_raw_parts(bytes as *const u8, length));
    }
    true
}

/// What `*mut JSStructuredCloneReader` points to.
struct Reader {
    host: Host,
    policy: *const JS::CloneDataPolicy,
    bytes: Vec<u8>,
    at: usize,
    /// The objects by their numbers.
    objects: Vec<Value>,
}

/// As for the writer, the methods that can run Servo's code take a pointer.
impl Reader {
    fn take(&mut self, length: usize) -> Result<&[u8], Stop> {
        let start = self.at;
        let end = start.checked_add(length).filter(|end| *end <= self.bytes.len()).ok_or(Stop::Damaged)?;
        self.at = end;
        Ok(&self.bytes[start..end])
    }

    fn word(&mut self) -> Result<u64, Stop> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn pair(&mut self) -> Result<(u32, u32), Stop> {
        let word = self.word()?;
        Ok(((word >> 32) as u32, word as u32))
    }

    fn length(&mut self) -> Result<usize, Stop> {
        usize::try_from(self.word()?).map_err(|_| Stop::Damaged)
    }

    /// The object with the next number exists now.
    fn begin(&mut self, object: Value) -> Value {
        self.objects.push(object.clone());
        object
    }

    /// The object that began as `number` could only be made now.
    fn replace(&mut self, number: usize, object: &Value) {
        self.objects[number] = object.clone();
    }

    /// A string value, without the tag.
    fn string(&mut self, tag: u32, length: usize) -> Result<Value, Stop> {
        if tag == NARROW_STRING {
            let text = std::str::from_utf8(self.take(length)?).map_err(|_| Stop::Damaged)?;
            return Ok(Value::str(text));
        }
        let bytes = self.take(length.checked_mul(2).ok_or(Stop::Damaged)?)?;
        let units: Vec<u16> = bytes.chunks_exact(2).map(|unit| u16::from_le_bytes([unit[0], unit[1]])).collect();
        Ok(Value::from_string(from_units(&units)))
    }

    /// A string that has to come here.
    fn text(&mut self) -> Result<String, Stop> {
        match self.pair()? {
            (tag @ (NARROW_STRING | WIDE_STRING), length) => match self.string(tag, length as usize)? {
                Value::Str(text) => Ok(text.to_string()),
                _ => unreachable!("a string"),
            },
            _ => Err(Stop::Damaged),
        }
    }

    fn buffer(&mut self) -> Result<(Vec<u8>, Option<usize>), Stop> {
        let (length, limit) = (self.length()?, self.length()?);
        let limit = limit.checked_sub(1);
        if limit.is_some_and(|limit| limit < length || limit > lumen_js::embed::MAX_BUFFER_BYTES) {
            return Err(Stop::Damaged);
        }
        Ok((self.take(length)?.to_vec(), limit))
    }

    unsafe fn value(this: *mut Reader) -> Result<Value, Stop> {
        let (tag, data) = (*this).pair()?;
        Reader::tagged(this, tag, data)
    }

    /// The value that begins with this word, which was read.
    unsafe fn tagged(this: *mut Reader, tag: u32, data: u32) -> Result<Value, Stop> {
        let reader = &mut *this;
        let cx = reader.host.cx;
        Ok(match tag {
            UNDEFINED => Value::Undefined,
            NULL => Value::Null,
            BOOLEAN => Value::Bool(data != 0),
            INTEGER => Value::Num(data as i32 as f64),
            NUMBER => Value::Num(canonical(reader.word()?)),
            NARROW_STRING | WIDE_STRING => reader.string(tag, data as usize)?,
            BIGINT => {
                let words = (0..data >> 1).map(|_| reader.word()).collect::<Result<Vec<u64>, Stop>>()?;
                bigint_from_words(data & 1 != 0, words)
            }
            AGAIN => reader.objects.get(data as usize).cloned().ok_or(Stop::Damaged)?,
            _ => {
                cx.with(|ctx| ctx.check_native_stack_for_host())?;
                return Reader::object(this, tag, data);
            }
        })
    }

    unsafe fn object(this: *mut Reader, tag: u32, data: u32) -> Result<Value, Stop> {
        let reader = &mut *this;
        let cx = reader.host.cx;
        Ok(match tag {
            OBJECT => {
                let object = reader.begin(cx.with(|ctx| ctx.plain_object(&[])));
                Reader::properties(this, &object)?;
                object
            }
            ARRAY => {
                let array = reader.begin(cx.with(|ctx| ctx.make_array(Vec::new())));
                Reader::properties(this, &array)?;
                // Holes at the end have no properties.
                let length = Value::Num(data as f64);
                cx.with(|ctx| ctx.reflect_set(&array, &Value::str("length"), length, &array))?;
                array
            }
            BOXED => {
                let number = reader.objects.len();
                reader.begin(Value::Undefined);
                let primitive = Reader::value(this)?;
                if matches!(primitive, Value::Obj(_) | Value::Undefined | Value::Null) {
                    return Err(Stop::Damaged);
                }
                let object = cx.with(|ctx| ctx.new_boxed_primitive(primitive));
                (*this).replace(number, &object);
                object
            }
            DATE => {
                let time = canonical(reader.word()?);
                reader.begin(cx.with(|ctx| ctx.new_date_value(time)))
            }
            REGEXP => {
                let (source, flags) = (reader.text()?, reader.text()?);
                let regexp = cx.with(|ctx| ctx.new_regexp_value(&source, &flags))?;
                reader.begin(regexp)
            }
            MAP | SET => {
                let collection = reader.begin(cx.with(|ctx| ctx.new_collection_value(tag == SET)));
                for _ in 0..data {
                    let key = Reader::value(this)?;
                    let value = if tag == MAP { Reader::value(this)? } else { Value::Undefined };
                    cx.engine().collection_insert(&collection, key, value);
                }
                collection
            }
            ERROR => Reader::error(this, data != 0)?,
            STACK => {
                let stack = Reader::value(this)?;
                let error = Reader::value(this)?;
                cx.with(|ctx| ctx.set_error_stack(&error, stack));
                error
            }
            BUFFER => {
                let (bytes, limit) = reader.buffer()?;
                reader.begin(cx.with(|ctx| ctx.new_array_buffer(bytes, limit)))
            }
            TYPED_ARRAY | DATA_VIEW => {
                let number = reader.objects.len();
                reader.begin(Value::Undefined);
                let (offset, length) = (reader.length()?, reader.word()?);
                let buffer = Reader::value(this)?;
                let kind = match tag {
                    DATA_VIEW => None,
                    _ => Some(u8::try_from(data).ok().and_then(TaKind::from_clone_code).ok_or(Stop::Damaged)?),
                };
                let follows = length == FOLLOWS;
                let length = if follows {
                    let all = cx.engine().buffer_memory(&buffer).map_or(0, |memory| memory.length);
                    all.checked_sub(offset).ok_or(Stop::Damaged)? / kind.map_or(1, TaKind::elsize)
                } else {
                    usize::try_from(length).map_err(|_| Stop::Damaged)?
                };
                let view = match kind {
                    None => cx.with(|ctx| ctx.new_data_view_value(&buffer, offset, length))?,
                    Some(kind) => cx.with(|ctx| ctx.new_typed_array_view(kind, &buffer, offset, length))?,
                };
                if follows {
                    cx.engine().let_view_follow_buffer(&view);
                }
                (*this).replace(number, &view);
                view
            }
            MODULE => {
                let (number, length) = (reader.word()?, reader.length()?);
                let bytes = reader.take(length)?.to_vec();
                let mut options = Options::default();
                for _ in 0..reader.word()? {
                    options.builtins.push(reader.text()?);
                }
                if reader.word()? != 0 {
                    options.string_constants = Some(reader.text()?);
                }
                let known = Compiled::shared(number)
                    .filter(|module| data == std::process::id() && module.bytes() == bytes && *module.options() == options);
                let module = known.map_or_else(|| Compiled::new(&bytes, &options), Ok).map_err(|_| Stop::Damaged)?;
                reader.begin(cx.with(|ctx| lumen_wasm::module_object(ctx, module)))
            }
            USER.. => {
                let number = reader.objects.len();
                reader.begin(Value::Undefined);
                let Host { callbacks, closure, .. } = reader.host;
                let read = callbacks.as_ref().and_then(|callbacks| callbacks.read).ok_or(Stop::Damaged)?;
                let object = read(cx.raw(), this as *mut JSStructuredCloneReader, (*this).policy, tag, data, closure);
                if object.is_null() {
                    return Err(if (*cx.0).exception.is_some() { Stop::Reported } else { Stop::Error(JS_SCERR_UNSUPPORTED_TYPE) });
                }
                let object = object_value(object);
                (*this).replace(number, &object);
                object
            }
            _ => return Err(Stop::Damaged),
        })
    }

    unsafe fn properties(this: *mut Reader, object: &Value) -> Result<(), Stop> {
        let cx = (*this).host.cx;
        loop {
            let key = match (*this).pair()? {
                (END, _) => return Ok(()),
                (INTEGER, index) => Value::str(index.to_string()),
                (tag @ (NARROW_STRING | WIDE_STRING), length) => (*this).string(tag, length as usize)?,
                _ => return Err(Stop::Damaged),
            };
            let value = Reader::value(this)?;
            let Value::Str(key) = key else { unreachable!("a string") };
            cx.with(|ctx| ctx.create_data_property(object, &key, value))?;
        }
    }

    unsafe fn error(this: *mut Reader, has_cause: bool) -> Result<Value, Stop> {
        let cx = (*this).host.cx;
        // The strings below are no objects, so this order gives the same numbers.
        let name = (*this).text()?;
        let kind = match &*name {
            "EvalError" | "RangeError" | "ReferenceError" | "SyntaxError" | "TypeError" | "URIError" => &*name,
            _ => "Error",
        };
        let error = (*this).begin(cx.with(|ctx| ctx.make_error(kind, "")));
        let define = |name: &str, value: Value| {
            let own = Descriptor {
                value: Some(value),
                writable: Some(true),
                enumerable: Some(false),
                configurable: Some(true),
                ..Descriptor::default()
            };
            cx.with(|ctx| ctx.define_own(&error, &Value::str(name), &own))
        };
        match Reader::value(this)? {
            Value::Undefined => cx.with(|ctx| ctx.reflect_delete(&error, &Value::str("message")))?,
            message => define("message", message)?,
        };
        let stack = Reader::value(this)?;
        cx.with(|ctx| ctx.set_error_stack(&error, stack));
        if has_cause {
            define("cause", Reader::value(this)?)?;
        }
        Ok(error)
    }

    /// Receive one transferred object.
    unsafe fn transfer(this: *mut Reader) -> Result<Value, Stop> {
        let Host { cx, callbacks, closure } = (*this).host;
        match (*this).pair()? {
            (TRANSFERRED_BUFFER, _) => {
                let (bytes, limit) = (*this).buffer()?;
                Ok(cx.with(|ctx| ctx.new_array_buffer(bytes, limit)))
            }
            (TRANSFERRED_OBJECT, tag) => {
                let extra = (*this).word()?;
                let read = callbacks.as_ref().and_then(|callbacks| callbacks.readTransfer).ok_or(Stop::Damaged)?;
                let mut object = std::ptr::null_mut();
                let out = JS::MutableHandle { _phantom_0: std::marker::PhantomData, ptr: &mut object };
                let reader = this as *mut JSStructuredCloneReader;
                if !read(cx.raw(), reader, (*this).policy, tag, std::ptr::null_mut(), extra, closure, out) || object.is_null() {
                    return Err(if (*cx.0).exception.is_some() { Stop::Reported } else { Stop::Error(JS_SCERR_TRANSFERABLE) });
                }
                Ok(object_value(object))
            }
            _ => Err(Stop::Damaged),
        }
    }

    unsafe fn run(this: *mut Reader) -> Result<Value, Stop> {
        if (*this).pair()? != (HEADER, FORMAT) {
            return Err(Stop::Damaged);
        }
        let (TRANSFERS, count) = (*this).pair()? else { return Err(Stop::Damaged) };
        for _ in 0..count {
            let object = Reader::transfer(this)?;
            (*this).begin(object);
        }
        Reader::value(this)
    }
}

/// The number with these bits. All that are no number become the one that the engine uses.
fn canonical(bits: u64) -> f64 {
    let number = f64::from_bits(bits);
    if number.is_nan() { f64::NAN } else { number }
}

pub unsafe fn JS_ReadStructuredClone(
    cx: *mut JSContext,
    data: *const JSStructuredCloneData,
    _version: u32,
    _scope: JS::StructuredCloneScope,
    value: JS::MutableHandleValue,
    policy: *const JS::CloneDataPolicy,
    callbacks: *const JSStructuredCloneCallbacks,
    closure: *mut c_void,
) -> bool {
    let cx = Cx::of(cx);
    let host = Host { cx, callbacks, closure };
    let bytes = std::mem::take(bytes_of(data as *mut JSStructuredCloneData));
    let mut reader = Reader { host, policy, bytes, at: 0, objects: Vec::new() };
    let result = Reader::run(&mut reader);
    *bytes_of(data as *mut JSStructuredCloneData) = reader.bytes;
    match result {
        Ok(result) => {
            *value.ptr = cx.to_js(&result);
            true
        }
        Err(stop) => {
            host.report(stop);
            false
        }
    }
}

pub unsafe fn JS_ReadUint32Pair(reader: *mut JSStructuredCloneReader, tag: *mut u32, data: *mut u32) -> bool {
    let reader = &mut *(reader as *mut Reader);
    match reader.pair() {
        Ok(pair) => {
            (*tag, *data) = pair;
            true
        }
        Err(_) => false,
    }
}

pub unsafe fn JS_ReadBytes(reader: *mut JSStructuredCloneReader, bytes: *mut c_void, length: usize) -> bool {
    let reader = &mut *(reader as *mut Reader);
    match reader.take(length) {
        Ok(from) => {
            std::ptr::copy_nonoverlapping(from.as_ptr(), bytes as *mut u8, length);
            true
        }
        Err(_) => false,
    }
}
