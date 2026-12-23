//! Split out of builtins/mod.rs (behavior-preserving move).

use super::*;
use lumen_common::buffer::{BufferError, ByteStore, StoreSlot};

pub(super) fn install_shared_array_buffer(it: &mut Interp) {
    // Modeled as a plain ArrayBuffer (no real sharing) — enough for tests that just need the type.
    let proto = Object::new(Some(it.object_proto.clone()));
    it.extra_protos.insert("SharedArrayBuffer", proto.clone());
    // byteLength/maxByteLength/growable accessor getters on the prototype.
    // SharedArrayBuffer.prototype accessors require a shared buffer: reject a plain ArrayBuffer
    // `this` with a TypeError (the shared side table is the discriminator).
    fn require_shared_buffer(i: &Interp, this: &Value) -> Result<(), Value> {
        let shared = matches!(this, Value::Obj(o) if i.shared_buffers.contains_key(&(Gc::as_ptr(o) as usize)));
        if !shared {
            return Err(i.make_error("TypeError", "requires a SharedArrayBuffer"));
        }
        Ok(())
    }
    let sab_getter = |it: &mut Interp, proto: &Gc, name: &str, f: NativeFn| {
        let g = it.make_native(&format!("get {name}"), 0, f);
        proto.borrow_mut().props.insert(
            name,
            Property::accessor_prop(Some(Value::Obj(g)), None, false, true),
        );
    };
    sab_getter(it, &proto, "byteLength", |i, this, _| {
        require_shared_buffer(i, &this)?;
        let p = this
            .as_obj()
            .filter(|o| o.borrow().props.contains("\u{0}ab_max_byte_length"))
            .map(|o| Gc::as_ptr(o) as usize)
            .ok_or_else(|| i.make_error("TypeError", "not a SharedArrayBuffer"))?;
        Ok(Value::Num(
            i.array_buffers.get(&p).map(|b| b.len()).unwrap_or(0) as f64,
        ))
    });
    sab_getter(it, &proto, "maxByteLength", |i, this, _| {
        require_shared_buffer(i, &this)?;
        this.as_obj()
            .and_then(|o| {
                o.borrow()
                    .props
                    .get("\u{0}ab_max_byte_length")
                    .map(|p| p.value())
            })
            .ok_or_else(|| i.make_error("TypeError", "not a SharedArrayBuffer"))
    });
    sab_getter(it, &proto, "growable", |i, this, _| {
        require_shared_buffer(i, &this)?;
        this.as_obj()
            .and_then(|o| o.borrow().props.get("\u{0}ab_resizable").map(|p| p.value()))
            .ok_or_else(|| i.make_error("TypeError", "not a SharedArrayBuffer"))
    });
    // grow(newLength): only allowed for a growable buffer and only to a larger size.
    it.def_method(&proto, "grow", 1, |i, this, a| {
        let o = this
            .as_obj()
            .cloned()
            .ok_or_else(|| i.make_error("TypeError", "not a SharedArrayBuffer"))?;
        let growable = ab(i.get_member(&this, "growable"))?;
        if !i.to_boolean(&growable) {
            return Err(i.make_error("TypeError", "SharedArrayBuffer is not growable"));
        }
        let mv = ab(i.get_member(&this, "maxByteLength"))?;
        let max = ab(i.to_number(&mv))? as usize;
        let new_len = ab(i.to_number(&arg(a, 0)))?;
        let ptr = Gc::as_ptr(&o) as usize;
        let cur = i.array_buffers.get(&ptr).map(|b| b.len()).unwrap_or(0);
        if !new_len.is_finite() || new_len < cur as f64 || new_len as usize > max {
            return Err(i.make_error("RangeError", "SharedArrayBuffer grow out of range"));
        }
        let new_len = new_len as usize;
        let id = match i.get_member(&this, "\u{0}sab_id") {
            Ok(Value::Num(id)) => id as u64,
            _ => return Err(i.make_error("TypeError", "not a SharedArrayBuffer")),
        };
        let memory = crate::interpreter::shared_mem_get(id)
            .ok_or_else(|| i.make_error("TypeError", "SharedArrayBuffer backing store is gone"))?;
        let mut bytes = memory.lock().unwrap();
        let len = bytes.len();
        if new_len > len {
            bytes
                .try_reserve_exact(new_len - len)
                .map_err(|_| i.make_error("RangeError", "SharedArrayBuffer allocation too large"))?;
        }
        let store = i
            .array_buffers
            .get(&ptr)
            .ok_or_else(|| i.make_error("TypeError", "SharedArrayBuffer backing is detached"))?;
        store
            .grow_metadata_to(new_len)
            .map_err(|e| buffer_error(i, e))?;
        bytes.resize(new_len, 0);
        Ok(Value::Undefined)
    });
    if let Some(key) = well_known_key(it, "toStringTag") {
        proto.borrow_mut().props.insert(
            key,
            Property::data(Value::str("SharedArrayBuffer"), false, false, true),
        );
    }
    it.def_method(&proto, "slice", 2, |i, this, a| {
        // RequireInternalSlot + IsSharedArrayBuffer(O).
        let o = this
            .as_obj()
            .filter(|o| i.shared_buffers.contains_key(&(Gc::as_ptr(o) as usize)))
            .ok_or_else(|| {
                i.make_error(
                    "TypeError",
                    "SharedArrayBuffer.prototype.slice requires a SharedArrayBuffer",
                )
            })?;
        let ptr = Gc::as_ptr(o) as usize;
        let len = i.array_buffers.get(&ptr).map(|b| b.len()).unwrap_or(0) as i64;
        let begin = norm_index(ab(i.to_number(&arg(a, 0)))?, len);
        let end = match arg(a, 1) {
            Value::Undefined => len,
            v => norm_index(ab(i.to_number(&v))?, len),
        };
        let new_len = (end - begin).max(0) as usize;
        // SpeciesConstructor(O, %SharedArrayBuffer%) makes the result, validated as a distinct,
        // large-enough SharedArrayBuffer.
        let sab_ctor = i
            .global
            .borrow()
            .props
            .get("SharedArrayBuffer")
            .map(|p| p.value())
            .unwrap_or(Value::Undefined);
        let ctor = species_constructor(i, &this, &sab_ctor)?;
        let new_buf = ab(i.construct(ctor, &[Value::Num(new_len as f64)]))?;
        let nptr = match &new_buf {
            Value::Obj(no) if i.shared_buffers.contains_key(&(Gc::as_ptr(no) as usize)) => {
                Gc::as_ptr(no) as usize
            }
            _ => {
                return Err(i.make_error(
                    "TypeError",
                    "slice species did not create a SharedArrayBuffer",
                ));
            }
        };
        if nptr == ptr {
            return Err(i.make_error(
                "TypeError",
                "slice species returned the same SharedArrayBuffer",
            ));
        }
        // The new buffer must be at least `new_len` bytes.
        let dst_byte_len = i.array_buffers.get(&nptr).map(|b| b.len()).unwrap_or(0);
        if dst_byte_len < new_len {
            return Err(i.make_error("TypeError", "slice species buffer is too small"));
        }
        // A SharedArrayBuffer's bytes live in the process-global shared block keyed by the shared-buffer id slot.
        let src_id = match i.get_member(&this, "\u{0}sab_id") {
            Ok(Value::Num(n)) => n as u64,
            _ => return Err(i.make_error("TypeError", "not a SharedArrayBuffer")),
        };
        let src = crate::interpreter::shared_mem_get(src_id)
            .map(|m| m.lock().unwrap().clone())
            .unwrap_or_default();
        if begin < end && (end as usize) <= src.len() {
            let slice = src[begin as usize..end as usize].to_vec();
            if let Ok(Value::Num(dst_id)) = i.get_member(&new_buf, "\u{0}sab_id") {
                if let Some(m) = crate::interpreter::shared_mem_get(dst_id as u64) {
                    let mut buf = m.lock().unwrap();
                    let n = slice.len().min(buf.len());
                    buf[..n].copy_from_slice(&slice[..n]);
                }
            }
        }
        Ok(new_buf)
    });
    let ctor = it.make_native("SharedArrayBuffer", 1, |i, _t, a| {
        if !i.flags.constructing {
            return Err(i.make_error("TypeError", "SharedArrayBuffer constructor requires 'new'"));
        }
        // ToIndex(length), then the options bag's maxByteLength — both *before* object creation
        // (a poisoned newTarget.prototype getter fires next), with allocation limits checked last.
        let nraw = ab(i.to_number(&arg(a, 0)))?;
        let n = if nraw.is_nan() { 0.0 } else { nraw.trunc() };
        if !(0.0..=9007199254740991.0).contains(&n) {
            return Err(i.make_error("RangeError", "Invalid SharedArrayBuffer length"));
        }
        let mut max: Option<f64> = None;
        if let Value::Obj(_) = arg(a, 1) {
            let mbl = ab(i.get_member(&arg(a, 1), "maxByteLength"))?;
            if !matches!(mbl, Value::Undefined) {
                let m = ab(i.to_number(&mbl))?;
                let m = if m.is_nan() { 0.0 } else { m.trunc() };
                if !(0.0..=9007199254740991.0).contains(&m) || m < n {
                    return Err(i.make_error("RangeError", "Invalid maxByteLength"));
                }
                max = Some(m);
            }
        }
        // OrdinaryCreateFromConstructor: the prototype comes from newTarget (abrupt propagates).
        let obj = new_from_ctor(i, "SharedArrayBuffer")?;
        // Data allocation happens after the object exists — an oversized request fails here.
        let len = n as usize;
        if n as u128 > MAX_BUFFER_BYTES as u128
            || max.is_some_and(|m| m as u128 > MAX_BUFFER_BYTES as u128)
        {
            return Err(i.make_error("RangeError", "SharedArrayBuffer allocation too large"));
        }
        let bp = Gc::as_ptr(&obj) as usize;
        i.gc_pin(&obj);
        let store = match max {
            Some(max) => ByteStore::metadata_only(len).with_max_len(max as usize),
            None => ByteStore::metadata_only(len),
        };
        i.array_buffers.insert(bp, store.into());
        set_internal(
            &obj,
            "\u{0}ab_max_byte_length",
            Value::Num(max.unwrap_or(n)),
        );
        set_internal(&obj, "\u{0}ab_resizable", Value::Bool(max.is_some()));
        let id = crate::interpreter::alloc_shared_mem(len);
        i.shared_buffers.insert(bp, id);
        set_internal(&obj, "\u{0}sab_id", Value::Num(id as f64));
        Ok(Value::Obj(obj))
    });
    ctor.borrow_mut().props.insert(
        "prototype",
        Property::data(Value::Obj(proto.clone()), false, false, false),
    );
    proto
        .borrow_mut()
        .props
        .insert("constructor", Property::builtin(Value::Obj(ctor.clone())));
    install_species(it, &ctor); // SharedArrayBuffer[@@species] returns `this`
    set_builtin(&it.global, "SharedArrayBuffer", Value::Obj(ctor));
}

/// ArrayBuffer.prototype.transfer / transferToFixedLength: move the bytes into a fresh fixed-length
/// buffer and detach the source (a TypeError if it's already detached).
fn ab_transfer(i: &mut Interp, this: Value, a: &[Value]) -> Result<Value, Value> {
    ab_transfer_impl(i, this, a, false)
}
fn ab_transfer_fixed(i: &mut Interp, this: Value, a: &[Value]) -> Result<Value, Value> {
    ab_transfer_impl(i, this, a, true)
}
/// ArrayBuffer.prototype.transfer / transferToFixedLength: move the source's bytes into a new
/// buffer of `newLength` and detach the source. `transfer` preserves the source's resizability
/// (its maxByteLength); `transferToFixedLength` always produces a fixed-length buffer.
fn ab_transfer_impl(i: &mut Interp, this: Value, a: &[Value], fixed: bool) -> Result<Value, Value> {
    let o = this
        .as_obj()
        .filter(|o| o.borrow().props.contains("\u{0}ab_max_byte_length"))
        .cloned()
        .ok_or_else(|| i.make_error("TypeError", "not an ArrayBuffer"))?;
    let ptr = Gc::as_ptr(&o) as usize;
    if i.shared_buffers.contains_key(&ptr) {
        return Err(i.make_error("TypeError", "transfer requires a non-shared ArrayBuffer"));
    }
    // The newLength argument is read (observably) before detachability is verified.
    let new_len = match arg(a, 0) {
        Value::Undefined => None,
        v => {
            let n = ab(i.to_number(&v))?;
            let n = if n.is_nan() { 0.0 } else { n.trunc() };
            if n < 0.0 || !n.is_finite() || n as usize > MAX_BUFFER_BYTES {
                return Err(i.make_error("RangeError", "invalid transfer length"));
            }
            Some(n as usize)
        }
    };
    if i.buffer_immutable(ptr) {
        return Err(i.make_error("TypeError", "an immutable ArrayBuffer is not detachable"));
    }
    let Some(src_len) = i.array_buffers.get(&ptr).map(|s| s.len()) else {
        return Err(i.make_error("TypeError", "ArrayBuffer is detached"));
    };
    let new_len = new_len.unwrap_or(src_len);
    // transfer() preserves the source's resizability; transferToFixedLength() is always fixed.
    let src_resizable = matches!(i.get_member(&this, "resizable"), Ok(Value::Bool(true)));
    let src_max = match i.get_member(&this, "maxByteLength") {
        Ok(Value::Num(n)) => n as usize,
        _ => new_len,
    };
    // Detach the source, taking its bytes (no copy for an owned store).
    let detached = match i.array_buffers.get(&ptr) {
        Some(src) => src.detach(),
        None => Err(BufferError::Detached),
    };
    let mut bytes = detached.map_err(|e| buffer_error(i, e))?;
    i.array_buffers.remove(&ptr);
    bytes.resize(new_len, 0);
    let max = (!fixed && src_resizable).then_some(src_max);
    let (bv, _) = array_buffer_from_store(i, store_with_max(ByteStore::new(bytes), max).into());
    if let (Some(m), Value::Obj(nb)) = (max, &bv) {
        set_internal(nb, "\u{0}ab_max_byte_length", Value::Num(m as f64));
    }
    Ok(bv)
}

/// `store` made resizable up to `max` when given.
fn store_with_max(store: ByteStore, max: Option<usize>) -> ByteStore {
    match max {
        Some(m) => store.with_max_len(m),
        None => store,
    }
}

/// `len` zero bytes, resizable up to `max` when given.
fn new_store(len: usize, max: Option<usize>) -> ByteStore {
    store_with_max(ByteStore::zeroed(len), max)
}

/// The JS error for a store operation the shared buffer refused.
pub(crate) fn buffer_error(i: &Interp, e: BufferError) -> Value {
    let msg = match e {
        BufferError::Pinned => {
            "ArrayBuffer has live exports and cannot be resized, transferred or detached"
        }
        BufferError::Detached => "ArrayBuffer is detached",
        BufferError::ReadOnly => "ArrayBuffer is immutable",
        e => e.message(),
    };
    let kind = match e {
        BufferError::TooLarge | BufferError::OutOfBounds => "RangeError",
        _ => "TypeError",
    };
    i.make_error(kind, msg)
}

/// A fixed-length ArrayBuffer owning `bytes` (no copy).
pub(crate) fn array_buffer_from_vec(i: &mut Interp, bytes: Vec<u8>) -> Value {
    array_buffer_from_store(i, ByteStore::new(bytes).into()).0
}

/// A new ArrayBuffer object over `store`; its maxByteLength / resizable slots mirror the store.
pub(crate) fn array_buffer_from_store(i: &mut Interp, store: StoreSlot) -> (Value, usize) {
    let obj = Object::new(i.extra_protos.get("ArrayBuffer").cloned());
    let p = Gc::as_ptr(&obj) as usize;
    i.gc_pin(&obj);
    // byteLength/detached derive from the side table; only max/resizable need stored slots, hidden
    // behind NUL-prefixed keys and surfaced through prototype accessor getters.
    let max = (store.max_len() as u64).min(9007199254740991);
    set_internal(&obj, "\u{0}ab_max_byte_length", Value::Num(max as f64));
    set_internal(&obj, "\u{0}ab_resizable", Value::Bool(store.is_resizable()));
    i.array_buffers.insert(p, store);
    (Value::Obj(obj), p)
}

fn make_array_buffer(i: &mut Interp, byte_len: usize) -> (Value, usize) {
    array_buffer_from_store(i, ByteStore::zeroed(byte_len).into())
}

/// `get ArrayBuffer.prototype.byteLength`.
pub(crate) fn ab_bytelength_get(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    if let Value::Obj(o) = &this {
        if i.shared_buffers.contains_key(&(Gc::as_ptr(o) as usize)) {
            return Err(i.make_error("TypeError", "requires a non-shared ArrayBuffer"));
        }
    }
    let p = this
        .as_obj()
        .filter(|o| o.borrow().props.contains("\u{0}ab_max_byte_length"))
        .map(|o| Gc::as_ptr(o) as usize)
        .ok_or_else(|| i.make_error("TypeError", "not an ArrayBuffer"))?;
    // Detached (absent from the side table) → 0.
    Ok(Value::Num(
        i.array_buffers.get(&p).map(|b| b.len()).unwrap_or(0) as f64,
    ))
}

pub(super) fn install_array_buffer(it: &mut Interp) {
    let proto = Object::new(Some(it.object_proto.clone()));
    it.extra_protos.insert("ArrayBuffer", proto.clone());
    set_to_string_tag(it, &proto, "ArrayBuffer");
    // byteLength/maxByteLength/resizable/detached are accessor getters on the prototype.
    // ArrayBuffer.prototype accessors/methods require a non-shared buffer: reject a SharedArrayBuffer
    // `this` with a TypeError (both buffer kinds carry the max-byte-length slot, so brand alone isn't enough).
    fn reject_shared_buffer(i: &Interp, this: &Value) -> Result<(), Value> {
        if let Value::Obj(o) = this {
            if i.shared_buffers.contains_key(&(Gc::as_ptr(o) as usize)) {
                return Err(i.make_error("TypeError", "requires a non-shared ArrayBuffer"));
            }
        }
        Ok(())
    }
    let ab_getter = |it: &mut Interp, proto: &Gc, name: &str, f: NativeFn| {
        let g = it.make_native(&format!("get {name}"), 0, f);
        proto.borrow_mut().props.insert(
            name,
            Property::accessor_prop(Some(Value::Obj(g)), None, false, true),
        );
    };
    ab_getter(it, &proto, "byteLength", ab_bytelength_get);
    ab_getter(it, &proto, "maxByteLength", |i, this, _| {
        reject_shared_buffer(i, &this)?;
        match this.as_obj().and_then(|o| {
            o.borrow()
                .props
                .get("\u{0}ab_max_byte_length")
                .map(|pr| pr.value())
        }) {
            Some(v) => {
                // A detached buffer reports 0.
                let detached = this
                    .as_obj()
                    .map(|o| !i.array_buffers.contains_key(&(Gc::as_ptr(o) as usize)))
                    .unwrap_or(true);
                Ok(if detached { Value::Num(0.0) } else { v })
            }
            None => Err(i.make_error("TypeError", "not an ArrayBuffer")),
        }
    });
    ab_getter(it, &proto, "resizable", |i, this, _| {
        reject_shared_buffer(i, &this)?;
        match this.as_obj().and_then(|o| {
            o.borrow()
                .props
                .get("\u{0}ab_resizable")
                .map(|pr| pr.value())
        }) {
            Some(v) => Ok(v),
            None => Err(i.make_error("TypeError", "not an ArrayBuffer")),
        }
    });
    ab_getter(it, &proto, "detached", |i, this, _| {
        reject_shared_buffer(i, &this)?;
        let o = this
            .as_obj()
            .filter(|o| o.borrow().props.contains("\u{0}ab_max_byte_length"))
            .ok_or_else(|| i.make_error("TypeError", "not an ArrayBuffer"))?;
        Ok(Value::Bool(
            !i.array_buffers.contains_key(&(Gc::as_ptr(o) as usize)),
        ))
    });
    ab_getter(it, &proto, "immutable", |i, this, _| {
        reject_shared_buffer(i, &this)?;
        let o = this
            .as_obj()
            .filter(|o| o.borrow().props.contains("\u{0}ab_max_byte_length"))
            .ok_or_else(|| i.make_error("TypeError", "not an ArrayBuffer"))?;
        Ok(Value::Bool(i.buffer_immutable(Gc::as_ptr(o) as usize)))
    });
    it.def_method(&proto, "slice", 2, |i, this, a| {
        // RequireInternalSlot([[ArrayBufferData]]), reject a shared buffer, then a detached one.
        reject_shared_buffer(i, &this)?;
        let o = this
            .as_obj()
            .filter(|o| o.borrow().props.contains("\u{0}ab_max_byte_length"))
            .ok_or_else(|| {
                i.make_error(
                    "TypeError",
                    "ArrayBuffer.prototype.slice requires an ArrayBuffer",
                )
            })?;
        let ptr = Gc::as_ptr(o) as usize;
        if !i.array_buffers.contains_key(&ptr) {
            return Err(i.make_error("TypeError", "Cannot slice a detached ArrayBuffer"));
        }
        let len = i.array_buffers[&ptr].len() as i64;
        let begin = norm_index(ab(i.to_number(&arg(a, 0)))?, len);
        let end = match arg(a, 1) {
            Value::Undefined => len,
            v => norm_index(ab(i.to_number(&v))?, len),
        };
        let new_len = (end - begin).max(0) as usize;
        // SpeciesConstructor(O, %ArrayBuffer%) creates the result buffer, then it is validated.
        let ab_ctor = i
            .global
            .borrow()
            .props
            .get("ArrayBuffer")
            .map(|p| p.value())
            .unwrap_or(Value::Undefined);
        let ctor = species_constructor(i, &this, &ab_ctor)?;
        let new_buf = ab(i.construct(ctor, &[Value::Num(new_len as f64)]))?;
        let nptr = match &new_buf {
            Value::Obj(no) if no.borrow().props.contains("\u{0}ab_max_byte_length") => {
                Gc::as_ptr(no) as usize
            }
            _ => {
                return Err(i.make_error("TypeError", "slice species did not create an ArrayBuffer"))
            }
        };
        if i.shared_buffers.contains_key(&nptr) {
            return Err(i.make_error("TypeError", "slice species returned a SharedArrayBuffer"));
        }
        if !i.array_buffers.contains_key(&nptr) {
            return Err(i.make_error("TypeError", "slice species returned a detached ArrayBuffer"));
        }
        if nptr == ptr {
            return Err(i.make_error("TypeError", "slice species returned the same ArrayBuffer"));
        }
        if i.buffer_immutable(nptr) {
            return Err(i.make_error("TypeError", "slice species returned an immutable buffer"));
        }
        if i.array_buffers[&nptr].len() < new_len {
            return Err(i.make_error("TypeError", "slice species buffer is too small"));
        }
        // The species constructor may have detached or shrunk the source.
        let Some(src) = i.array_buffers.get(&ptr) else {
            return Err(i.make_error("TypeError", "source ArrayBuffer was detached during slice"));
        };
        let (begin, end) = (begin.min(src.len() as i64), end.min(src.len() as i64));
        if begin < end {
            // Copied out first: two buffer objects may share one store.
            let slice = src.bytes()[begin as usize..end as usize].to_vec();
            i.array_buffers[&nptr].write_at(0, &slice);
        }
        Ok(new_buf)
    });
    it.def_method(&proto, "resize", 1, |i, this, a| {
        let o = this
            .as_obj()
            .cloned()
            .ok_or_else(|| i.make_error("TypeError", "not an ArrayBuffer"))?;
        let rv = ab(i.get_member(&this, "resizable"))?;
        if !i.to_boolean(&rv) {
            return Err(i.make_error("TypeError", "ArrayBuffer is not resizable"));
        }
        let mv = ab(i.get_member(&this, "maxByteLength"))?;
        let max = ab(i.to_number(&mv))? as usize;
        let new_len = ab(i.to_number(&arg(a, 0)))?;
        let new_len = if new_len.is_nan() {
            0.0
        } else {
            new_len.trunc()
        };
        if !new_len.is_finite() || new_len < 0.0 {
            return Err(i.make_error("RangeError", "ArrayBuffer resize out of range"));
        }
        // The coercion may have detached the buffer — that is a TypeError, checked before the
        // max-length RangeError.
        if !i.array_buffers.contains_key(&(Gc::as_ptr(&o) as usize)) {
            return Err(i.make_error("TypeError", "ArrayBuffer is detached"));
        }
        if new_len as usize > max {
            return Err(i.make_error("RangeError", "ArrayBuffer resize out of range"));
        }
        let n = new_len as usize;
        if i.buffer_immutable(Gc::as_ptr(&o) as usize) {
            return Err(i.make_error("TypeError", "ArrayBuffer is immutable"));
        }
        if let Some(buf) = i.array_buffers.get(&(Gc::as_ptr(&o) as usize)) {
            buf.resize(n).map_err(|e| buffer_error(i, e))?;
        }
        // byteLength derives from the backing store length, which the resize above updated.
        Ok(Value::Undefined)
    });
    it.def_method(&proto, "transfer", 0, ab_transfer);
    it.def_method(&proto, "transferToFixedLength", 0, ab_transfer_fixed);
    // Immutable-ArrayBuffer proposal: move the bytes into a fresh immutable (always fixed-length)
    // buffer, detaching the source; or copy a range into an immutable buffer (source intact).
    it.def_method(&proto, "transferToImmutable", 0, |i, this, a| {
        let bv = ab_transfer_fixed(i, this, a)?;
        if let Value::Obj(o) = &bv {
            if let Some(store) = i.array_buffers.get(&(Gc::as_ptr(o) as usize)) {
                store.set_readonly();
            }
        }
        Ok(bv)
    });
    it.def_method(&proto, "sliceToImmutable", 2, |i, this, a| {
        reject_shared_buffer(i, &this)?;
        let ptr = this
            .as_obj()
            .filter(|o| o.borrow().props.contains("\u{0}ab_max_byte_length"))
            .map(|o| Gc::as_ptr(o) as usize)
            .ok_or_else(|| i.make_error("TypeError", "not an ArrayBuffer"))?;
        if !i.array_buffers.contains_key(&ptr) {
            return Err(i.make_error("TypeError", "ArrayBuffer is detached"));
        }
        let len = i.array_buffers[&ptr].len() as i64;
        let begin = norm_index(ab(i.to_number(&arg(a, 0)))?, len);
        let end = match arg(a, 1) {
            Value::Undefined => len,
            v => norm_index(ab(i.to_number(&v))?, len),
        };
        // Coercing start/end may have detached or shrunk the source buffer: detachment is a
        // TypeError, and a resolved range past the current length is a RangeError.
        let bytes = i
            .array_buffers
            .get(&ptr)
            .ok_or_else(|| i.make_error("TypeError", "ArrayBuffer is detached"))?;
        let cur = bytes.len() as i64;
        if begin < end && end > cur {
            return Err(i.make_error(
                "RangeError",
                "source ArrayBuffer shrank below the resolved range",
            ));
        }
        let slice = if begin < end {
            bytes.bytes()[begin as usize..end as usize].to_vec()
        } else {
            Vec::new()
        };
        let store = ByteStore::new(slice).readonly();
        Ok(array_buffer_from_store(i, store.into()).0)
    });
    let ctor = it.make_native("ArrayBuffer", 1, |i, _t, a| {
        if !i.flags.constructing {
            return Err(i.make_error("TypeError", "ArrayBuffer constructor requires 'new'"));
        }
        // ToIndex(length): NaN → 0, truncate; negative or non-finite is a RangeError.
        let n = ab(i.to_number(&arg(a, 0)))?;
        let n = if n.is_nan() { 0.0 } else { n.trunc() };
        if n < 0.0 || !n.is_finite() {
            return Err(i.make_error("RangeError", "Invalid ArrayBuffer length"));
        }
        // GetArrayBufferMaxByteLengthOption: coerced before the object is created.
        let max: Option<f64> = if let Value::Obj(_) = arg(a, 1) {
            let mbl = ab(i.get_member(&arg(a, 1), "maxByteLength"))?;
            if matches!(mbl, Value::Undefined) {
                None
            } else {
                let m = ab(i.to_number(&mbl))?;
                let m = if m.is_nan() { 0.0 } else { m.trunc() };
                if m < 0.0 || !m.is_finite() {
                    return Err(i.make_error("RangeError", "Invalid maxByteLength"));
                }
                Some(m)
            }
        } else {
            None
        };
        if let Some(m) = max {
            if m < n {
                return Err(i.make_error("RangeError", "maxByteLength is below the length"));
            }
        }
        // OrdinaryCreateFromConstructor: new.target's prototype is read (observably) before the
        // data block is allocated, so a poisoned getter beats an allocation RangeError.
        let obj = new_from_ctor(i, "ArrayBuffer")?;
        if n as usize > MAX_BUFFER_BYTES || max.is_some_and(|m| m as usize > MAX_BUFFER_BYTES) {
            return Err(i.make_error("RangeError", "ArrayBuffer allocation too large"));
        }
        let len = n as usize;
        let p = Gc::as_ptr(&obj) as usize;
        i.gc_pin(&obj);
        i.array_buffers
            .insert(p, new_store(len, max.map(|m| m as usize)).into());
        set_internal(
            &obj,
            "\u{0}ab_max_byte_length",
            Value::Num(max.unwrap_or(n)),
        );
        set_internal(&obj, "\u{0}ab_resizable", Value::Bool(max.is_some()));
        Ok(Value::Obj(obj))
    });
    ctor.borrow_mut().props.insert(
        "prototype",
        Property::data(Value::Obj(proto.clone()), false, false, false),
    );
    proto
        .borrow_mut()
        .props
        .insert("constructor", Property::builtin(Value::Obj(ctor.clone())));
    it.def_method(&ctor, "isView", 1, |i, _t, a| {
        // A view is a TypedArray or a DataView (identified by its internal buffer slot).
        let is_view = match arg(a, 0) {
            Value::Obj(o) => {
                i.typed_arrays.contains_key(&(Gc::as_ptr(&o) as usize))
                    || o.borrow().props.contains("\u{0}dv_buffer")
            }
            _ => false,
        };
        Ok(Value::Bool(is_view))
    });
    install_species(it, &ctor); // ArrayBuffer[@@species] returns `this`
    set_builtin(&it.global, "ArrayBuffer", Value::Obj(ctor));
}

/// A %TypedArray%.prototype method: brand-check the receiver, then delegate to the like-named
/// Array.prototype method.
fn ta_delegate(i: &mut Interp, this: &Value, method: &str, args: &[Value]) -> Result<Value, Value> {
    let info = map_ptr(this).and_then(|p| i.typed_arrays.get(&p).copied());
    let info = match info {
        Some(info) => info,
        None => return Err(i.make_error("TypeError", "method called on a non-TypedArray receiver")),
    };
    // ValidateTypedArray: a detached (or out-of-bounds, after a resizable buffer shrank) backing
    // buffer makes the operation throw.
    if i.ta_len(&info).is_none() {
        return Err(i.make_error(
            "TypeError",
            "Cannot perform operation on a detached or out-of-bounds TypedArray",
        ));
    }
    // %TypedArray%.prototype.with has TypedArray-specific semantics (value coerced to the element
    // type *before* the index bounds check) that the generic Array delegation can't reproduce.
    if method == "with" {
        let len = i.ta_len(&info).unwrap_or(0);
        let rel = ab(i.to_number(&arg(args, 0)))?;
        let rel = if rel.is_nan() { 0.0 } else { rel.trunc() };
        let actual = if rel >= 0.0 { rel } else { len as f64 + rel };
        // Coerce the value to the element type (this can run user code).
        let coerced = if info.kind.is_bigint() {
            Value::BigInt(ab(i.to_bigint(&arg(args, 1)))?)
        } else {
            Value::Num(ab(i.to_number(&arg(args, 1)))?)
        };
        // IsValidIntegerIndex is re-checked against the *current* length: coercing the value may
        // have grown or shrunk a resizable backing buffer.
        let cur_len = i.ta_len(&info).unwrap_or(0);
        if actual < 0.0 || actual >= cur_len as f64 {
            return Err(i.make_error("RangeError", "invalid TypedArray index"));
        }
        let actual = actual as usize;
        // `with` uses TypedArrayCreateSameType — it ignores `@@species`.
        let (new_ta, new_info) = ta_create_same(i, info.kind, len)?;
        for k in 0..len {
            let val = if k == actual {
                coerced.clone()
            } else {
                i.ta_read(&info, k)
            };
            ab(i.ta_store(&new_info, k, &val))?;
        }
        return Ok(new_ta);
    }
    // Most iteration / search / mutation methods have TypedArray-specific semantics the generic
    // Array delegation can't reproduce: the length is captured once up front, out-of-bounds reads
    // (after a mid-operation detach or resizable-buffer shrink) yield `undefined` instead of
    // stopping early, and the mutators re-validate the buffer after argument coercion.
    if let Some(r) = ta_native(i, this, &info, method, args) {
        return r;
    }
    let f = it_array_method(i, method);
    let result = ab(i.call(f, this.clone(), args))?;
    // Methods that produce a new collection return a TypedArray built via TypedArraySpeciesCreate
    // (the receiver's `constructor[@@species]`, falling back to the kind's intrinsic constructor).
    if matches!(
        method,
        "map" | "filter" | "slice" | "toReversed" | "toSorted" | "with"
    ) {
        let len = ab(i.get_member(&result, "length"))?;
        let len = ab(i.to_number(&len))? as usize;
        let new_ta = ta_species_create(i, this, info.kind, &[Value::Num(len as f64)], true)?;
        // SpeciesConstructor access can run user code that detaches the source — re-validate.
        if !i.array_buffers.contains_key(&info.buffer) {
            return Err(i.make_error(
                "TypeError",
                "Cannot perform operation on a detached ArrayBuffer",
            ));
        }
        for k in 0..len {
            let v = ab(i.get_member(&result, &k.to_string()))?;
            ab(i.set_member(&new_ta, &k.to_string(), v))?;
        }
        return Ok(new_ta);
    }
    Ok(result)
}

/// Construct a fresh TypedArray of the same element kind via its intrinsic constructor (ignoring
/// `@@species`), as `TypedArrayCreateSameType` does for toSorted/toReversed/with.
fn ta_create_same(i: &mut Interp, kind: TaKind, len: usize) -> Result<(Value, TaInfo), Value> {
    let ctor = ab(i.get_member(&Value::Obj(i.global.clone()), kind.name()))?;
    let r = ab(i.construct(ctor, &[Value::Num(len as f64)]))?;
    let info = map_ptr(&r)
        .and_then(|p| i.typed_arrays.get(&p).copied())
        .ok_or_else(|| i.make_error("TypeError", "TypedArray constructor did not return a view"))?;
    Ok((r, info))
}

/// CompareTypedArrayElements default (no comparefn): a total order over numbers where NaN sorts last
/// and -0 precedes +0.
fn ta_default_cmp_num(a: f64, b: f64) -> i32 {
    if a.is_nan() {
        return if b.is_nan() { 0 } else { 1 };
    }
    if b.is_nan() {
        return -1;
    }
    if a < b {
        -1
    } else if a > b {
        1
    } else {
        // Equal magnitude: distinguish -0 (< +0).
        match (a.is_sign_negative(), b.is_sign_negative()) {
            (true, false) => -1,
            (false, true) => 1,
            _ => 0,
        }
    }
}

/// SortCompare for a TypedArray element pair: a user comparefn (result ToNumber, NaN treated as 0)
/// or the default numeric order.
fn ta_sort_compare(
    i: &mut Interp,
    a: &Value,
    b: &Value,
    cmp: &Value,
    is_bigint: bool,
) -> Result<i32, Value> {
    if cmp.is_callable() {
        let r = ab(i.call(cmp.clone(), Value::Undefined, &[a.clone(), b.clone()]))?;
        let n = ab(i.to_number(&r))?;
        return Ok(if n.is_nan() {
            0
        } else if n < 0.0 {
            -1
        } else if n > 0.0 {
            1
        } else {
            0
        });
    }
    if is_bigint {
        let ord = match (a, b) {
            (Value::BigInt(x), Value::BigInt(y)) => x.cmp(y),
            _ => std::cmp::Ordering::Equal,
        };
        Ok(ord as i32)
    } else {
        let x = if let Value::Num(x) = a { *x } else { f64::NAN };
        let y = if let Value::Num(y) = b { *y } else { f64::NAN };
        Ok(ta_default_cmp_num(x, y))
    }
}

/// A stable merge sort that propagates a throwing comparefn.
fn ta_merge_sort(
    i: &mut Interp,
    vals: &mut [Value],
    cmp: &Value,
    is_bigint: bool,
) -> Result<(), Value> {
    let mut prepared = cmp
        .is_callable()
        .then(|| crate::bytecode::PreparedCall::new(i, cmp.clone(), Value::Undefined));
    let mut gt = |i: &mut Interp, a: &Value, b: &Value| -> Result<bool, Value> {
        match &mut prepared {
            Some(f) => {
                let r = ab(f.call(i, &mut [a.clone(), b.clone()]))?;
                let n = match r {
                    Value::Num(n) => n,
                    other => ab(i.to_number(&other))?,
                };
                Ok(n > 0.0)
            }
            None => Ok(ta_sort_compare(i, a, b, cmp, is_bigint)? > 0),
        }
    };
    super::array_fast::merge_sort_by(i, vals, &mut gt)
}

/// ToIntegerOrInfinity then clamp to a relative index in `[0, len]` (negatives count from the end).
fn rel_index(n: f64, len: usize) -> usize {
    if n.is_nan() {
        return 0;
    }
    let n = if n.is_infinite() {
        if n > 0.0 { len as f64 } else { 0.0 }
    } else {
        n.trunc()
    };
    if n < 0.0 {
        (len as f64 + n).max(0.0) as usize
    } else {
        n.min(len as f64) as usize
    }
}

/// TypedArray-specific implementations of the iteration/search/mutation prototype methods. Returns
/// `None` for methods handled by the generic Array delegation. `len` semantics: captured once here,
/// so out-of-bounds element reads (after a detach/shrink during a callback) surface as `undefined`.
fn ta_native(
    i: &mut Interp,
    this: &Value,
    info: &TaInfo,
    method: &str,
    args: &[Value],
) -> Option<Result<Value, Value>> {
    let info = *info;
    let len = i.ta_len(&info).unwrap_or(0);
    let cb = arg(args, 0);
    let this_arg = arg(args, 1);
    // A predicate/callback method requires its first argument to be callable.
    let require_cb = |i: &mut Interp| {
        if cb.is_callable() {
            Ok(())
        } else {
            Err(i.make_error("TypeError", "callback is not a function"))
        }
    };
    match method {
        "at" => Some((|| {
            // Uses [[ArrayLength]], never a `length` Get (an own accessor must not run).
            let rel = ab(i.to_number(&arg(args, 0)))?;
            let rel = if rel.is_nan() { 0.0 } else { rel.trunc() };
            let k = if rel >= 0.0 { rel } else { len as f64 + rel };
            if k < 0.0 || k >= len as f64 {
                return Ok(Value::Undefined);
            }
            Ok(i.ta_read(&info, k as usize))
        })()),
        "forEach" => Some((|| {
            require_cb(i)?;
            let mut f = crate::bytecode::PreparedCall::new(i, cb.clone(), this_arg.clone());
            for k in 0..len {
                let v = i.ta_read(&info, k);
                f.call3(i, v, Value::Num(k as f64), this)?;
            }
            Ok(Value::Undefined)
        })()),
        "every" => Some((|| {
            require_cb(i)?;
            let mut f = crate::bytecode::PreparedCall::new(i, cb.clone(), this_arg.clone());
            for k in 0..len {
                let v = i.ta_read(&info, k);
                let r = f.call3(i, v, Value::Num(k as f64), this)?;
                if !i.to_boolean(&r) {
                    return Ok(Value::Bool(false));
                }
            }
            Ok(Value::Bool(true))
        })()),
        "some" => Some((|| {
            require_cb(i)?;
            let mut f = crate::bytecode::PreparedCall::new(i, cb.clone(), this_arg.clone());
            for k in 0..len {
                let v = i.ta_read(&info, k);
                let r = f.call3(i, v, Value::Num(k as f64), this)?;
                if i.to_boolean(&r) {
                    return Ok(Value::Bool(true));
                }
            }
            Ok(Value::Bool(false))
        })()),
        "find" | "findIndex" | "findLast" | "findLastIndex" => Some((|| {
            require_cb(i)?;
            let mut f = crate::bytecode::PreparedCall::new(i, cb.clone(), this_arg.clone());
            let want_value = method == "find" || method == "findLast";
            let reverse = method == "findLast" || method == "findLastIndex";
            let order: Vec<usize> = if reverse {
                (0..len).rev().collect()
            } else {
                (0..len).collect()
            };
            for k in order {
                let v = i.ta_read(&info, k);
                let r = f.call3(i, v.clone(), Value::Num(k as f64), this)?;
                if i.to_boolean(&r) {
                    return Ok(if want_value { v } else { Value::Num(k as f64) });
                }
            }
            Ok(if want_value {
                Value::Undefined
            } else {
                Value::Num(-1.0)
            })
        })()),
        "map" => Some((|| {
            require_cb(i)?;
            let mut f = crate::bytecode::PreparedCall::new(i, cb.clone(), this_arg.clone());
            let new_ta = ta_species_create(i, this, info.kind, &[Value::Num(len as f64)], true)?;
            let new_info = map_ptr(&new_ta)
                .and_then(|p| i.typed_arrays.get(&p).copied())
                .ok_or_else(|| {
                    i.make_error("TypeError", "map: species did not return a TypedArray")
                })?;
            for k in 0..len {
                let v = i.ta_read(&info, k);
                let mapped = f.call3(i, v, Value::Num(k as f64), this)?;
                ab(i.ta_store(&new_info, k, &mapped))?;
            }
            Ok(new_ta)
        })()),
        "filter" => Some((|| {
            require_cb(i)?;
            let mut f = crate::bytecode::PreparedCall::new(i, cb.clone(), this_arg.clone());
            let mut kept: Vec<Value> = Vec::new();
            for k in 0..len {
                let v = i.ta_read(&info, k);
                let r = f.call3(i, v.clone(), Value::Num(k as f64), this)?;
                if i.to_boolean(&r) {
                    kept.push(v);
                }
            }
            let new_ta =
                ta_species_create(i, this, info.kind, &[Value::Num(kept.len() as f64)], true)?;
            let new_info = map_ptr(&new_ta)
                .and_then(|p| i.typed_arrays.get(&p).copied())
                .ok_or_else(|| {
                    i.make_error("TypeError", "filter: species did not return a TypedArray")
                })?;
            for (n, v) in kept.iter().enumerate() {
                ab(i.ta_store(&new_info, n, v))?;
            }
            Ok(new_ta)
        })()),
        "reduce" | "reduceRight" => Some((|| {
            require_cb(i)?;
            let right = method == "reduceRight";
            let order: Vec<usize> = if right {
                (0..len).rev().collect()
            } else {
                (0..len).collect()
            };
            let mut acc: Value;
            let mut start = 0;
            if args.len() >= 2 {
                acc = arg(args, 1);
            } else {
                if len == 0 {
                    return Err(
                        i.make_error("TypeError", "Reduce of empty array with no initial value")
                    );
                }
                acc = i.ta_read(&info, order[0]);
                start = 1;
            }
            for &k in &order[start..] {
                let v = i.ta_read(&info, k);
                acc = ab(i.call(
                    cb.clone(),
                    Value::Undefined,
                    &[acc, v, Value::Num(k as f64), this.clone()],
                ))?;
            }
            Ok(acc)
        })()),
        "indexOf" | "lastIndexOf" => Some((|| {
            let search = arg(args, 0);
            if len == 0 {
                return Ok(Value::Num(-1.0));
            }
            let last = method == "lastIndexOf";
            // fromIndex: ToIntegerOrInfinity when *present* (even if explicitly `undefined`, which
            // coerces to 0); the default when absent is 0 (indexOf) / len-1 (lastIndexOf).
            let from = if args.len() >= 2 {
                let n = ab(i.to_number(&arg(args, 1)))?;
                if n.is_nan() { 0.0 } else { n.trunc() }
            } else if last {
                (len - 1) as f64
            } else {
                0.0
            };
            // Argument coercion may have detached/resized the buffer; re-derive the live length
            // (indexOf/lastIndexOf only inspect indices that still HasProperty, i.e. in-bounds).
            let curlen = match i.ta_len(&info) {
                Some(l) => l,
                None => return Ok(Value::Num(-1.0)),
            };
            if !last && !info.kind.is_bigint() {
                if let Value::Num(needle) = &search {
                    let start = if from >= 0.0 {
                        (from as usize).min(len)
                    } else {
                        (len as f64 + from).max(0.0) as usize
                    };
                    let end = len.min(curlen);
                    if start >= end {
                        return Ok(Value::Num(-1.0));
                    }
                    let es = info.kind.elsize();
                    let found = i
                        .with_buffer_bytes(info.buffer, |bytes| {
                            bytes
                                .get(info.offset + start * es..info.offset + end * es)
                                .and_then(|bytes| {
                                    lumen_common::scan::numeric_find(
                                        bytes,
                                        info.kind.elem(),
                                        *needle,
                                        false,
                                    )
                                })
                        })
                        .flatten();
                    return Ok(Value::Num(
                        found.map(|k| (start + k) as f64).unwrap_or(-1.0),
                    ));
                }
            }
            let order: Vec<i64> = if last {
                let k = if from >= 0.0 {
                    from.min((len - 1) as f64) as i64
                } else {
                    (len as f64 + from) as i64
                };
                (0..=k).rev().collect()
            } else {
                let k = if from >= 0.0 {
                    from as i64
                } else {
                    (len as f64 + from).max(0.0) as i64
                };
                (k..len as i64).collect()
            };
            for k in order {
                if k < 0 || k as usize >= curlen {
                    continue;
                }
                let v = i.ta_read(&info, k as usize);
                if i.strict_equals(&v, &search) {
                    return Ok(Value::Num(k as f64));
                }
            }
            Ok(Value::Num(-1.0))
        })()),
        "includes" => Some((|| {
            let search = arg(args, 0);
            // A zero-length array is false before ToIntegerOrInfinity(fromIndex) runs any user code.
            if len == 0 {
                return Ok(Value::Bool(false));
            }
            let from = match args.get(1) {
                Some(v) if !matches!(v, Value::Undefined) => {
                    let n = ab(i.to_number(v))?;
                    if n.is_nan() { 0.0 } else { n.trunc() }
                }
                _ => 0.0,
            };
            // includes iterates the *captured* length and reads out-of-bounds indices as `undefined`
            // (so `includes(undefined)` is true after a mid-coercion detach/shrink).
            let lo = if from < 0.0 {
                (len as f64 + from).max(0.0) as usize
            } else {
                (from as usize).min(len)
            };
            if !info.kind.is_bigint() {
                if let Value::Num(needle) = &search {
                    let end = len.min(i.ta_len(&info).unwrap_or(0));
                    if lo >= end {
                        return Ok(Value::Bool(false));
                    }
                    let es = info.kind.elsize();
                    let found = i
                        .with_buffer_bytes(info.buffer, |bytes| {
                            bytes
                                .get(info.offset + lo * es..info.offset + end * es)
                                .and_then(|bytes| {
                                    lumen_common::scan::numeric_find(
                                        bytes,
                                        info.kind.elem(),
                                        *needle,
                                        true,
                                    )
                                })
                        })
                        .flatten();
                    return Ok(Value::Bool(found.is_some()));
                }
            }
            for k in lo..len {
                let v = i.ta_read(&info, k);
                if same_value_zero(&v, &search) {
                    return Ok(Value::Bool(true));
                }
            }
            Ok(Value::Bool(false))
        })()),
        "fill" => Some((|| {
            if i.buffer_immutable(info.buffer) {
                return Err(i.make_error("TypeError", "Cannot write to an immutable ArrayBuffer"));
            }
            // The fill value is coerced to the element type exactly once.
            let value = if info.kind.is_bigint() {
                Value::BigInt(ab(i.to_bigint(&arg(args, 0)))?)
            } else {
                Value::Num(ab(i.to_number(&arg(args, 0)))?)
            };
            let start = rel_index(ab(i.to_number(&arg(args, 1)))?, len);
            let end = match args.get(2) {
                Some(v) if !matches!(v, Value::Undefined) => rel_index(ab(i.to_number(v))?, len),
                _ => len,
            };
            // Re-validate after coercions: a detach/shrink that put the view out of bounds throws.
            let curlen = i
                .ta_len(&info)
                .ok_or_else(|| i.make_error("TypeError", "TypedArray is out of bounds"))?;
            let start = start.min(curlen);
            let end = end.min(curlen);
            if start < end {
                let es = info.kind.elsize();
                let mut pattern = [0u8; 8];
                match &value {
                    Value::BigInt(n) => info
                        .kind
                        .write_int(n.to_i128_wrapping(), &mut pattern[..es]),
                    Value::Num(n) => info.kind.write(*n, &mut pattern[..es]),
                    _ => unreachable!(),
                }
                let begin = info.offset + start * es;
                let limit = info.offset + end * es;
                i.with_buffer_bytes_mut(info.buffer, |buf| {
                    if let Some(dst) = buf.get_mut(begin..limit) {
                        lumen_common::scan::fill_pattern(dst, &pattern[..es]);
                    }
                });
            }
            Ok(this.clone())
        })()),
        "copyWithin" => Some((|| {
            if i.buffer_immutable(info.buffer) {
                return Err(i.make_error("TypeError", "Cannot write to an immutable ArrayBuffer"));
            }
            let to = rel_index(ab(i.to_number(&arg(args, 0)))?, len);
            let from = rel_index(ab(i.to_number(&arg(args, 1)))?, len);
            let final_ = match args.get(2) {
                Some(v) if !matches!(v, Value::Undefined) => rel_index(ab(i.to_number(v))?, len),
                _ => len,
            };
            let count = (final_ as i64 - from as i64).min(len as i64 - to as i64);
            // Re-validate after coercions.
            let curlen = i
                .ta_len(&info)
                .ok_or_else(|| i.make_error("TypeError", "TypedArray is out of bounds"))?;
            let to = to.min(curlen);
            let from = from.min(curlen);
            let count = count
                .min(curlen as i64 - to as i64)
                .min(curlen as i64 - from as i64);
            if count > 0 {
                // Raw bytes preserve floating NaN payloads; overlap copies as memmove.
                i.ta_copy_bytes(&info, from, &info, to, count as usize);
            }
            Ok(this.clone())
        })()),
        "sort" | "toSorted" => Some((|| {
            let cmp = arg(args, 0);
            if !matches!(cmp, Value::Undefined) && !cmp.is_callable() {
                return Err(i.make_error("TypeError", "comparefn must be a function"));
            }
            let in_place = method == "sort";
            if in_place && i.buffer_immutable(info.buffer) {
                return Err(i.make_error("TypeError", "Cannot write to an immutable ArrayBuffer"));
            }
            // Default (no comparator) numeric sort runs natively — the Value-boxed merge sort
            // is far too slow for the quarter-million-element perf tests.
            if matches!(cmp, Value::Undefined) && !info.kind.is_bigint() {
                let mut nums: Vec<f64> = (0..len)
                    .map(|k| match i.ta_read(&info, k) {
                        Value::Num(n) => n,
                        _ => f64::NAN,
                    })
                    .collect();
                // TypedArray sort order: numeric ascending, -0 before +0, NaNs last.
                nums.sort_unstable_by(|a, b| {
                    match (a.is_nan(), b.is_nan()) {
                        (true, true) => std::cmp::Ordering::Equal,
                        (true, false) => std::cmp::Ordering::Greater,
                        (false, true) => std::cmp::Ordering::Less,
                        _ => {
                            if a == b {
                                // -0 sorts before +0.
                                (1.0f64 / a)
                                    .partial_cmp(&(1.0f64 / b))
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            } else {
                                a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                            }
                        }
                    }
                });
                if in_place {
                    for (k, n) in nums.iter().enumerate() {
                        ab(i.ta_store(&info, k, &Value::Num(*n)))?;
                    }
                    return Ok(this.clone());
                }
                let (new_ta, new_info) = ta_create_same(i, info.kind, len)?;
                for (k, n) in nums.iter().enumerate() {
                    ab(i.ta_store(&new_info, k, &Value::Num(*n)))?;
                }
                return Ok(new_ta);
            }
            let mut vals: Vec<Value> = (0..len).map(|k| i.ta_read(&info, k)).collect();
            ta_merge_sort(i, &mut vals, &cmp, info.kind.is_bigint())?;
            if in_place {
                for (k, v) in vals.iter().enumerate() {
                    ab(i.ta_store(&info, k, v))?;
                }
                Ok(this.clone())
            } else {
                let (new_ta, new_info) = ta_create_same(i, info.kind, len)?;
                for (k, v) in vals.iter().enumerate() {
                    ab(i.ta_store(&new_info, k, v))?;
                }
                Ok(new_ta)
            }
        })()),
        "toReversed" => Some((|| {
            let (new_ta, new_info) = ta_create_same(i, info.kind, len)?;
            for k in 0..len {
                let v = i.ta_read(&info, len - 1 - k);
                ab(i.ta_store(&new_info, k, &v))?;
            }
            Ok(new_ta)
        })()),
        "reverse" => Some((|| {
            if i.buffer_immutable(info.buffer) {
                return Err(i.make_error("TypeError", "Cannot write to an immutable ArrayBuffer"));
            }
            for k in 0..len / 2 {
                let a = i.ta_read(&info, k);
                let b = i.ta_read(&info, len - 1 - k);
                ab(i.ta_store(&info, k, &b))?;
                ab(i.ta_store(&info, len - 1 - k, &a))?;
            }
            Ok(this.clone())
        })()),
        "slice" => Some((|| {
            let start = rel_index(ab(i.to_number(&arg(args, 0)))?, len);
            let end = match args.get(1) {
                Some(v) if !matches!(v, Value::Undefined) => rel_index(ab(i.to_number(v))?, len),
                _ => len,
            };
            let count = end.saturating_sub(start);
            let new_ta = ta_species_create(i, this, info.kind, &[Value::Num(count as f64)], true)?;
            let new_info = map_ptr(&new_ta)
                .and_then(|p| i.typed_arrays.get(&p).copied())
                .ok_or_else(|| i.make_error("TypeError", "slice: species did not return a view"))?;
            if count > 0 {
                // The species constructor ran user code; re-validate the source view.
                let curlen = i.ta_len(&info).ok_or_else(|| {
                    i.make_error("TypeError", "TypedArray source is out of bounds")
                })?;
                if new_info.kind == info.kind {
                    // Same element type: copy bitwise (NaN payloads must survive) — but element
                    // by element, forward: a species constructor may hand back a view aliasing
                    // the source buffer, and the spec's sequential Set makes later reads observe
                    // earlier writes.
                    let es = info.kind.elsize();
                    let n = count.min(curlen.saturating_sub(start));
                    // Owned stores cannot move during this owner-thread turn. Only disjoint
                    // ranges can use a snapshot: aliasing species retains sequential Set order.
                    let disjoint = match (
                        i.array_buffers.get(&info.buffer),
                        i.array_buffers.get(&new_info.buffer),
                    ) {
                        (Some(src), Some(dst)) if !src.is_external() && !dst.is_external() => {
                            let source = src.as_ptr() as usize + info.offset + start * es;
                            let target = dst.as_ptr() as usize + new_info.offset;
                            source + n * es <= target || target + n * es <= source
                        }
                        _ => false,
                    };
                    if disjoint {
                        i.ta_copy_bytes(&info, start, &new_info, 0, n);
                        return Ok(new_ta);
                    }
                    for j in 0..n {
                        if let Some(bytes) = i.ta_read_bytes(&info, start + j, 1) {
                            debug_assert_eq!(bytes.len(), es);
                            i.ta_write_bytes(&new_info, j, &bytes);
                        }
                    }
                } else {
                    for j in 0..count {
                        let src_idx = start + j;
                        // Indices past the (possibly shrunk) source stay zero-initialised.
                        if src_idx < curlen {
                            let v = i.ta_read(&info, src_idx);
                            ab(i.ta_store(&new_info, j, &v))?;
                        }
                    }
                }
            }
            Ok(new_ta)
        })()),
        "join" => Some((|| {
            let sep = match args.first() {
                Some(v) if !matches!(v, Value::Undefined) => ab(i.to_string(v))?.to_string(),
                _ => ",".to_string(),
            };
            let mut out = String::new();
            for k in 0..len {
                if k > 0 {
                    out.push_str(&sep);
                }
                let v = i.ta_read(&info, k);
                if !matches!(v, Value::Undefined | Value::Null) {
                    out.push_str(&ab(i.to_string(&v))?);
                }
            }
            Ok(Value::from_string(out))
        })()),
        _ => None,
    }
}

/// TypedArraySpeciesCreate(O, args): construct a new TypedArray using `O.constructor[@@species]`,
/// falling back to the receiver kind's intrinsic constructor. Validates the result is a TypedArray.
fn ta_species_create(
    i: &mut Interp,
    this: &Value,
    kind: TaKind,
    args: &[Value],
    write: bool,
) -> Result<Value, Value> {
    let default_ctor = ab(i.get_member(&Value::Obj(i.global.clone()), kind.name()))?;
    let ctor = ab(i.get_member(this, "constructor"))?;
    let chosen = if matches!(ctor, Value::Undefined) {
        default_ctor
    } else if matches!(ctor, Value::Obj(_)) {
        let species_key = well_known_key(i, "species").unwrap_or_default();
        let species = ab(i.get_member(&ctor, &species_key))?;
        if matches!(species, Value::Undefined | Value::Null) {
            default_ctor
        } else {
            species
        }
    } else {
        return Err(i.make_error(
            "TypeError",
            "TypedArray constructor property is not an object",
        ));
    };
    if !chosen.is_callable() {
        return Err(i.make_error("TypeError", "TypedArray species is not a constructor"));
    }
    let result = ab(i.construct(chosen, args))?;
    ta_validate_created(i, result, args, write)
}

/// TypedArrayCreate validation of a just-constructed result: it must be a TypedArray, in bounds
/// (not detached/shrunk), and — for a single-Number argument list — at least that long. When
/// `write` is set (the result will be written into), an immutable backing buffer is also rejected.
fn ta_validate_created(
    i: &mut Interp,
    result: Value,
    args: &[Value],
    write: bool,
) -> Result<Value, Value> {
    let new_info = match map_ptr(&result).and_then(|p| i.typed_arrays.get(&p).copied()) {
        Some(info) => info,
        None => {
            return Err(i.make_error(
                "TypeError",
                "TypedArray constructor did not return a TypedArray",
            ));
        }
    };
    let actual_len = match i.ta_len(&new_info) {
        Some(l) => l,
        None => {
            return Err(i.make_error(
                "TypeError",
                "TypedArray destination is detached or out of bounds",
            ));
        }
    };
    if write && i.buffer_immutable(new_info.buffer) {
        return Err(i.make_error(
            "TypeError",
            "TypedArray destination is backed by an immutable buffer",
        ));
    }
    if args.len() == 1 {
        if let Value::Num(n) = args[0] {
            if (actual_len as f64) < n {
                return Err(i.make_error("TypeError", "TypedArray destination is too small"));
            }
        }
    }
    Ok(result)
}
fn it_array_method(i: &Interp, method: &str) -> Value {
    i.array_proto
        .borrow()
        .props
        .get(method)
        .map(|p| p.value())
        .unwrap_or(Value::Undefined)
}
macro_rules! ta_methods {
    ($($name:literal => $fname:ident),* $(,)?) => {
        $(fn $fname(i: &mut Interp, this: Value, a: &[Value]) -> Result<Value, Value> {
            ta_delegate(i, &this, $name, a)
        })*
        const TA_METHODS: &[(&str, NativeFn)] = &[$(($name, $fname)),*];
    };
}
ta_methods! {
    "forEach" => tad_foreach, "map" => tad_map, "filter" => tad_filter, "reduce" => tad_reduce,
    "reduceRight" => tad_reduceright, "some" => tad_some, "every" => tad_every, "find" => tad_find,
    "findIndex" => tad_findindex, "findLast" => tad_findlast, "findLastIndex" => tad_findlastindex,
    "indexOf" => tad_indexof, "lastIndexOf" => tad_lastindexof, "includes" => tad_includes,
    "join" => tad_join, "fill" => tad_fill, "reverse" => tad_reverse, "sort" => tad_sort,
    "slice" => tad_slice, "at" => tad_at, "keys" => tad_keys, "values" => tad_values,
    "entries" => tad_entries, "copyWithin" => tad_copywithin,
    "toReversed" => tad_toreversed, "toSorted" => tad_tosorted, "with" => tad_with,
}

fn ta_construct(i: &mut Interp, args: &[Value], kind: TaKind) -> Result<Value, Value> {
    // With an Object first argument (buffer / typed array / iterable) — or none —
    // AllocateTypedArray runs before the argument coercions: newTarget's `prototype` getter
    // (which may throw or revoke) is observed first. A non-object first argument instead runs
    // ToIndex first (spec step 6.c). The value is re-read cheaply below.
    if matches!(
        args.first(),
        None | Some(Value::Obj(_)) | Some(Value::Undefined)
    ) {
        if let nt @ Value::Obj(_) = &i.new_target.clone() {
            if !matches!(ab(i.get_member(nt, "prototype"))?, Value::Obj(_)) {
                ctor_realm_proto(i, nt, kind.name())?;
            }
        }
    }
    if !i.flags.constructing {
        return Err(i.make_error("TypeError", "TypedArray constructor requires 'new'"));
    }
    let es = kind.elsize();
    let (buf_val, buf_ptr, offset, len, track) = match args.first() {
        None => {
            let (bv, bp) = make_array_buffer(i, 0);
            (bv, bp, 0, 0, false)
        }
        // An ArrayBuffer (or SharedArrayBuffer) backing store: identified by the live side table, or
        // by the [[ArrayBufferData]] marker for a detached buffer (still an ArrayBuffer, so it can't
        // fall through to the array-like path — using a detached buffer is a TypeError).
        Some(Value::Obj(o))
            if i.array_buffers.contains_key(&(Gc::as_ptr(o) as usize))
                || o.borrow().props.contains("\u{0}ab_max_byte_length") =>
        {
            let bp = Gc::as_ptr(o) as usize;
            let bv = Value::Obj(o.clone());
            // byteOffset is a ToIndex value and must be a multiple of the element size — both
            // observed BEFORE the detached-buffer check (spec steps 6-7 precede step 9).
            let offset = match args.get(1) {
                Some(v) if !matches!(v, Value::Undefined) => to_index(i, v)?,
                _ => 0,
            };
            if offset % es != 0 {
                return Err(i.make_error(
                    "RangeError",
                    "byteOffset is not aligned to the element size",
                ));
            }
            let explicit = matches!(args.get(2), Some(v) if !matches!(v, Value::Undefined));
            let len_arg = match args.get(2) {
                Some(v) if !matches!(v, Value::Undefined) => Some(to_index(i, v)?),
                _ => None,
            };
            // Coercing byteOffset/length above may have detached the buffer.
            if !i.array_buffers.contains_key(&bp) {
                return Err(i.make_error("TypeError", "ArrayBuffer is detached"));
            }
            let buflen = i.array_buffers[&bp].len();
            // A resizable ArrayBuffer or a growable SharedArrayBuffer makes an auto-length view
            // length-tracking.
            let resizable = matches!(
                o.borrow().props.get("\u{0}ab_resizable").map(|p| p.value()),
                Some(Value::Bool(true))
            );
            let len = match len_arg {
                Some(l) => {
                    if offset + l * es > buflen {
                        return Err(i.make_error("RangeError", "invalid typed array length"));
                    }
                    l
                }
                None => {
                    // The "not a multiple of element size" rule only applies to a fixed-length
                    // buffer; over a resizable buffer the view is length-tracking (auto length).
                    if !resizable && !buflen.is_multiple_of(es) {
                        return Err(i.make_error(
                            "RangeError",
                            "buffer length is not a multiple of the element size",
                        ));
                    }
                    if offset > buflen {
                        return Err(i.make_error("RangeError", "byteOffset is out of bounds"));
                    }
                    buflen.saturating_sub(offset) / es
                }
            };
            (bv, bp, offset, len, !explicit && resizable)
        }
        // A non-object first argument is a length (ToIndex): NaN→0, negative/too-large→RangeError,
        // a Symbol/BigInt → TypeError via ToNumber.
        Some(v) if !matches!(v, Value::Obj(_)) => {
            let n = ab(i.to_number(v))?;
            let n = if n.is_nan() { 0.0 } else { n.trunc() };
            if !(0.0..=9007199254740991.0).contains(&n) {
                let shown = i.num_to_str(n);
                return Err(
                    i.make_error("RangeError", format!("Invalid typed array length: {shown}"))
                );
            }
            let len = n as usize;
            // A fresh typed array is one flat allocation, so the byte ceiling is the bound —
            // not the element cap that guards Value-per-element arrays. `Buffer.alloc(2 MiB)`
            // is ordinary Node.
            if len.saturating_mul(es) > MAX_BUFFER_BYTES {
                return Err(
                    i.make_error("RangeError", format!("Invalid typed array length: {len}"))
                );
            }
            let (bv, bp) = make_array_buffer(i, len * es);
            (bv, bp, 0, len, false)
        }
        // InitializeTypedArrayFromTypedArray: a source typed array is copied element by element
        // (bytewise when the element types match), never through its iterator — which also keeps
        // a multi-megabyte `new Uint8Array(bytes)` clear of the per-element iteration cap.
        Some(other)
            if let Some(src) = map_ptr(other).and_then(|p| i.typed_arrays.get(&p).copied()) =>
        {
            let len = i
                .ta_len(&src)
                .ok_or_else(|| i.make_error("TypeError", "source typed array is detached"))?;
            if len.saturating_mul(es) > MAX_BUFFER_BYTES {
                return Err(i.make_error("RangeError", "Invalid typed array length"));
            }
            let (bv, bp) = make_array_buffer(i, len * es);
            let info = TaInfo {
                buffer: bp,
                offset: 0,
                len,
                kind,
                track: false,
            };
            if src.kind == kind {
                i.ta_copy_bytes(&src, 0, &info, 0, len);
            } else {
                for idx in 0..len {
                    let v = i.ta_read(&src, idx);
                    ab(i.ta_store(&info, idx, &v))?;
                }
            }
            (bv, bp, 0, len, false)
        }
        Some(other) => {
            // Array-like / iterable object: copy element values into a fresh buffer.
            // GetMethod(@@iterator): a non-callable non-nullish value is a TypeError, and a
            // callable one is used (so a patched Array.prototype[@@iterator] is honored).
            let iter_key = well_known_key(i, "iterator");
            let iter_method = match &iter_key {
                Some(k) => ab(i.get_member(other, k))?,
                None => Value::Undefined,
            };
            if !matches!(iter_method, Value::Undefined | Value::Null) && !iter_method.is_callable()
            {
                return Err(i.make_error("TypeError", "@@iterator is not callable"));
            }
            let items = if iter_method.is_callable() {
                ab(i.iterate_with(other, iter_method))?
            } else {
                let lenv = ab(i.get_member(other, "length"))?;
                let n = ab(i.to_number(&lenv))?.max(0.0) as usize;
                if n > MAX_ARRAY_OP_LEN {
                    return Err(i.make_error("RangeError", "Invalid typed array length"));
                }
                let mut v = Vec::with_capacity(n.min(1024));
                for k in 0..n {
                    v.push(ab(i.get_member(other, &k.to_string()))?);
                }
                v
            };
            let len = items.len();
            let (bv, bp) = make_array_buffer(i, len * es);
            let info = TaInfo {
                buffer: bp,
                offset: 0,
                len,
                kind,
                track: false,
            };
            if !kind.is_bigint() && items.iter().all(|v| matches!(v, Value::Num(_))) {
                i.with_buffer_bytes_mut(bp, |buf| {
                    for (chunk, item) in buf.chunks_exact_mut(es).zip(&items) {
                        if let Value::Num(n) = item {
                            kind.write(*n, chunk);
                        }
                    }
                });
            } else {
                for (idx, item) in items.iter().enumerate() {
                    ab(i.ta_store(&info, idx, item))?;
                }
            }
            (bv, bp, 0, len, false)
        }
    };
    // The instance prototype comes from new.target.prototype when it's an object (subclassing /
    // Reflect.construct), else the intrinsic %TypedArray.prototype% for this element type in
    // new.target's realm (GetPrototypeFromConstructor).
    let proto = match &i.new_target {
        nt @ Value::Obj(_) => match ab(i.get_member(&nt.clone(), "prototype"))? {
            Value::Obj(p) => Some(p),
            _ => ctor_realm_proto(i, &i.new_target.clone(), kind.name())?
                .or_else(|| i.extra_protos.get(kind.name()).cloned()),
        },
        _ => i.extra_protos.get(kind.name()).cloned(),
    };
    let obj = Object::new(proto);
    let p = Gc::as_ptr(&obj) as usize;
    i.gc_pin(&obj);
    obj.borrow().ic_plain.set(false);
    i.typed_arrays.insert(
        p,
        TaInfo {
            buffer: buf_ptr,
            offset,
            len,
            kind,
            track,
        },
    );
    // length / byteLength / byteOffset / buffer / BYTES_PER_ELEMENT are inherited accessors+constants,
    // not own properties: length/byteLength/byteOffset are computed in get_member, the buffer object
    // is kept in a side table, and BYTES_PER_ELEMENT lives on the prototype.
    let _ = es;
    i.ta_buffer.insert(p, buf_val);
    Ok(Value::Obj(obj))
}

fn ta_set(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ptr = map_ptr(&this).ok_or_else(|| i.make_error("TypeError", "set on non-TypedArray"))?;
    let info = *i
        .typed_arrays
        .get(&ptr)
        .ok_or_else(|| i.make_error("TypeError", "set on non-TypedArray"))?;
    // An immutable target buffer can't be written — verified before any argument is coerced.
    if i.buffer_immutable(info.buffer) {
        return Err(i.make_error("TypeError", "Cannot write to an immutable ArrayBuffer"));
    }
    // targetOffset = ToIntegerOrInfinity(offset); a negative offset is a RangeError.
    let offset_n = match arg(args, 1) {
        Value::Undefined => 0.0,
        v => {
            let n = ab(i.to_number(&v))?;
            if n.is_nan() { 0.0 } else { n.trunc() }
        }
    };
    if offset_n < 0.0 {
        return Err(i.make_error("RangeError", "TypedArray.prototype.set offset is negative"));
    }
    // Re-validate the target after offset coercion: an out-of-bounds (detached or shrunk-resizable)
    // target is a TypeError, and an immutable target buffer can't be written.
    let target_len = i
        .ta_len(&info)
        .ok_or_else(|| i.make_error("TypeError", "TypedArray target is out of bounds"))?;
    let source = arg(args, 0);
    let src_info = source
        .as_obj()
        .and_then(|o| i.typed_arrays.get(&(Gc::as_ptr(o) as usize)).copied());
    if let Some(src_info) = src_info {
        // SetTypedArrayFromTypedArray: the source view must be in bounds, the target long enough,
        // and the content types must match (mixing BigInt and Number is a TypeError).
        let src_len = i
            .ta_len(&src_info)
            .ok_or_else(|| i.make_error("TypeError", "TypedArray source is out of bounds"))?;
        if offset_n + src_len as f64 > target_len as f64 {
            return Err(i.make_error("RangeError", "source is too large for the target at offset"));
        }
        if src_info.kind.is_bigint() != info.kind.is_bigint() {
            return Err(i.make_error(
                "TypeError",
                "TypedArray content types (BigInt vs Number) differ",
            ));
        }
        let offset = offset_n as usize;
        // Same element type: SetTypedArrayFromTypedArray transfers the raw bytes (step 24), so
        // copy them in one go (as memmove, so an overlapping same-buffer copy reads pre-write
        // values).
        if src_info.kind == info.kind {
            i.ta_copy_bytes(&src_info, 0, &info, offset, src_len);
            return Ok(Value::Undefined);
        }
        // Snapshot the source first so an overlapping same-buffer copy reads pre-write values.
        let vals: Vec<Value> = (0..src_len).map(|k| i.ta_read(&src_info, k)).collect();
        for (k, v) in vals.iter().enumerate() {
            ab(i.ta_store(&info, offset + k, v))?;
        }
        return Ok(Value::Undefined);
    }
    // SetTypedArrayFromArrayLike: ToObject(source), read its length, bounds-check, then copy element
    // by element (coercing each value; a throwing getter leaves earlier elements written).
    let src = to_object_arg(i, source, "TypedArray.prototype.set")?;
    let src_len = ab(i.to_length(&src))?;
    if offset_n + src_len as f64 > target_len as f64 {
        return Err(i.make_error("RangeError", "source is too large for the target at offset"));
    }
    let offset = offset_n as usize;
    let src = Value::Obj(src);
    for k in 0..src_len {
        let item = ab(i.get_member(&src, &k.to_string()))?;
        ab(i.ta_store(&info, offset + k, &item))?;
    }
    Ok(Value::Undefined)
}

fn ta_subarray(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ptr =
        map_ptr(&this).ok_or_else(|| i.make_error("TypeError", "subarray on non-TypedArray"))?;
    let info = *i
        .typed_arrays
        .get(&ptr)
        .ok_or_else(|| i.make_error("TypeError", "subarray on non-TypedArray"))?;
    let es = info.kind.elsize();
    // srcLength is the length at entry (0 if the view is already out of bounds); the begin/end
    // coercions below clamp against it even if they resize the buffer.
    let len = i.ta_len(&info).unwrap_or(0);
    let begin = rel_index(ab(i.to_number(&arg(args, 0)))?, len);
    let new_offset = info.offset + begin * es;
    let buf_val = ab(i.get_member(&this, "buffer"))?;
    // A length-tracking source subarrayed with no explicit end stays length-tracking: pass only
    // «buffer, byteOffset» so the result auto-sizes to the buffer (TypedArraySpeciesCreate honors
    // a subclass `@@species`).
    let end_absent = matches!(args.get(1), None | Some(Value::Undefined));
    if info.track && end_absent {
        return ta_species_create(
            i,
            &this,
            info.kind,
            &[buf_val, Value::Num(new_offset as f64)],
            false,
        );
    }
    let end = match arg(args, 1) {
        Value::Undefined => len,
        v => rel_index(ab(i.to_number(&v))?, len),
    };
    let new_len = end.saturating_sub(begin);
    ta_species_create(
        i,
        &this,
        info.kind,
        &[
            buf_val,
            Value::Num(new_offset as f64),
            Value::Num(new_len as f64),
        ],
        false,
    )
}

macro_rules! ta_ctor {
    ($name:ident, $kind:expr) => {
        fn $name(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
            ta_construct(i, a, $kind)
        }
    };
}
ta_ctor!(ta_ctor_i8, TaKind::I8);
ta_ctor!(ta_ctor_u8, TaKind::U8);
ta_ctor!(ta_ctor_u8c, TaKind::U8Clamped);
ta_ctor!(ta_ctor_i16, TaKind::I16);
ta_ctor!(ta_ctor_u16, TaKind::U16);
ta_ctor!(ta_ctor_i32, TaKind::I32);
ta_ctor!(ta_ctor_u32, TaKind::U32);
ta_ctor!(ta_ctor_f16, TaKind::F16);
ta_ctor!(ta_ctor_f32, TaKind::F32);
ta_ctor!(ta_ctor_f64, TaKind::F64);
ta_ctor!(ta_ctor_i64, TaKind::I64);
ta_ctor!(ta_ctor_u64, TaKind::U64);

pub(super) fn install_typed_arrays(it: &mut Interp) {
    install_array_buffer(it);

    // Shared %TypedArray% prototype. Each method brand-checks the receiver is a TypedArray, then
    // delegates to the generic Array method (which works through get_member/array_length/set_member).
    let ta_proto = Object::new(Some(it.object_proto.clone()));
    for (name, f) in TA_METHODS {
        // Each method's `length` matches its required-parameter count.
        let len = match *name {
            "copyWithin" | "slice" | "subarray" | "with" => 2,
            "keys" | "values" | "entries" | "toReversed" | "reverse" => 0,
            _ => 1,
        };
        it.def_method(&ta_proto, name, len, *f);
    }
    // %TypedArray%.prototype.toString is the very same function object as %Array.prototype.toString%.
    if let Some(p) = it
        .array_proto
        .borrow()
        .props
        .get("toString")
        .map(|p| p.clone())
    {
        ta_proto.borrow_mut().props.insert("toString", p);
    }
    // %TypedArray%.prototype[@@iterator] is the same function object as its own `values`.
    if let Some(sym) = it.iterator_sym.clone() {
        let k = Interp::sym_key(&sym);
        let values_prop = ta_proto.borrow().props.get("values").map(|p| p.clone());
        if let Some(p) = values_prop {
            ta_proto.borrow_mut().props.insert(k, p);
        }
    }
    it.def_method(&ta_proto, "set", 1, ta_set);
    it.def_method(&ta_proto, "subarray", 2, ta_subarray);
    it.def_method(&ta_proto, "toLocaleString", 0, |i, this, a| {
        // ValidateTypedArray then Invoke `toLocaleString` on each element, joining with ",". The
        // length is captured once; an out-of-bounds/detached receiver throws, but an element that
        // reads back `undefined` after a mid-iteration shrink is skipped.
        let info = map_ptr(&this).and_then(|p| i.typed_arrays.get(&p).copied());
        let info = info.ok_or_else(|| i.make_error("TypeError", "not a TypedArray"))?;
        let len = i
            .ta_len(&info)
            .ok_or_else(|| i.make_error("TypeError", "TypedArray is out of bounds"))?;
        let mut out = String::new();
        for k in 0..len {
            if k > 0 {
                out.push(',');
            }
            let v = i.ta_read(&info, k);
            if matches!(v, Value::Undefined | Value::Null) {
                continue;
            }
            let tls = ab(i.get_member(&v, "toLocaleString"))?;
            if !tls.is_callable() {
                return Err(i.make_error("TypeError", "toLocaleString is not a function"));
            }
            let s = ab(i.call(tls, v, &[arg(a, 0), arg(a, 1)]))?;
            out.push_str(&ab(i.to_string(&s))?);
        }
        Ok(Value::from_string(out))
    });
    // length / byteLength / byteOffset / buffer are accessor getters on %TypedArray.prototype% that
    // brand-check the receiver (calling one on a non-TypedArray is a TypeError).
    for (k, (name, getter)) in [
        (
            "length",
            ta_length_get as fn(&mut Interp, Value, &[Value]) -> Result<Value, Value>,
        ),
        ("byteLength", ta_bytelength_get),
        ("byteOffset", ta_byteoffset_get),
        ("buffer", ta_buffer_get),
    ]
    .into_iter()
    .enumerate()
    {
        let g = it.make_native(&format!("get {name}"), 0, getter);
        // Remembered for `Interp::ta_meta_intrinsic` (the `ta.length` fast path's guard).
        it.extra_protos
            .insert(crate::interpreter::ta_meta::TA_META_GETTERS[k], g.clone());
        ta_proto.borrow_mut().props.insert(
            name,
            Property::accessor_prop(Some(Value::Obj(g)), None, false, true),
        );
    }
    // %TypedArray.prototype%[@@toStringTag]: a getter returning the kind name (e.g. "Int8Array")
    // for a TypedArray receiver, else undefined (no throw, no setter).
    if let Some(key) = well_known_key(it, "toStringTag") {
        let g = it.make_native("get [Symbol.toStringTag]", 0, |i, this, _| {
            Ok(match map_ptr(&this).and_then(|p| i.typed_arrays.get(&p)) {
                Some(info) => Value::str(info.kind.name()),
                None => Value::Undefined,
            })
        });
        ta_proto.borrow_mut().props.insert(
            key,
            Property::accessor_prop(Some(Value::Obj(g)), None, false, true),
        );
    }

    // The abstract %TypedArray% intrinsic: each concrete TypedArray constructor inherits from it,
    // and its `.prototype` is the shared `ta_proto`. Tests reach it via Object.getPrototypeOf(Int8Array).
    let ta_ctor = it.make_native("TypedArray", 0, |i, t, _a| {
        // Abstract: a direct `new %TypedArray%()` throws; subclass `super()` (this is set) is allowed.
        if matches!(t, Value::Undefined) {
            return Err(i.make_error(
                "TypeError",
                "Abstract class TypedArray not directly constructable",
            ));
        }
        Ok(t)
    });
    ta_ctor.borrow_mut().is_constructor = true;
    ta_ctor.borrow_mut().props.insert(
        "prototype",
        Property::data(Value::Obj(ta_proto.clone()), false, false, false),
    );
    ta_proto.borrow_mut().props.insert(
        "constructor",
        Property::builtin(Value::Obj(ta_ctor.clone())),
    );
    it.def_method(&ta_ctor, "of", 0, ta_of);
    it.def_method(&ta_ctor, "from", 1, ta_from);
    install_species(it, &ta_ctor);

    let kinds: [(TaKind, NativeFn); 12] = [
        (TaKind::I8, ta_ctor_i8),
        (TaKind::U8, ta_ctor_u8),
        (TaKind::U8Clamped, ta_ctor_u8c),
        (TaKind::I16, ta_ctor_i16),
        (TaKind::U16, ta_ctor_u16),
        (TaKind::I32, ta_ctor_i32),
        (TaKind::U32, ta_ctor_u32),
        (TaKind::F16, ta_ctor_f16),
        (TaKind::F32, ta_ctor_f32),
        (TaKind::F64, ta_ctor_f64),
        (TaKind::I64, ta_ctor_i64),
        (TaKind::U64, ta_ctor_u64),
    ];
    for (kind, ctor_fn) in kinds {
        let proto = Object::new(Some(ta_proto.clone()));
        it.extra_protos.insert(kind.name(), proto.clone());
        // BYTES_PER_ELEMENT is a non-writable, non-enumerable, non-configurable constant.
        proto.borrow_mut().props.insert(
            "BYTES_PER_ELEMENT",
            Property::data(Value::Num(kind.elsize() as f64), false, false, false),
        );
        let ctor = it.make_native(kind.name(), 3, ctor_fn);
        ctor.borrow_mut().proto = Some(ta_ctor.clone()); // [[Prototype]] is %TypedArray%
        ctor.borrow_mut().props.insert(
            "prototype",
            Property::data(Value::Obj(proto.clone()), false, false, false),
        );
        proto
            .borrow_mut()
            .props
            .insert("constructor", Property::builtin(Value::Obj(ctor.clone())));
        ctor.borrow_mut().props.insert(
            "BYTES_PER_ELEMENT",
            Property::data(Value::Num(kind.elsize() as f64), false, false, false),
        );
        // from/of are inherited from %TypedArray% (they construct through `this`), not own here.
        set_builtin(&it.global, kind.name(), Value::Obj(ctor));
    }
    install_uint8_base64(it);
}

// --- Uint8Array base64 / hex (the Stage-3 proposal) -------------------------------------------

use lumen_common::codec::{self, LastChunk, PartialDecode};

/// FromHex: an odd UTF-16 length is an error before anything is decoded.
fn hex_decode_spec(s: &str, max_len: usize) -> PartialDecode {
    if !crate::jstr::unit_len(s).is_multiple_of(2) {
        return PartialDecode {
            read: 0,
            bytes: Vec::new(),
            error: true,
        };
    }
    codec::hex_decode_partial(s.as_bytes(), max_len)
}

/// Read a Uint8Array receiver's bytes; errors if `this` isn't a (non-detached) Uint8Array.
fn u8_bytes(i: &mut Interp, this: &Value) -> Result<Vec<u8>, Value> {
    let ptr = map_ptr(this).ok_or_else(|| i.make_error("TypeError", "not a Uint8Array"))?;
    let info = *i
        .typed_arrays
        .get(&ptr)
        .ok_or_else(|| i.make_error("TypeError", "not a Uint8Array"))?;
    if !matches!(info.kind, TaKind::U8) {
        return Err(i.make_error("TypeError", "method requires a Uint8Array"));
    }
    let len = i
        .ta_len(&info)
        .ok_or_else(|| i.make_error("TypeError", "detached buffer"))?;
    let end = info
        .offset
        .checked_add(len)
        .ok_or_else(|| i.make_error("TypeError", "detached buffer"))?;
    i.with_buffer_bytes(info.buffer, |bytes| {
        bytes.get(info.offset..end).map(<[u8]>::to_vec)
    })
    .flatten()
    .ok_or_else(|| i.make_error("TypeError", "detached buffer"))
}
fn make_u8array(i: &mut Interp, bytes: Vec<u8>) -> Result<Value, Value> {
    let ctor = ab(i.get_member(&Value::Obj(i.global.clone()), "Uint8Array"))?;
    let ta = ab(i.construct(ctor, &[Value::Num(bytes.len() as f64)]))?;
    if let Some(ptr) = map_ptr(&ta) {
        if let Some(info) = i.typed_arrays.get(&ptr).copied() {
            if let Some(buf) = i.array_buffers.get(&info.buffer) {
                buf.bytes_mut()[info.offset..info.offset + bytes.len()].copy_from_slice(&bytes);
            }
        }
    }
    Ok(ta)
}
fn b64_option_url(i: &mut Interp, opts: &Value) -> Result<bool, Value> {
    if let Value::Obj(_) = opts {
        let a = ab(i.get_member(opts, "alphabet"))?;
        match a {
            Value::Undefined => Ok(false),
            Value::Str(s) if &*s == "base64" => Ok(false),
            Value::Str(s) if &*s == "base64url" => Ok(true),
            _ => Err(i.make_error("TypeError", "alphabet must be 'base64' or 'base64url'")),
        }
    } else if matches!(opts, Value::Undefined) {
        Ok(false)
    } else {
        Err(i.make_error("TypeError", "options must be an object"))
    }
}

/// Read `{alphabet, lastChunkHandling}` for the base64 decode methods.
fn b64_decode_options(i: &mut Interp, opts: &Value) -> Result<(bool, LastChunk), Value> {
    let url = b64_option_url(i, opts)?;
    let handling = if let Value::Obj(_) = opts {
        match ab(i.get_member(opts, "lastChunkHandling"))? {
            Value::Undefined => LastChunk::Loose,
            Value::Str(s) if &*s == "loose" => LastChunk::Loose,
            Value::Str(s) if &*s == "strict" => LastChunk::Strict,
            Value::Str(s) if &*s == "stop-before-partial" => LastChunk::StopBeforePartial,
            _ => {
                return Err(i.make_error(
                    "TypeError",
                    "lastChunkHandling must be 'loose', 'strict', or 'stop-before-partial'",
                ));
            }
        }
    } else {
        LastChunk::Loose
    };
    Ok((url, handling))
}

pub(super) fn install_uint8_base64(it: &mut Interp) {
    let proto = it.extra_protos.get("Uint8Array").cloned().unwrap();
    let ctor = match it
        .global
        .borrow()
        .props
        .get("Uint8Array")
        .map(|p| p.value())
    {
        Some(Value::Obj(c)) => c,
        _ => return,
    };
    it.def_method(&proto, "toHex", 0, |i, this, _| {
        let bytes = u8_bytes(i, &this)?;
        Ok(Value::from_string(codec::hex_encode(&bytes)))
    });
    it.def_method(&proto, "toBase64", 0, |i, this, a| {
        // Receiver validation, then options, then the (detachment-sensitive) byte read.
        u8_validate(i, &this)?;
        let url = b64_option_url(i, &arg(a, 0))?;
        let omit_padding = if let Value::Obj(_) = arg(a, 0) {
            let op = ab(i.get_member(&arg(a, 0), "omitPadding"))?;
            i.to_boolean(&op)
        } else {
            false
        };
        let bytes = u8_bytes(i, &this)?;
        Ok(Value::from_string(codec::base64_encode(
            &bytes,
            url,
            !omit_padding,
        )))
    });
    it.def_method(&ctor, "fromHex", 1, |i, _t, a| {
        let s = match arg(a, 0) {
            Value::Str(s) => s,
            _ => return Err(i.make_error("TypeError", "fromHex requires a string")),
        };
        let PartialDecode { bytes, error, .. } = hex_decode_spec(&s, usize::MAX);
        if error {
            return Err(i.make_error("SyntaxError", "invalid hex string"));
        }
        make_u8array(i, bytes)
    });
    it.def_method(&ctor, "fromBase64", 1, |i, _t, a| {
        let s = match arg(a, 0) {
            Value::Str(s) => s,
            _ => return Err(i.make_error("TypeError", "fromBase64 requires a string")),
        };
        let (url, handling) = b64_decode_options(i, &arg(a, 1))?;
        let PartialDecode { bytes, error, .. } =
            codec::base64_decode_partial(s.as_bytes(), url, handling, usize::MAX);
        if error {
            return Err(i.make_error("SyntaxError", "invalid base64 string"));
        }
        make_u8array(i, bytes)
    });
    it.def_method(&proto, "setFromHex", 1, |i, this, a| {
        let info = u8_validate_writable(i, &this)?;
        let s = match arg(a, 0) {
            Value::Str(s) => s,
            _ => return Err(i.make_error("TypeError", "setFromHex requires a string")),
        };
        let max = i
            .ta_len(&info)
            .ok_or_else(|| i.make_error("TypeError", "detached buffer"))?;
        // Valid chunks decoded before an error are still written, then the SyntaxError surfaces.
        let PartialDecode { read, bytes, error } = hex_decode_spec(&s, max);
        let result = u8_set_bytes(i, &info, read, &bytes)?;
        if error {
            return Err(i.make_error("SyntaxError", "invalid hex string"));
        }
        Ok(result)
    });
    it.def_method(&proto, "setFromBase64", 1, |i, this, a| {
        let info = u8_validate_writable(i, &this)?;
        let s = match arg(a, 0) {
            Value::Str(s) => s,
            _ => return Err(i.make_error("TypeError", "setFromBase64 requires a string")),
        };
        let (url, handling) = b64_decode_options(i, &arg(a, 1))?;
        let max = i
            .ta_len(&info)
            .ok_or_else(|| i.make_error("TypeError", "detached buffer"))?;
        // Valid chunks decoded before an error are still written, then the SyntaxError surfaces.
        let PartialDecode { read, bytes, error } =
            codec::base64_decode_partial(s.as_bytes(), url, handling, max);
        let result = u8_set_bytes(i, &info, read, &bytes)?;
        if error {
            return Err(i.make_error("SyntaxError", "invalid base64 string"));
        }
        Ok(result)
    });
}

/// ValidateUint8Array for the mutating methods: also rejects an immutable backing buffer
/// (before any argument is read).
fn u8_validate_writable(i: &mut Interp, this: &Value) -> Result<TaInfo, Value> {
    let info = u8_validate(i, this)?;
    if i.buffer_immutable(info.buffer) {
        return Err(i.make_error(
            "TypeError",
            "cannot write into a view over an immutable ArrayBuffer",
        ));
    }
    Ok(info)
}

/// ValidateUint8Array: the receiver must be a Uint8Array (detachment is checked separately).
fn u8_validate(i: &mut Interp, this: &Value) -> Result<TaInfo, Value> {
    let ptr = map_ptr(this).ok_or_else(|| i.make_error("TypeError", "not a Uint8Array"))?;
    let info = *i
        .typed_arrays
        .get(&ptr)
        .ok_or_else(|| i.make_error("TypeError", "not a Uint8Array"))?;
    if !matches!(info.kind, TaKind::U8) {
        return Err(i.make_error("TypeError", "requires a Uint8Array"));
    }
    Ok(info)
}

/// SetUint8ArrayBytes + result object: write decoded `bytes` into the view, report `{read, written}`.
fn u8_set_bytes(i: &mut Interp, info: &TaInfo, read: usize, bytes: &[u8]) -> Result<Value, Value> {
    if !bytes.is_empty() && i.buffer_immutable(info.buffer) {
        return Err(i.make_error(
            "TypeError",
            "cannot write into a view over an immutable ArrayBuffer",
        ));
    }
    let len = i
        .ta_len(info)
        .ok_or_else(|| i.make_error("TypeError", "detached buffer"))?;
    if bytes.len() > len {
        return Err(i.make_error("TypeError", "detached buffer"));
    }
    let end = info
        .offset
        .checked_add(bytes.len())
        .ok_or_else(|| i.make_error("TypeError", "detached buffer"))?;
    let wrote = i.with_buffer_bytes_mut(info.buffer, |buf| {
        buf.get_mut(info.offset..end)
            .map(|dst| dst.copy_from_slice(bytes))
    });
    if !matches!(wrote, Some(Some(()))) {
        return Err(i.make_error("TypeError", "detached buffer"));
    }
    let result = i.new_object();
    set_data(&result, "read", Value::Num(read as f64));
    set_data(&result, "written", Value::Num(bytes.len() as f64));
    Ok(Value::Obj(result))
}

fn ta_of(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !is_constructor_value(&this) {
        return Err(i.make_error("TypeError", "TypedArray.of requires a constructor receiver"));
    }
    let len_args = [Value::Num(args.len() as f64)];
    let ta = ab(i.construct(this, &len_args))?;
    let ta = ta_validate_created(i, ta, &len_args, true)?;
    for (k, v) in args.iter().enumerate() {
        ab(i.set_member(&ta, &k.to_string(), v.clone()))?;
    }
    Ok(ta)
}
fn ta_from(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !is_constructor_value(&this) {
        return Err(i.make_error(
            "TypeError",
            "TypedArray.from requires a constructor receiver",
        ));
    }
    let mapfn = arg(args, 1);
    if !matches!(mapfn, Value::Undefined) && !mapfn.is_callable() {
        return Err(i.make_error("TypeError", "mapfn is not callable"));
    }
    let this_arg = arg(args, 2);
    let source = arg(args, 0);
    // GetMethod(source, @@iterator): reading @@iterator off undefined/null throws, and a throwing
    // getter propagates. A callable result means the source is iterated; otherwise it is array-like.
    let iter_key = well_known_key(i, "iterator");
    let using_iter = match &iter_key {
        Some(k) => ab(i.get_member(&source, k))?,
        None => Value::Undefined,
    };
    if !matches!(using_iter, Value::Undefined | Value::Null) && !using_iter.is_callable() {
        return Err(i.make_error("TypeError", "@@iterator is not callable"));
    }
    if using_iter.is_callable() {
        // Iterable source: collect all values (reusing the already-fetched @@iterator), then
        // construct the target and fill it.
        let items = ab(i.iterate_with(&source, using_iter))?;
        let len_args = [Value::Num(items.len() as f64)];
        let ta = ab(i.construct(this, &len_args))?;
        let ta = ta_validate_created(i, ta, &len_args, true)?;
        for (k, v) in items.into_iter().enumerate() {
            let val = if mapfn.is_callable() {
                ab(i.call(mapfn.clone(), this_arg.clone(), &[v, Value::Num(k as f64)]))?
            } else {
                v
            };
            ab(i.set_elem_slow(&ta, &Value::Num(k as f64), val))?;
        }
        return Ok(ta);
    }
    // Array-like source: ToObject, read its length, construct the target *before* visiting any
    // element, then read and set each element in turn.
    let src = Value::Obj(to_object_arg(i, source, "TypedArray.from")?);
    let len = ab(i.to_length(src.as_obj().unwrap()))?;
    let len_args = [Value::Num(len as f64)];
    let ta = ab(i.construct(this, &len_args))?;
    let ta = ta_validate_created(i, ta, &len_args, true)?;
    for k in 0..len {
        let v = ab(i.get_elem_slow(&src, &Value::Num(k as f64)))?;
        let val = if mapfn.is_callable() {
            ab(i.call(mapfn.clone(), this_arg.clone(), &[v, Value::Num(k as f64)]))?
        } else {
            v
        };
        ab(i.set_elem_slow(&ta, &Value::Num(k as f64), val))?;
    }
    Ok(ta)
}

// ---------------------------------------------------------------------------------------------
// Date  (treated entirely as UTC — getTimezoneOffset is 0 — which is enough for most test262 Date
// tests, which use explicit timestamps. Calendar math uses the days-from-civil algorithm.)
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Element window: a small direct-mapped table of the TypedArrays read and written by index, so an
// element access is a table hit and a bounds check instead of two hash lookups. Compiled code
// reads the same table (`bytecode::shared::emit::layout`), so its layout is `repr(C)` and the
// table lives at a fixed address per thread, which the workers of its coroutines share.
//
// An entry names the view (`obj`), the shared store of its buffer, the byte range the view needs
// (`off..end`), its element count and kind. The store's own length, borrow state and lends are
// checked on every access, so a resize, detach or lent buffer never needs an invalidation; the
// table is cleared whenever a `typed_arrays` / `array_buffers` entry changes identity (see
// `Interp::ta_cache_clear`). Length-tracking views, shared buffers and BigInt / Float16 kinds are
// never entered.
// ---------------------------------------------------------------------------------------------

pub(crate) const TA_WIN_SLOTS: usize = 16;

#[repr(C, align(64))]
pub(crate) struct TaWin {
    /// The view's object pointer; 0 for an empty entry.
    pub(crate) obj: usize,
    pub(crate) store: *const ByteStore,
    /// Byte offset of element 0 in the store.
    pub(crate) off: usize,
    /// Byte offset just past the last element; the store must be at least this long.
    pub(crate) end: usize,
    /// Element count.
    pub(crate) len: usize,
    /// `win_code` of the element kind (read by compiled code).
    #[allow(dead_code)]
    pub(crate) code: u8,
    kind: crate::value::TaKind,
    /// Keeps `store` alive.
    owner: Option<std::rc::Rc<ByteStore>>,
}

impl TaWin {
    const EMPTY: TaWin = TaWin {
        obj: 0,
        store: std::ptr::null(),
        off: 0,
        end: 0,
        len: 0,
        code: 0,
        kind: crate::value::TaKind::U8,
        owner: None,
    };
}

type Windows = std::cell::UnsafeCell<[TaWin; TA_WIN_SLOTS]>;

thread_local! {
    static OWN_TA_WIN: Windows = const { std::cell::UnsafeCell::new([const { TaWin::EMPTY }; TA_WIN_SLOTS]) };
    /// The table that this thread uses: its own, or the driver's on the worker thread of a
    /// coroutine. With one of its own, a worker would miss when the driver clears the table, and
    /// take a new view for a dead one at the same address. Null until the first use.
    static TA_WIN: std::cell::Cell<*const Windows> = const { std::cell::Cell::new(std::ptr::null()) };
}

/// The table that this thread uses, for a coroutine body it hands to a worker thread.
#[inline(always)]
pub(crate) fn windows() -> *const Windows {
    let table = TA_WIN.get();
    if table.is_null() {
        own_windows()
    } else {
        table
    }
}

#[cold]
#[inline(never)]
fn own_windows() -> *const Windows {
    let own = OWN_TA_WIN.with(|own| own as *const Windows);
    TA_WIN.set(own);
    own
}

/// Make this (coroutine worker) thread use `table`, the [`windows`] of its driver, or its own
/// again for null. Returns the previous setting.
pub(crate) fn enter_windows(table: *const Windows) -> *const Windows {
    TA_WIN.replace(table)
}

/// The entry an object pointer maps to.
#[inline(always)]
pub(crate) fn win_slot(obj: usize) -> usize {
    ((obj >> 4) ^ (obj >> 8)) & (TA_WIN_SLOTS - 1)
}

/// The element kinds the window serves, numbered for compiled code; `None` for the others.
pub(crate) fn win_code(kind: crate::value::TaKind) -> Option<u8> {
    use crate::value::TaKind as K;
    Some(match kind {
        K::U8 => 0,
        K::F64 => 1,
        K::I32 => 2,
        K::I8 => 3,
        K::U8Clamped => 4,
        K::I16 => 5,
        K::U16 => 6,
        K::U32 => 7,
        K::F32 => 8,
        _ => return None,
    })
}

/// The address of the first entry, for compiled code.
#[cfg(feature = "jit")]
pub(crate) fn win_addr() -> usize {
    windows() as usize
}

/// Empty the table (the owners of its entries are released).
pub(crate) fn win_clear() {
    // The thread can be ending, and its own table gone with it.
    let table = TA_WIN.get();
    if table.is_null() || OWN_TA_WIN.try_with(|_| ()).is_err() {
        return;
    }
    // SAFETY: only the functions of this section touch the table, and none of them runs while
    // another holds a reference into it. A driver waits while its worker runs, and outlives it.
    let table = unsafe { &mut *(*table).get() };
    for entry in table.iter_mut() {
        *entry = TaWin::EMPTY;
    }
}

/// Clears the table when the interpreter that owns it is created or dropped, so entries of a
/// finished interpreter never match an object of the next one on this thread.
pub(crate) struct WinGuard;

impl Default for WinGuard {
    fn default() -> WinGuard {
        win_clear();
        WinGuard
    }
}

impl Drop for WinGuard {
    fn drop(&mut self) {
        win_clear();
    }
}

/// `o[idx]` for a cached view and an index below its length: the element as a Number. `None`
/// when `o` is not cached or the store is not quietly readable (take the generic path).
#[inline]
pub(crate) fn win_get(o: &Gc, idx: usize) -> Option<Value> {
    let p = Gc::as_ptr(o) as usize;
    // SAFETY: see `win_clear`.
    let e = unsafe { &(*(*windows()).get())[win_slot(p)] };
    if e.obj != p || idx >= e.len {
        return None;
    }
    // SAFETY: a live entry's `owner` keeps the store alive.
    let st = unsafe { &*e.store };
    if st.len() < e.end || !st.quiet_for_read() {
        return None;
    }
    let es = e.kind.elsize();
    // SAFETY: `idx < len` and `off + len * es == end <= st.len()`, so the element lies in the
    // store's live bytes, which nothing writes while the slice is read.
    let b = unsafe { std::slice::from_raw_parts(st.as_ptr_ro().add(e.off + idx * es), es) };
    Some(Value::Num(e.kind.read(b)))
}

/// `o[idx] = n` for a cached view and an index below its length, converting `n` as the element
/// kind does. `false` (nothing written) when `o` is not cached or the store is not quietly
/// writable.
#[inline]
pub(crate) fn win_set(o: &Gc, idx: usize, n: f64) -> bool {
    let p = Gc::as_ptr(o) as usize;
    // SAFETY: see `win_clear`.
    let e = unsafe { &(*(*windows()).get())[win_slot(p)] };
    if e.obj != p || idx >= e.len {
        return false;
    }
    // SAFETY: see `win_get`.
    let st = unsafe { &*e.store };
    if st.len() < e.end || !st.quiet_for_write() {
        return false;
    }
    let es = e.kind.elsize();
    // SAFETY: as in `win_get`, and `quiet_for_write` means no guard, lend or snapshot aliases
    // the bytes; the pointer comes from a store marked as escaping (see `win_fill`).
    let b = unsafe {
        std::slice::from_raw_parts_mut(st.as_ptr_ro().cast_mut().add(e.off + idx * es), es)
    };
    e.kind.write(n, b);
    true
}

/// Enter the view `o` into the window when it qualifies (see the section comment); `true` when
/// it is there afterwards.
pub(crate) fn win_fill(i: &mut Interp, o: &Gc) -> bool {
    let p = Gc::as_ptr(o) as usize;
    // SAFETY: see `win_clear`.
    if unsafe { (&(*(*windows()).get()))[win_slot(p)].obj == p } {
        return true;
    }
    let Some(info) = i.typed_arrays.get(&p).copied() else {
        return false;
    };
    let Some(code) = win_code(info.kind) else {
        return false;
    };
    if info.track || i.shared_buffers.contains_key(&info.buffer) {
        return false;
    }
    let es = info.kind.elsize();
    let Some(end) = info.len.checked_mul(es).and_then(|n| n.checked_add(info.offset)) else {
        return false;
    };
    let Some(slot) = i.array_buffers.get_mut(&info.buffer) else {
        return false;
    };
    if end > slot.len() || slot.is_detached() {
        return false;
    }
    let rc = slot.share();
    // Compiled code writes through the pointer without telling the store, so it must never be
    // shared as a snapshot afterwards.
    let _ = rc.as_ptr_escaping();
    let entry = TaWin {
        obj: p,
        store: std::rc::Rc::as_ptr(&rc),
        off: info.offset,
        end,
        len: info.len,
        code,
        kind: info.kind,
        owner: Some(rc),
    };
    // SAFETY: see `win_clear`.
    unsafe { (&mut (*(*windows()).get()))[win_slot(p)] = entry };
    true
}
