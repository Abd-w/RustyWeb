//! The built-in objects and global functions. This is the realm: a freshly-constructed [`Interp`]
//! calls [`install`] to populate `globalThis`, the standard constructors/prototypes, `Math`, and
//! the global functions. The set grows as the test262 score climbs — it is intentionally a subset.

use crate::interpreter::{Abrupt, Interp, MAX_ARRAY_OP_LEN, MAX_BUFFER_BYTES, MAX_STR_LEN};
use crate::value::*;
use lumen_common::limits::size;
use std::cmp::Ordering;
use std::rc::Rc;

// Per-object modules split out of this file (behavior-preserving). Shared helpers remain here and
// are reachable from each submodule via `use super::*`.
mod array_fast;
mod array_iterator;
mod atomics;
pub(crate) mod collection_data;
pub(crate) mod collections;
mod num_fmt;
use collections::brand::{coll_ptr, coll_ptr_kind};
pub(crate) mod dataview;
pub(crate) mod date;
#[cfg(feature = "embed")]
pub(crate) use date::time_clip;
mod disposable;
mod errors;
#[cfg(feature = "embed")]
pub(crate) use errors::{construct_error, host_error_class};
pub(crate) mod function_proto;
pub(crate) use function_proto::nf_function_call;
pub(crate) use reflect::nf_reflect_apply;
mod globals;
mod host;
pub(crate) mod leaf;
pub(crate) mod json;
pub(crate) fn parse_json_module_default(i:&mut Interp,text:&str)->Result<Value,Value> {
    json::parse_module_default(i,text)
}
pub(crate) mod math;
pub(crate) mod natives;
mod primitives;
mod promise;
pub(crate) use promise::{make_aggregate_error_value, promise_then_is_silent};
pub(crate) mod proxy;
pub(crate) mod reflect;
pub(crate) mod regexp;
mod shadowrealm;
mod string_code_point;
mod string_substring;
pub(crate) mod vm_context;
pub(crate) use collections::make_collection_iterator;
pub(crate) use string_code_point::nf_code_point_at;
pub(crate) mod typedarray;
pub(crate) mod weakrefs;

/// `args[i]` or `undefined`.
fn arg(args: &[Value], i: usize) -> Value {
    args.get(i).cloned().unwrap_or(Value::Undefined)
}

/// Map an `Abrupt` (which, from inside a native function, can only be a `Throw`) to its value so it
/// fits the native `Result<_, Value>` contract.
fn ab<T>(r: Result<T, Abrupt>) -> Result<T, Value> {
    r.map_err(|a| match a {
        Abrupt::Throw(v) => v,
        _ => Value::Undefined,
    })
}

/// The GroupBy operation behind `Object.groupBy` and `Map.groupBy`: step `items`, call `cb` with each
/// value and its index, and hand the key and the value to `add`. The iterator is closed when either
/// of them throws, so an endless iterator ends there.
fn group_by(
    i: &mut Interp,
    items: &Value,
    cb: &Value,
    mut add: impl FnMut(&mut Interp, Value, Value) -> Result<(), Abrupt>,
) -> Result<(), Value> {
    let (iter, next) = ab(i.get_iterator(items))?;
    let mut idx = 0.0;
    while let Some(el) = ab(i.iterator_step(&iter, &next))? {
        let added = i
            .call(cb.clone(), Value::Undefined, &[el.clone(), Value::Num(idx)])
            .and_then(|key| add(i, key, el));
        if let Err(e) = added {
            i.iterator_close(&iter);
            return ab(Err(e));
        }
        idx += 1.0;
    }
    Ok(())
}

/// The default `Function.prototype[@@hasInstance]` intrinsic. Kept as a named native so the
/// `instanceof` fast path can recognize the unmodified intrinsic by function identity and call
/// `OrdinaryHasInstance` directly, without building a second native-call frame.
pub(crate) fn default_has_instance(
    i: &mut Interp,
    this: Value,
    a: &[Value],
) -> Result<Value, Value> {
    Ok(Value::Bool(ab(i.ordinary_has_instance(&this, &arg(a, 0)))?))
}

/// `Function.prototype.apply`.
pub(crate) fn nf_function_apply(
    i: &mut Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    crate::bytecode::reflect::native_transparent(i);
    let this_arg = arg(args, 0);
    let list = apply_arg_list(i, arg(args, 1))?;
    ab(i.call(this, this_arg, &list))
}

/// The argument list `Function.prototype.apply` passes for its `argArray` (CreateListFromArrayLike,
/// with `undefined`/`null` as no arguments). Shared with the bytecode VM's inline `f.apply(..)`.
pub(crate) fn apply_arg_list(i: &mut Interp, list: Value) -> Result<Vec<Value>, Value> {
    Ok(match list {
        Value::Undefined | Value::Null => Vec::new(),
        Value::Obj(o) => {
            let len = ab(i.checked_array_len(&o))?;
            let mut v = ab(i.value_list_with_capacity(len))?;
            let direct_dense = i.ordinary_get_ptr(Gc::as_ptr(&o) as usize)
                && !i.mapped_arguments.contains_key(&(Gc::as_ptr(&o) as usize));
            for k in 0..len {
                // Arrays and unmapped arguments objects overwhelmingly contain plain own dense
                // entries. Read those by slot: the generic path allocates a decimal key and walks
                // the prototype chain for every argument. Holes, accessors, proxies, typed
                // arrays, and mapped arguments retain full [[Get]] semantics.
                let own = direct_dense.then(|| {
                    let b = o.borrow();
                    b.props
                        .get_index(k as u32)
                        .filter(|p| !p.accessor())
                        .map(|p| p.value())
                });
                match own.flatten() {
                    Some(value) => v.push(value),
                    None => {
                        ab(i.poll_native(k))?;
                        v.push(ab(i.get_member(&Value::Obj(o.clone()), &k.to_string()))?)
                    }
                }
            }
            v
        }
        _ => return Err(i.make_error("TypeError", "apply: argument list must be array-like")),
    })
}

fn this_obj(this: &Value) -> Option<Gc> {
    this.as_obj().cloned()
}

/// The newTarget realm's %RegExp.prototype% (GetFunctionRealm fallback for RegExp construction).
pub(crate) fn regexp_realm_proto(i: &mut Interp, nt: &Value) -> Result<Option<Gc>, Value> {
    ctor_realm_proto(i, nt, "RegExp")
}

/// Set(O, P, V, true): perform [[Set]] and throw a TypeError if it returns false, matching the
/// spec's `Set(..., Throw=true)` used by Array mutators regardless of the surrounding strict mode.
/// Whether no object on `receiver`'s prototype chain has an own `key`, every one being a plain
/// ordinary object or Array (so [[GetOwnProperty]] along the chain is the property table).
fn set_creates_own(receiver: &Object, key: &str) -> bool {
    let mut cur = receiver.proto.clone();
    while let Some(p) = cur {
        let b = p.borrow();
        if !b.ic_plain.get()
            || !matches!(b.exotic, Exotic::None | Exotic::Array)
            || b.props.get(key).is_some()
        {
            return false;
        }
        cur = b.proto.clone();
    }
    true
}

fn set_throw(i: &mut Interp, base: &Value, key: &str, value: Value) -> Result<(), Value> {
    // Overwriting an existing own writable data property (the shape of every hot builtin write,
    // e.g. a RegExp's `lastIndex` after each exec) needs none of the [[Set]] machinery.
    if let Value::Obj(o) = base {
        if matches!(o.borrow().exotic, crate::value::Exotic::None)
            && i.ordinary_get_ptr(Gc::as_ptr(o) as usize)
        {
            let mut b = o.borrow_mut();
            if let Some(p) = b.props.get_mut(key) {
                if !p.accessor() && p.writable() {
                    p.set_value(value);
                    return Ok(());
                }
            } else if b.extensible && b.ic_plain.get() && set_creates_own(&b, key) {
                // OrdinarySet finding no `key` along an all-ordinary chain: CreateDataProperty
                // on the extensible receiver.
                b.props.insert(key, Property::plain(value));
                return Ok(());
            }
        }
    }
    let ok = ab(i.set_member_recv(base, key, value, base.clone()))?;
    if !ok {
        return Err(i.make_error(
            "TypeError",
            format!("Cannot assign to read only property '{key}'"),
        ));
    }
    Ok(())
}

/// Define an internal-slot-style data property: writable, non-enumerable, non-configurable.
fn set_internal(obj: &Gc, key: &str, v: Value) {
    obj.borrow_mut()
        .props
        .insert(key, Property::data(v, true, false, false));
}

/// ToDateTimeOptions default for toLocaleDateString/toLocaleTimeString: when `options` is undefined,
/// supply the date-only or time-only component defaults; otherwise pass the options through.
fn date_style_default(i: &mut Interp, options: &Value, date: bool) -> Result<Value, Value> {
    // ToDateTimeOptions(options, required, defaults) for toLocaleDateString(date)/toLocaleTimeString(time):
    // add the dimension's numeric defaults unless a component of that dimension (or a dateStyle/
    // timeStyle) is already present. The user's other-dimension components are kept (via the proto chain).
    let user_obj = match options {
        Value::Undefined => None,
        Value::Obj(o) => Some(o.clone()),
        _ => return Err(i.make_error("TypeError", "options must be an object")),
    };
    let dim: &[&str] = if date {
        &["weekday", "year", "month", "day"]
    } else {
        &[
            "dayPeriod",
            "hour",
            "minute",
            "second",
            "fractionalSecondDigits",
        ]
    };
    let mut need = true;
    if user_obj.is_some() {
        for k in dim.iter().chain(["dateStyle", "timeStyle"].iter()) {
            if !matches!(ab(i.get_member(options, k))?, Value::Undefined) {
                need = false;
                break;
            }
        }
    }
    let o = i.new_object();
    if let Some(uo) = &user_obj {
        o.borrow_mut().proto = Some(uo.clone());
    }
    if need {
        let defs: &[&str] = if date {
            &["year", "month", "day"]
        } else {
            &["hour", "minute", "second"]
        };
        for k in defs {
            set_data(&o, k, Value::str("numeric"));
        }
    }
    Ok(Value::Obj(o))
}

/// ToDateTimeOptions(options, "any", "all") for toLocaleString: add both date and time numeric
/// defaults unless the caller already requested a date/time component or a dateStyle/timeStyle.
fn date_all_default(i: &mut Interp, options: &Value) -> Result<Value, Value> {
    let user_obj = match options {
        Value::Undefined => None,
        Value::Obj(o) => Some(o.clone()),
        _ => return Err(i.make_error("TypeError", "options must be an object")),
    };
    let mut need = true;
    if user_obj.is_some() {
        for k in [
            "weekday",
            "year",
            "month",
            "day",
            "dayPeriod",
            "hour",
            "minute",
            "second",
            "fractionalSecondDigits",
            "dateStyle",
            "timeStyle",
        ] {
            if !matches!(ab(i.get_member(options, k))?, Value::Undefined) {
                need = false;
                break;
            }
        }
    }
    let o = i.new_object();
    if let Some(uo) = &user_obj {
        o.borrow_mut().proto = Some(uo.clone());
    }
    if need {
        for k in ["year", "month", "day", "hour", "minute", "second"] {
            set_data(&o, k, Value::str("numeric"));
        }
    }
    Ok(Value::Obj(o))
}

/// [`intl_delegate`] without ECMA-402: the `toLocale*`/`localeCompare` surface must still exist
/// (it's ECMA-262), so degrade the way engines built without i18n do — the locale-independent
/// equivalents. Services with no reasonable 262-only fallback report the missing feature.
#[cfg(not(feature = "intl"))]
pub(crate) fn intl_delegate(
    i: &mut Interp,
    service: &str,
    _locales: Value,
    _options: Value,
    method: &str,
    call_args: &[Value],
) -> Result<Value, Value> {
    match (service, method) {
        // String.prototype.localeCompare → code-unit order (the spec's only hard requirement
        // is a consistent total order over equal/before/after).
        ("Collator", "compare") => {
            let a = ab(i.to_string(&arg(call_args, 0)))?;
            let b = ab(i.to_string(&arg(call_args, 1)))?;
            Ok(Value::Num(match crate::jstr::cmp_units(&a, &b) {
                std::cmp::Ordering::Less => -1.0,
                std::cmp::Ordering::Equal => 0.0,
                std::cmp::Ordering::Greater => 1.0,
            }))
        }
        // Number/BigInt.prototype.toLocaleString → ToString.
        ("NumberFormat", "format") => Ok(Value::Str(ab(i.to_string(&arg(call_args, 0)))?)),
        // Date.prototype.toLocale{,Date,Time}String → the plain toString rendering.
        ("DateTimeFormat", "format") => {
            let t = match arg(call_args, 0) {
                Value::Num(t) => t,
                other => ab(i.to_number(&other))?,
            };
            Ok(Value::from_string(date::date_to_string(t)))
        }
        _ => Err(i.make_error(
            "TypeError",
            format!("Intl.{service} is unavailable: lumen was built without the `intl` feature"),
        )),
    }
}

/// Construct `Intl.<service>(locales, options)` and invoke `method(args…)` on it. Used to route the
/// `toLocale*`/`localeCompare` methods through the Intl services now that they exist.
#[cfg(feature = "intl")]
pub(crate) fn intl_delegate(
    i: &mut Interp,
    service: &str,
    locales: Value,
    options: Value,
    method: &str,
    call_args: &[Value],
) -> Result<Value, Value> {
    // Use the cached intrinsic (immune to tainted Intl globals), falling back to the global.
    let ctor = match i.extra_protos.get(format!("%Intl.{service}%").as_str()) {
        Some(c) => Value::Obj(c.clone()),
        None => {
            let intl = ab(i.get_member(&Value::Obj(i.global.clone()), "Intl"))?;
            ab(i.get_member(&intl, service))?
        }
    };
    let inst = ab(i.construct(ctor, &[locales, options]))?;
    let f = ab(i.get_member(&inst, method))?;
    ab(i.call(f, inst, call_args))
}

/// Whether the few `keys` an `ownKeys` trap returned are distinct and those of an extensible
/// plain `target` whose non-configurable properties are among them.
fn own_keys_unpinned(target: &Value, keys: &[crate::eval::KeyStr]) -> bool {
    let Value::Obj(target) = target else {
        return false;
    };
    let target = target.borrow();
    if keys.len() > 16 || !target.ic_plain.get() || !target.extensible {
        return false;
    }
    let distinct = keys.iter().enumerate().all(|(n, key)| keys[..n].iter().all(|k| **k != **key));
    distinct
        && target.props.keys().into_iter().all(|key| {
            target.props.get(&key).is_none_or(|p| p.configurable()) || keys.iter().any(|k| **k == *key)
        })
}

/// Proxy `[[OwnPropertyKeys]]`: the trap result (must be a list of strings/symbols) or the target's
/// own keys.
pub(crate) fn proxy_own_keys(
    i: &mut Interp,
    target: &Value,
    handler: &Value,
) -> Result<Vec<Value>, Value> {
    let trap = ab(i.proxy_trap(handler, "ownKeys"))?;
    if matches!(trap, Value::Undefined | Value::Null) {
        return proxy_target_own_keys(i, target);
    }
    if !trap.is_callable() {
        return Err(i.make_error("TypeError", "proxy 'ownKeys' trap is not callable"));
    }
    if trap.is_callable() {
        let res = ab(i.call(trap, handler.clone(), std::slice::from_ref(target)))?;
        if !matches!(res, Value::Obj(_)) {
            return Err(i.make_error("TypeError", "ownKeys trap must return an array-like object"));
        }
        let keys = ab(i.create_list_from_arraylike(&res))?;
        let mut key_strs: Vec<crate::eval::KeyStr> = Vec::with_capacity(keys.len());
        for k in &keys {
            if !matches!(k, Value::Str(_) | Value::Sym(_)) {
                return Err(i.make_error(
                    "TypeError",
                    "ownKeys trap result must contain only strings and symbols",
                ));
            }
            key_strs.push(ab(i.to_property_key(k))?);
        }
        if own_keys_unpinned(target, &key_strs) {
            return Ok(keys);
        }
        // No duplicate keys.
        let result_set: std::collections::HashSet<&str> =
            key_strs.iter().map(|s| s.as_str()).collect();
        if result_set.len() != key_strs.len() {
            return Err(i.make_error(
                "TypeError",
                "'ownKeys' on proxy: trap returned duplicate entries",
            ));
        }
        // Invariants relative to the target's own [[OwnPropertyKeys]], [[GetOwnProperty]], and
        // [[IsExtensible]] methods. In particular, a wrapped WindowProxy is always extensible and
        // contributes its child-window index descriptors here.
        let extensible = proxy_target_is_extensible(i, target)?;
        let mut target_keys = Vec::new();
        for target_key in proxy_target_own_keys(i, target)? {
            let target_key = ab(i.to_property_key(&target_key))?;
            let descriptor = proxy_target_own_property(i, target, &target_key)?;
            let Value::Obj(descriptor) = descriptor else {
                continue;
            };
            let configurable = matches!(
                descriptor
                    .borrow()
                    .props
                    .get("configurable")
                    .map(|property| property.value()),
                Some(Value::Bool(true))
            );
            target_keys.push((target_key, configurable));
        }
        for (target_key, configurable) in &target_keys {
            if !configurable && !result_set.contains(target_key.as_str()) {
                return Err(i.make_error(
                    "TypeError",
                    format!("'ownKeys' on proxy: trap result did not include '{target_key}'"),
                ));
            }
        }
        if !extensible {
            for (target_key, _) in &target_keys {
                if !result_set.contains(target_key.as_str()) {
                    return Err(i.make_error(
                        "TypeError",
                        format!("'ownKeys' on proxy: trap result did not include '{target_key}'"),
                    ));
                }
            }
            if key_strs.len() != target_keys.len() {
                return Err(i.make_error(
                    "TypeError",
                    "'ownKeys' on proxy: trap returned extra keys but proxy target is non-extensible",
                ));
            }
        }
        Ok(keys)
    } else if let Value::Obj(t) = target {
        Ok(t.borrow()
            .props
            .keys()
            .into_iter()
            .map(|k| Value::Str(crate::value::key_value(&k)))
            .collect())
    } else {
        Ok(Vec::new())
    }
}

/// Proxy `[[GetPrototypeOf]]`: call the trap or forward to the target.
/// `[[IsExtensible]]`, proxy-aware (recurses into a proxy target, enforcing the trap invariant).
fn js_is_extensible(i: &mut Interp, obj: &Value) -> Result<bool, Value> {
    #[cfg(feature = "embed")]
    if matches!(obj, Value::Obj(o) if i.is_window_proxy(o)) {
        return Ok(true);
    }
    if let Some((target, handler)) = proxy_pair(i, obj) {
        if matches!(handler, Value::Null) {
            return Err(i.make_error("TypeError", "proxy is revoked"));
        }
        let trap = ab(i.proxy_trap(&handler, "isExtensible"))?;
        if matches!(trap, Value::Undefined | Value::Null) {
            return js_is_extensible(i, &target);
        }
        if !trap.is_callable() {
            return Err(i.make_error("TypeError", "proxy 'isExtensible' trap is not callable"));
        }
        let res = ab(i.call(trap, handler, std::slice::from_ref(&target)))?;
        let result = i.to_boolean(&res);
        if result != js_is_extensible(i, &target)? {
            return Err(i.make_error("TypeError", "proxy 'isExtensible' must match the target"));
        }
        return Ok(result);
    }
    Ok(matches!(obj, Value::Obj(o) if o.borrow().extensible))
}

/// `[[SetPrototypeOf]]`, proxy-aware. Returns whether the operation succeeded (Reflect-style).
fn js_set_prototype_of(i: &mut Interp, obj: &Value, proto: &Value) -> Result<bool, Value> {
    let o = match obj {
        Value::Obj(o) => o.clone(),
        _ => return Ok(true),
    };
    #[cfg(feature = "embed")]
    if i.is_window_proxy(&o) {
        let Some(decision) = ab(i.window_proxy_decision(
            &o,
            crate::embed_realms::WindowProxyOperation::SetPrototypeOf {
                prototype: proto.clone(),
            },
        ))?
        else {
            unreachable!("WindowProxy registry entry disappeared during operation")
        };
        return match decision {
            crate::embed_realms::WindowProxyDecision::Handled(
                crate::embed_realms::WindowProxyResult::SetPrototypeOf(success),
            ) => Ok(success),
            crate::embed_realms::WindowProxyDecision::Handled(_) => Err(i.make_error(
                "TypeError",
                "WindowProxy policy returned a result for the wrong operation",
            )),
            crate::embed_realms::WindowProxyDecision::Forward(forward) => {
                let target = forward.target.as_obj().ok_or_else(|| {
                    i.make_error("TypeError", "WindowProxy target is not an object")
                })?;
                let current = target
                    .borrow()
                    .proto
                    .clone()
                    .map(Value::Obj)
                    .unwrap_or(Value::Null);
                Ok(i.strict_equals(proto, &current))
            }
        };
    }
    if let Some((target, handler)) = proxy_pair(i, obj) {
        if matches!(handler, Value::Null) {
            return Err(i.make_error("TypeError", "proxy is revoked"));
        }
        let trap = ab(i.proxy_trap(&handler, "setPrototypeOf"))?;
        if matches!(trap, Value::Undefined | Value::Null) {
            return js_set_prototype_of(i, &target, proto);
        }
        if !trap.is_callable() {
            return Err(i.make_error("TypeError", "proxy 'setPrototypeOf' trap is not callable"));
        }
        let res = ab(i.call(trap, handler, &[target.clone(), proto.clone()]))?;
        if !i.to_boolean(&res) {
            return Ok(false);
        }
        // Invariant: a non-extensible target's prototype can't be changed.
        if !js_is_extensible(i, &target)? {
            let cur = js_get_prototype_of(i, &target)?;
            if !i.strict_equals(proto, &cur) {
                return Err(i.make_error(
                    "TypeError",
                    "proxy 'setPrototypeOf' changed a non-extensible target's prototype",
                ));
            }
        }
        return Ok(true);
    }
    // Ordinary [[SetPrototypeOf]]. A split view (either side) becomes an ordinary Array first.
    i.materialize(&o);
    i.materialize_val(proto);
    let cur = o
        .borrow()
        .proto
        .clone()
        .map(Value::Obj)
        .unwrap_or(Value::Null);
    if i.strict_equals(proto, &cur) {
        return Ok(true);
    }
    // %Object.prototype% is an immutable-prototype exotic object: any actual change fails.
    if Gc::ptr_eq(&o, &i.object_proto) {
        return Ok(false);
    }
    #[cfg(feature = "embed")]
    if o.borrow().props.contains(crate::embed_objects::FIXED_PROTOTYPE_SLOT) {
        return Ok(false);
    }
    if !o.borrow().extensible {
        return Ok(false);
    }
    // Cycle check: refuse if `o` already lies on the candidate prototype's chain (walking stops at
    // any proxy, whose [[GetPrototypeOf]] may be non-deterministic).
    let mut p = proto.clone();
    while let Value::Obj(po) = &p {
        if Gc::ptr_eq(po, &o) {
            return Ok(false);
        }
        if proxy_pair(i, &p).is_some() || i.is_host_exotic(po) {
            break;
        }
        let next = po.borrow().proto.clone();
        p = match next {
            Some(n) => Value::Obj(n),
            None => break,
        };
    }
    // A swap on an object no creation-IC fill ever walked through changes no proven chain (the
    // receiver's own proto identity is re-checked by the cache), so only a marked prototype
    // invalidates the caches.
    if o.borrow().props.is_marked_proto() {
        crate::value::bump_proto_epoch();
    }
    o.borrow_mut().proto = match proto {
        Value::Obj(p) => Some(p.clone()),
        _ => None,
    };
    Ok(true)
}

fn ta_byteoffset_get(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let (info, _) = ta_receiver(i, &this)?;
    Ok(Value::Num(if i.ta_len(&info).is_none() {
        0.0
    } else {
        info.offset as f64
    }))
}

/// A proxy's own enumerable string keys (for Object.keys/values/entries): the ownKeys trap result
/// filtered by each key's [[GetOwnProperty]] enumerable flag.
pub(crate) fn proxy_enum_string_keys(i: &mut Interp, proxy: &Value) -> Result<Vec<Value>, Value> {
    let (target, handler) = proxy_pair(i, proxy).unwrap();
    let keys = proxy_own_keys(i, &target, &handler)?;
    let mut out = Vec::new();
    for k in keys {
        if let Value::Str(ks) = &k {
            if proxy_key_enumerable(i, &target, &handler, ks)? {
                out.push(k);
            }
        }
    }
    Ok(out)
}

/// `[[PreventExtensions]]`, proxy-aware. Returns whether it succeeded.
fn js_prevent_extensions(i: &mut Interp, obj: &Value) -> Result<bool, Value> {
    #[cfg(feature = "embed")]
    if matches!(obj, Value::Obj(o) if i.is_window_proxy(o)) {
        return Ok(false);
    }
    if let Some((target, handler)) = proxy_pair(i, obj) {
        if matches!(handler, Value::Null) {
            return Err(i.make_error("TypeError", "proxy is revoked"));
        }
        let trap = ab(i.proxy_trap(&handler, "preventExtensions"))?;
        if matches!(trap, Value::Undefined | Value::Null) {
            return js_prevent_extensions(i, &target);
        }
        if !trap.is_callable() {
            return Err(i.make_error(
                "TypeError",
                "proxy 'preventExtensions' trap is not callable",
            ));
        }
        let res = ab(i.call(trap, handler, std::slice::from_ref(&target)))?;
        let ok = i.to_boolean(&res);
        // Invariant: a true result requires the target to actually be non-extensible.
        if ok && js_is_extensible(i, &target)? {
            return Err(i.make_error(
                "TypeError",
                "proxy 'preventExtensions' reported success but the target is extensible",
            ));
        }
        return Ok(ok);
    }
    if let Value::Obj(o) = obj {
        // TypedArray [[PreventExtensions]] refuses unless IsTypedArrayFixedLength: length-tracking
        // views, and any view over a resizable (non-shared) buffer, can change length.
        if let Some(info) = ta_info(i, o) {
            let resizable = Gc::as_ptr(o) as usize;
            let resizable = i
                .ta_buffer
                .get(&resizable)
                .and_then(|b| b.as_obj())
                .is_some_and(|b| {
                    matches!(
                        b.borrow().props.get("\u{0}ab_resizable").map(|p| p.value()),
                        Some(Value::Bool(true))
                    )
                });
            let shared = i.shared_buffers.contains_key(&info.buffer);
            if info.track || (resizable && !shared) {
                return Ok(false);
            }
        }
        i.materialize(o);
        o.borrow_mut().extensible = false;
    }
    Ok(true)
}

fn proxy_get_prototype(i: &mut Interp, target: &Value, handler: &Value) -> Result<Value, Value> {
    let trap = ab(i.proxy_trap(handler, "getPrototypeOf"))?;
    if matches!(trap, Value::Undefined | Value::Null) {
        // Forward to the target's [[GetPrototypeOf]] (recursing for a proxy target).
        return js_get_prototype_of(i, target);
    }
    if !trap.is_callable() {
        return Err(i.make_error("TypeError", "proxy 'getPrototypeOf' trap is not callable"));
    }
    if trap.is_callable() {
        let res = ab(i.call(trap, handler.clone(), std::slice::from_ref(target)))?;
        if !matches!(res, Value::Obj(_) | Value::Null) {
            return Err(i.make_error(
                "TypeError",
                "getPrototypeOf trap must return an object or null",
            ));
        }
        // Step 9: IsExtensible(target) runs unconditionally (its trap is observable and may
        // throw); a non-extensible target pins the reported prototype to the real one (via the
        // target's own [[GetPrototypeOf]], which may itself be a trap).
        let extensible = js_is_extensible(i, target)?;
        if !extensible {
            let actual = js_get_prototype_of(i, target)?;
            if !i.strict_equals(&res, &actual) {
                return Err(i.make_error(
                    "TypeError",
                    "getPrototypeOf trap result differs from a non-extensible target's prototype",
                ));
            }
        }
        Ok(res)
    } else if let Value::Obj(t) = target {
        Ok(t.borrow()
            .proto
            .clone()
            .map(Value::Obj)
            .unwrap_or(Value::Null))
    } else {
        Ok(Value::Null)
    }
}

fn ta_length_get(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let (info, _) = ta_receiver(i, &this)?;
    Ok(Value::Num(i.ta_len(&info).unwrap_or(0) as f64))
}

fn ta_buffer_get(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let _ = ta_receiver(i, &this)?;
    let ptr = map_ptr(&this).unwrap();
    Ok(i.ta_buffer.get(&ptr).cloned().unwrap_or(Value::Undefined))
}

/// If `v` is a Proxy, its (target, handler) pair.
pub(crate) fn proxy_pair(i: &Interp, v: &Value) -> Option<(Value, Value)> {
    if let Value::Obj(o) = v {
        i.proxies.get(&(Gc::as_ptr(o) as usize)).cloned()
    } else {
        None
    }
}

/// WindowProxy `[[GetOwnProperty]]`, returning `None` only when `object` is not a WindowProxy.
/// `Undefined` is the (authorized) absent-property result.
#[cfg(feature = "embed")]
pub(crate) fn window_proxy_get_own_property(
    i: &mut Interp,
    object: &Value,
    key: &str,
) -> Result<Option<Value>, Value> {
    let Some(window_proxy) = object.as_obj() else {
        return Ok(None);
    };
    if !i.is_window_proxy(window_proxy) {
        return Ok(None);
    }
    let key_value = i
        .sym_from_key(key)
        .unwrap_or_else(|| Value::from_string(key.to_owned()));
    let Some(decision) = ab(i.window_proxy_decision(
        window_proxy,
        crate::embed_realms::WindowProxyOperation::GetOwnProperty { key: key_value },
    ))?
    else {
        unreachable!("WindowProxy registry entry disappeared during operation")
    };
    let descriptor = match decision {
        crate::embed_realms::WindowProxyDecision::Handled(
            crate::embed_realms::WindowProxyResult::GetOwnProperty(descriptor),
        ) => descriptor.unwrap_or(Value::Undefined),
        crate::embed_realms::WindowProxyDecision::Handled(_) => {
            return Err(i.make_error(
                "TypeError",
                "WindowProxy policy returned a result for the wrong operation",
            ));
        }
        crate::embed_realms::WindowProxyDecision::Forward(forward) => {
            if let Some(index) = crate::value::canonical_index(key) {
                return Ok(Some(match ab(i.window_proxy_child_at(&forward, index))? {
                    Some(child) => {
                        descriptor_from_prop(i, Property::data(child, false, true, true))
                    }
                    None => Value::Undefined,
                }));
            }
            let target = forward
                .target
                .as_obj()
                .ok_or_else(|| i.make_error("TypeError", "WindowProxy target is not an object"))?;
            let property = target
                .borrow()
                .props
                .get(key)
                .map(|property| property.clone());
            property
                .map(|property| descriptor_from_prop(i, property))
                .unwrap_or(Value::Undefined)
        }
    };
    Ok(Some(descriptor))
}

/// WindowProxy `[[OwnPropertyKeys]]`, returning `None` only for non-WindowProxy values.
#[cfg(feature = "embed")]
pub(crate) fn window_proxy_own_property_keys(
    i: &mut Interp,
    object: &Value,
) -> Result<Option<Vec<Value>>, Value> {
    let Some(window_proxy) = object.as_obj() else {
        return Ok(None);
    };
    if !i.is_window_proxy(window_proxy) {
        return Ok(None);
    }
    let Some(decision) = ab(i.window_proxy_decision(
        window_proxy,
        crate::embed_realms::WindowProxyOperation::OwnPropertyKeys,
    ))?
    else {
        unreachable!("WindowProxy registry entry disappeared during operation")
    };
    match decision {
        crate::embed_realms::WindowProxyDecision::Handled(
            crate::embed_realms::WindowProxyResult::OwnPropertyKeys(keys),
        ) => Ok(Some(keys)),
        crate::embed_realms::WindowProxyDecision::Handled(_) => Err(i.make_error(
            "TypeError",
            "WindowProxy policy returned a result for the wrong operation",
        )),
        crate::embed_realms::WindowProxyDecision::Forward(forward) => {
            let count = i.window_proxy_child_count(&forward);
            let target = forward
                .target
                .as_obj()
                .ok_or_else(|| i.make_error("TypeError", "WindowProxy target is not an object"))?;
            let ordinary_keys = ordinary_own_keys_ordered(i, target);
            let mut keys = Vec::with_capacity(count.saturating_add(ordinary_keys.len()));
            for index in 0..count {
                keys.push(Value::from_string(index.to_string()));
            }
            for key in ordinary_keys {
                if Interp::is_private_key(&key) {
                    continue;
                }
                if let Some(symbol) = i.sym_from_key(&key) {
                    keys.push(symbol);
                } else {
                    keys.push(Value::from_string(key));
                }
            }
            Ok(Some(keys))
        }
    }
}

// WindowProxy identities can only be installed by the embed realm API. With
// that feature disabled these helpers leave ordinary object behavior intact.
#[cfg(not(feature = "embed"))]
pub(crate) fn window_proxy_get_own_property(
    _i: &mut Interp,
    _object: &Value,
    _key: &str,
) -> Result<Option<Value>, Value> {
    Ok(None)
}

#[cfg(not(feature = "embed"))]
pub(crate) fn window_proxy_own_property_keys(
    _i: &mut Interp,
    _object: &Value,
) -> Result<Option<Vec<Value>>, Value> {
    Ok(None)
}

/// Whether `v` is an object whose internal methods the embedder answers (a WindowProxy or a host
/// proxy), so that its own property map must not be read directly.
pub(crate) fn is_host_exotic_value(i: &Interp, v: &Value) -> bool {
    matches!(v, Value::Obj(object) if i.is_host_exotic(object))
}

fn descriptor_enumerable(i: &mut Interp, descriptor: &Value) -> Result<bool, Value> {
    if !matches!(descriptor, Value::Obj(_)) {
        return Ok(false);
    }
    let enumerable = ab(i.get_member(descriptor, "enumerable"))?;
    Ok(i.to_boolean(&enumerable))
}

/// Own enumerable keys (strings, then symbols, as property keys) of a WindowProxy or host proxy;
/// `None` for every other value.
pub(crate) fn window_proxy_enum_keys(
    i: &mut Interp,
    object: &Value,
) -> Result<Option<Vec<String>>, Value> {
    let Some(keys) = window_proxy_own_property_keys(i, object)? else {
        return Ok(None);
    };
    let mut enumerable = Vec::with_capacity(keys.len());
    for key in keys {
        let key = ab(i.to_property_key(&key))?.into_string();
        let descriptor =
            window_proxy_get_own_property(i, object, &key)?.unwrap_or(Value::Undefined);
        if descriptor_enumerable(i, &descriptor)? {
            enumerable.push(key);
        }
    }
    Ok(Some(enumerable))
}

/// Own enumerable string keys of a WindowProxy, preserving internal-method authorization and
/// child-index descriptors.
pub(crate) fn window_proxy_enum_string_keys(
    i: &mut Interp,
    object: &Value,
) -> Result<Option<Vec<Value>>, Value> {
    #[cfg(feature = "embed")]
    if let Value::Obj(proxy) = object {
        if let Some(Value::Obj(target)) = i.host_proxy_enumerable_target(proxy) {
            return own_enum_string_keys(i, &target).map(Some);
        }
    }
    let Some(keys) = window_proxy_own_property_keys(i, object)? else {
        return Ok(None);
    };
    let mut enumerable = Vec::new();
    for key in keys {
        let Value::Str(_) = key else {
            continue;
        };
        let property = ab(i.to_property_key(&key))?;
        let Some(descriptor) = window_proxy_get_own_property(i, object, &property)? else {
            unreachable!("WindowProxy disappeared during key enumeration")
        };
        let Value::Obj(descriptor) = descriptor else {
            continue;
        };
        if matches!(
            descriptor
                .borrow()
                .props
                .get("enumerable")
                .map(|property| property.value()),
            Some(Value::Bool(true))
        ) {
            enumerable.push(key);
        }
    }
    Ok(Some(enumerable))
}

/// The target side of an ordinary Proxy internal-method operation. A Proxy whose target is a
/// WindowProxy still invokes the target's exotic methods; it must never see the holder's empty
/// ordinary property table.
fn proxy_target_own_property(i: &mut Interp, target: &Value, key: &str) -> Result<Value, Value> {
    if let Some(descriptor) = window_proxy_get_own_property(i, target, key)? {
        return Ok(descriptor);
    }
    if let Some((nested_target, nested_handler)) = proxy_pair(i, target) {
        return proxy_gopd_value(i, &nested_target, &nested_handler, key);
    }
    if let Value::Obj(object) = target {
        let property = object
            .borrow()
            .props
            .get(key)
            .map(|property| property.clone());
        return Ok(property
            .map(|property| descriptor_from_prop(i, property))
            .unwrap_or(Value::Undefined));
    }
    Ok(Value::Undefined)
}

pub(crate) fn proxy_target_property(
    i: &mut Interp,
    target: &Value,
    key: &str,
) -> Result<Option<Property>, Value> {
    // A plain object's property is its descriptor.
    if let Value::Obj(object) = target {
        let object = object.borrow();
        if object.ic_plain.get() {
            return Ok(object.props.get(key).map(|property| property.clone()));
        }
    }
    let descriptor = proxy_target_own_property(i, target, key)?;
    if matches!(descriptor, Value::Undefined) {
        return Ok(None);
    }
    let partial = ab(build_partial(i, &descriptor))?;
    Ok(Some(complete_descriptor(partial)))
}

fn proxy_target_own_keys(i: &mut Interp, target: &Value) -> Result<Vec<Value>, Value> {
    if let Some(keys) = window_proxy_own_property_keys(i, target)? {
        return Ok(keys);
    }
    if let Some((nested_target, nested_handler)) = proxy_pair(i, target) {
        return proxy_own_keys(i, &nested_target, &nested_handler);
    }
    Ok(match target {
        Value::Obj(object) => ordinary_own_keys_ordered(i, object)
            .into_iter()
            .map(|key| {
                i.sym_from_key(&key)
                    .unwrap_or_else(|| Value::from_string(key))
            })
            .collect(),
        _ => Vec::new(),
    })
}

fn proxy_target_is_extensible(i: &mut Interp, target: &Value) -> Result<bool, Value> {
    js_is_extensible(i, target)
}

fn ta_bytelength_get(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let (info, _) = ta_receiver(i, &this)?;
    Ok(Value::Num(
        (i.ta_len(&info).unwrap_or(0) * info.kind.elsize()) as f64,
    ))
}

const TA_META_KEYS: [&str; 5] = [
    "length",
    "byteLength",
    "byteOffset",
    "buffer",
    "BYTES_PER_ELEMENT",
];

/// `[[GetPrototypeOf]]`, proxy-aware.
pub(crate) fn js_get_prototype_of(i: &mut Interp, obj: &Value) -> Result<Value, Value> {
    #[cfg(feature = "embed")]
    if let Value::Obj(window_proxy) = obj {
        if i.is_window_proxy(window_proxy) {
            let Some(decision) = ab(i.window_proxy_decision(
                window_proxy,
                crate::embed_realms::WindowProxyOperation::GetPrototypeOf,
            ))?
            else {
                unreachable!("WindowProxy registry entry disappeared during operation")
            };
            return match decision {
                crate::embed_realms::WindowProxyDecision::Handled(
                    crate::embed_realms::WindowProxyResult::GetPrototypeOf(prototype),
                ) => Ok(prototype),
                crate::embed_realms::WindowProxyDecision::Handled(_) => Err(i.make_error(
                    "TypeError",
                    "WindowProxy policy returned a result for the wrong operation",
                )),
                crate::embed_realms::WindowProxyDecision::Forward(forward) => {
                    let target = forward.target.as_obj().ok_or_else(|| {
                        i.make_error("TypeError", "WindowProxy target is not an object")
                    })?;
                    Ok(target
                        .borrow()
                        .proto
                        .clone()
                        .map(Value::Obj)
                        .unwrap_or(Value::Null))
                }
            };
        }
    }
    if let Some((target, handler)) = proxy_pair(i, obj) {
        if matches!(handler, Value::Null) {
            return Err(i.make_error("TypeError", "proxy is revoked"));
        }
        return proxy_get_prototype(i, &target, &handler);
    }
    Ok(match obj {
        Value::Obj(o) => o
            .borrow()
            .proto
            .clone()
            .map(Value::Obj)
            .unwrap_or(Value::Null),
        _ => Value::Null,
    })
}

/// Proxy `[[DefineOwnProperty]]`: call the trap (ToBoolean its result) or forward to the target.
/// Proxy `[[GetOwnProperty]]`: the trap result as a descriptor object (or undefined), enforcing the
/// absent-property invariant; a missing trap forwards to the target (recursing for a proxy target).
/// Trap-aware HasOwnProperty (for CopyNameAndLength across realm boundaries).
pub(crate) fn has_own_property_trapped(
    i: &mut Interp,
    v: &Value,
    key: &str,
) -> Result<bool, Value> {
    if let Some(descriptor) = window_proxy_get_own_property(i, v, key)? {
        return Ok(!matches!(descriptor, Value::Undefined));
    }
    if let Some((t, h)) = proxy_pair(i, v) {
        return Ok(!matches!(
            proxy_gopd_value(i, &t, &h, key)?,
            Value::Undefined
        ));
    }
    i.materialize_fn_val(v);
    Ok(matches!(v, Value::Obj(o) if {
        let b = o.borrow();
        crate::split_view::has_own_elem_obj(&b, key) || b.props.contains(key)
    }))
}

pub(crate) fn proxy_gopd_value(
    i: &mut Interp,
    target: &Value,
    handler: &Value,
    key: &str,
) -> Result<Value, Value> {
    if matches!(handler, Value::Null) {
        return Err(i.make_error("TypeError", "proxy is revoked"));
    }
    let trap = ab(i.proxy_trap(handler, "getOwnPropertyDescriptor"))?;
    if matches!(trap, Value::Undefined | Value::Null) {
        return proxy_target_own_property(i, target, key);
    }
    if !trap.is_callable() {
        return Err(i.make_error(
            "TypeError",
            "proxy 'getOwnPropertyDescriptor' trap is not callable",
        ));
    }
    let key_val = i.interned(key);
    let res = ab(i.call(trap, handler.clone(), &[target.clone(), key_val]))?;
    let target_descriptor = proxy_target_own_property(i, target, key)?;
    let target_exists = !matches!(target_descriptor, Value::Undefined);
    let target_extensible = proxy_target_is_extensible(i, target)?;
    if matches!(res, Value::Undefined) {
        // The trap may report a property absent only if the target permits it.
        if target_exists {
            let target_pd = ab(build_partial(i, &target_descriptor))?;
            if !target_pd.configurable.unwrap_or(false) {
                return Err(i.make_error(
                    "TypeError",
                    "gOPD trap reported undefined for a non-configurable property",
                ));
            }
            if !target_extensible {
                return Err(i.make_error(
                    "TypeError",
                    "gOPD trap reported undefined for a non-extensible target's property",
                ));
            }
        }
        return Ok(Value::Undefined);
    }
    if !matches!(res, Value::Obj(_)) {
        return Err(i.make_error(
            "TypeError",
            "getOwnPropertyDescriptor trap must return an object or undefined",
        ));
    }
    let pd = ab(build_partial(i, &res))?;
    // A `vm` context's interceptor reports the sandbox's descriptors as they are.
    if vm_context::is_vm_handler(handler) {
        return Ok(descriptor_from_prop(i, complete_descriptor(pd)));
    }
    // A descriptor may be reported for a property the target lacks only on an extensible target.
    if !target_exists && !target_extensible {
        return Err(i.make_error(
            "TypeError",
            "gOPD trap reported a property missing from a non-extensible target",
        ));
    }
    // A non-configurable target property pins the reported descriptor: configurability,
    // enumerability and the data/accessor shape must all match (IsCompatiblePropertyDescriptor).
    let target_pd = if target_exists {
        Some(ab(build_partial(i, &target_descriptor))?)
    } else {
        None
    };
    if let Some(target_pd) = &target_pd {
        if !target_pd.configurable.unwrap_or(false) {
            if !matches!(pd.configurable, Some(false)) {
                return Err(i.make_error(
                    "TypeError",
                    format!("proxy can't report an existing non-configurable property '{key}' as configurable"),
                ));
            }
            if let Some(enumerable) = pd.enumerable {
                if enumerable != target_pd.enumerable.unwrap_or(false) {
                    return Err(i.make_error(
                        "TypeError",
                        format!("proxy can't report a different 'enumerable' for '{key}' when the target property is not configurable"),
                    ));
                }
            }
            let target_accessor = target_pd.is_accessor();
            let reported_accessor = pd.is_accessor();
            let reported_data = pd.is_data();
            if (reported_accessor && !target_accessor) || (reported_data && target_accessor) {
                return Err(i.make_error(
                    "TypeError",
                    format!("proxy can't report a differently-shaped descriptor for the non-configurable property '{key}'"),
                ));
            }
            if !target_accessor
                && !target_pd.writable.unwrap_or(false)
                && matches!(pd.writable, Some(true))
            {
                return Err(i.make_error(
                    "TypeError",
                    format!("proxy can't report a non-configurable, non-writable property '{key}' as writable"),
                ));
            }
            if !target_accessor && !target_pd.writable.unwrap_or(false) {
                if let Some(value) = &pd.value {
                    if !target_pd
                        .value
                        .as_ref()
                        .is_some_and(|target_value| same_value(value, target_value))
                    {
                        return Err(i.make_error(
                            "TypeError",
                            format!("proxy must report the same value for the non-writable, non-configurable property '{key}'"),
                        ));
                    }
                }
            }
            let same_fn = |left: &Option<Value>, right: &Option<Value>| match (left, right) {
                (Some(x), Some(y)) => same_value(x, y),
                (None, None) => true,
                (Some(x), None) | (None, Some(x)) => matches!(x, Value::Undefined),
            };
            if target_accessor {
                if pd.get.is_some() && !same_fn(&pd.get, &target_pd.get) {
                    return Err(i.make_error(
                        "TypeError",
                        format!("proxy must report the same getter for the non-configurable property '{key}'"),
                    ));
                }
                if pd.set.is_some() && !same_fn(&pd.set, &target_pd.set) {
                    return Err(i.make_error(
                        "TypeError",
                        format!("proxy must report the same setter for the non-configurable property '{key}'"),
                    ));
                }
            }
        }
    }
    // A reported non-configurable descriptor must be backed by the target.
    if matches!(pd.configurable, Some(false)) {
        match target_pd.as_ref() {
            None => {
                return Err(i.make_error(
                    "TypeError",
                    "gOPD trap reported a non-configurable descriptor the target lacks",
                ));
            }
            Some(target_pd) => {
                if target_pd.configurable.unwrap_or(false) {
                    return Err(i.make_error(
                        "TypeError",
                        "gOPD trap reported non-configurable for a configurable target property",
                    ));
                }
                if matches!(pd.writable, Some(false))
                    && !target_pd.is_accessor()
                    && target_pd.writable.unwrap_or(false)
                {
                    return Err(i.make_error(
                        "TypeError",
                        "gOPD trap reported non-writable for a writable target property",
                    ));
                }
            }
        }
    }
    Ok(descriptor_from_prop(i, complete_descriptor(pd)))
}

fn proxy_key_enumerable(
    i: &mut Interp,
    target: &Value,
    handler: &Value,
    key: &str,
) -> Result<bool, Value> {
    let trap = ab(i.proxy_trap(handler, "getOwnPropertyDescriptor"))?;
    if trap.is_callable() {
        let kv = i.interned(key);
        let res = ab(i.call(trap, handler.clone(), &[target.clone(), kv]))?;
        if matches!(res, Value::Undefined) {
            return Ok(false);
        }
        let enum_v = ab(i.get_member(&res, "enumerable"))?;
        Ok(i.to_boolean(&enum_v))
    } else {
        Ok(proxy_target_property(i, target, key)?.is_some_and(|property| property.enumerable()))
    }
}

fn proxy_define_property(
    i: &mut Interp,
    target: &Value,
    handler: &Value,
    key: &str,
    desc: &Value,
) -> Result<bool, Abrupt> {
    let trap = i.proxy_trap(handler, "defineProperty")?;
    if matches!(trap, Value::Undefined | Value::Null) {
        return if let Some((t2, h2)) = proxy_pair(i, target) {
            proxy_define_property(i, &t2, &h2, key, desc)
        } else if let Value::Obj(target) = target {
            define_own_property(i, target, key, desc)
        } else {
            Ok(false)
        };
    }
    if !trap.is_callable() {
        return Err(i.throw("TypeError", "proxy 'defineProperty' trap is not callable"));
    }
    let key_val = i
        .sym_from_key(key)
        .unwrap_or_else(|| Value::from_string(key.to_string()));
    // The trap receives FromPropertyDescriptor(desc): a fresh object holding only the present
    // fields, in the spec's order (value, writable, get, set, enumerable, configurable).
    let pd = build_partial(i, desc)?;
    let norm = i.new_object();
    if let Some(v) = &pd.value {
        set_data(&norm, "value", v.clone());
    }
    if let Some(w) = pd.writable {
        set_data(&norm, "writable", Value::Bool(w));
    }
    if let Some(g) = &pd.get {
        set_data(&norm, "get", g.clone());
    }
    if let Some(st) = &pd.set {
        set_data(&norm, "set", st.clone());
    }
    if let Some(e) = pd.enumerable {
        set_data(&norm, "enumerable", Value::Bool(e));
    }
    if let Some(c) = pd.configurable {
        set_data(&norm, "configurable", Value::Bool(c));
    }
    let res = i.call(
        trap,
        handler.clone(),
        &[target.clone(), key_val, Value::Obj(norm)],
    )?;
    if !i.to_boolean(&res) {
        return Ok(false);
    }
    if vm_context::is_vm_handler(handler) {
        return Ok(true);
    }
    // Invariants relative to the target's existing property and extensibility.
    let setting_config_false = matches!(pd.configurable, Some(false));
    if matches!(target, Value::Obj(_)) {
        // A Proxy's target can itself be exotic. In particular, querying the ordinary property
        // table here would miss WindowProxy's child-index properties and policy-controlled
        // descriptors, so use its actual [[GetOwnProperty]] and [[IsExtensible]] operations.
        let tprop = proxy_target_property(i, target, key).map_err(Abrupt::Throw)?;
        let extensible = proxy_target_is_extensible(i, target).map_err(Abrupt::Throw)?;
        match tprop {
            None => {
                if !extensible {
                    return Err(i.throw(
                        "TypeError",
                        "proxy 'defineProperty' added a property to a non-extensible target",
                    ));
                }
                if setting_config_false {
                    return Err(i.throw(
                        "TypeError",
                        "proxy 'defineProperty' defined a non-configurable property the target lacks",
                    ));
                }
            }
            Some(p) => {
                if setting_config_false && p.configurable() {
                    return Err(i.throw(
                        "TypeError",
                        "proxy 'defineProperty' made a configurable target property non-configurable",
                    ));
                }
                // IsCompatiblePropertyDescriptor: a non-configurable target property can't be
                // redefined as configurable, change enumerability, or switch shape.
                if !p.configurable() && matches!(pd.configurable, Some(true)) {
                    return Err(i.throw(
                        "TypeError",
                        "proxy 'defineProperty' made a non-configurable target property configurable",
                    ));
                }
                if !p.configurable() {
                    if let Some(e) = pd.enumerable {
                        if e != p.enumerable() {
                            return Err(i.throw(
                                "TypeError",
                                format!("proxy can't report a different 'enumerable' for '{key}' when the target property is not configurable"),
                            ));
                        }
                    }
                    let rep_acc = pd.get.is_some() || pd.set.is_some();
                    let rep_data = pd.value.is_some() || pd.writable.is_some();
                    if (rep_acc && !p.accessor()) || (rep_data && p.accessor()) {
                        return Err(i.throw(
                            "TypeError",
                            format!("proxy can't change the descriptor shape of the non-configurable property '{key}'"),
                        ));
                    }
                    if p.accessor() {
                        let same_fn = |a: &Option<Value>, b: &Option<Value>| match (a, b) {
                            (Some(x), Some(y)) => same_value(x, y),
                            (None, None) => true,
                            (Some(x), None) | (None, Some(x)) => matches!(x, Value::Undefined),
                        };
                        if pd.get.is_some() && !same_fn(&pd.get, &p.getter().cloned()) {
                            return Err(i.throw(
                                "TypeError",
                                format!("proxy must define the same getter for the non-configurable property '{key}'"),
                            ));
                        }
                        if pd.set.is_some() && !same_fn(&pd.set, &p.setter().cloned()) {
                            return Err(i.throw(
                                "TypeError",
                                format!("proxy must define the same setter for the non-configurable property '{key}'"),
                            ));
                        }
                    }
                }
                if !p.configurable() && !p.accessor() && !p.writable() {
                    if matches!(pd.writable, Some(true)) {
                        return Err(i.throw(
                            "TypeError",
                            "proxy 'defineProperty' made a non-writable property writable",
                        ));
                    }
                    // A non-configurable, non-writable data property's value can't be changed.
                    if let Some(v) = &pd.value {
                        if !i.strict_equals(v, &p.value()) {
                            return Err(i.throw(
                                "TypeError",
                                "proxy 'defineProperty' changed a non-configurable non-writable value",
                            ));
                        }
                    }
                }
                // Step 16.c: a non-configurable *writable* data target can't be reported non-writable.
                if !p.configurable()
                    && !p.accessor()
                    && p.writable()
                    && matches!(pd.writable, Some(false))
                {
                    return Err(i.throw(
                        "TypeError",
                        "proxy 'defineProperty' reported a non-configurable writable property as non-writable",
                    ));
                }
            }
        }
    }
    Ok(true)
}

/// `(info, detached)` for a TypedArray receiver, or a TypeError (brand check for the meta getters).
fn ta_receiver(i: &mut Interp, this: &Value) -> Result<(crate::value::TaInfo, bool), Value> {
    let ptr = map_ptr(this).filter(|p| i.typed_arrays.contains_key(p));
    match ptr {
        Some(p) => {
            let info = i.typed_arrays[&p];
            Ok((info, !i.array_buffers.contains_key(&info.buffer)))
        }
        None => Err(i.make_error(
            "TypeError",
            "TypedArray.prototype accessor called on a non-TypedArray",
        )),
    }
}

/// RequireObjectCoercible for an `Array.prototype` method receiver (null/undefined → TypeError).
fn arr_require_coercible(i: &mut Interp, this: &Value) -> Result<(), Value> {
    if matches!(this, Value::Undefined | Value::Null) {
        return Err(i.make_error(
            "TypeError",
            "Array.prototype method called on null or undefined",
        ));
    }
    Ok(())
}

/// TypedArray info for `o`, if it is one.
fn ta_info(i: &Interp, o: &Gc) -> Option<crate::value::TaInfo> {
    i.typed_arrays.get(&(Gc::as_ptr(o) as usize)).copied()
}

/// ToObject for an `Object.*` argument: an object is returned as-is, a primitive is boxed to its
/// wrapper object, and null/undefined throw a TypeError. A split view comes back materialized
/// (these callers read or write the property map directly — see `crate::split_view`).
fn to_object_arg(i: &mut Interp, v: Value, method: &str) -> Result<Gc, Value> {
    let o = to_object_arg_lazy(i, v, method)?;
    i.materialize(&o);
    Ok(o)
}

/// [`to_object_arg`] leaving a split view lazy: for callers that only [[Get]] / [[HasProperty]]
/// through the generic (view-aware) paths or handle the view themselves.
fn to_object_arg_lazy(i: &mut Interp, v: Value, method: &str) -> Result<Gc, Value> {
    match v {
        Value::Obj(o) => Ok(o),
        Value::Undefined | Value::Null => {
            Err(i.make_error("TypeError", format!("{method} called on null or undefined")))
        }
        other => match box_primitive(i, other) {
            Value::Obj(o) => Ok(o),
            _ => Err(i.make_error("TypeError", "ToObject failed")),
        },
    }
}

/// A Promise combinator (`Promise.all`/`race`/…) requires `this` to be a constructor.
/// ToObject for a generic `Array.prototype` method receiver: primitives are boxed (so the method
/// reads the inherited array-like properties), null/undefined throw.
fn arr_to_object(i: &mut Interp, this: &Value) -> Result<Gc, Value> {
    to_object_arg_lazy(i, this.clone(), "Array.prototype method")
}

/// Set(to, key, value) with Throw=true, for Object.assign: a non-writable data property or a
/// setter-less accessor (own or inherited along the chain) makes the assignment throw a TypeError.
fn assign_set(i: &mut Interp, to: &Value, key: &str, value: Value) -> Result<(), Value> {
    // Set(to, key, value, true): a false [[Set]] throws even in sloppy mode (read-only
    // properties, and property creation on a non-extensible/sealed target).
    set_throw(i, to, key, value)
}

/// IsArray, seeing through proxies (a Proxy whose target is an Array is itself an Array).
pub(crate) fn json_is_array(i: &mut Interp, v: &Value) -> Result<bool, Value> {
    let mut cur = v.clone();
    while let Some((target, handler)) = proxy_pair(i, &cur) {
        if matches!(handler, Value::Null) {
            return Err(i.make_error("TypeError", "Cannot perform IsArray on a revoked Proxy"));
        }
        cur = target;
    }
    #[cfg(feature = "embed")]
    if let Value::Obj(object) = &cur {
        if let Some(target) = i.host_proxy_array_target(object) {
            return json_is_array(i, &target);
        }
    }
    Ok(matches!(&cur, Value::Obj(o) if o.borrow().exotic.is_array()))
}

/// EnumerableOwnProperties for Object.values/entries: for each own string key (in order), do
/// [[GetOwnProperty]] then — if enumerable — [[Get]] the value, interleaved per key (matters for the
/// observable trap order on proxies). `entries` controls value vs `[key, value]` output.
fn enumerable_own_value_list(i: &mut Interp, o: &Value, entries: bool) -> Result<Value, Value> {
    let mut out = Vec::new();
    if let Some(keys) = window_proxy_enum_string_keys(i, o)? {
        for key in keys {
            let property = ab(i.to_property_key(&key))?;
            let value = ab(i.get_member(o, &property))?;
            out.push(if entries {
                i.make_array(vec![key, value])
            } else {
                value
            });
        }
        return Ok(i.make_array(out));
    }
    if let Some((t, h)) = proxy_pair(i, o) {
        for k in proxy_own_keys(i, &t, &h)? {
            if let Value::Str(ks) = &k {
                if proxy_key_enumerable(i, &t, &h, ks)? {
                    let v = ab(i.get_member(o, ks))?;
                    out.push(if entries {
                        i.make_array(vec![Value::Str(ks.clone()), v])
                    } else {
                        v
                    });
                }
            }
        }
    } else if let Some(info) = o.as_obj().and_then(|obj| ta_info(i, obj)) {
        // A TypedArray's enumerable own properties are its integer indices (plus any expandos).
        let n = i.ta_len(&info).unwrap_or(0);
        for idx in 0..n {
            let v = i.ta_read(&info, idx);
            out.push(if entries {
                i.make_array(vec![Value::from_string(idx.to_string()), v])
            } else {
                v
            });
        }
        let expandos: Vec<Rc<str>> = o
            .as_obj()
            .map(|obj| {
                obj.borrow()
                    .props
                    .ordered_keys()
                    .into_iter()
                    .filter(|k| {
                        !Interp::is_sym_key(k)
                            && k.parse::<usize>().is_err()
                            && !TA_META_KEYS.contains(&&**k)
                    })
                    .collect()
            })
            .unwrap_or_default();
        for k in expandos {
            let enumerable = o
                .as_obj()
                .and_then(|obj| obj.borrow().props.get(&k).map(|p| p.enumerable()));
            if enumerable == Some(true) {
                let v = ab(i.get_member(o, &k))?;
                out.push(if entries {
                    i.make_array(vec![Value::Str(crate::value::key_value(&k)), v])
                } else {
                    v
                });
            }
        }
    } else {
        // EnumerableOwnProperties: snapshot the key list, but re-read each property's descriptor
        // just before its Get — a getter may delete or hide keys not yet visited.
        let keys: Vec<Rc<str>> = o
            .as_obj()
            .map(|obj| {
                obj.borrow()
                    .props
                    .ordered_keys()
                    .into_iter()
                    .filter(|k| !Interp::is_sym_key(k))
                    .collect()
            })
            .unwrap_or_default();
        for k in keys {
            let live = o
                .as_obj()
                .and_then(|obj| obj.borrow().props.get(&k).map(|p| p.enumerable()));
            if live != Some(true) {
                continue;
            }
            let v = ab(i.get_member(o, &k))?;
            out.push(if entries {
                i.make_array(vec![Value::Str(crate::value::key_value(&k)), v])
            } else {
                v
            });
        }
    }
    Ok(i.make_array(out))
}

fn global_fn(it: &Interp, name: &str, len: usize, f: NativeFn) {
    let func = it.make_native(name, len, f);
    set_builtin(&it.global, name, Value::Obj(func));
}

// ---------------------------------------------------------------------------------------------
// Function.prototype
// ---------------------------------------------------------------------------------------------

/// OrdinarySet(target, key, value, receiver): walks target's prototype chain to find the controlling
/// descriptor, then applies the result on `receiver` (which may differ from `target`). Returns the
/// success boolean. Proxies on the chain fall back to the receiver-less [[Set]].
fn reflect_ordinary_set(
    i: &mut Interp,
    target: &Value,
    key: &str,
    value: Value,
    receiver: &Value,
) -> Result<bool, Value> {
    #[cfg(feature = "embed")]
    if matches!(target, Value::Obj(o) if i.is_window_proxy(o)) {
        return ab(i.set_member_recv(target, key, value, receiver.clone()));
    }
    // Integer-indexed exotic [[Set]]: a canonical numeric index on a TypedArray is handled by
    // TypedArraySetElement (which coerces the value unconditionally, writing only when the index is
    // in range) and never falls back to creating an ordinary shadowing property.
    // A module namespace exotic object's [[Set]] always returns false.
    if let Value::Obj(o) = target {
        if i.is_namespace(Gc::as_ptr(o) as usize) {
            return Ok(false);
        }
    }
    let mut current = target.clone();
    loop {
        i.materialize_val(&current);
        if proxy_pair(i, &current).is_some()
            || current.as_obj().is_some_and(|object| i.is_host_exotic(object))
        {
            // A proxy's [[Set]] returns its own success boolean (via the trap or a forwarded [[Set]]).
            return ab(i.set_member_recv(&current, key, value, receiver.clone()));
        }
        // Integer-indexed exotic [[Set]] — applies to the target or any TypedArray reached along
        // the prototype chain. With the TypedArray itself as receiver, TypedArraySetElement
        // coerces unconditionally and writes only in-range; with a foreign receiver, a valid
        // index acts as a writable data property (created on the receiver) and a canonical
        // non-index is an inert success.
        if let Some(info) = map_ptr(&current).and_then(|p| i.typed_arrays.get(&p).copied()) {
            if i.canonical_numeric_index(key).is_some() {
                let same = matches!((&current, receiver), (Value::Obj(a), Value::Obj(b)) if Gc::ptr_eq(a, b));
                if same {
                    if info.kind.is_bigint() {
                        let n = ab(i.to_bigint(&value))?;
                        if let TaIndex::Element(idx) = i.ta_index_kind(&info, key) {
                            i.ta_write_bigint(&info, idx, n.to_i128_wrapping());
                        }
                    } else {
                        let n = ab(i.to_number(&value))?;
                        if let TaIndex::Element(idx) = i.ta_index_kind(&info, key) {
                            i.ta_write(&info, idx, n);
                        }
                    }
                    return Ok(true);
                }
                match i.ta_index_kind(&info, key) {
                    TaIndex::Exotic => return Ok(true),
                    TaIndex::Element(_) => {
                        return reflect_define_on_receiver(i, receiver, key, value);
                    }
                    TaIndex::Ordinary => {}
                }
            }
        }
        let obj = match &current {
            Value::Obj(o) => o.clone(),
            _ => return Ok(false),
        };
        let own = obj.borrow().props.get(key).map(|p| p.clone());
        match own {
            Some(p) if p.accessor() => {
                return match p.setter().cloned() {
                    Some(setter) if setter.is_callable() => {
                        ab(i.call(setter, receiver.clone(), &[value]))?;
                        Ok(true)
                    }
                    _ => Ok(false),
                };
            }
            Some(p) => {
                if !p.writable() {
                    return Ok(false);
                }
                return reflect_define_on_receiver(i, receiver, key, value);
            }
            None => {
                let proto = obj.borrow().proto.clone();
                match proto {
                    Some(pp) => current = Value::Obj(pp),
                    None => return reflect_define_on_receiver(i, receiver, key, value),
                }
            }
        }
    }
}

/// Apply a writable data assignment to `receiver`: update an existing writable data property, or
/// CreateDataProperty when absent (respecting extensibility); accessor/non-writable existing → false.
pub(crate) fn reflect_define_on_receiver(
    i: &mut Interp,
    receiver: &Value,
    key: &str,
    value: Value,
) -> Result<bool, Value> {
    #[cfg(feature = "embed")]
    if matches!(receiver, Value::Obj(o) if i.is_window_proxy(o)) {
        let existing = window_proxy_get_own_property(i, receiver, key)?
            .expect("WindowProxy receiver was recognized");
        let desc = i.new_object();
        if let Value::Obj(existing) = &existing {
            let (is_accessor, writable) = {
                let properties = existing.borrow();
                (
                    properties.props.contains("get") || properties.props.contains("set"),
                    matches!(
                        properties
                            .props
                            .get("writable")
                            .map(|property| property.value()),
                        Some(Value::Bool(true))
                    ),
                )
            };
            if is_accessor || !writable {
                return Ok(false);
            }
            set_data(&desc, "value", value);
        } else {
            set_data(&desc, "value", value);
            set_data(&desc, "writable", Value::Bool(true));
            set_data(&desc, "enumerable", Value::Bool(true));
            set_data(&desc, "configurable", Value::Bool(true));
        }
        let object = receiver.as_obj().expect("WindowProxy object");
        return ab(define_own_property(i, object, key, &Value::Obj(desc)));
    }
    if proxy_pair(i, receiver).is_some() {
        let (target, handler) = proxy_pair(i, receiver).unwrap();
        // OrdinarySetWithOwnDescriptor: the receiver's [[GetOwnProperty]] runs first (its trap is
        // observable); an existing accessor or non-writable property rejects, an existing data
        // property is redefined with just {value}, and an absent one gets CreateDataProperty.
        let existing = proxy_gopd_value(i, &target, &handler, key)?;
        let desc = i.new_object();
        if let Value::Obj(d) = &existing {
            let (is_accessor, writable) = {
                let db = d.borrow();
                (
                    db.props.contains("get") || db.props.contains("set"),
                    matches!(
                        db.props.get("writable").map(|p| p.value()),
                        Some(Value::Bool(true))
                    ),
                )
            };
            if is_accessor || !writable {
                return Ok(false);
            }
            set_data(&desc, "value", value);
        } else {
            set_data(&desc, "value", value);
            set_data(&desc, "writable", Value::Bool(true));
            set_data(&desc, "enumerable", Value::Bool(true));
            set_data(&desc, "configurable", Value::Bool(true));
        }
        return ab(proxy_define_property(
            i,
            &target,
            &handler,
            key,
            &Value::Obj(desc),
        ));
    }
    let ro = match receiver {
        Value::Obj(o) => o.clone(),
        _ => return Ok(false),
    };
    i.materialize(&ro);
    // A TypedArray receiver's integer index is written through its exotic [[DefineOwnProperty]]
    // (CreateDataProperty semantics), not stored as an ordinary property.
    if let Some(info) = ta_info(i, &ro) {
        if i.canonical_numeric_index(key).is_some() {
            return match i.ta_index_kind(&info, key) {
                TaIndex::Element(idx) => {
                    ab(i.ta_store(&info, idx, &value))?;
                    Ok(true)
                }
                _ => Ok(false),
            };
        }
    }
    // An Array receiver's `length` (and index writes) go through the exotic [[Set]] semantics
    // (double coercion, RangeError, truncation) rather than a raw property write.
    if matches!(ro.borrow().exotic, Exotic::Array) {
        let saved = i.flags.strict;
        i.flags.strict = false;
        let r = i.set_member_recv(&Value::Obj(ro.clone()), key, value, Value::Obj(ro.clone()));
        i.flags.strict = saved;
        return ab(r);
    }
    let existing = ro.borrow().props.get(key).map(|p| p.clone());
    match existing {
        Some(ep) if ep.accessor() || !ep.writable() => Ok(false),
        Some(_) => {
            ro.borrow_mut().props.set_existing_value(key, value);
            Ok(true)
        }
        None => {
            if !ro.borrow().extensible {
                return Ok(false);
            }
            ro.borrow_mut()
                .props
                .insert(key, Property::data(value, true, true, true));
            Ok(true)
        }
    }
}

/// OrdinaryGet(target, key, receiver): walk target's chain; a data property returns its value, an
/// accessor invokes its getter with `receiver` as `this`. Proxies on the chain fall back to the
/// receiver-less [[Get]].
pub(crate) fn reflect_ordinary_get(
    i: &mut Interp,
    target: &Value,
    key: &str,
    receiver: &Value,
) -> Result<Value, Value> {
    #[cfg(feature = "embed")]
    if matches!(target, Value::Obj(o) if i.is_window_proxy(o)) {
        return ab(i.get_member_recv(target, key, receiver.clone()));
    }
    let mut current = target.clone();
    loop {
        if proxy_pair(i, &current).is_some()
            || current.as_obj().is_some_and(|object| i.is_host_exotic(object))
        {
            // A proxy's [[Get]](P, Receiver) threads the explicit receiver.
            return ab(i.get_member_recv(&current, key, receiver.clone()));
        }
        let obj = match &current {
            Value::Obj(o) => o.clone(),
            _ => return Ok(Value::Undefined),
        };
        // A deferred namespace on the chain triggers its module's evaluation before the read.
        ab(i.defer_trigger(&obj, Some(key)))?;
        // A module namespace's [[Get]] reads the export's live value (throwing for a TDZ binding).
        let ptr = Gc::as_ptr(&obj) as usize;
        if i.is_namespace(ptr) {
            if let Some(res) = i.namespace_own_property(ptr, key) {
                return Ok(ab(res)?.into_value());
            }
        }
        // A TypedArray's integer-indexed elements are own properties; a canonical-numeric
        // non-index short-circuits to undefined without consulting the prototype chain.
        if let Some(info) = i.typed_arrays.get(&ptr).copied() {
            match i.ta_index_kind(&info, key) {
                TaIndex::Element(idx) => return Ok(i.ta_read(&info, idx)),
                TaIndex::Exotic => return Ok(Value::Undefined),
                TaIndex::Ordinary => {}
            }
        }
        if let Some(v) = crate::split_view::own_elem(&obj, key) {
            return Ok(v);
        }
        i.materialize_fn(&obj);
        let own = obj.borrow().props.get(key).map(|p| p.clone());
        match own {
            Some(p) if p.accessor() => {
                return match p.getter().cloned() {
                    Some(g) if g.is_callable() => ab(i.call(g, receiver.clone(), &[])),
                    _ => Ok(Value::Undefined),
                };
            }
            Some(p) => return Ok(p.into_value()),
            None => {
                let proto = obj.borrow().proto.clone();
                match proto {
                    Some(pp) => current = Value::Obj(pp),
                    None => return Ok(Value::Undefined),
                }
            }
        }
    }
}

/// DeletePropertyOrThrow(O, P): [[Delete]] and throw a TypeError if it returns false. An absent
/// property deletes successfully (returns true), matching the spec used by Array mutators.
fn delete_or_throw(i: &mut Interp, holder: &Value, key: &str) -> Result<(), Value> {
    if let Some((target, handler)) = proxy_pair(i, holder) {
        let ok = ab(i.proxy_delete(target, handler, key))?;
        if !ok {
            return Err(i.make_error("TypeError", format!("Cannot delete property '{key}'")));
        }
        return Ok(());
    }
    if is_host_exotic_value(i, holder) {
        let key_value = i
            .sym_from_key(key)
            .unwrap_or_else(|| Value::from_string(key.to_owned()));
        let deleted = reflect::reflect_delete(i, Value::Undefined, &[holder.clone(), key_value])?;
        if !i.to_boolean(&deleted) {
            return Err(i.make_error("TypeError", format!("Cannot delete property '{key}'")));
        }
        return Ok(());
    }
    if let Value::Obj(o) = holder {
        i.materialize(o);
        let present = o.borrow().props.contains(key);
        if !present {
            return Ok(());
        }
        let configurable = o
            .borrow()
            .props
            .get(key)
            .map(|p| p.configurable())
            .unwrap_or(true);
        if !configurable {
            return Err(i.make_error("TypeError", format!("Cannot delete property '{key}'")));
        }
        o.borrow_mut().props.remove(key);
    }
    Ok(())
}

fn set_internal_obj(target: &Value, key: &str, v: Value) {
    if let Value::Obj(o) = target {
        o.borrow_mut()
            .props
            .insert(key, Property::data(v, true, false, false));
    }
}

fn make_aggregate_error(i: &mut Interp, errors: Value) -> Result<Value, Value> {
    let ctor = ab(i.get_member(&Value::Obj(i.global.clone()), "AggregateError"))?;
    ab(i.construct(ctor, &[errors]))
}

/// `Promise.resolve(x)` as a value helper (returns existing promises unchanged).
fn promise_resolve_value(i: &mut Interp, v: Value) -> Value {
    if let Value::Obj(o) = &v {
        if crate::eval::promise_fast::is_promise_obj(o) {
            return v;
        }
    }
    let p = i.new_promise();
    i.resolve_promise(&p, v);
    p
}

/// Sentinel call slot for a function-targeted proxy, so `is_callable()` is true; the actual
/// dispatch happens in `call_inner`/`construct_inner` via the proxies table (this never runs).
fn proxy_uncallable(i: &mut Interp, _t: Value, _a: &[Value]) -> Result<Value, Value> {
    Err(i.make_error("TypeError", "proxy call dispatch error"))
}

/// OrdinaryCreateFromConstructor: a new object whose [[Prototype]] is `new.target.prototype` when
/// that's an object (subclassing / Reflect.construct), else the named intrinsic prototype. Safe to
/// call from any native constructor: outside a `new`, `new_target` is Undefined so the default wins.
/// CanBeHeldWeakly: an object, or a non-registered (collectable) symbol.
pub(crate) fn can_be_held_weakly(i: &Interp, v: &Value) -> bool {
    match v {
        Value::Obj(_) => true,
        Value::Sym(s) => {
            let _ = i;
            !crate::interpreter::sym_for_contains(s)
        }
        _ => false,
    }
}

/// Decode (sec-decodeuri-decode): percent-escapes become bytes, validated as strict UTF-8 per
/// sequence (a bad hex digit, truncated escape, stray continuation byte, overlong form, encoded
/// surrogate, or > U+10FFFF is a URIError -> None). An escape whose decoded octet is an ASCII
/// character in `preserve` (decodeURI's reservedSet) keeps its original `%XX` text instead.
fn uri_decode(s: &str, preserve: &str) -> Option<String> {
    use lumen_common::codec::percent_escape_at as hex_at;
    let bytes = s.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            let c = s[i..].chars().next()?;
            out.push(c);
            i += c.len_utf8();
            continue;
        }
        let start = i;
        let b0 = hex_at(bytes, i)?;
        i += 3;
        if b0 < 0x80 {
            let c = b0 as char;
            if preserve.contains(c) {
                out.push_str(&s[start..i]);
            } else {
                out.push(c);
            }
            continue;
        }
        let cont = match b0 {
            0xC2..=0xDF => 1,
            0xE0..=0xEF => 2,
            0xF0..=0xF4 => 3,
            _ => return None,
        };
        let mut buf = [b0, 0, 0, 0];
        for k in 0..cont {
            let bc = hex_at(bytes, i)?;
            if bc & 0xC0 != 0x80 {
                return None;
            }
            buf[k + 1] = bc;
            i += 3;
        }
        let decoded = std::str::from_utf8(&buf[..cont + 1]).ok()?;
        for c in decoded.chars() {
            crate::jstr::push_char_utf16(&mut out, c);
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------------------------
// ArrayBuffer + TypedArrays. Backing bytes live in `Interp::array_buffers`; each view's state in
// `Interp::typed_arrays`. Integer-index get/set is wired in `get_member`/`set_member`; the named
// metadata (length/byteLength/byteOffset/buffer/BYTES_PER_ELEMENT) is stored as real own props.
// ---------------------------------------------------------------------------------------------

/// SetIntegrityLevel(obj, frozen?): PreventExtensions then make every own property non-configurable
/// (and, when freezing, non-writable for data properties), all through trap-aware operations.
fn set_integrity_level(i: &mut Interp, obj: &Value, freeze: bool) -> Result<bool, Value> {
    if !matches!(obj, Value::Obj(_)) {
        return Ok(true);
    }
    if !js_prevent_extensions(i, obj)? {
        return Ok(false);
    }
    // TypedArray elements can never be made non-configurable (or non-writable), so sealing or
    // freezing any view that currently has elements fails at the first DefinePropertyOrThrow.
    if let Value::Obj(o) = obj {
        if let Some(info) = ta_info(i, o) {
            if i.ta_len(&info).unwrap_or(0) > 0 {
                return Ok(false);
            }
        }
    }
    let proxy = proxy_pair(i, obj);
    let keys: Vec<String> = if let Some((t, h)) = &proxy {
        let mut ks = Vec::new();
        for k in proxy_own_keys(i, t, h)? {
            ks.push(ab(i.to_property_key(&k))?.into_string());
        }
        ks
    } else if let Some(host_keys) = window_proxy_own_property_keys(i, obj)? {
        let mut ks = Vec::new();
        for k in host_keys {
            ks.push(ab(i.to_property_key(&k))?.into_string());
        }
        ks
    } else {
        obj.as_obj()
            .unwrap()
            .borrow()
            .props
            .ordered_keys()
            .iter()
            .filter(|k| !Interp::is_private_key(k))
            .map(|k| k.to_string())
            .collect()
    };
    for key in keys {
        let is_accessor = if let Some((t, h)) = &proxy {
            let d = proxy_gopd_value(i, t, h, &key)?;
            matches!(&d, Value::Obj(o) if o.borrow().props.contains("get") || o.borrow().props.contains("set"))
        } else if let Some(d) = window_proxy_get_own_property(i, obj, &key)? {
            matches!(&d, Value::Obj(o) if o.borrow().props.contains("get") || o.borrow().props.contains("set"))
        } else {
            obj.as_obj()
                .unwrap()
                .borrow()
                .props
                .get(&key)
                .map(|p| p.accessor())
                .unwrap_or(false)
        };
        let desc = i.new_object();
        set_data(&desc, "configurable", Value::Bool(false));
        if freeze && !is_accessor {
            set_data(&desc, "writable", Value::Bool(false));
        }
        let ok = if let Some((t, h)) = &proxy {
            ab(proxy_define_property(i, t, h, &key, &Value::Obj(desc)))?
        } else {
            ab(define_own_property(
                i,
                obj.as_obj().unwrap(),
                &key,
                &Value::Obj(desc),
            ))?
        };
        if !ok {
            return Err(i.make_error("TypeError", "could not set the object's integrity level"));
        }
    }
    Ok(true)
}

pub(crate) fn new_from_ctor(i: &mut Interp, default_proto: &str) -> Result<Gc, Value> {
    let proto = match &i.new_target {
        nt @ Value::Obj(_) => match ab(i.get_member(&nt.clone(), "prototype"))? {
            Value::Obj(p) => Some(p),
            // The constructor's `prototype` isn't an object — use its realm's intrinsic
            // (GetFunctionRealm, which throws for a proxy revoked mid-construct — the
            // `prototype` getter may have revoked it).
            _ => ctor_realm_proto(i, &i.new_target.clone(), default_proto)?
                .or_else(|| i.extra_protos.get(default_proto).cloned()),
        },
        _ => i.extra_protos.get(default_proto).cloned(),
    };
    Ok(Object::new(proto))
}

/// Encode (sec-encodeuri-encode): per character; a lone (smuggled) surrogate is a URIError
/// (`None`).
fn uri_encode(s: &str, keep: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = s.chars().peekable();
    while let Some(mut c) = chars.next() {
        if crate::jstr::smuggled(c).is_some() {
            // A smuggled pair encodes a real smuggle-range character; a lone one is malformed.
            {
                let real = chars.peek().and_then(|&n| crate::jstr::paired_char(c, n))?;
                chars.next();
                c = real;
            }
        }
        if c.is_ascii()
            && (c.is_ascii_alphanumeric() || "-_.!~*'()".contains(c) || keep.contains(c))
        {
            out.push(c);
        } else {
            let mut buf = [0u8; 4];
            for b in c.encode_utf8(&mut buf).bytes() {
                lumen_common::codec::push_percent_escape(&mut out, b);
            }
        }
    }
    Some(out)
}

/// ObjectDefineProperties(O, Properties): ToObject(Properties), then for each *enumerable* own key
/// (string or symbol, proxy-aware) collect its descriptor object, then DefinePropertyOrThrow each on
/// O (which may itself be a proxy).
fn object_define_properties(
    i: &mut Interp,
    o: &Value,
    props_arg: Value,
    who: &str,
) -> Result<(), Value> {
    let props = Value::Obj(to_object_arg(i, props_arg, who)?);
    let host_keys = window_proxy_enum_keys(i, &props)?;
    let is_host = host_keys.is_some();
    let keys: Vec<String> = if let Some(keys) = host_keys {
        keys
    } else if let Some((t, h)) = proxy_pair(i, &props) {
        let mut ks = Vec::new();
        for k in proxy_own_keys(i, &t, &h)? {
            ks.push(ab(i.to_property_key(&k))?.into_string());
        }
        ks
    } else {
        props
            .as_obj()
            .unwrap()
            .borrow()
            .props
            .ordered_keys()
            .iter()
            .filter(|k| !Interp::is_private_key(k))
            .map(|k| k.to_string())
            .collect()
    };
    // Collect descriptor objects for enumerable own keys first (so all Gets precede any Defines).
    let mut descs: Vec<(String, Value)> = Vec::new();
    for key in keys {
        let enumerable = if is_host {
            true
        } else if let Some((t, h)) = proxy_pair(i, &props) {
            let d = proxy_gopd_value(i, &t, &h, &key)?;
            match &d {
                Value::Obj(_) => {
                    let e = ab(i.get_member(&d, "enumerable"))?;
                    i.to_boolean(&e)
                }
                _ => false,
            }
        } else {
            props
                .as_obj()
                .unwrap()
                .borrow()
                .props
                .get(&key)
                .map(|p| p.enumerable())
                .unwrap_or(false)
        };
        if enumerable {
            let desc_obj = ab(i.get_member(&props, &key))?;
            descs.push((key, desc_obj));
        }
    }
    for (key, desc_obj) in descs {
        let ok = if let Some((t, h)) = proxy_pair(i, o) {
            ab(proxy_define_property(i, &t, &h, &key, &desc_obj))?
        } else {
            ab(define_own_property(i, o.as_obj().unwrap(), &key, &desc_obj))?
        };
        if !ok {
            return Err(i.make_error("TypeError", "cannot define property"));
        }
    }
    Ok(())
}

/// CreateListFromArrayLike: the object must be array-like (TypeError otherwise); reads `length`
/// (ToLength) then the indexed elements in order. Used by Reflect.apply/construct.
fn create_list_from_array_like(i: &mut Interp, v: &Value) -> Result<Vec<Value>, Value> {
    let o = match v {
        Value::Obj(o) => o.clone(),
        _ => {
            return Err(i.make_error(
                "TypeError",
                "CreateListFromArrayLike called on a non-object",
            ));
        }
    };
    let len = ab(i.to_length(&o))?;
    let mut out = Vec::with_capacity(len.min(1024));
    for k in 0..len {
        ab(i.poll_native(k))?;
        ab(i.check_grow(&out))?;
        out.push(ab(i.get_member(v, &k.to_string()))?);
    }
    Ok(out)
}

/// GetFunctionRealm-style lookup: when `new.target`'s `prototype` isn't an object, the instance's
/// [[Prototype]] is `new.target`'s realm's intrinsic. The realm is identified by which registered
/// realm's `Function.prototype` lies on `new.target`'s own prototype chain.
/// GetFunctionRealm-backed intrinsic lookup for OrdinaryCreateFromConstructor's fallback: a
/// revoked proxy on the newTarget chain is a TypeError (the spec's GetFunctionRealm throws).
fn ctor_realm_proto(i: &mut Interp, nt: &Value, default_proto: &str) -> Result<Option<Gc>, Value> {
    let Some(o) = nt.as_obj() else {
        return Ok(None);
    };
    let mut ntobj: Gc = o.clone();
    // GetFunctionRealm unwraps bound functions and (unrevoked) proxies to their targets.
    for _ in 0..64 {
        if let Some((target, handler)) = i.proxies.get(&(Gc::as_ptr(&ntobj) as usize)) {
            if matches!(handler, Value::Null) {
                return Err(i.make_error("TypeError", "cannot get the realm of a revoked proxy"));
            }
            match target {
                Value::Obj(t) => {
                    ntobj = t.clone();
                    continue;
                }
                _ => return Ok(None),
            }
        }
        let bound = match &ntobj.borrow().call {
            Callable::Bound(bound) => Some(bound.target.clone()),
            _ => None,
        };
        match bound {
            Some(t) => ntobj = t,
            None => break,
        }
    }
    let Some(g) = i.callee_realm_global(&ntobj) else {
        return Ok(None);
    };
    let Some(rs) = i.realms.get(&g) else {
        return Ok(None);
    };
    // Core intrinsics live in named fields; errors in error_protos; the rest in extra_protos.
    Ok(match default_proto {
        "Object" => Some(rs.object_proto.clone()),
        "Array" => Some(rs.array_proto.clone()),
        "Function" => Some(rs.function_proto.clone()),
        "String" => Some(rs.string_proto.clone()),
        "Number" => Some(rs.number_proto.clone()),
        "Boolean" => Some(rs.boolean_proto.clone()),
        "Symbol" => Some(rs.symbol_proto.clone()),
        other => rs
            .error_protos
            .get(other)
            .cloned()
            .or_else(|| rs.extra_protos.get(other).cloned()),
    })
}

/// AdvanceStringIndex over UNIT offsets: one code unit, or a whole surrogate pair in unicode mode.
fn advance_string_index(index: usize, s: &str, unicode: bool) -> usize {
    if !unicode {
        return index + 1;
    }
    let (b, mid) = crate::str_index::locate_scan(s, index);
    if mid || b >= s.len() {
        return index + 1;
    }
    let mut it = crate::jstr::UnitIter::new(&s[b..]);
    match (it.next(), it.next()) {
        (Some(hi), Some(lo))
            if (0xD800..0xDC00).contains(&(hi as u32))
                && (0xDC00..0xE000).contains(&(lo as u32)) =>
        {
            index + 2
        }
        _ => index + 1,
    }
}

/// RegExpExec(R, S): call `R.exec` if it is callable (validating the result is an Object or null),
/// otherwise fall back to the built-in `RegExp.prototype.exec` (which requires a real RegExp).
fn regexp_exec_abstract(i: &mut Interp, r: &Value, s: crate::lstr::LStr) -> Result<Value, Value> {
    let exec = ab(i.get_member(r, "exec"))?;
    if exec.is_callable() {
        let res = ab(i.call(exec, r.clone(), &[Value::Str(s)]))?;
        if !matches!(res, Value::Obj(_) | Value::Null) {
            return Err(i.make_error(
                "TypeError",
                "RegExp exec method returned something other than an Object or null",
            ));
        }
        return Ok(res);
    }
    if map_ptr(r).map(|p| i.regexps.contains_key(&p)) != Some(true) {
        return Err(i.make_error("TypeError", "exec called on a non-RegExp object"));
    }
    regexp_exec(i, r.clone(), &[Value::Str(s)])
}

/// Coerce `v` to a RegExp object (returning it unchanged if already one).
/// All non-overlapping matches of `re` in `text`, each as capture spans (element indices).
fn regex_find_all(
    re: &crate::regex::Regex,
    text: &crate::regex::ReText,
) -> Result<Vec<Vec<Option<(usize, usize)>>>, crate::regex::BacktrackLimit> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos <= text.len() {
        match re.exec_text_shared(text, pos)? {
            None => break,
            Some(caps) => {
                let (a, b) = caps[0].unwrap();
                pos = if b > a { b } else { b + 1 };
                out.push(caps.as_ref().to_vec());
                if out.len() > MAX_ARRAY_OP_LEN {
                    break;
                }
            }
        }
    }
    Ok(out)
}

/// ToLength of a value (clamped to a non-negative integer).
fn to_length_val(i: &mut Interp, v: &Value) -> Result<usize, Value> {
    let n = ab(i.to_number(v))?;
    Ok(if n.is_nan() || n < 0.0 {
        0usize
    } else {
        n.min(9_007_199_254_740_991.0) as usize
    })
}

/// `RegExp.prototype.exec`: returns the match array (with `index`/`input`) or `null`, advancing
/// `lastIndex` for global/sticky regexes.
pub(crate) fn regexp_exec(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ptr = map_ptr(&this).ok_or_else(|| i.make_error("TypeError", "exec on non-RegExp"))?;
    if !i.regexps.contains_key(&ptr) {
        return Err(i.make_error("TypeError", "exec on non-RegExp"));
    }
    let input = match args.first() {
        Some(Value::Str(s)) => s.clone(),
        v => ab(i.to_string(v.unwrap_or(&Value::Undefined)))?,
    };
    // lastIndex is read (and length-coerced) unconditionally; it only *steers* the match when
    // the regexp is global or sticky. Its valueOf can recompile the regexp (`compile()`), so the
    // matcher slot is only sampled afterwards. Reading an own non-accessor `lastIndex` (its
    // invariable shape — it is non-configurable) skips the [[Get]] machinery.
    let li = {
        let own = match &this {
            Value::Obj(o) => {
                let b = o.borrow();
                b.props
                    .get("lastIndex")
                    .filter(|p| !p.accessor())
                    .map(|p| p.value())
            }
            _ => None,
        };
        match own {
            Some(v) => v,
            None => ab(i.get_member(&this, "lastIndex"))?,
        }
    };
    let read_units = match li {
        Value::Num(n) if n >= 0.0 && n <= u32::MAX as f64 => n as usize,
        li => to_length_val(i, &li)?,
    };
    let re = i
        .regexps
        .get(&ptr)
        .cloned()
        .ok_or_else(|| i.make_error("TypeError", "exec on non-RegExp"))?;
    // Elements are code units (non-unicode) or code points (u/v); JS-visible indices are units.
    let text = i.re_text(re.unicode, &input);
    let use_last = re.global || re.sticky;
    let last_units = if use_last { read_units } else { 0 };
    if last_units > text.unit_index(text.len()) {
        if use_last {
            set_throw(i, &this, "lastIndex", Value::Num(0.0))?;
        }
        return Ok(Value::Null);
    }
    let last = text.elem_at_unit(last_units);
    let found = re
        .exec_text_discard_shared(&text, last)
        .map_err(|e| regexp::backtrack_error(i, e))?;
    match found {
        None => {
            if use_last {
                set_throw(i, &this, "lastIndex", Value::Num(0.0))?;
            }
            Ok(Value::Null)
        }
        Some(caps) => {
            let (start, end) = caps[0].unwrap();
            if use_last {
                set_throw(
                    i,
                    &this,
                    "lastIndex",
                    Value::Num(text.unit_index(end) as f64),
                )?;
            }
            update_regexp_legacy_statics(i, &re, &caps, &text, &input);
            // `groups`: a null-prototype object of named captures, or undefined if there are none.
            let groups = if re.names.is_empty() {
                Value::Undefined
            } else {
                let g = i.new_object();
                g.borrow_mut().proto = None;
                // One property per name, in first-occurrence order; for duplicate names the value
                // comes from whichever same-named group actually matched (else undefined).
                let mut seen: Vec<&str> = Vec::new();
                for (name, _) in &re.names {
                    if seen.contains(&name.as_str()) {
                        continue;
                    }
                    seen.push(name.as_str());
                    let v = re
                        .names
                        .iter()
                        .filter(|(n, _)| n == name)
                        .find_map(|(_, idx)| caps.get(*idx).copied().flatten())
                        .map(|(a, b)| Value::Str(text.slice_str(a, b)))
                        .unwrap_or(Value::Undefined);
                    set_data(&g, name, v);
                }
                Value::Obj(g)
            };
            // `indices` (the `d` flag): [start, end] pairs per capture (undefined if unmatched),
            // plus a null-prototype `groups` of the same for named captures.
            let indices = if re.flags.contains('d') {
                let pair = |i: &mut Interp, span: Option<(usize, usize)>| match span {
                    Some((a, b)) => i.make_array(vec![
                        Value::Num(text.unit_index(a) as f64),
                        Value::Num(text.unit_index(b) as f64),
                    ]),
                    None => Value::Undefined,
                };
                let mut idx_items = Vec::with_capacity(re.ngroups + 1);
                for g in 0..=re.ngroups {
                    let span = caps.get(g).copied().flatten();
                    idx_items.push(pair(i, span));
                }
                let arr = i.make_array(idx_items);
                let igroups = if re.names.is_empty() {
                    Value::Undefined
                } else {
                    let g = i.new_object();
                    g.borrow_mut().proto = None;
                    let mut seen: Vec<String> = Vec::new();
                    for (name, _) in &re.names {
                        if seen.iter().any(|s| s == name) {
                            continue;
                        }
                        seen.push(name.clone());
                        let span = re
                            .names
                            .iter()
                            .filter(|(n, _)| n == name)
                            .find_map(|(_, idx)| caps.get(*idx).copied().flatten());
                        let v = pair(i, span);
                        set_data(&g, name, v);
                    }
                    Value::Obj(g)
                };
                if let Value::Obj(o) = &arr {
                    set_data(o, "groups", igroups);
                }
                Some(arr)
            } else {
                None
            };
            // The match array is built in its final {length, index, input, groups} shape.
            let items = (0..re.ngroups + 1).map(|g| match caps[g] {
                Some((a, b)) => Value::Str(text.slice_str(a, b)),
                None => Value::Undefined,
            });
            let index = Value::Num(text.unit_index(start) as f64);
            let result = i.make_exec_result(items, index, Value::Str(input), groups);
            if let (Value::Obj(o), Some(ind)) = (&result, indices) {
                set_data(o, "indices", ind);
            }
            Ok(result)
        }
    }
}

/// Allocation-free `RegExp.prototype.exec` for a call whose result is immediately discarded.
/// Returns `None` unless every potentially observable coercion/property operation is proven to be
/// the ordinary built-in shape, in which case all matcher side effects (lastIndex and the legacy
/// RegExp statics) are preserved.
pub(crate) fn regexp_exec_discard_fast(
    i: &mut Interp,
    this: &Value,
    input: &crate::lstr::LStr,
) -> Option<Result<bool, Value>> {
    let Value::Obj(obj) = this else {
        return None;
    };
    let ptr = Gc::as_ptr(obj) as usize;
    let re = i.regexps.get(&ptr)?.clone();
    {
        let b = obj.borrow();
        if !matches!(b.exotic, Exotic::None) {
            return None;
        }
        regexp::plain_last_index(&b)?;
    }
    Some(regexp_exec_discard_direct(i, obj, &re, input))
}

/// Committed half of [`regexp_exec_discard_fast`] for a caller that has already proven the
/// direct ordinary RegExp object and pinned its matcher. No JavaScript runs during this routine,
/// so a structural loop helper can validate those guards once and reuse them for every subject.
pub(crate) fn regexp_exec_discard_direct(
    i: &mut Interp,
    obj: &Gc,
    re: &Rc<crate::regex::Regex>,
    input: &crate::lstr::LStr,
) -> Result<bool, Value> {
    let use_last = re.global || re.sticky;
    let read_units = if use_last {
        let b = obj.borrow();
        match b
            .props
            .get("lastIndex")
            .expect("direct regexp lastIndex")
            .value()
        {
            Value::Num(n) => n as usize,
            _ => unreachable!("direct regexp lastIndex guard"),
        }
    } else {
        0
    };
    let text = i.re_text(re.unicode, input);
    let last_units = if use_last { read_units } else { 0 };
    let set_last = |n: usize| {
        let mut b = obj.borrow_mut();
        let p = b.props.get_mut("lastIndex").expect("guarded lastIndex");
        p.set_value(Value::Num(n as f64));
    };
    if last_units > text.unit_index(text.len()) {
        if use_last {
            set_last(0);
        }
        return Ok(false);
    }
    let last = text.elem_at_unit(last_units);
    let found = re
        .find_text_shared(&text, last)
        .map_err(|e| regexp::backtrack_error(i, e))?;
    match found {
        None => {
            if use_last {
                set_last(0);
            }
            Ok(false)
        }
        Some(whole @ (_, end)) => {
            if use_last {
                set_last(text.unit_index(end));
            }
            update_regexp_legacy_statics_lazy(i, re, whole, last, &text, input);
            Ok(true)
        }
    }
}

/// Refresh the %RegExp% constructor's legacy static state after a successful RegExpBuiltinExec.
/// Record a successful match for the legacy `RegExp.$1`-style statics — deferred: the 14 strings
/// (including full left/right-context copies of the subject) only materialize when one of the
/// accessors actually reads them (`flush_regexp_legacy`). A pending match for a *different*
/// realm's constructor flushes first so its statics aren't lost.
fn update_regexp_legacy_statics(
    i: &mut Interp,
    re: &crate::regex::Regex,
    caps: &[Option<(usize, usize)>],
    text: &Rc<crate::regex::ReText>,
    input: &crate::lstr::LStr,
) {
    let same_realm = i.regexp_last.as_ref().is_some_and(|prev| i.is_regexp_ctor(&prev.ctor));
    if let Some(previous) = i.regexp_last.as_mut().filter(|_| same_realm) {
        previous.input = input.clone();
        previous.text = text.clone();
        previous.caps.clear();
        previous.caps.extend_from_slice(caps);
        previous.ngroups = re.ngroups;
        previous.lazy_captures = None;
        return;
    }
    let Some(ctor) = i.extra_protos.get("%RegExpCtor%").cloned() else {
        return;
    };
    flush_regexp_legacy(i);
    i.regexp_last = Some(crate::interpreter::RegexpLastMatch {
        ctor,
        input: input.clone(),
        text: text.clone(),
        caps: caps.to_vec(),
        ngroups: re.ngroups,
        lazy_captures: None,
    });
}

fn update_regexp_legacy_statics_lazy(
    i: &mut Interp,
    re: &Rc<crate::regex::Regex>,
    whole: (usize, usize),
    search_start: usize,
    text: &Rc<crate::regex::ReText>,
    input: &crate::lstr::LStr,
) {
    let same_realm = i.regexp_last.as_ref().is_some_and(|prev| i.is_regexp_ctor(&prev.ctor));
    if let Some(previous) = i.regexp_last.as_mut().filter(|_| same_realm) {
        previous.input = input.clone();
        previous.text = text.clone();
        previous.caps.clear();
        previous.caps.push(Some(whole));
        previous.ngroups = re.ngroups;
        previous.lazy_captures = Some((re.clone(), search_start));
        return;
    }
    let Some(ctor) = i.extra_protos.get("%RegExpCtor%").cloned() else {
        return;
    };
    flush_regexp_legacy(i);
    i.regexp_last = Some(crate::interpreter::RegexpLastMatch {
        ctor,
        input: input.clone(),
        text: text.clone(),
        caps: vec![Some(whole)],
        ngroups: re.ngroups,
        lazy_captures: Some((re.clone(), search_start)),
    });
}

/// Materialize the pending legacy-statics match (if any) into its constructor's hidden props.
/// Called by the `RegExp.$1`/`lastMatch`/… accessors before they read.
pub(crate) fn flush_regexp_legacy(i: &mut Interp) {
    let Some(mut m) = i.regexp_last.take() else {
        return;
    };
    if let Some((re, start)) = m.lazy_captures.take() {
        // Same program and subject as the successful search, so it cannot exceed the budget.
        if let Ok(Some(captures)) = re.exec_text_shared(&m.text, start) {
            m.caps.clear();
            m.caps.extend_from_slice(&captures);
        }
    }
    let (caps, text, ctor) = (&m.caps, &m.text, &m.ctor);
    let put = |k: &'static str, v: String| {
        ctor.borrow_mut()
            .props
            .insert(k, Property::data(Value::from_string(v), true, false, false));
    };
    let (start, end) = caps[0].unwrap();
    put("__legacy_input", m.input.to_string());
    put("__legacy_lastMatch", text.slice(start, end));
    put("__legacy_leftContext", text.slice(0, start));
    put("__legacy_rightContext", text.slice(end, text.len()));
    let cap_str = |k: usize| {
        caps.get(k)
            .copied()
            .flatten()
            .map(|(a, b)| text.slice(a, b))
            .unwrap_or_default()
    };
    put(
        "__legacy_lastParen",
        if m.ngroups >= 1 {
            cap_str(m.ngroups)
        } else {
            String::new()
        },
    );
    const DOLLARS: [&str; 9] = [
        "__legacy_$1",
        "__legacy_$2",
        "__legacy_$3",
        "__legacy_$4",
        "__legacy_$5",
        "__legacy_$6",
        "__legacy_$7",
        "__legacy_$8",
        "__legacy_$9",
    ];
    for (k, slot) in DOLLARS.iter().enumerate() {
        put(slot, cap_str(k + 1));
    }
}

/// ToIndex: a non-negative integer in [0, 2^53-1]; anything else is a RangeError.
fn to_index(i: &mut Interp, v: &Value) -> Result<usize, Value> {
    let n = ab(i.to_number(v))?;
    let n = if n.is_nan() { 0.0 } else { n.trunc() };
    if !(0.0..=9007199254740991.0).contains(&n) {
        return Err(i.make_error("RangeError", "index out of range"));
    }
    Ok(n as usize)
}

pub fn install(it: &mut Interp) {
    // Primitive globals.
    let g = it.global.clone();
    // The global value properties are { writable:false, enumerable:false, configurable:false }.
    for (name, val) in [
        ("undefined", Value::Undefined),
        ("NaN", Value::Num(f64::NAN)),
        ("Infinity", Value::Num(f64::INFINITY)),
    ] {
        g.borrow_mut()
            .props
            .insert(name, Property::data(val, false, false, false));
    }
    g.borrow_mut().props.insert(
        "globalThis",
        Property::data(Value::Obj(g.clone()), true, false, true),
    );

    function_proto::install_function_proto(it);
    install_object(it);
    // Symbol before Array/String so `Symbol.iterator` exists when they define `@@iterator`.
    primitives::install_symbol(it);
    // After Symbol so the intrinsics' @@toStringTag resolves.
    function_proto::install_generator_function_ctors(it);
    // Function.prototype[@@hasInstance] (default OrdinaryHasInstance) — installed after Symbol so the
    // well-known key exists; non-writable/non-configurable.
    if let Some(key) = well_known_key(it, "hasInstance") {
        let f = it.make_native("[Symbol.hasInstance]", 1, default_has_instance);
        it.function_proto
            .borrow_mut()
            .props
            .insert(key, Property::data(Value::Obj(f), false, false, false));
    }
    install_iterator(it);
    install_array(it);
    install_string(it);
    primitives::install_number(it);
    primitives::install_boolean(it);
    primitives::install_bigint(it);
    math::install_math(it);
    errors::install_errors(it);
    reflect::install_reflect(it);
    proxy::install_proxy(it);
    promise::install_promise(it);
    json::install_json(it);
    collections::install_collections(it);
    date::install_date(it);
    typedarray::install_typed_arrays(it);
    dataview::install_dataview(it);
    typedarray::install_shared_array_buffer(it);
    regexp::install_regexp(it);
    globals::install_globals(it);
    globals::install_console(it);
    host::install_host(it);
    atomics::install_atomics(it);
    weakrefs::install_weak_refs(it);
    disposable::install_disposable_stack(it);
    shadowrealm::install_shadow_realm(it);
    crate::temporal::install(it);
    #[cfg(feature = "intl")]
    crate::intl::install(it);
    crate::sync_callbacks::record_builtins(it);
}

/// Whether a value is a constructor: a callable with an own `prototype` (built-in ctors / user
/// non-arrow functions, which also set is_constructor) — matching the `new` constructability rule.
fn is_constructor_value(v: &Value) -> bool {
    matches!(v, Value::Obj(o) if {
        let b = o.borrow();
        match &b.call {
            Callable::None | Callable::SplitView(_) => false,
            // A user function's constructability is determined by its shape: arrows, methods,
            // generators and async functions are never constructors (a generator still has a
            // `prototype` property, so the fallback below would misclassify it).
            Callable::User(user) => {
                !user.func.is_arrow
                    && !user.func.is_method
                    && !user.func.is_generator
                    && !user.func.is_async
            }
            _ => b.is_constructor || b.props.contains("prototype"),
        }
    })
}

/// Install the `get [Symbol.species]` accessor (returns the receiver `this`) on a constructor.
fn install_species(it: &Interp, ctor: &Gc) {
    if let Some(key) = well_known_key(it, "species") {
        let getter = it.make_native("get [Symbol.species]", 0, nf_species_getter);
        ctor.borrow_mut().props.insert(
            key,
            Property::accessor_prop(Some(Value::Obj(getter)), None, false, true),
        );
    }
}

fn nf_species_getter(_i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    Ok(this)
}

/// The internal property key for a well-known `Symbol.<name>`.
pub(crate) fn well_known_key(it: &Interp, name: &str) -> Option<Rc<str>> {
    // `install_symbol` mints these in this fixed order. Protocol dispatch is hot enough that a
    // name scan here (notably every `instanceof`) is visible in native profiles.
    let index = match name {
        "iterator" => 0,
        "asyncIterator" => 1,
        "hasInstance" => 2,
        "isConcatSpreadable" => 3,
        "match" => 4,
        "matchAll" => 5,
        "replace" => 6,
        "search" => 7,
        "species" => 8,
        "split" => 9,
        "toPrimitive" => 10,
        "toStringTag" => 11,
        "unscopables" => 12,
        "dispose" => 13,
        "asyncDispose" => 14,
        "metadata" => 15,
        _ => return None,
    };
    it.wk_syms.get(index).and_then(|(n, _, key)| {
        debug_assert_eq!(*n, name);
        (*n == name).then(|| key.clone())
    })
}

fn map_ptr(this: &Value) -> Option<usize> {
    this.as_obj().map(|o| Gc::as_ptr(o) as usize)
}

/// ArraySpeciesCreate(originalArray, length): build the result array for a method like map/filter,
/// honoring `this.constructor[@@species]`; for an ordinary array (or no species) it's a plain array.
fn make_sparse_array(i: &mut Interp, len: usize) -> Result<Value, Value> {
    // ArrayCreate: a length past 2^32-1 is a RangeError. (Compared as u64: usize is 32-bit on
    // wasm32, where the comparison would be vacuous.)
    if len as u64 > 4294967295 {
        return Err(i.make_error("RangeError", "invalid array length"));
    }
    let arr = i.make_array(Vec::new());
    if let Value::Obj(o) = &arr {
        o.borrow_mut().props.insert(
            "length",
            crate::value::Property::data(Value::Num(len as f64), true, false, false),
        );
    }
    Ok(arr)
}

/// ArraySpeciesCreate(originalArray, length), also reporting whether the default route (a fresh ordinary Array
/// from `make_sparse_array`) was taken.
fn array_species_create_ex(
    i: &mut Interp,
    original: &Value,
    len: usize,
) -> Result<(Value, bool), Value> {
    // IsArray pierces proxies (a proxy over an array is an array).
    if !json_is_array(i, original)? {
        return Ok((make_sparse_array(i, len)?, true));
    }
    let mut c = ab(i.get_member(original, "constructor"))?;
    // A constructor that is another realm's %Array% counts as the default (its @@species is
    // never read).
    if is_constructor_value(&c) {
        if let Value::Obj(co) = &c {
            let foreign_array = i.realms.values().any(|rs| {
                matches!(
                    rs.global.borrow().props.get("Array").map(|p| p.value()),
                    Some(Value::Obj(ac)) if Gc::ptr_eq(&ac, co)
                        && !Gc::ptr_eq(&rs.global, &i.global)
                )
            });
            if foreign_array {
                return Ok((make_sparse_array(i, len)?, true));
            }
        }
    }
    if matches!(&c, Value::Obj(_)) {
        if let Some(key) = well_known_key(i, "species") {
            c = ab(i.get_member(&c, &key))?;
        }
        if matches!(c, Value::Null) {
            c = Value::Undefined;
        }
    }
    if matches!(c, Value::Undefined) {
        return Ok((make_sparse_array(i, len)?, true));
    }
    let array_ctor = i.global.borrow().props.get("Array").map(|p| p.value());
    if let (Value::Obj(s), Some(Value::Obj(ac))) = (&c, &array_ctor) {
        if Gc::ptr_eq(s, ac) {
            return Ok((make_sparse_array(i, len)?, true));
        }
    }
    if !is_constructor_value(&c) {
        return Err(i.make_error("TypeError", "Array @@species is not a constructor"));
    }
    Ok((ab(i.construct(c, &[Value::Num(len as f64)]))?, false))
}

/// Own enumerable string keys in spec [[OwnPropertyKeys]] order (array-index ascending first).
fn ordered_enum_keys(o: &Gc) -> Vec<Rc<str>> {
    let b = o.borrow();
    b.props
        .ordered_keys()
        .into_iter()
        .filter(|k| {
            !Interp::is_sym_key(k) && b.props.get(k).map(|p| p.enumerable()).unwrap_or(false)
        })
        .collect()
}

/// The property key for `@@toStringTag` (`Symbol.toStringTag`), if Symbol is installed.
pub(crate) fn to_string_tag_key(i: &Interp) -> Option<String> {
    let sym = i.global.borrow().props.get("Symbol").map(|p| p.value())?;
    if let Value::Obj(o) = sym {
        if let Some(p) = o.borrow().props.get("toStringTag") {
            if let Value::Sym(d) = p.value() {
                return Some(Interp::sym_key(&d));
            }
        }
    }
    None
}

/// Install a non-enumerable, configurable `@@toStringTag` data property.
pub(crate) fn set_to_string_tag(i: &Interp, obj: &Gc, tag: &str) {
    if let Some(key) = to_string_tag_key(i) {
        obj.borrow_mut().props.insert(
            key,
            Property::data(Value::from_string(tag.to_string()), false, false, true),
        );
    }
}

/// The Object.prototype.toString builtin tag for `this` (the `[object <tag>]` body without an
/// overriding `@@toStringTag`).
fn builtin_tag(i: &Interp, this: &Value) -> &'static str {
    match this {
        Value::Num(_) => "Number",
        Value::Str(_) => "String",
        Value::Bool(_) => "Boolean",
        Value::Obj(o) => {
            let b = o.borrow();
            if b.exotic.is_array() {
                "Array"
            } else if matches!(b.exotic, Exotic::Arguments) {
                "Arguments"
            } else if b.call.is_fn() {
                "Function"
            } else if matches!(b.exotic, Exotic::Error) {
                "Error"
            } else if matches!(b.exotic, Exotic::BoolWrap) {
                "Boolean"
            } else if matches!(b.exotic, Exotic::NumWrap) {
                "Number"
            } else if matches!(b.exotic, Exotic::StrWrap) {
                "String"
            } else if matches!(b.exotic, Exotic::Date) {
                "Date"
            } else if i.regexps.contains_key(&(Gc::as_ptr(o) as usize)) {
                "RegExp"
            } else {
                "Object"
            }
        }
        _ => "Object",
    }
}

/// A bound handler `(target, this=Undefined, [bound...])` used to thread per-element state into a
/// `Promise.all` reaction without closures.
fn make_bound(i: &Interp, target: NativeFn, bound_args: Vec<Value>) -> Value {
    make_bound_len(i, target, bound_args, 1.0)
}

/// Like [`make_bound`] but with an explicit observable `length`. These internal closures are
/// anonymous built-in functions, so they carry own `name` (the empty string) and `length` data
/// properties (both non-writable, non-enumerable, configurable), which test262's verifyProperty checks.
pub(crate) fn make_bound_len(
    i: &Interp,
    target: NativeFn,
    bound_args: Vec<Value>,
    length: f64,
) -> Value {
    let t = i.make_native("", 1, target);
    let obj = Object::new(Some(i.function_proto.clone()));
    {
        let mut b = obj.borrow_mut();
        b.call = Callable::bound(t, Value::Undefined, bound_args);
        b.props.insert(
            "length",
            Property::data(Value::Num(length), false, false, true),
        );
        b.props
            .insert("name", Property::data(Value::str(""), false, false, true));
    }
    Value::Obj(obj)
}

/// The executor passed to `new C(executor)` inside NewPromiseCapability: capture the resolve/reject
/// functions (and reject a second invocation). `args = [cap, resolve, reject]`.
fn capability_executor(i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let cap = arg(args, 0);
    let already = !matches!(ab(i.get_member(&cap, "__resolve"))?, Value::Undefined)
        || !matches!(ab(i.get_member(&cap, "__reject"))?, Value::Undefined);
    if already {
        return Err(i.make_error("TypeError", "promise capability executor already invoked"));
    }
    set_internal_obj(&cap, "__resolve", arg(args, 1));
    set_internal_obj(&cap, "__reject", arg(args, 2));
    Ok(Value::Undefined)
}

/// `Promise.prototype.finally` helpers: the value/reason pass-through thunks and the then/catch
/// reactions that run `onFinally` then forward the original settlement.
fn pf_return(_i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    Ok(arg(a, 0))
}
fn pf_throw(_i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    Err(arg(a, 0))
}
fn pf_then_finally(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    // bound args [onFinally, C]; called with (value)
    let (on_finally, c, value) = (arg(a, 0), arg(a, 1), arg(a, 2));
    let result = ab(i.call(on_finally, Value::Undefined, &[]))?;
    let resolve = ab(i.get_member(&c, "resolve"))?;
    let p = ab(i.call(resolve, c.clone(), &[result]))?;
    let thunk = make_bound_len(i, pf_return, vec![value], 0.0);
    let then = ab(i.get_member(&p, "then"))?;
    ab(i.call(then, p, &[thunk]))
}
fn pf_catch_finally(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    let (on_finally, c, reason) = (arg(a, 0), arg(a, 1), arg(a, 2));
    let result = ab(i.call(on_finally, Value::Undefined, &[]))?;
    let resolve = ab(i.get_member(&c, "resolve"))?;
    let p = ab(i.call(resolve, c.clone(), &[result]))?;
    let thrower = make_bound_len(i, pf_throw, vec![reason], 0.0);
    let then = ab(i.get_member(&p, "then"))?;
    ab(i.call(then, p, &[thrower]))
}

/// SpeciesConstructor(O, defaultCtor): O.constructor[@@species], or the default.
fn species_constructor(i: &mut Interp, obj: &Value, default_ctor: &Value) -> Result<Value, Value> {
    let c = ab(i.get_member(obj, "constructor"))?;
    if matches!(c, Value::Undefined) {
        return Ok(default_ctor.clone());
    }
    if !matches!(c, Value::Obj(_)) {
        return Err(i.make_error("TypeError", "constructor is not an object"));
    }
    let species = match well_known_key(i, "species") {
        Some(k) => ab(i.get_member(&c, &k))?,
        None => Value::Undefined,
    };
    if matches!(species, Value::Undefined | Value::Null) {
        return Ok(default_ctor.clone());
    }
    if !is_constructor_value(&species) {
        return Err(i.make_error("TypeError", "@@species is not a constructor"));
    }
    Ok(species)
}

/// GetPromiseResolve(C): read `C.resolve` once, requiring it to be callable.
fn get_promise_resolve(i: &mut Interp, ctor: &Value) -> Result<Value, Value> {
    let r = ab(i.get_member(ctor, "resolve"))?;
    if !r.is_callable() {
        return Err(i.make_error(
            "TypeError",
            "Promise combinator: this.resolve is not callable",
        ));
    }
    Ok(r)
}

/// NewPromiseCapability(C): `new C(executor)`, capturing the resolve/reject functions the executor is
/// called with (and validating they're callable). Returns the result promise built by `C`.
fn new_promise_capability(i: &mut Interp, ctor: &Value) -> Result<Value, Value> {
    new_promise_capability_full(i, ctor).map(|(p, _, _)| p)
}

/// NewPromiseCapability returning `(promise, resolve, reject)`. The resolve/reject are the
/// constructor's own capability functions, so a combinator that resolves through them works with a
/// subclass / foreign Promise constructor (not just the native machinery).
/// The combinators' final `Call(capability.[[Resolve]])`: an abrupt completion rejects the
/// capability instead of being swallowed (IfAbruptRejectPromise).
fn capability_resolve_or_reject(i: &mut Interp, resolve_fn: Value, reject_fn: Value, v: Value) {
    if let Err(e) = i.call(resolve_fn, Value::Undefined, &[v]) {
        let reason = crate::interpreter::abrupt_value(e);
        let _ = i.call(reject_fn, Value::Undefined, &[reason]);
    }
}

fn new_promise_capability_full(
    i: &mut Interp,
    ctor: &Value,
) -> Result<(Value, Value, Value), Value> {
    if !ctor.is_callable() {
        return Err(i.make_error(
            "TypeError",
            "NewPromiseCapability: receiver is not a constructor",
        ));
    }
    let cap = i.new_object();
    // GetCapabilitiesExecutor is an anonymous built-in function of length 2.
    let executor = make_bound_len(i, capability_executor, vec![Value::Obj(cap.clone())], 2.0);
    let promise = ab(i.construct(ctor.clone(), &[executor]))?;
    let resolve = ab(i.get_member(&Value::Obj(cap.clone()), "__resolve"))?;
    let reject = ab(i.get_member(&Value::Obj(cap.clone()), "__reject"))?;
    if !resolve.is_callable() || !reject.is_callable() {
        return Err(i.make_error("TypeError", "promise capability functions are not callable"));
    }
    Ok((promise, resolve, reject))
}

/// `Promise.all` per-element fulfill reaction. `args = [resultPromise, index, value]`.
fn promise_all_element(i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let state = arg(args, 0);
    let idx = ab(i.to_number(&arg(args, 1)))? as usize;
    let already = arg(args, 2);
    let resolve_fn = arg(args, 3);
    let value = arg(args, 4);
    // [[AlreadyCalled]]: a second settlement of the same element is a no-op.
    if let Value::Obj(o) = &already {
        if matches!(
            o.borrow().props.get("__called").map(|p| p.value()),
            Some(Value::Bool(true))
        ) {
            return Ok(Value::Undefined);
        }
        set_internal(o, "__called", Value::Bool(true));
    }
    let results = ab(i.get_member(&state, "__results"))?;
    // CreateDataProperty: a direct own data property, so Array.prototype index setters aren't invoked.
    if let Value::Obj(o) = &results {
        crate::value::set_data(o, &idx.to_string(), value);
    }
    let rem_v = ab(i.get_member(&state, "__remaining"))?;
    let rem = ab(i.to_number(&rem_v))? - 1.0;
    ab(i.set_member(&state, "__remaining", Value::Num(rem)))?;
    if rem == 0.0 {
        ab(i.call(resolve_fn, Value::Undefined, &[results]))?;
    }
    Ok(Value::Undefined)
}

/// Promise.allKeyed / Promise.allSettledKeyed (the await-dictionary proposal): iterate the
/// input object's enumerable own string keys ([[OwnPropertyKeys]] + [[GetOwnProperty]]), resolve
/// each value through C.resolve, and settle with a key-ordered plain result object.
fn promise_keyed_combinator(
    i: &mut Interp,
    t: Value,
    input: Value,
    settled: bool,
) -> Result<Value, Value> {
    let (result, resolve_fn, reject_fn) = new_promise_capability_full(i, &t)?;
    macro_rules! reject_with {
        ($e:expr) => {{
            let e = $e;
            let _ = i.call(reject_fn.clone(), Value::Undefined, &[e]);
            return Ok(result);
        }};
    }
    let promise_resolve = match get_promise_resolve(i, &t) {
        Ok(r) => r,
        Err(e) => reject_with!(e),
    };
    if !matches!(input, Value::Obj(_)) {
        reject_with!(i.make_error("TypeError", "argument must be an object"));
    }
    // allKeys = ? input.[[OwnPropertyKeys]](); keep enumerable string keys (GetOwnProperty each).
    let keys: Vec<String> = {
        let attempt = (|i: &mut Interp| -> Result<Vec<String>, Value> {
            if let Some(keys) = window_proxy_enum_keys(i, &input)? {
                return Ok(keys);
            }
            let mut out = Vec::new();
            if let Some((target, handler)) = proxy_pair(i, &input) {
                for k in proxy_own_keys(i, &target, &handler)? {
                    let Value::Str(ks) = &k else { continue };
                    let desc = proxy_gopd_value(i, &target, &handler, ks)?;
                    if matches!(desc, Value::Obj(_)) {
                        let en = ab(i.get_member(&desc, "enumerable"))?;
                        if i.to_boolean(&en) {
                            out.push(ks.to_string());
                        }
                    }
                }
            } else if let Value::Obj(o) = &input {
                // Enumerable own keys — strings AND symbols, in [[OwnPropertyKeys]] order.
                let borrowed = o.borrow();
                let mut strs: Vec<String> = Vec::new();
                let mut syms: Vec<String> = Vec::new();
                for k in borrowed.props.ordered_keys() {
                    let Some(p) = borrowed.props.get(&k) else {
                        continue;
                    };
                    if !p.enumerable() {
                        continue;
                    }
                    if Interp::is_sym_key(&k) {
                        syms.push(k.to_string());
                    } else {
                        strs.push(k.to_string());
                    }
                }
                out.extend(strs);
                out.extend(syms);
            }
            Ok(out)
        })(i);
        match attempt {
            Ok(k) => k,
            Err(e) => reject_with!(e),
        }
    };
    let state = i.new_object();
    let values = i.make_array(vec![Value::Undefined; keys.len()]);
    let keys_arr = i.make_array(keys.iter().map(|k| Value::from_string(k.clone())).collect());
    set_internal(&state, "__values", values);
    set_internal(&state, "__keys", keys_arr);
    set_internal(&state, "__remaining", Value::Num(1.0));
    for (idx, key) in keys.iter().enumerate() {
        let value = match ab(i.get_member(&input, key)) {
            Ok(v) => v,
            Err(e) => reject_with!(e),
        };
        let rem_v = ab(i.get_member(&Value::Obj(state.clone()), "__remaining"))?;
        let rem = ab(i.to_number(&rem_v))?;
        set_internal(&state, "__remaining", Value::Num(rem + 1.0));
        let p = match i.call(promise_resolve.clone(), t.clone(), &[value]) {
            Ok(p) => p,
            Err(e) => reject_with!(crate::interpreter::abrupt_value(e)),
        };
        let already = i.new_object();
        set_internal(&already, "__called", Value::Bool(false));
        let mk = |i: &mut Interp, f: NativeFn| {
            make_bound(
                i,
                f,
                vec![
                    Value::Obj(state.clone()),
                    Value::Num(idx as f64),
                    Value::Obj(already.clone()),
                    resolve_fn.clone(),
                ],
            )
        };
        let (on_f, on_r) = if settled {
            (mk(i, promise_keyed_settle_f), mk(i, promise_keyed_settle_r))
        } else {
            (mk(i, promise_keyed_element), reject_fn.clone())
        };
        let then = match i.get_member(&p, "then") {
            Ok(t) => t,
            Err(e) => reject_with!(crate::interpreter::abrupt_value(e)),
        };
        if let Err(e) = i.call(then, p, &[on_f, on_r]) {
            reject_with!(crate::interpreter::abrupt_value(e));
        }
    }
    let rem_v = ab(i.get_member(&Value::Obj(state.clone()), "__remaining"))?;
    let rem = ab(i.to_number(&rem_v))?;
    set_internal(&state, "__remaining", Value::Num(rem - 1.0));
    if rem - 1.0 == 0.0 {
        let out = promise_keyed_result(i, &Value::Obj(state.clone()))?;
        capability_resolve_or_reject(i, resolve_fn, reject_fn, out);
    }
    Ok(result)
}

/// Assemble the keyed combinator's result: a plain object with the recorded values in key order.
fn promise_keyed_result(i: &mut Interp, state: &Value) -> Result<Value, Value> {
    let keys = ab(i.get_member(state, "__keys"))?;
    let values = ab(i.get_member(state, "__values"))?;
    let len = match ab(i.get_member(&keys, "length"))? {
        Value::Num(n) => n as usize,
        _ => 0,
    };
    let out = i.new_object();
    out.borrow_mut().proto = None; // the keyed result is a null-prototype object
    for k in 0..len {
        let kv = ab(i.get_member(&keys, &k.to_string()))?;
        let key = ab(i.to_string(&kv))?;
        let v = ab(i.get_member(&values, &k.to_string()))?;
        set_data(&out, &key, v);
    }
    Ok(Value::Obj(out))
}

/// Shared element bookkeeping for the keyed combinators. `payload` is what lands in the values
/// slot; the last settlement assembles and resolves the keyed result.
fn promise_keyed_record(i: &mut Interp, args: &[Value], payload: Value) -> Result<Value, Value> {
    let state = arg(args, 0);
    let idx = ab(i.to_number(&arg(args, 1)))? as usize;
    let already = arg(args, 2);
    let resolve_fn = arg(args, 3);
    if let Value::Obj(o) = &already {
        if matches!(
            o.borrow().props.get("__called").map(|p| p.value()),
            Some(Value::Bool(true))
        ) {
            return Ok(Value::Undefined);
        }
        set_internal(o, "__called", Value::Bool(true));
    }
    let values = ab(i.get_member(&state, "__values"))?;
    if let Value::Obj(o) = &values {
        crate::value::set_data(o, &idx.to_string(), payload);
    }
    let rem_v = ab(i.get_member(&state, "__remaining"))?;
    let rem = ab(i.to_number(&rem_v))? - 1.0;
    ab(i.set_member(&state, "__remaining", Value::Num(rem)))?;
    if rem == 0.0 {
        let out = promise_keyed_result(i, &state)?;
        ab(i.call(resolve_fn, Value::Undefined, &[out]))?;
    }
    Ok(Value::Undefined)
}

fn promise_keyed_element(i: &mut Interp, _t: Value, args: &[Value]) -> Result<Value, Value> {
    let payload = arg(args, 4);
    promise_keyed_record(i, args, payload)
}

fn promise_keyed_settle(i: &mut Interp, args: &[Value], fulfilled: bool) -> Result<Value, Value> {
    let value = arg(args, 4);
    let status = i.new_object();
    set_data(
        &status,
        "status",
        Value::str(if fulfilled { "fulfilled" } else { "rejected" }),
    );
    set_data(&status, if fulfilled { "value" } else { "reason" }, value);
    promise_keyed_record(i, args, Value::Obj(status))
}

fn promise_keyed_settle_f(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    promise_keyed_settle(i, a, true)
}
fn promise_keyed_settle_r(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    promise_keyed_settle(i, a, false)
}

fn promise_settled(i: &mut Interp, args: &[Value], fulfilled: bool) -> Result<Value, Value> {
    let state = arg(args, 0);
    let idx = ab(i.to_number(&arg(args, 1)))? as usize;
    let already = arg(args, 2);
    let resolve_fn = arg(args, 3);
    let value = arg(args, 4);
    // The fulfill and reject functions for one index share this [[AlreadyCalled]] record.
    if let Value::Obj(o) = &already {
        if matches!(
            o.borrow().props.get("__called").map(|p| p.value()),
            Some(Value::Bool(true))
        ) {
            return Ok(Value::Undefined);
        }
        set_internal(o, "__called", Value::Bool(true));
    }
    let status = i.new_object();
    set_data(
        &status,
        "status",
        Value::str(if fulfilled { "fulfilled" } else { "rejected" }),
    );
    set_data(&status, if fulfilled { "value" } else { "reason" }, value);
    let results = ab(i.get_member(&state, "__results"))?;
    if let Value::Obj(o) = &results {
        crate::value::set_data(o, &idx.to_string(), Value::Obj(status));
    }
    let rem_v = ab(i.get_member(&state, "__remaining"))?;
    let rem = ab(i.to_number(&rem_v))? - 1.0;
    ab(i.set_member(&state, "__remaining", Value::Num(rem)))?;
    if rem == 0.0 {
        ab(i.call(resolve_fn, Value::Undefined, &[results]))?;
    }
    Ok(Value::Undefined)
}
fn promise_settled_fulfill(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    promise_settled(i, a, true)
}
fn promise_settled_reject(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    promise_settled(i, a, false)
}
fn promise_any_reject(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    let state = arg(a, 0);
    let idx = ab(i.to_number(&arg(a, 1)))? as usize;
    let already = arg(a, 2);
    let reject_fn = arg(a, 3);
    let reason = arg(a, 4);
    if let Value::Obj(o) = &already {
        if matches!(
            o.borrow().props.get("__called").map(|p| p.value()),
            Some(Value::Bool(true))
        ) {
            return Ok(Value::Undefined);
        }
        set_internal(o, "__called", Value::Bool(true));
    }
    let errors = ab(i.get_member(&state, "__errors"))?;
    ab(i.set_member(&errors, &idx.to_string(), reason))?;
    let rem_v = ab(i.get_member(&state, "__remaining"))?;
    let rem = ab(i.to_number(&rem_v))? - 1.0;
    ab(i.set_member(&state, "__remaining", Value::Num(rem)))?;
    if rem == 0.0 {
        let agg = make_aggregate_error(i, errors)?;
        ab(i.call(reject_fn, Value::Undefined, &[agg]))?;
    }
    Ok(Value::Undefined)
}
fn install_object(it: &mut Interp) {
    let op = it.object_proto.clone();
    it.def_method(&op, "hasOwnProperty", 1, nf_has_own_property);
    // Annex B __defineGetter__/__defineSetter__/__lookupGetter__/__lookupSetter__.
    fn define_accessor(
        i: &mut Interp,
        this: &Value,
        args: &[Value],
        is_get: bool,
    ) -> Result<Value, Value> {
        let name = if is_get {
            "__defineGetter__"
        } else {
            "__defineSetter__"
        };
        let o = to_object_arg(i, this.clone(), name)?;
        let f = arg(args, 1);
        if !f.is_callable() {
            return Err(i.make_error("TypeError", "accessor must be a function"));
        }
        // DefinePropertyOrThrow with { get/set: f, enumerable: true, configurable: true }.
        let desc = i.new_object();
        set_data(&desc, if is_get { "get" } else { "set" }, f);
        set_data(&desc, "enumerable", Value::Bool(true));
        set_data(&desc, "configurable", Value::Bool(true));
        let key = ab(i.to_property_key(&arg(args, 0)))?;
        let ov = Value::Obj(o.clone());
        let ok = if let Some((t, h)) = proxy_pair(i, &ov) {
            ab(proxy_define_property(i, &t, &h, &key, &Value::Obj(desc)))?
        } else {
            ab(define_own_property(i, &o, &key, &Value::Obj(desc)))?
        };
        if !ok {
            return Err(i.make_error("TypeError", format!("cannot define accessor '{key}'")));
        }
        Ok(Value::Undefined)
    }
    fn lookup_accessor(
        i: &mut Interp,
        this: &Value,
        args: &[Value],
        is_get: bool,
    ) -> Result<Value, Value> {
        let name = if is_get {
            "__lookupGetter__"
        } else {
            "__lookupSetter__"
        };
        let o = to_object_arg(i, this.clone(), name)?;
        let key = ab(i.to_property_key(&arg(args, 0)))?;
        let mut cur = Value::Obj(o);
        loop {
            // [[GetOwnProperty]] goes through a proxy's trap, propagating abrupt completions.
            let exotic = if let Some((t, h)) = proxy_pair(i, &cur) {
                Some(proxy_gopd_value(i, &t, &h, &key)?)
            } else {
                window_proxy_get_own_property(i, &cur, &key)?
            };
            if let Some(desc) = exotic {
                if let Value::Obj(d) = &desc {
                    let is_accessor =
                        d.borrow().props.contains("get") || d.borrow().props.contains("set");
                    if !is_accessor {
                        return Ok(Value::Undefined);
                    }
                    return ab(i.get_member(&desc, if is_get { "get" } else { "set" }));
                }
            } else if let Value::Obj(co) = &cur {
                i.materialize(co);
                if let Some(p) = co.borrow().props.get(&key) {
                    if p.accessor() {
                        let f = if is_get {
                            p.getter().cloned()
                        } else {
                            p.setter().cloned()
                        };
                        return Ok(f.unwrap_or(Value::Undefined));
                    }
                    return Ok(Value::Undefined);
                }
            }
            cur = js_get_prototype_of(i, &cur)?;
            if !matches!(cur, Value::Obj(_)) {
                return Ok(Value::Undefined);
            }
        }
    }
    it.def_method(&op, "__defineGetter__", 2, |i, this, a| {
        define_accessor(i, &this, a, true)
    });
    it.def_method(&op, "__defineSetter__", 2, |i, this, a| {
        define_accessor(i, &this, a, false)
    });
    it.def_method(&op, "__lookupGetter__", 1, |i, this, a| {
        lookup_accessor(i, &this, a, true)
    });
    it.def_method(&op, "__lookupSetter__", 1, |i, this, a| {
        lookup_accessor(i, &this, a, false)
    });
    it.def_method(&op, "isPrototypeOf", 1, |i, this, args| {
        let v = arg(args, 0);
        if !matches!(v, Value::Obj(_)) {
            return Ok(Value::Bool(false));
        }
        let me = to_object_arg(i, this, "Object.prototype.isPrototypeOf")?;
        let mut cur = js_get_prototype_of(i, &v)?;
        loop {
            match &cur {
                Value::Obj(o) if Gc::ptr_eq(o, &me) => return Ok(Value::Bool(true)),
                Value::Obj(_) => {}
                _ => return Ok(Value::Bool(false)),
            }
            cur = js_get_prototype_of(i, &cur)?;
        }
    });
    it.def_method(&op, "propertyIsEnumerable", 1, |i, this, args| {
        let key = ab(i.to_property_key(&arg(args, 0)))?;
        let o = to_object_arg(i, this, "Object.prototype.propertyIsEnumerable")?;
        let ptr = Gc::as_ptr(&o) as usize;
        if i.is_namespace(ptr) {
            if let Some(res) = i.namespace_own_property(ptr, &key) {
                ab(res)?;
                return Ok(Value::Bool(true));
            }
        }
        // A proxy reads [[GetOwnProperty]]'s enumerable flag through its trap.
        if let Some((target, handler)) = proxy_pair(i, &Value::Obj(o.clone())) {
            let desc = proxy_gopd_value(i, &target, &handler, &key)?;
            let e = match desc {
                Value::Undefined => false,
                d => {
                    let ev = ab(i.get_member(&d, "enumerable"))?;
                    i.to_boolean(&ev)
                }
            };
            return Ok(Value::Bool(e));
        }
        if let Some(desc) = window_proxy_get_own_property(i, &Value::Obj(o.clone()), &key)? {
            let enumerable = match desc {
                Value::Obj(desc) => matches!(
                    desc.borrow()
                        .props
                        .get("enumerable")
                        .map(|property| property.value()),
                    Some(Value::Bool(true))
                ),
                _ => false,
            };
            return Ok(Value::Bool(enumerable));
        }
        let e = o
            .borrow()
            .props
            .get(&key)
            .map(|p| p.enumerable())
            .unwrap_or(false);
        Ok(Value::Bool(e))
    });
    it.def_method(&op, "toString", 0, |i, this, _args| {
        if matches!(this, Value::Undefined) {
            return Ok(Value::str("[object Undefined]"));
        }
        if matches!(this, Value::Null) {
            return Ok(Value::str("[object Null]"));
        }
        // IsArray pierces proxies (a revoked proxy throws).
        let builtin = if json_is_array(i, &this)? {
            "Array"
        } else {
            builtin_tag(i, &this)
        };
        if let Some(key) = to_string_tag_key(i) {
            if let Value::Str(tag) = ab(i.get_member(&this, &key))? {
                return Ok(Value::str(format!("[object {tag}]")));
            }
        }
        Ok(i.interned(match builtin {
            "Object" => "[object Object]",
            "Array" => "[object Array]",
            "Function" => "[object Function]",
            other => return Ok(Value::str(format!("[object {other}]"))),
        }))
    });
    it.def_method(&op, "valueOf", 0, |i, this, _args| {
        to_object_arg(i, this, "Object.prototype.valueOf").map(Value::Obj)
    });
    // Object.prototype.toLocaleString(): the default just invokes `this.toString()`.
    it.def_method(&op, "toLocaleString", 0, |i, this, _args| {
        let to_string = ab(i.get_member(&this, "toString"))?;
        if !to_string.is_callable() {
            return Err(i.make_error("TypeError", "toString is not callable"));
        }
        ab(i.call(to_string, this, &[]))
    });
    // Object.prototype.__proto__ — an accessor (Annex B) over [[GetPrototypeOf]]/[[SetPrototypeOf]].
    {
        let getter = it.make_native("get __proto__", 0, |i, this, _| {
            // RequireObjectCoercible, then ToObject before reading the prototype.
            let o = to_object_arg(i, this, "get __proto__")?;
            js_get_prototype_of(i, &Value::Obj(o))
        });
        let setter = it.make_native("set __proto__", 1, |i, this, args| {
            if matches!(this, Value::Undefined | Value::Null) {
                return Err(i.make_error("TypeError", "__proto__ set on null or undefined"));
            }
            let v = arg(args, 0);
            // Only an Object receiver with an Object/Null value actually changes the prototype;
            // everything else is a silent no-op.
            if matches!(&this, Value::Obj(_))
                && matches!(v, Value::Obj(_) | Value::Null)
                && !js_set_prototype_of(i, &this, &v)?
            {
                return Err(i.make_error("TypeError", "cyclic __proto__ value"));
            }
            Ok(Value::Undefined)
        });
        op.borrow_mut().props.insert(
            "__proto__",
            Property::accessor_prop(
                Some(Value::Obj(getter)),
                Some(Value::Obj(setter)),
                false,
                true,
            ),
        );
    }

    let ctor = it.make_native("Object", 1, |i, _this, args| {
        // `new Object()` with a newTarget other than %Object% itself (a subclass or a
        // Reflect.construct target): OrdinaryCreateFromConstructor(newTarget, %Object.prototype%).
        if i.flags.constructing {
            if let Value::Obj(nt) = i.new_target.clone() {
                let is_self = matches!(
                    i.extra_protos.get("%ObjectCtor%"),
                    Some(c) if Gc::ptr_eq(c, &nt)
                );
                if !is_self {
                    let proto = match ab(i.get_member(&Value::Obj(nt.clone()), "prototype"))? {
                        Value::Obj(p) => Some(p),
                        _ => ctor_realm_proto(i, &Value::Obj(nt), "Object")?
                            .or_else(|| Some(i.object_proto.clone())),
                    };
                    return Ok(Value::Obj(Object::new(proto)));
                }
            }
        }
        Ok(match arg(args, 0) {
            Value::Undefined | Value::Null => Value::Obj(i.new_object()),
            Value::Obj(o) => Value::Obj(o),
            // ToObject of a primitive yields its wrapper object.
            other => box_primitive(i, other),
        })
    });
    it.extra_protos.insert("%ObjectCtor%", ctor.clone());
    ctor.borrow_mut().props.insert(
        "prototype",
        Property::data(Value::Obj(op.clone()), false, false, false),
    );
    op.borrow_mut()
        .props
        .insert("constructor", Property::builtin(Value::Obj(ctor.clone())));

    it.def_method(&ctor, "hasOwn", 2, nf_object_has_own);
    it.def_method(&ctor, "groupBy", 2, |i, _this, args| {
        let cb = arg(args, 1);
        if !cb.is_callable() {
            return Err(i.make_error("TypeError", "Object.groupBy callback is not callable"));
        }
        let mut groups: Vec<(String, Vec<Value>)> = Vec::new();
        let mut index: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        group_by(i, &arg(args, 0), &cb, |i, key, el| {
            let key = i.to_property_key(&key)?.into_string();
            match index.get(&key) {
                Some(&at) => groups[at].1.push(el),
                None => {
                    index.insert(key.clone(), groups.len());
                    groups.push((key, vec![el]));
                }
            }
            Ok(())
        })?;
        let result = i.new_object();
        result.borrow_mut().proto = None; // groupBy returns a null-prototype object
        for (k, v) in groups {
            let arr = i.make_array(v);
            result.borrow_mut().props.insert(k, Property::plain(arr));
        }
        Ok(Value::Obj(result))
    });
    it.def_method(&ctor, "keys", 1, nf_object_keys);
    it.def_method(&ctor, "getOwnPropertyNames", 1, |i, _this, args| {
        let o = to_object_arg(i, arg(args, 0), "Object.getOwnPropertyNames")?;
        ab(i.defer_trigger(&o, None))?;
        if let Some((target, handler)) = proxy_pair(i, &Value::Obj(o.clone())) {
            let keys = proxy_own_keys(i, &target, &handler)?;
            let strs: Vec<Value> = keys
                .into_iter()
                .filter(|k| matches!(k, Value::Str(_)))
                .collect();
            return Ok(i.make_array(strs));
        }
        if let Some(keys) = window_proxy_own_property_keys(i, &Value::Obj(o.clone()))? {
            return Ok(i.make_array(
                keys.into_iter()
                    .filter(|key| matches!(key, Value::Str(_)))
                    .collect(),
            ));
        }
        // A TypedArray's own keys are its integer indices, then any string expandos (the
        // length/buffer/... metadata are inherited, not own).
        if let Some(info) = ta_info(i, &o) {
            let n = i.ta_len(&info).unwrap_or(0);
            let mut keys: Vec<Value> = (0..n).map(|k| Value::from_string(k.to_string())).collect();
            for k in o.borrow().props.keys() {
                if !Interp::is_sym_key(&k)
                    && k.parse::<usize>().is_err()
                    && !TA_META_KEYS.contains(&&*k)
                {
                    keys.push(Value::Str(crate::value::key_value(&k)));
                }
            }
            return Ok(i.make_array(keys));
        }
        // Spec order: array-index keys ascending, then other string keys in insertion order.
        let keys: Vec<Value> = o
            .borrow()
            .props
            .ordered_keys()
            .into_iter()
            .filter(|k| !Interp::is_sym_key(k) && !Interp::is_private_key(k))
            .map(|k| Value::Str(crate::value::key_value(&k)))
            .collect();
        Ok(i.make_array(keys))
    });
    it.def_method(&ctor, "getOwnPropertySymbols", 1, |i, _this, args| {
        // ToObject coerces primitives (and throws for null/undefined).
        let o = to_object_arg(i, arg(args, 0), "Object.getOwnPropertySymbols")?;
        ab(i.defer_trigger(&o, None))?;
        let ov = Value::Obj(o.clone());
        // A proxy's symbol keys come from its [[OwnPropertyKeys]] trap.
        if let Some((target, handler)) = proxy_pair(i, &ov) {
            let syms: Vec<Value> = proxy_own_keys(i, &target, &handler)?
                .into_iter()
                .filter(|k| matches!(k, Value::Sym(_)))
                .collect();
            return Ok(i.make_array(syms));
        }
        if let Some(keys) = window_proxy_own_property_keys(i, &ov)? {
            return Ok(i.make_array(
                keys.into_iter()
                    .filter(|key| matches!(key, Value::Sym(_)))
                    .collect(),
            ));
        }
        let syms: Vec<Value> = o
            .borrow()
            .props
            .ordered_keys()
            .into_iter()
            .filter(|k| Interp::is_sym_key(k))
            .filter_map(|k| i.sym_from_key(&k))
            .collect();
        Ok(i.make_array(syms))
    });
    it.def_method(&ctor, "getPrototypeOf", 1, nf_object_get_prototype_of);
    it.def_method(&ctor, "setPrototypeOf", 2, |i, _this, args| {
        let proto = arg(args, 1);
        if !matches!(proto, Value::Obj(_) | Value::Null) {
            return Err(i.make_error(
                "TypeError",
                "Object prototype may only be an Object or null",
            ));
        }
        if matches!(arg(args, 0), Value::Undefined | Value::Null) {
            return Err(i.make_error(
                "TypeError",
                "Object.setPrototypeOf called on null or undefined",
            ));
        }
        let obj = arg(args, 0);
        // Object.setPrototypeOf throws if [[SetPrototypeOf]] returns false.
        if !js_set_prototype_of(i, &obj, &proto)? {
            return Err(i.make_error("TypeError", "could not set prototype"));
        }
        Ok(obj)
    });
    it.def_method(&ctor, "create", 2, |i, _this, args| {
        let proto = match arg(args, 0) {
            Value::Obj(o) => {
                i.materialize(&o);
                Some(o)
            }
            Value::Null => None,
            _ => {
                return Err(i.make_error("TypeError", "Object.create proto must be object or null"));
            }
        };
        let obj = Object::new(proto);
        // Object.create(O, Properties): when Properties is not undefined, ObjectDefineProperties.
        let props_arg = arg(args, 1);
        if !matches!(props_arg, Value::Undefined) {
            object_define_properties(i, &Value::Obj(obj.clone()), props_arg, "Object.create")?;
        }
        Ok(Value::Obj(obj))
    });
    it.def_method(&ctor, "defineProperty", 3, |i, _this, args| {
        object_define_property(i, arg(args, 0), arg(args, 1), arg(args, 2))
    });
    it.def_method(&ctor, "getOwnPropertyDescriptor", 2, |i, _this, args| {
        // ToObject coerces a primitive target (and throws for null/undefined).
        let o = to_object_arg(i, arg(args, 0), "Object.getOwnPropertyDescriptor")?;
        let key = ab(i.to_property_key(&arg(args, 1)))?;
        ab(i.defer_trigger(&o, Some(&key)))?;
        i.materialize_lazy_globals(&o, Some(&key))?;
        if Interp::is_private_key(&key) {
            return Ok(Value::Undefined); // private-name slot is not an own property
        }
        // A mapped arguments index reports the live parameter value.
        if let Some(v) = i.mapped_arg_value(Gc::as_ptr(&o) as usize, &key) {
            if let Some(p) = o.borrow_mut().props.get_mut(&key) {
                p.set_value(v);
            }
        }
        // A TypedArray canonical numeric index is an own data property reading from the buffer; a
        // canonical-but-out-of-range index has no own property (a non-canonical key like "1.0" or
        // "+1" is an ordinary property, handled below).
        if let Some(info) = ta_info(i, &o) {
            if i.canonical_numeric_index(&key).is_some() {
                return Ok(match i.ta_index_kind(&info, &key) {
                    TaIndex::Element(idx) => {
                        let val = i.ta_read(&info, idx);
                        descriptor_from_prop(i, Property::data(val, true, true, true))
                    }
                    _ => Value::Undefined,
                });
            }
        }
        if let Some((target, handler)) = proxy_pair(i, &Value::Obj(o.clone())) {
            return proxy_gopd_value(i, &target, &handler, &key);
        }
        if let Some(descriptor) = window_proxy_get_own_property(i, &Value::Obj(o.clone()), &key)? {
            return Ok(descriptor);
        }
        let ptr = Gc::as_ptr(&o) as usize;
        if i.is_namespace(ptr) {
            if let Some(res) = i.namespace_own_property(ptr, &key) {
                return Ok(descriptor_from_prop(i, ab(res)?));
            }
        }
        let prop = o.borrow().props.get(&key).map(|p| p.clone());
        match prop {
            None => Ok(Value::Undefined),
            Some(p) => Ok(descriptor_from_prop(i, p)),
        }
    });
    it.def_method(&ctor, "getOwnPropertyDescriptors", 1, |i, _this, args| {
        // ToObject coerces primitives (and throws for null/undefined).
        let o = to_object_arg(i, arg(args, 0), "Object.getOwnPropertyDescriptors")?;
        let ov = Value::Obj(o.clone());
        i.materialize_lazy_globals(&o, None)?;
        let result = i.new_object();
        // A proxy goes through its [[OwnPropertyKeys]]/[[GetOwnProperty]] traps, in order.
        if let Some((target, handler)) = proxy_pair(i, &ov) {
            for k in proxy_own_keys(i, &target, &handler)? {
                let key = ab(i.to_property_key(&k))?;
                let desc = proxy_gopd_value(i, &target, &handler, &key)?;
                if !matches!(desc, Value::Undefined) {
                    result
                        .borrow_mut()
                        .props
                        .insert(key.as_str(), Property::plain(desc));
                }
            }
            return Ok(Value::Obj(result));
        }
        if let Some(keys) = window_proxy_own_property_keys(i, &ov)? {
            for key_value in keys {
                let key = ab(i.to_property_key(&key_value))?;
                let descriptor = window_proxy_get_own_property(i, &ov, &key)?
                    .expect("WindowProxy descriptor operation remains registered");
                if !matches!(descriptor, Value::Undefined) {
                    result
                        .borrow_mut()
                        .props
                        .insert(key, Property::plain(descriptor));
                }
            }
            return Ok(Value::Obj(result));
        }
        for key in o.borrow().props.ordered_keys() {
            if Interp::is_private_key(&key)
                || (Interp::is_sym_key(&key) && i.sym_from_key(&key).is_none())
            {
                continue;
            }
            let prop = o.borrow().props.get(&key).map(|p| p.clone());
            if let Some(p) = prop {
                let d = descriptor_from_prop(i, p);
                result
                    .borrow_mut()
                    .props
                    .insert(key.as_ref(), Property::plain(d));
            }
        }
        Ok(Value::Obj(result))
    });
    it.def_method(&ctor, "freeze", 1, |i, _this, args| {
        let o = arg(args, 0);
        if matches!(o, Value::Obj(_)) && !set_integrity_level(i, &o, true)? {
            return Err(i.make_error("TypeError", "Object.freeze could not freeze the object"));
        }
        Ok(o)
    });
    it.def_method(&ctor, "preventExtensions", 1, |i, _this, args| {
        let obj = arg(args, 0);
        if matches!(obj, Value::Obj(_)) && !js_prevent_extensions(i, &obj)? {
            return Err(i.make_error("TypeError", "could not prevent extensions"));
        }
        Ok(obj)
    });
    it.def_method(&ctor, "isExtensible", 1, nf_object_is_extensible);
    it.def_method(&ctor, "assign", 2, nf_object_assign);
    it.def_method(&ctor, "is", 2, nf_object_is);
    it.def_method(&ctor, "values", 1, |i, _this, args| {
        let o = to_object_arg(i, arg(args, 0), "Object.values")?;
        ab(i.defer_trigger(&o, None))?;
        enumerable_own_value_list(i, &Value::Obj(o), false)
    });
    it.def_method(&ctor, "entries", 1, |i, _this, args| {
        let o = to_object_arg(i, arg(args, 0), "Object.entries")?;
        ab(i.defer_trigger(&o, None))?;
        enumerable_own_value_list(i, &Value::Obj(o), true)
    });
    it.def_method(&ctor, "fromEntries", 1, |i, _this, args| {
        // RequireObjectCoercible(iterable).
        let iterable = arg(args, 0);
        if matches!(iterable, Value::Undefined | Value::Null) {
            return Err(i.make_error(
                "TypeError",
                "Object.fromEntries called on null or undefined",
            ));
        }
        let obj = i.new_object();
        // Lazily step the iterator; an abrupt completion while processing an entry closes it.
        let (iter, next) = ab(i.get_iterator(&iterable))?;
        loop {
            let entry = match ab(i.iterator_step(&iter, &next))? {
                Some(v) => v,
                None => break,
            };
            let processed = (|i: &mut Interp| -> Result<(), Value> {
                // Each entry must be an Object; keys/values are added via CreateDataPropertyOnObject,
                // which defines a plain data property and never invokes inherited setters.
                if !matches!(entry, Value::Obj(_)) {
                    return Err(
                        i.make_error("TypeError", "Object.fromEntries entry is not an object")
                    );
                }
                let k = ab(i.get_member(&entry, "0"))?;
                let v = ab(i.get_member(&entry, "1"))?;
                let key = ab(i.to_property_key(&k))?;
                obj.borrow_mut()
                    .props
                    .insert(key.as_str(), Property::data(v, true, true, true));
                Ok(())
            })(i);
            if let Err(e) = processed {
                i.iterator_close(&iter);
                return Err(e);
            }
        }
        Ok(Value::Obj(obj))
    });
    it.def_method(&ctor, "defineProperties", 2, |i, _this, args| {
        let o = arg(args, 0);
        if !matches!(o, Value::Obj(_)) {
            return Err(i.make_error("TypeError", "Object.defineProperties on non-object"));
        }
        object_define_properties(i, &o, arg(args, 1), "Object.defineProperties")?;
        Ok(o)
    });
    it.def_method(&ctor, "seal", 1, |i, _this, args| {
        let o = arg(args, 0);
        if matches!(o, Value::Obj(_)) && !set_integrity_level(i, &o, false)? {
            return Err(i.make_error("TypeError", "Object.seal could not seal the object"));
        }
        Ok(o)
    });
    it.def_method(&ctor, "isSealed", 1, |i, _this, args| {
        Ok(Value::Bool(test_integrity_level(i, &arg(args, 0), false)?))
    });
    it.def_method(&ctor, "isFrozen", 1, |i, _this, args| {
        Ok(Value::Bool(test_integrity_level(i, &arg(args, 0), true)?))
    });

    set_builtin(&it.global, "Object", Value::Obj(ctor));
}

/// Named entry so the bytecode call cache can recognize and specialize `Object.hasOwn`.
pub(crate) fn nf_has_own_property(
    i: &mut Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    #[cfg(feature = "embed")]
    if matches!(&this, Value::Obj(object) if i.is_window_proxy(object)) {
        let key = ab(i.to_property_key(&arg(args, 0)))?;
        if Interp::is_private_key(&key) {
            return Ok(Value::Bool(false));
        }
        let descriptor = window_proxy_get_own_property(i, &this, &key)?
            .expect("WindowProxy descriptor operation remains registered");
        return Ok(Value::Bool(!matches!(descriptor, Value::Undefined)));
    }
    // A string key on an ordinary object or array (no proxy, namespace or typed array —
    // those clear `ic_plain`): the own entries decide, with no key copy.
    if let (Some(Value::Str(k)), Value::Obj(o)) = (args.first(), &this) {
        if let Ok(b) = o.try_borrow() {
            if matches!(
                b.exotic,
                crate::value::Exotic::None | crate::value::Exotic::Array
            ) && b.ic_plain.get()
                && !Interp::is_private_key(k)
            {
                return Ok(Value::Bool(b.props.contains(k)));
            }
        }
    }
    let key = ab(i.to_property_key(&arg(args, 0)))?;
    // A private-name slot (`#x`) is never an observable own property.
    if Interp::is_private_key(&key) {
        return Ok(Value::Bool(false));
    }
    let o = to_object_arg_lazy(i, this, "Object.prototype.hasOwnProperty")?;
    i.materialize_fn(&o);
    if crate::split_view::has_own_elem_obj(&o.borrow(), &key) {
        return Ok(Value::Bool(true));
    }
    // A TypedArray index in range is an own property even though it isn't in the property map;
    // a canonical-numeric non-index is never an own property.
    if let Some(info) = ta_info(i, &o) {
        match i.ta_index_kind(&info, &key) {
            crate::value::TaIndex::Element(_) => return Ok(Value::Bool(true)),
            crate::value::TaIndex::Exotic => return Ok(Value::Bool(false)),
            crate::value::TaIndex::Ordinary => {}
        }
    }
    // A proxy's [[GetOwnProperty]] goes through its trap (recursing for a proxy target).
    if let Some((target, handler)) = proxy_pair(i, &Value::Obj(o.clone())) {
        let desc = proxy_gopd_value(i, &target, &handler, &key)?;
        return Ok(Value::Bool(!matches!(desc, Value::Undefined)));
    }
    // A module namespace's [[GetOwnProperty]] reads live and throws for an uninitialized export.
    let ptr = Gc::as_ptr(&o) as usize;
    if i.is_namespace(ptr) {
        if let Some(res) = i.namespace_own_property(ptr, &key) {
            ab(res)?;
            return Ok(Value::Bool(true));
        }
    }
    let has = o.borrow().props.contains(&key);
    Ok(Value::Bool(has))
}

pub(crate) fn nf_object_has_own(
    i: &mut Interp,
    _this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let target = arg(args, 0);
    if matches!(target, Value::Undefined | Value::Null) {
        return Err(i.make_error("TypeError", "Cannot convert undefined or null to object"));
    }
    nf_has_own_property(i, target, args.get(1..).unwrap_or(&[]))
}

/// TestIntegrityLevel: extensibility plus per-key configurability (and, for frozen, data-property
/// writability), through the proxy [[IsExtensible]]/[[OwnPropertyKeys]]/[[GetOwnProperty]] traps.
fn test_integrity_level(i: &mut Interp, v: &Value, frozen: bool) -> Result<bool, Value> {
    if !matches!(v, Value::Obj(_)) {
        return Ok(true);
    }
    if js_is_extensible(i, v)? {
        return Ok(false);
    }
    // A TypedArray's in-bounds elements are always configurable and writable, so a view with any
    // elements is never sealed or frozen.
    if let Value::Obj(o) = v {
        if let Some(info) = ta_info(i, o) {
            if i.ta_len(&info).unwrap_or(0) > 0 {
                return Ok(false);
            }
        }
    }
    // A host exotic object never gets here: it is always extensible.
    if let Some((t, h)) = proxy_pair(i, v) {
        for k in proxy_own_keys(i, &t, &h)? {
            let key = ab(i.to_property_key(&k))?;
            let desc = proxy_gopd_value(i, &t, &h, &key)?;
            let d = match &desc {
                Value::Obj(d) => d.clone(),
                _ => continue,
            };
            let c = ab(i.get_member(&desc, "configurable"))?;
            if i.to_boolean(&c) {
                return Ok(false);
            }
            if frozen && d.borrow().props.contains("value") {
                let w = ab(i.get_member(&desc, "writable"))?;
                if i.to_boolean(&w) {
                    return Ok(false);
                }
            }
        }
        return Ok(true);
    }
    let o = v.as_obj().unwrap();
    // Private fields are invisible to integrity levels (they stay mutable on a frozen object).
    let ok = o.borrow().props.integrity_ok(frozen);
    Ok(ok)
}

/// Build a property descriptor from a JS descriptor object.
/// Build a descriptor object (`{value, writable, enumerable, configurable}` or `{get, set, ...}`).
pub(crate) fn descriptor_from_prop(i: &mut Interp, mut p: Property) -> Value {
    let d = i.new_object();
    if p.accessor() {
        set_data(&d, "get", p.getter().cloned().unwrap_or(Value::Undefined));
        set_data(&d, "set", p.setter().cloned().unwrap_or(Value::Undefined));
    } else {
        set_data(&d, "value", p.take_value());
        set_data(&d, "writable", Value::Bool(p.writable()));
    }
    set_data(&d, "enumerable", Value::Bool(p.enumerable()));
    set_data(&d, "configurable", Value::Bool(p.configurable()));
    Value::Obj(d)
}

/// A property descriptor with only the explicitly-present fields populated.
#[derive(Default, Clone)]
struct PartialDesc {
    value: Option<Value>,
    get: Option<Value>,
    set: Option<Value>,
    writable: Option<bool>,
    enumerable: Option<bool>,
    configurable: Option<bool>,
}
/// CompletePropertyDescriptor: fill in default attributes for a partial descriptor.
fn complete_descriptor(pd: PartialDesc) -> Property {
    if pd.is_accessor() {
        Property::accessor_prop(
            Some(pd.get.unwrap_or(Value::Undefined)),
            Some(pd.set.unwrap_or(Value::Undefined)),
            pd.enumerable.unwrap_or(false),
            pd.configurable.unwrap_or(false),
        )
    } else {
        Property::data(
            pd.value.unwrap_or(Value::Undefined),
            pd.writable.unwrap_or(false),
            pd.enumerable.unwrap_or(false),
            pd.configurable.unwrap_or(false),
        )
    }
}
impl PartialDesc {
    fn is_accessor(&self) -> bool {
        self.get.is_some() || self.set.is_some()
    }
    fn is_data(&self) -> bool {
        self.value.is_some() || self.writable.is_some()
    }
}

/// Read + validate a descriptor object into a PartialDesc (ToPropertyDescriptor).
/// ToPropertyDescriptor, for hosts.
#[cfg(feature = "embed")]
pub(crate) fn to_descriptor(
    i: &mut Interp,
    desc: &Value,
) -> Result<crate::embed_objects::Descriptor, Value> {
    let PartialDesc { value, get, set, writable, enumerable, configurable } =
        ab(build_partial(i, desc))?;
    Ok(crate::embed_objects::Descriptor { value, writable, get, set, enumerable, configurable })
}

fn build_partial(i: &mut Interp, desc: &Value) -> Result<PartialDesc, Abrupt> {
    let o = match desc {
        Value::Obj(o) => o.clone(),
        _ => return Err(i.throw("TypeError", "Property description must be an object")),
    };
    // ToPropertyDescriptor reads each field with HasProperty/Get (both trap-aware — the
    // descriptor may itself be a proxy), in the spec's field order: enumerable, configurable,
    // value, writable, get, set.
    let base = Value::Obj(o.clone());
    let bool_field = |i: &mut Interp, k: &str| -> Result<Option<bool>, Abrupt> {
        if i.js_has_property(&base, k)? {
            let v = i.get_member(&base, k)?;
            Ok(Some(i.to_boolean(&v)))
        } else {
            Ok(None)
        }
    };
    let enumerable = bool_field(i, "enumerable")?;
    let configurable = bool_field(i, "configurable")?;
    let value = if i.js_has_property(&base, "value")? {
        Some(i.get_member(&base, "value")?)
    } else {
        None
    };
    let writable = bool_field(i, "writable")?;
    let get = if i.js_has_property(&base, "get")? {
        Some(i.get_member(&base, "get")?)
    } else {
        None
    };
    let set = if i.js_has_property(&base, "set")? {
        Some(i.get_member(&base, "set")?)
    } else {
        None
    };
    if (get.is_some() || set.is_some()) && (value.is_some() || writable.is_some()) {
        return Err(i.throw(
            "TypeError",
            "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute",
        ));
    }
    if let Some(g) = &get {
        if !matches!(g, Value::Undefined) && !g.is_callable() {
            return Err(i.throw("TypeError", "Getter must be a function"));
        }
    }
    if let Some(s) = &set {
        if !matches!(s, Value::Undefined) && !s.is_callable() {
            return Err(i.throw("TypeError", "Setter must be a function"));
        }
    }
    Ok(PartialDesc {
        value,
        get,
        set,
        writable,
        enumerable,
        configurable,
    })
}

/// Intrinsic Object.defineProperty, also used by native host property definitions.
pub(crate) fn object_define_property(
    i: &mut Interp,
    target: Value,
    property: Value,
    descriptor: Value,
) -> Result<Value, Value> {
    let o = match target {
        Value::Obj(o) => o,
        _ => {
            return Err(i.make_error("TypeError", "Object.defineProperty called on non-object"));
        }
    };
    let key = ab(i.to_property_key(&property))?;
    if let Some((target, handler)) = proxy_pair(i, &Value::Obj(o.clone())) {
        if !ab(proxy_define_property(
            i,
            &target,
            &handler,
            &key,
            &descriptor,
        ))? {
            if vm_context::is_vm_handler(&handler) {
                return Err(i.make_error(
                    "TypeError",
                    format!(
                        "Cannot redefine property: {}",
                        vm_context::key_display(i, &key)
                    ),
                ));
            }
            return Err(i.make_error("TypeError", "proxy defineProperty returned a falsish value"));
        }
        return Ok(Value::Obj(o));
    }
    if !ab(define_own_property(i, &o, &key, &descriptor))? {
        let shown = vm_context::key_display(i, &key);
        return Err(i.make_error("TypeError", format!("Cannot redefine property: {shown}")));
    }
    Ok(Value::Obj(o))
}

fn opt_norm(v: Option<Value>) -> Option<Value> {
    v.filter(|x| !matches!(x, Value::Undefined))
}

/// OrdinaryDefineOwnProperty with the non-configurable / non-extensible invariant checks.
/// Deferred-namespace trigger for builtin MOP entry points (`None` key = key-less operations
/// like [[OwnPropertyKeys]], which always trigger).
fn defer_trigger_v(i: &mut Interp, v: &Value, key: Option<&str>) -> Result<(), Value> {
    if let Value::Obj(o) = v {
        ab(i.defer_trigger(o, key))?;
    }
    Ok(())
}

fn define_own_property(i: &mut Interp, o: &Gc, key: &str, desc: &Value) -> Result<bool, Abrupt> {
    #[cfg(feature = "embed")]
    if i.is_window_proxy(o) {
        let key_value = i
            .sym_from_key(key)
            .unwrap_or_else(|| Value::from_string(key.to_owned()));
        let operation = crate::embed_realms::WindowProxyOperation::DefineOwnProperty {
            key: key_value,
            descriptor: desc.clone(),
        };
        let Some(decision) = i.window_proxy_decision(o, operation)? else {
            unreachable!("WindowProxy registry entry disappeared during operation")
        };
        return match decision {
            crate::embed_realms::WindowProxyDecision::Handled(
                crate::embed_realms::WindowProxyResult::DefineOwnProperty(success),
            ) => Ok(success),
            crate::embed_realms::WindowProxyDecision::Handled(_) => Err(i.throw(
                "TypeError",
                "WindowProxy policy returned a result for the wrong operation",
            )),
            crate::embed_realms::WindowProxyDecision::Forward(forward) => {
                if crate::value::canonical_index(key).is_some() {
                    return Ok(false);
                }
                let target = forward
                    .target
                    .as_obj()
                    .ok_or_else(|| i.throw("TypeError", "WindowProxy target is not an object"))?;
                define_own_property(i, target, key, desc)
            }
        };
    }
    i.defer_trigger(o, Some(key))?;
    let d = build_partial(i, desc)?;
    // ArgumentsExoticObject [[DefineOwnProperty]]: sync the live parameter value into the
    // ordinary property first; after a successful ordinary define, a plain value write goes
    // through the map, and only an accessor or writable:false severs the alias.
    let args_ptr = Gc::as_ptr(o) as usize;
    let mapped = i.mapped_arg_name(args_ptr, key).is_some();
    if mapped {
        if let Some(cur) = i.mapped_arg_value(args_ptr, key) {
            if let Some(p) = o.borrow_mut().props.get_mut(key) {
                p.set_value(cur);
            }
        }
        let allowed = define_own_property_ordinary(i, o, key, &d)?;
        if !allowed {
            return Ok(false);
        }
        if d.is_accessor() {
            i.unmap_argument(args_ptr, key);
        } else {
            if let Some(v) = d.value.clone() {
                i.mapped_arg_write(args_ptr, key, v);
            }
            if d.writable == Some(false) {
                i.unmap_argument(args_ptr, key);
            }
        }
        return Ok(true);
    }
    define_own_property_ordinary(i, o, key, &d)
}

fn define_own_property_ordinary(
    i: &mut Interp,
    o: &Gc,
    key: &str,
    d: &PartialDesc,
) -> Result<bool, Abrupt> {
    #[cfg(feature = "embed")]
    crate::embed_convert::retain_identity_receiver(i, &Value::Obj(o.clone()));
    // A defineProperty can rewrite attributes (data → accessor, writable → false) without a
    // structural change: invalidate what was proven of a prototype chain with this object in it.
    // Every such proof marks the objects it is about.
    if o.borrow().props.is_marked_proto() {
        crate::value::bump_proto_epoch();
    }
    // A split view becomes an ordinary Array before any define.
    i.materialize(o);
    let d = d.clone();
    // Module namespace [[DefineOwnProperty]]: a String key is only redefinable to a descriptor that
    // matches the export's fixed shape (writable, enumerable, non-configurable, same value); adding
    // a new String key fails. Symbol keys fall through to the ordinary algorithm.
    let ptr = Gc::as_ptr(o) as usize;
    if i.is_namespace(ptr) && !Interp::is_sym_key(key) {
        return match i.namespace_own_property(ptr, key) {
            Some(res) => {
                let cur = res?;
                let ok = d.configurable != Some(true)
                    && d.enumerable != Some(false)
                    && !d.is_accessor()
                    && d.writable != Some(false)
                    && match &d.value {
                        Some(v) => same_value(v, &cur.value()),
                        None => true,
                    };
                Ok(ok)
            }
            None => Ok(false),
        };
    }
    // TypedArray integer-index [[DefineOwnProperty]]: a valid in-range index accepts only a
    // configurable+enumerable+writable data descriptor and writes the value; a canonical-numeric
    // non-index can't be defined; both never touch the property map.
    if let Some(info) = ta_info(i, o) {
        match i.ta_index_kind(&info, key) {
            crate::value::TaIndex::Element(idx) => {
                if d.is_accessor()
                    || d.configurable == Some(false)
                    || d.enumerable == Some(false)
                    || d.writable == Some(false)
                {
                    return Ok(false);
                }
                if let Some(v) = d.value.clone() {
                    i.ta_store(&info, idx, &v)?;
                }
                return Ok(true);
            }
            crate::value::TaIndex::Exotic => return Ok(false),
            crate::value::TaIndex::Ordinary => {}
        }
    }
    let is_array = matches!(o.borrow().exotic, crate::value::Exotic::Array);
    // Array exotic [[DefineOwnProperty]]: `length` and array indices have special rules.
    if is_array && key == "length" {
        return array_set_length(i, o, &d);
    }
    let array_index = if is_array {
        key.parse::<u32>().ok().filter(|&n| n < 4294967295)
    } else {
        None
    };
    if let Some(idx) = array_index {
        // Adding an index at or past a non-writable `length` is rejected.
        let len = i.array_length(o);
        if idx as usize >= len
            && !o
                .borrow()
                .props
                .get("length")
                .map(|p| p.writable())
                .unwrap_or(true)
        {
            return Ok(false);
        }
    }
    let existing = o.borrow().props.get(key).map(|p| p.clone());

    let mut cur = match existing {
        None => {
            if !o.borrow().extensible {
                return Ok(false);
            }
            let prop = if d.is_accessor() {
                Property::accessor_prop(
                    opt_norm(d.get),
                    opt_norm(d.set),
                    d.enumerable.unwrap_or(false),
                    d.configurable.unwrap_or(false),
                )
            } else {
                Property::data(
                    d.value.unwrap_or(Value::Undefined),
                    d.writable.unwrap_or(false),
                    d.enumerable.unwrap_or(false),
                    d.configurable.unwrap_or(false),
                )
            };
            o.borrow_mut().props.insert(key, prop);
            grow_array_length(i, o, array_index);
            return Ok(true);
        }
        Some(p) => p,
    };
    // Redefining an existing property: a non-configurable property restricts what may change.
    if !cur.configurable() {
        if d.configurable == Some(true) {
            return Ok(false);
        }
        if let Some(e) = d.enumerable {
            if e != cur.enumerable() {
                return Ok(false);
            }
        }
        if d.is_accessor() != cur.accessor() && (d.is_accessor() || d.is_data()) {
            return Ok(false);
        }
        if cur.accessor() {
            if let Some(g) = &d.get {
                if !same_value(g, cur.getter().unwrap_or(&Value::Undefined)) {
                    return Ok(false);
                }
            }
            if let Some(s) = &d.set {
                if !same_value(s, cur.setter().unwrap_or(&Value::Undefined)) {
                    return Ok(false);
                }
            }
        } else if !cur.writable() {
            if d.writable == Some(true) {
                return Ok(false);
            }
            if let Some(v) = &d.value {
                if !same_value(v, &cur.value()) {
                    return Ok(false);
                }
            }
        }
    }
    // Apply the present fields.
    if d.is_accessor() {
        cur.set_accessor(true);
        cur.set_value(Value::Undefined);
        cur.set_writable(false);
        if let Some(g) = d.get {
            cur.set_getter(opt_norm(Some(g)));
        }
        if let Some(s) = d.set {
            cur.set_setter(opt_norm(Some(s)));
        }
    } else if d.is_data() || !cur.accessor() {
        if cur.accessor() {
            cur.clear_accessors();
            cur.set_accessor(false);
            cur.set_value(Value::Undefined);
            cur.set_writable(false);
        }
        if let Some(v) = d.value {
            cur.set_value(v);
        }
        if let Some(w) = d.writable {
            cur.set_writable(w);
        }
    }
    if let Some(e) = d.enumerable {
        cur.set_enumerable(e);
    }
    if let Some(c) = d.configurable {
        cur.set_configurable(c);
    }
    o.borrow_mut().props.insert(key, cur);
    grow_array_length(i, o, array_index);
    Ok(true)
}

/// After defining an array index, grow `length` to `index + 1` if the index reached past the end.
fn grow_array_length(i: &mut Interp, o: &Gc, array_index: Option<u32>) {
    if let Some(idx) = array_index {
        if idx as usize >= i.array_length(o) {
            let writable = o
                .borrow()
                .props
                .get("length")
                .map(|p| p.writable())
                .unwrap_or(true);
            o.borrow_mut().props.insert(
                "length",
                Property::data(Value::Num((idx as f64) + 1.0), writable, false, false),
            );
        }
    }
}

/// Array exotic `length` define: validate the new length is a valid uint32, honor a non-writable
/// `length`, and drop the now-out-of-range index properties.
fn array_set_length(i: &mut Interp, o: &Gc, d: &PartialDesc) -> Result<bool, Abrupt> {
    let new_len = match &d.value {
        None => {
            // `length` is a non-configurable, non-enumerable data property.
            if d.is_accessor()
                || matches!(d.configurable, Some(true))
                || matches!(d.enumerable, Some(true))
            {
                return Ok(false);
            }
            let len_writable = o
                .borrow()
                .props
                .get("length")
                .map(|p| p.writable())
                .unwrap_or(true);
            // No value: only a writable change.
            if let Some(w) = d.writable {
                if !len_writable && w {
                    return Ok(false); // can't make a non-writable length writable again
                }
                let cur = i.array_length(o) as f64;
                o.borrow_mut()
                    .props
                    .insert("length", Property::data(Value::Num(cur), w, false, false));
            }
            return Ok(true);
        }
        Some(v) => {
            // ArraySetLength coerces first — ToUint32(value) then ToNumber(value), both
            // observable — and a mismatch (fraction, negative, ≥ 2^32) is a RangeError before
            // any attribute validation.
            let n1 = i.to_number(v)?;
            let new_len: u32 = if n1.is_nan() || n1.is_infinite() || n1 == 0.0 {
                0
            } else {
                (n1.trunc() as i64 as u64 & 0xFFFF_FFFF) as u32
            };
            let number_len = i.to_number(v)?;
            let same = if number_len == 0.0 {
                new_len == 0
            } else {
                (new_len as f64) == number_len
            };
            if !same {
                return Err(i.throw("RangeError", "Invalid array length"));
            }
            new_len as usize
        }
    };
    // Now the ordinary-define validation against the current `length`.
    if d.is_accessor() || matches!(d.configurable, Some(true)) || matches!(d.enumerable, Some(true))
    {
        return Ok(false);
    }
    let len_writable = o
        .borrow()
        .props
        .get("length")
        .map(|p| p.writable())
        .unwrap_or(true);
    let old_len = i.array_length(o);
    if !len_writable && (new_len != old_len || matches!(d.writable, Some(true))) {
        return Ok(false);
    }
    let writable = d.writable.unwrap_or(len_writable);
    if new_len < old_len {
        // ArraySetLength deletes elements from the top down; a non-configurable element blocks the
        // shrink, so length only drops to just past it and the operation reports failure.
        let mut indices: Vec<usize> = o
            .borrow()
            .props
            .keys()
            .iter()
            .filter_map(|k| k.parse::<usize>().ok())
            .filter(|&idx| idx >= new_len)
            .collect();
        indices.sort_unstable_by(|a, b| b.cmp(a));
        for idx in indices {
            let configurable = o
                .borrow()
                .props
                .get(&idx.to_string())
                .map(|p| p.configurable())
                .unwrap_or(true);
            if configurable {
                o.borrow_mut().props.remove(&idx.to_string());
            } else {
                // Stop here: length settles at idx+1; length stays writable unless explicitly frozen.
                o.borrow_mut().props.insert(
                    "length",
                    Property::data(Value::Num((idx + 1) as f64), writable, false, false),
                );
                return Ok(false);
            }
        }
    }
    o.borrow_mut().props.insert(
        "length",
        Property::data(Value::Num(new_len as f64), writable, false, false),
    );
    Ok(true)
}

pub(crate) fn same_value_pub(a: &Value, b: &Value) -> bool {
    same_value(a, b)
}
/// ToObject on a primitive (for sloppy-mode `this` coercion). Objects pass through.
pub(crate) fn box_primitive_pub(i: &mut Interp, v: Value) -> Value {
    box_primitive(i, v)
}
fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Num(x), Value::Num(y)) => {
            if x.is_nan() && y.is_nan() {
                return true;
            }
            if *x == 0.0 && *y == 0.0 {
                return x.is_sign_negative() == y.is_sign_negative();
            }
            x == y
        }
        (Value::Undefined, Value::Undefined) => true,
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::BigInt(x), Value::BigInt(y)) => x == y,
        (Value::Sym(x), Value::Sym(y)) => Rc::ptr_eq(x, y),
        (Value::Obj(x), Value::Obj(y)) => Gc::ptr_eq(x, y),
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------
// Array
// ---------------------------------------------------------------------------------------------

fn install_array(it: &mut Interp) {
    let ap = it.array_proto.clone();
    ap.borrow().props.mark_array();
    ap.borrow_mut().exotic = Exotic::Array;
    ap.borrow_mut().props.insert(
        "length",
        Property::data(Value::Num(0.0), true, false, false),
    );
    // %Array.prototype% [@@unscopables]: a null-prototype object naming the `with`-transparent
    // methods; { writable: false, enumerable: false, configurable: true }.
    if let Some(key) = well_known_key(it, "unscopables") {
        let un = Object::new(None);
        for name in [
            "at",
            "copyWithin",
            "entries",
            "fill",
            "find",
            "findIndex",
            "findLast",
            "findLastIndex",
            "flat",
            "flatMap",
            "includes",
            "keys",
            "toReversed",
            "toSorted",
            "toSpliced",
            "values",
        ] {
            un.borrow_mut()
                .props
                .insert(name, Property::data(Value::Bool(true), true, true, true));
        }
        ap.borrow_mut()
            .props
            .insert(key, Property::data(Value::Obj(un), false, false, true));
    }

    it.def_method(&ap, "push", 1, nf_array_push);
    it.def_method(&ap, "pop", 0, nf_array_pop);
    install_array_rest(it, &ap);
}

pub(crate) fn nf_array_push(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    let o = arr_to_object(i, &this)?;
    i.materialize(&o);
    // Dense fast path: a plain array whose `length` is a writable own data property and
    // whose tail is exactly the dense frontier appends in place — no key strings, no
    // existence scans, no observable coercions (a whole-number own `length` needs none).
    if matches!(o.borrow().exotic, Exotic::Array)
        && o.borrow().extensible
        && i.ordinary_get_ptr(Gc::as_ptr(&o) as usize)
        && i.array_append_unshadowed(&o)
    {
        let mut b = o.borrow_mut();
        let len = match b.props.length_property() {
            Some(p) if !p.accessor() && p.writable() => match p.value() {
                Value::Num(n) if n.trunc() == n && (0.0..=u32::MAX as f64).contains(&n) => {
                    Some(n as u32)
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(mut len) = len {
            if (len as u64 + args.len() as u64) <= u32::MAX as u64 {
                let mut ok = true;
                for a in args {
                    if b.props.append_element(len, Property::plain(a.clone())) {
                        len += 1;
                    } else {
                        ok = false;
                        break;
                    }
                }
                // Sync length up to what actually landed (partial success still moved it).
                if !matches!(b.props.length_property().map(|p| p.value()),
                             Some(Value::Num(n)) if n == len as f64)
                {
                    let s = b.props.slot_of("length").unwrap();
                    b.props
                        .entry_at_mut(s)
                        .unwrap()
                        .set_value(Value::Num(len as f64));
                }
                if ok {
                    return Ok(Value::Num(len as f64));
                }
            }
        }
    }
    let ov = Value::Obj(o.clone());
    // `push` only writes at the tail, so a huge array-like length is fine (use ToLength, not the
    // engine's materialization cap).
    let mut len = ab(i.to_length(&o))? as u64;
    // The resulting length may not exceed 2^53-1.
    if len + args.len() as u64 > 9007199254740991 {
        return Err(i.make_error("TypeError", "push would exceed the maximum array length"));
    }
    for a in args {
        set_throw(i, &ov, &len.to_string(), a.clone())?;
        len += 1;
    }
    // Generic objects don't auto-track length the way arrays do, so set it explicitly.
    set_throw(i, &ov, "length", Value::Num(len as f64))?;
    Ok(Value::Num(len as f64))
}

pub(crate) fn nf_array_pop(i: &mut Interp, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let o = arr_to_object(i, &this)?;
    i.materialize(&o);
    // Dense fast path (mirror of push's): take the last element straight off the entries
    // tail — no key strings, no hash lookups, and crucially NO shape reset, so the array's
    // inline caches survive a pop (stack-discipline arrays live on push/pop).
    if matches!(o.borrow().exotic, Exotic::Array) && i.ordinary_get_ptr(Gc::as_ptr(&o) as usize) {
        let mut b = o.borrow_mut();
        let len = match b.props.length_property() {
            Some(p) if !p.accessor() && p.writable() => match p.value() {
                Value::Num(n) if n.trunc() == n && (1.0..=u32::MAX as f64).contains(&n) => {
                    Some(n as u32)
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(len) = len {
            if let Some(v) = b.props.pop_last_element(len - 1) {
                let s = b.props.slot_of("length").unwrap();
                b.props
                    .entry_at_mut(s)
                    .unwrap()
                    .set_value(Value::Num((len - 1) as f64));
                return Ok(v);
            }
        }
    }
    let ov = Value::Obj(o.clone());
    // `pop` only touches the last index, so a huge array-like length is fine (use ToLength).
    let len = ab(i.to_length(&o))?;
    if len == 0 {
        set_throw(i, &ov, "length", Value::Num(0.0))?;
        return Ok(Value::Undefined);
    }
    let last = ab(i.get_member(&ov, &(len - 1).to_string()))?;
    delete_or_throw(i, &ov, &(len - 1).to_string())?;
    set_throw(i, &ov, "length", Value::Num((len - 1) as f64))?;
    Ok(last)
}

fn install_array_rest(it: &mut Interp, ap: &Gc) {
    it.def_method(ap, "shift", 0, array_fast::array_shift);
    it.def_method(ap, "unshift", 1, array_fast::array_unshift);
    it.def_method(ap, "slice", 2, array_fast::array_slice);
    it.def_method(ap, "indexOf", 1, array_fast::array_index_of);
    it.def_method(ap, "includes", 1, array_fast::array_includes);
    it.def_method(ap, "join", 1, array_fast::array_join);
    it.def_method(ap, "concat", 1, array_fast::array_concat);
    it.def_method(ap, "forEach", 1, array_fast::array_for_each);
    it.def_method(ap, "map", 1, array_fast::array_map);
    it.def_method(ap, "filter", 1, array_fast::array_filter);
    it.def_method(ap, "reduce", 1, |i, this, args| {
        array_fast::array_reduce(i, this, args, false)
    });
    it.def_method(ap, "reverse", 0, array_fast::array_reverse);
    it.def_method(ap, "toString", 0, |i, this, _args| {
        let ov = Value::Obj(arr_to_object(i, &this)?);
        let join = ab(i.get_member(&ov, "join"))?;
        if join.is_callable() {
            ab(i.call(join, ov, &[]))
        } else {
            // Fall back to the %Object.prototype.toString% INTRINSIC semantics (the live
            // Object.prototype.toString may have been deleted or replaced). IsArray pierces
            // proxies (and throws on a revoked one).
            let builtin = if json_is_array(i, &ov)? {
                "Array"
            } else {
                builtin_tag(i, &ov)
            };
            let tag = match to_string_tag_key(i) {
                Some(key) => match ab(i.get_member(&ov, &key))? {
                    Value::Str(s) => s.to_string(),
                    _ => builtin.to_string(),
                },
                None => builtin.to_string(),
            };
            Ok(Value::str(format!("[object {tag}]")))
        }
    });
    it.def_method(ap, "toLocaleString", 0, |i, this, args| {
        let o = arr_to_object(i, &this)?;
        array_fast::with_join_guard(&o.clone(), || {
        let ov = Value::Obj(o.clone());
        let len = ab(i.checked_array_len(&o))?;
        let mut out = String::new();
        for k in 0..len {
            if k > 0 {
                out.push(',');
            }
            let el = ab(i.get_member(&ov, &k.to_string()))?;
            if !matches!(el, Value::Undefined | Value::Null) {
                // ToString(? Invoke(element, "toLocaleString", « locales, options »)).
                let tls = ab(i.get_member(&el, "toLocaleString"))?;
                if !tls.is_callable() {
                    return Err(i.make_error("TypeError", "toLocaleString is not a function"));
                }
                let s = ab(i.call(tls, el, &[arg(args, 0), arg(args, 1)]))?;
                out.push_str(&ab(i.to_string(&s))?);
            }
        }
        Ok(Value::from_string(out))
        })
    });
    it.def_method(ap, "at", 1, array_fast::array_at);
    it.def_method(ap, "find", 1, |i, this, args| {
        array_find(i, this, args, true, false)
    });
    it.def_method(ap, "findIndex", 1, |i, this, args| {
        array_find(i, this, args, false, false)
    });
    it.def_method(ap, "findLast", 1, |i, this, args| {
        array_find(i, this, args, true, true)
    });
    it.def_method(ap, "findLastIndex", 1, |i, this, args| {
        array_find(i, this, args, false, true)
    });
    it.def_method(ap, "some", 1, |i, this, args| {
        array_some_every(i, this, args, false)
    });
    it.def_method(ap, "every", 1, |i, this, args| {
        array_some_every(i, this, args, true)
    });
    it.def_method(ap, "fill", 1, array_fast::array_fill);
    it.def_method(ap, "lastIndexOf", 1, array_fast::array_last_index_of);
    it.def_method(ap, "flat", 0, array_fast::array_flat);
    it.def_method(ap, "flatMap", 1, array_fast::array_flat_map);
    it.def_method(ap, "splice", 2, array_splice);
    it.def_method(ap, "sort", 1, array_fast::array_sort);
    // ----- change-array-by-copy (return a new Array, leave the receiver untouched) -----
    it.def_method(ap, "toReversed", 0, |i, this, _| {
        let o = arr_to_object(i, &this)?;
        let ov = Value::Obj(o.clone());
        let len = ab(i.checked_array_len(&o))?;
        // Elements are read from the end down (from = len - k - 1) into ascending targets.
        let mut items = ab(i.value_list_with_capacity(len))?;
        for k in 0..len {
            items.push(ab(i.get_member(&ov, &(len - k - 1).to_string()))?);
        }
        Ok(i.make_array(items))
    });
    it.def_method(ap, "toSorted", 1, |i, this, args| {
        // The comparator is validated before the receiver is read.
        let cmp = arg(args, 0);
        if !matches!(cmp, Value::Undefined) && !cmp.is_callable() {
            return Err(i.make_error("TypeError", "comparator is not callable"));
        }
        let o = arr_to_object(i, &this)?;
        let ov = Value::Obj(o.clone());
        let len = ab(i.checked_array_len(&o))?;
        let mut items = ab(i.value_list_with_capacity(len))?;
        for k in 0..len {
            items.push(ab(i.get_member(&ov, &k.to_string()))?);
        }
        merge_sort(i, &mut items, &cmp)?;
        Ok(i.make_array(items))
    });
    it.def_method(ap, "with", 2, |i, this, args| {
        let o = arr_to_object(i, &this)?;
        let ov = Value::Obj(o.clone());
        let len = ab(i.checked_array_len(&o))? as i64;
        // ToIntegerOrInfinity truncates first (so -0.5 → 0), then negatives count from the end.
        let rel = ab(i.to_number(&arg(args, 0)))?;
        let rel = if rel.is_nan() { 0.0 } else { rel.trunc() };
        let idx = if rel < 0.0 {
            len + rel as i64
        } else {
            rel as i64
        };
        if idx < 0 || idx >= len {
            return Err(i.make_error("RangeError", "invalid index"));
        }
        // The replaced index is never read.
        let mut items = Vec::with_capacity(len as usize);
        for k in 0..len {
            if k == idx {
                items.push(arg(args, 1));
            } else {
                items.push(ab(i.get_member(&ov, &k.to_string()))?);
            }
        }
        Ok(i.make_array(items))
    });
    it.def_method(ap, "toSpliced", 2, |i, this, args| {
        let o = arr_to_object(i, &this)?;
        let ov = Value::Obj(o.clone());
        let len = ab(i.to_length(&o))? as u64;
        let start = norm_index(ab(i.to_number(&arg(args, 0)))?, len as i64) as u64;
        // No start → skip 0; start but no deleteCount → delete through the end.
        let del = if args.is_empty() {
            0
        } else if args.len() < 2 {
            len - start
        } else {
            let d = ab(i.to_number(&arg(args, 1)))?;
            let d = if d.is_nan() { 0.0 } else { d.trunc().max(0.0) };
            (d.min((len - start) as f64)) as u64
        };
        let inserts: Vec<Value> = args.iter().skip(2).cloned().collect();
        let new_len = len - del + inserts.len() as u64;
        if new_len > 9007199254740991 {
            return Err(i.make_error("TypeError", "toSpliced result is too long"));
        }
        if new_len as usize > MAX_ARRAY_OP_LEN {
            return Err(i.make_error("RangeError", "array length exceeds engine limit"));
        }
        // The discarded span is never read.
        let mut items = Vec::with_capacity(new_len as usize);
        for k in 0..start {
            items.push(ab(i.get_member(&ov, &k.to_string()))?);
        }
        items.extend(inserts);
        for k in (start + del)..len {
            items.push(ab(i.get_member(&ov, &k.to_string()))?);
        }
        Ok(i.make_array(items))
    });
    it.def_method(ap, "reduceRight", 1, |i, this, args| {
        array_fast::array_reduce(i, this, args, true)
    });
    it.def_method(ap, "copyWithin", 2, |i, this, args| {
        let o = arr_to_object(i, &this)?;
        i.materialize(&o);
        let ov = Value::Obj(o.clone());
        let len = ab(i.to_length(&o))? as i64;
        let target = norm_index(ab(i.to_number(&arg(args, 0)))?, len);
        let start = norm_index(ab(i.to_number(&arg(args, 1)))?, len);
        let end = match arg(args, 2) {
            Value::Undefined => len,
            v => norm_index(ab(i.to_number(&v))?, len),
        };
        // Copy element by element (backwards when the ranges overlap that way), with live
        // HasProperty/Get/Set and DeletePropertyOrThrow for source holes.
        let mut count = (end - start).min(len - target).max(0);
        let (mut from, mut to, dir) = if start < target && target < start + count {
            (start + count - 1, target + count - 1, -1i64)
        } else {
            (start, target, 1i64)
        };
        while count > 0 {
            ab(i.poll_native(count as usize))?;
            let fk = from.to_string();
            let tk = to.to_string();
            if ab(i.js_has_property(&ov, &fk))? {
                let v = ab(i.get_member(&ov, &fk))?;
                set_throw(i, &ov, &tk, v)?;
            } else {
                delete_or_throw(i, &ov, &tk)?;
            }
            from += dir;
            to += dir;
            count -= 1;
        }
        Ok(ov)
    });
    it.def_method(ap, "values", 0, |i, this, _| {
        arr_require_coercible(i, &this)?;
        Ok(make_array_iterator(i, this, 0))
    });
    it.def_method(ap, "keys", 0, |i, this, _| {
        arr_require_coercible(i, &this)?;
        Ok(make_array_iterator(i, this, 1))
    });
    it.def_method(ap, "entries", 0, |i, this, _| {
        arr_require_coercible(i, &this)?;
        Ok(make_array_iterator(i, this, 2))
    });
    // `arr[Symbol.iterator]` is `Array.prototype.values`.
    if let Some(sym) = it.iterator_sym.clone() {
        let values_fn = ap.borrow().props.get("values").map(|p| p.value()).unwrap();
        crate::bytecode::array_destructure::remember_values(it, &values_fn);
        ap.borrow_mut()
            .props
            .insert(Interp::sym_key(&sym), Property::builtin(values_fn));
    }

    let ctor = it.make_native("Array", 1, nf_array_ctor);
    ctor.borrow_mut().props.insert(
        "prototype",
        Property::data(Value::Obj(ap.clone()), false, false, false),
    );
    ap.borrow_mut()
        .props
        .insert("constructor", Property::builtin(Value::Obj(ctor.clone())));
    it.def_method(&ctor, "isArray", 1, nf_array_is_array);
    it.def_method(&ctor, "of", 0, |i, this, args| {
        // If `this` is a constructor, build the result via `new this(len)`; else a plain Array.
        let len = args.len();
        let arr = if is_constructor_value(&this) {
            ab(i.construct(this.clone(), &[Value::Num(len as f64)]))?
        } else {
            i.make_array(Vec::new())
        };
        for (k, v) in args.iter().enumerate() {
            // CreateDataPropertyOrThrow(A, k, v).
            if let Value::Obj(o) = &arr {
                let desc = i.new_object();
                set_data(&desc, "value", v.clone());
                set_data(&desc, "writable", Value::Bool(true));
                set_data(&desc, "enumerable", Value::Bool(true));
                set_data(&desc, "configurable", Value::Bool(true));
                if !ab(define_own_property(i, o, &k.to_string(), &Value::Obj(desc)))? {
                    return Err(i.make_error("TypeError", "Array.of: cannot define property"));
                }
            }
        }
        ab(i.set_member(&arr, "length", Value::Num(len as f64)))?;
        Ok(arr)
    });
    it.def_method(&ctor, "from", 1, |i, this, args| {
        let source = arg(args, 0);
        let mapfn = arg(args, 1);
        let this_arg = arg(args, 2);
        // `Array.from(pristineArrayMapOrSet)` into this realm's %Array%, unmapped: GetMethod,
        // the iteration and the element defines run no user code — one bulk copy (see
        // `bytecode::iter_fast`).
        if matches!(mapfn, Value::Undefined)
            && matches!(&this, Value::Obj(c) if {
                let b = c.borrow();
                matches!(b.call, Callable::Native(f) if f as usize == nf_array_ctor as NativeFn as usize)
                    && matches!(b.props.get("prototype").map(|p| p.value()),
                        Some(Value::Obj(p)) if Gc::ptr_eq(&p, &i.array_proto))
            })
        {
            if let Some(out) = crate::bytecode::iter_fast::values(i, &source) {
                return Ok(i.make_array(out));
            }
        }
        if !matches!(mapfn, Value::Undefined) && !mapfn.is_callable() {
            return Err(i.make_error("TypeError", "Array.from: mapFn is not callable"));
        }
        // GetMethod(items, @@iterator): a throwing getter propagates; non-callable non-nullish
        // is a TypeError.
        let iter_method = match well_known_key(i, "iterator") {
            Some(k) if !matches!(source, Value::Undefined | Value::Null) => {
                ab(i.get_member(&source, &k))?
            }
            _ => Value::Undefined,
        };
        if !matches!(iter_method, Value::Undefined | Value::Null) && !iter_method.is_callable() {
            return Err(i.make_error("TypeError", "@@iterator is not callable"));
        }
        let use_ctor = i.value_is_constructor(&this);
        if iter_method.is_callable() {
            // Iterator path: the target is constructed BEFORE iteration (constructor errors
            // propagate as-is), then elements are defined one at a time; a map/define failure
            // closes the iterator.
            let intrinsic_ctor = matches!(&this, Value::Obj(c) if matches!(
                c.borrow().call,
                Callable::Native(f) if f as usize == nf_array_ctor as NativeFn as usize
            ));
            // A pristine dense Array into the default target, unmapped: iteration runs no JS
            // (intrinsic @@iterator and `next`, plain data elements), so it is one bulk copy.
            // (`this` must be *this* realm's %Array%: another realm's builds its own arrays.)
            let own_realm_ctor = intrinsic_ctor
                && matches!(&this, Value::Obj(c) if matches!(
                    c.borrow().props.get("prototype").map(|p| p.value()),
                    Some(Value::Obj(p)) if Gc::ptr_eq(&p, &i.array_proto)
                ));
            if (!use_ctor || own_realm_ctor) && !mapfn.is_callable() {
                if let Value::Obj(so) = &source {
                    // A pristine split view: the copy is another view of the same pieces.
                    if i.pristine_view_iteration(so) {
                        if let Some(v) = crate::split_view::view_of(so) {
                            return Ok(crate::split_view::make_view(&i.array_proto, v.slice(0, v.len())));
                        }
                    }
                    if i.pristine_array_iteration(so) {
                        if let Some(out) = i.dense_array_values(so) {
                            return Ok(i.make_array(out));
                        }
                    }
                }
            }
            let arr = if use_ctor {
                ab(i.construct(this, &[]))?
            } else {
                i.make_array(Vec::new())
            };
            let iter = ab(i.call(iter_method, source.clone(), &[]))?;
            let next = ab(i.get_member(&iter, "next"))?;
            // A Map/Set iterator driven by its intrinsic `next`: step it in place instead of
            // allocating (and immediately unpacking) a result object per element. A default
            // array target is fresh and unreachable, so its elements are built natively.
            let coll_iter = match (&iter, &next) {
                (Value::Obj(it_obj), Value::Obj(nf))
                    if matches!(
                        nf.borrow().call,
                        Callable::Native(f)
                            if f as usize == collections::map_set_iter_next as NativeFn as usize
                    ) && it_obj.borrow().props.get("__ci_coll").is_some() =>
                {
                    Some(it_obj.clone())
                }
                _ => None,
            };
            let fresh_default = match &arr {
                Value::Obj(a) => {
                    let b = a.borrow();
                    (!use_ctor || intrinsic_ctor)
                        && matches!(b.exotic, Exotic::Array)
                        && b.proto.as_ref().is_some_and(|p| Gc::ptr_eq(p, &i.array_proto))
                        && b.props.get_index(0).is_none()
                }
                _ => false,
            };
            if let (Some(it_obj), true) = (coll_iter, fresh_default) {
                if !mapfn.is_callable() {
                    let out = collections::map_set_iter_drain(i, &it_obj);
                    return Ok(i.make_array(out));
                }
                let mut out: Vec<Value> = Vec::new();
                while let Some(raw) = collections::map_set_iter_step(i, &it_obj) {
                    let v = if mapfn.is_callable() {
                        let k = out.len();
                        let r = i.call(mapfn.clone(), this_arg.clone(), &[raw, Value::Num(k as f64)]);
                        match ab(r) {
                            Ok(v) => v,
                            Err(e) => {
                                i.iterator_close(&iter);
                                return Err(e);
                            }
                        }
                    } else {
                        raw
                    };
                    out.push(v);
                }
                return Ok(i.make_array(out));
            }
            // An intrinsic Array Iterator `next` is stepped without its result object.
            let arr_next = match &next {
                Value::Obj(nf) => match nf.borrow().call {
                    Callable::Native(f) if array_iterator::is_next(f) => Some(f),
                    _ => None,
                },
                _ => None,
            };
            let mut out: Vec<Value> = Vec::new();
            let mut k = 0u64;
            let mut mapper = crate::bytecode::PreparedCall::new(i, mapfn.clone(), this_arg.clone());
            loop {
                let raw = match arr_next {
                    Some(f) => match array_iterator::step_with(i, f, &iter)? {
                        Some(v) => v,
                        None => break,
                    },
                    None => {
                        let res = ab(i.call(next.clone(), iter.clone(), &[]))?;
                        if !matches!(res, Value::Obj(_)) {
                            return Err(
                                i.make_error("TypeError", "iterator result is not an object")
                            );
                        }
                        let done = ab(i.get_member(&res, "done"))?;
                        if i.to_boolean(&done) {
                            break;
                        }
                        ab(i.get_member(&res, "value"))?
                    }
                };
                ab(i.poll_native(k as usize))?;
                ab(i.check_grow(&out))?;
                let step = (|i: &mut Interp| -> Result<(), Value> {
                    let v = if mapfn.is_callable() {
                        ab(mapper.call(i, &mut [raw, Value::Num(k as f64)]))?
                    } else {
                        raw
                    };
                    if fresh_default {
                        // The target is unreachable until returned: build it at the end.
                        out.push(v);
                        Ok(())
                    } else {
                        cdp_or_throw(i, &arr, &k.to_string(), v)
                    }
                })(i);
                if let Err(e) = step {
                    i.iterator_close(&iter);
                    return Err(e);
                }
                k += 1;
            }
            if fresh_default {
                return Ok(i.make_array(out));
            }
            set_length_throw(i, &arr, k as f64)?;
            return Ok(arr);
        }
        // Array-like path: ToObject, read length, construct with «len», then per-index Get
        // (lazily, so mutations during mapping are observed).
        let o = to_object_arg_lazy(i, source.clone(), "Array.from")?;
        let ov = Value::Obj(o.clone());
        let len = ab(i.to_length(&o))?;
        let intrinsic_ctor = matches!(&this, Value::Obj(c) if matches!(
            c.borrow().call,
            Callable::Native(f) if f as usize == nf_array_ctor as NativeFn as usize
        ));
        if !use_ctor || intrinsic_ctor {
            // The default target: `new Array(len)` / ArrayCreate(len) is unobservable apart from
            // its RangeError, and it stays unreachable until returned.
            if len as u64 > 4294967295 {
                return Err(i.make_error("RangeError", "invalid array length"));
            }
            let mut out: Vec<Value> = Vec::with_capacity(len.min(1 << 16));
            let mut mapper = crate::bytecode::PreparedCall::new(i, mapfn.clone(), this_arg.clone());
            for k in 0..len {
                let raw = array_fast::get_elem(i, &o, &ov, k)?;
                ab(i.check_grow(&out))?;
                out.push(if mapfn.is_callable() {
                    ab(mapper.call(i, &mut [raw, Value::Num(k as f64)]))?
                } else {
                    raw
                });
            }
            return Ok(i.make_array(out));
        }
        let arr = if use_ctor {
            ab(i.construct(this, &[Value::Num(len as f64)]))?
        } else {
            if len as u64 > 4294967295 {
                return Err(i.make_error("RangeError", "invalid array length"));
            }
            i.make_array(Vec::new())
        };
        for k in 0..len {
            ab(i.poll_native(k))?;
            let raw = ab(i.get_member(&ov, &k.to_string()))?;
            let v = if mapfn.is_callable() {
                ab(i.call(
                    mapfn.clone(),
                    this_arg.clone(),
                    &[raw, Value::Num(k as f64)],
                ))?
            } else {
                raw
            };
            cdp_or_throw(i, &arr, &k.to_string(), v)?;
        }
        set_length_throw(i, &arr, len as f64)?;
        Ok(arr)
    });
    it.def_method(&ctor, "fromAsync", 1, array_from_async);
    install_species(it, &ctor);
    crate::bytecode::inline_callback::record_intrinsics(it, ap, &ctor);
    set_builtin(&it.global, "Array", Value::Obj(ctor));
}

pub(crate) fn nf_array_ctor(i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let a = if args.len() == 1 && matches!(args[0], Value::Num(_)) {
        // `new Array(len)` sets length without materializing elements; the length setter
        // validates that it is a valid uint32 (else RangeError: Invalid array length).
        let a = i.make_array(Vec::new());
        ab(i.set_member(&a, "length", args[0].clone()))?;
        a
    } else {
        i.make_array(args.to_vec())
    };
    // GetPrototypeFromConstructor: a subclass / cross-realm new.target redirects the
    // instance prototype (falling back to new.target's realm's %Array.prototype%).
    if i.flags.constructing {
        let nt = i.new_target.clone();
        if let Value::Obj(_) = &nt {
            let proto = match ab(i.get_member(&nt, "prototype"))? {
                Value::Obj(p) => Some(p),
                _ => ctor_realm_proto(i, &nt, "Array")?,
            };
            if let (Value::Obj(o), Some(p)) = (&a, proto) {
                if !Gc::ptr_eq(&p, &i.array_proto) {
                    o.borrow_mut().proto = Some(p);
                }
            }
        }
    }
    Ok(a)
}

fn array_find(
    i: &mut Interp,
    this: Value,
    args: &[Value],
    want_value: bool,
    from_last: bool,
) -> Result<Value, Value> {
    array_fast::array_find_impl(i, this, args, want_value, from_last)
}

fn array_some_every(
    i: &mut Interp,
    this: Value,
    args: &[Value],
    every: bool,
) -> Result<Value, Value> {
    array_fast::array_some_every_impl(i, this, args, every)
}

fn array_splice(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    array_fast::array_splice_impl(i, this, args)
}

fn merge_sort(i: &mut Interp, items: &mut Vec<Value>, cmp: &Value) -> Result<(), Value> {
    array_fast::sort_values(i, items, cmp)
}

/// A native that returns its `this` — the `@@iterator` of an iterator object is itself.
pub(crate) fn return_this(_i: &mut Interp, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(this)
}

fn install_iterator(it: &mut Interp) {
    // %IteratorPrototype%: the common prototype of all built-in iterators; `[@@iterator]()` is the
    // identity function so an iterator is itself iterable.
    let proto = Object::new(Some(it.object_proto.clone()));
    it.extra_protos.insert("%IteratorPrototype%", proto.clone());
    if let Some(sym) = it.iterator_sym.clone() {
        let f = it.make_native("[Symbol.iterator]", 0, return_this);
        proto
            .borrow_mut()
            .props
            .insert(Interp::sym_key(&sym), Property::builtin(Value::Obj(f)));
    }
    // Iterator-helper methods on %IteratorPrototype%.
    it.def_method(&proto, "map", 1, |i, t, a| {
        make_iter_helper(i, t, "map", arg(a, 0))
    });
    it.def_method(&proto, "filter", 1, |i, t, a| {
        make_iter_helper(i, t, "filter", arg(a, 0))
    });
    it.def_method(&proto, "take", 1, |i, t, a| {
        make_iter_helper(i, t, "take", arg(a, 0))
    });
    it.def_method(&proto, "drop", 1, |i, t, a| {
        make_iter_helper(i, t, "drop", arg(a, 0))
    });
    it.def_method(&proto, "flatMap", 1, |i, t, a| {
        make_iter_helper(i, t, "flatMap", arg(a, 0))
    });
    it.def_method(&proto, "chunks", 1, |i, t, a| {
        make_chunking_helper(i, t, false, arg(a, 0), Value::Undefined)
    });
    it.def_method(&proto, "windows", 1, |i, t, a| {
        make_chunking_helper(i, t, true, arg(a, 0), arg(a, 1))
    });
    it.def_method(&proto, "includes", 1, |i, this, a| {
        require_iterator_object(i, &this)?;
        // skippedElements: undefined → 0, else an integral Number or ±Infinity (no coercion,
        // TypeError); negative or finite above 2^53 - 1 is a RangeError. A failure closes the
        // receiver without reading its `next`.
        let to_skip = match arg(a, 1) {
            Value::Undefined => Ok(0.0),
            Value::Num(n) if n.is_infinite() || n.trunc() == n => {
                if n < 0.0 || (n.is_finite() && n > 9007199254740991.0) {
                    Err("RangeError")
                } else {
                    Ok(n)
                }
            }
            _ => Err("TypeError"),
        };
        let to_skip = match to_skip {
            Ok(n) => n,
            Err(ty) => {
                i.iterator_close(&this);
                return Err(i.make_error(ty, "invalid skippedElements"));
            }
        };
        let search = arg(a, 0);
        let next = ab(i.get_member(&this, "next"))?;
        let mut skipped = 0.0;
        while let Some(v) = step_iter_with(i, &this, &next)? {
            if skipped < to_skip {
                skipped += 1.0;
            } else if same_value_zero(&v, &search) {
                ab(i.iterator_close_normal(&this))?;
                return Ok(Value::Bool(true));
            }
        }
        Ok(Value::Bool(false))
    });
    it.def_method(&proto, "join", 1, |i, this, a| {
        require_iterator_object(i, &this)?;
        // The separator is coerced before `next` is read; a throwing coercion (of it or of an
        // element) closes the iterator, iterator-protocol errors don't.
        let sep = match arg(a, 0) {
            Value::Undefined => ",".to_string(),
            v => match i.to_string(&v) {
                Ok(s) => s.to_string(),
                Err(e) => {
                    i.iterator_close(&this);
                    return Err(crate::interpreter::abrupt_value(e));
                }
            },
        };
        let next = ab(i.get_member(&this, "next"))?;
        let mut parts = Vec::new();
        while let Some(v) = step_iter_with(i, &this, &next)? {
            parts.push(match v {
                Value::Undefined | Value::Null => String::new(),
                other => match i.to_string(&other) {
                    Ok(s) => s.to_string(),
                    Err(e) => {
                        i.iterator_close(&this);
                        return Err(crate::interpreter::abrupt_value(e));
                    }
                },
            });
        }
        let out = parts.join(&sep);
        Ok(Value::from_string(
            crate::jstr::canonicalize(&out).unwrap_or(out),
        ))
    });
    it.def_method(&proto, "toArray", 0, |i, this, _| {
        require_iterator_object(i, &this)?;
        let next = ab(i.get_member(&this, "next"))?;
        let mut out = Vec::new();
        while let Some(v) = step_iter_with(i, &this, &next)? {
            out.push(v);
        }
        Ok(i.make_array(out))
    });
    it.def_method(&proto, "forEach", 1, |i, this, a| {
        require_iterator_object(i, &this)?;
        let f = arg(a, 0);
        if !f.is_callable() {
            // Closes the underlying iterator without reading `next`; the TypeError wins.
            i.iterator_close(&this);
            return Err(i.make_error(
                "TypeError",
                "Iterator.prototype.forEach argument is not callable",
            ));
        }
        let next = ab(i.get_member(&this, "next"))?;
        let mut k = 0.0;
        while let Some(v) = step_iter_with(i, &this, &next)? {
            if let Err(e) = i.call(f.clone(), Value::Undefined, &[v, Value::Num(k)]) {
                i.iterator_close(&this);
                return Err(crate::interpreter::abrupt_value(e));
            }
            k += 1.0;
        }
        Ok(Value::Undefined)
    });
    it.def_method(&proto, "reduce", 1, |i, this, a| {
        require_iterator_object(i, &this)?;
        let f = arg(a, 0);
        if !f.is_callable() {
            // Closes the underlying iterator without reading `next`; the TypeError wins.
            i.iterator_close(&this);
            return Err(i.make_error("TypeError", "reducer is not callable"));
        }
        let next = ab(i.get_member(&this, "next"))?;
        let mut acc;
        let mut k = 0.0;
        if a.len() >= 2 {
            acc = arg(a, 1);
        } else {
            acc = match step_iter_with(i, &this, &next)? {
                Some(v) => v,
                None => {
                    return Err(i.make_error(
                        "TypeError",
                        "Reduce of empty iterator with no initial value",
                    ));
                }
            };
            k = 1.0;
        }
        while let Some(v) = step_iter_with(i, &this, &next)? {
            acc = match i.call(f.clone(), Value::Undefined, &[acc, v, Value::Num(k)]) {
                Ok(r) => r,
                Err(e) => {
                    i.iterator_close(&this);
                    return Err(crate::interpreter::abrupt_value(e));
                }
            };
            k += 1.0;
        }
        Ok(acc)
    });
    it.def_method(&proto, "some", 1, |i, t, a| iter_some_every(i, t, a, true));
    it.def_method(&proto, "every", 1, |i, t, a| {
        iter_some_every(i, t, a, false)
    });
    it.def_method(&proto, "find", 1, |i, this, a| {
        require_iterator_object(i, &this)?;
        let f = arg(a, 0);
        if !f.is_callable() {
            // Closes the underlying iterator without reading `next`; the TypeError wins.
            i.iterator_close(&this);
            return Err(i.make_error("TypeError", "predicate is not callable"));
        }
        let next = ab(i.get_member(&this, "next"))?;
        let mut k = 0.0;
        while let Some(v) = step_iter_with(i, &this, &next)? {
            let r = match i.call(f.clone(), Value::Undefined, &[v.clone(), Value::Num(k)]) {
                Ok(r) => r,
                Err(e) => {
                    i.iterator_close(&this);
                    return Err(crate::interpreter::abrupt_value(e));
                }
            };
            if i.to_boolean(&r) {
                ab(i.iterator_close_normal(&this))?;
                return Ok(v);
            }
            k += 1.0;
        }
        Ok(Value::Undefined)
    });

    // Iterator.prototype[@@dispose]: close the iterator (calls its return method).
    if let Some(key) = well_known_key(it, "dispose") {
        let disp = it.make_native("[Symbol.dispose]", 0, |i, this, _a| {
            i.iterator_close(&this);
            Ok(Value::Undefined)
        });
        proto
            .borrow_mut()
            .props
            .insert(key, Property::builtin(Value::Obj(disp)));
    }

    // %WrapForValidIteratorPrototype%: the prototype of Iterator.from's wrappers.
    {
        let wrap_proto = Object::new(Some(proto.clone()));
        fn wrap_slot(this: &Value, key: &str) -> Option<Value> {
            // [[Iterated]] internal-slot access: read own properties directly (no observable get).
            let o = this.as_obj()?;
            let v = o.borrow().props.get(key).map(|p| p.value());
            v.filter(|v| !matches!(v, Value::Undefined))
        }
        it.def_method(&wrap_proto, "next", 0, |i, this, _a| {
            let Some(iter) = wrap_slot(&this, "__wrap_iter") else {
                return Err(i.make_error("TypeError", "next called on an incompatible receiver"));
            };
            let nx = wrap_slot(&this, "__wrap_next").unwrap_or(Value::Undefined);
            ab(i.call(nx, iter, &[]))
        });
        it.def_method(&wrap_proto, "return", 0, |i, this, _a| {
            let Some(iter) = wrap_slot(&this, "__wrap_iter") else {
                return Err(i.make_error("TypeError", "return called on an incompatible receiver"));
            };
            // GetMethod(iterator, "return"); its result is returned as-is.
            let rm = ab(i.get_member(&iter, "return"))?;
            if matches!(rm, Value::Undefined | Value::Null) {
                return Ok(iter_result(i, Value::Undefined, true));
            }
            if !rm.is_callable() {
                return Err(i.make_error("TypeError", "iterator return is not callable"));
            }
            ab(i.call(rm, iter, &[]))
        });
        it.extra_protos
            .insert("%WrapForValidIteratorPrototype%", wrap_proto);
    }

    // %IteratorHelperPrototype%: the shared prototype of every map/filter/take/drop/flatMap/
    // chunks/windows helper (so cross-realm helpers interoperate — the methods live here, not per-object).
    {
        let helper_proto = Object::new(Some(proto.clone()));
        it.def_method(&helper_proto, "next", 0, iter_helper_next);
        it.def_method(&helper_proto, "return", 0, iter_helper_return);
        set_to_string_tag(it, &helper_proto, "Iterator Helper");
        it.extra_protos
            .insert("%IteratorHelperPrototype%", helper_proto);
    }

    let ctor = it.make_native("Iterator", 0, |i, t, _a| {
        // Abstract: NewTarget must be present and must not be %Iterator% itself.
        let nt = i.new_target.clone();
        let is_self = match (&nt, i.extra_protos.get("%IteratorCtorMarker%")) {
            (Value::Obj(a), Some(b)) => Gc::ptr_eq(a, b),
            _ => false,
        };
        if !i.flags.constructing || matches!(nt, Value::Undefined) || is_self {
            return Err(i.make_error(
                "TypeError",
                "Abstract class Iterator not directly constructable",
            ));
        }
        // `super()` from a subclass arrives with the instance already created.
        if matches!(t, Value::Obj(_)) {
            return Ok(t);
        }
        // OrdinaryCreateFromConstructor: a newTarget whose `prototype` is not an object falls
        // back to the newTarget realm's %Iterator.prototype%.
        let proto = match ab(i.get_member(&nt, "prototype"))? {
            Value::Obj(p) => Some(p),
            _ => ctor_realm_proto(i, &nt, "%IteratorPrototype%")?
                .or_else(|| i.extra_protos.get("%IteratorPrototype%").cloned()),
        };
        Ok(Value::Obj(Object::new(proto)))
    });
    ctor.borrow_mut().is_constructor = true;
    it.extra_protos.insert("%IteratorCtorMarker%", ctor.clone());
    it.def_method(&ctor, "from", 1, |i, _t, a| {
        let v = arg(a, 0);
        // GetIteratorFlattenable (strings allowed): a string/iterable via @@iterator, or an iterator
        // used directly. If the result already inherits %Iterator.prototype%, return it; else wrap it.
        let iter = get_iterator_flattenable(i, &v, true)?;
        // GetIteratorDirect's `next` get happens before the OrdinaryHasInstance walk, whose
        // [[GetPrototypeOf]] a proxy observes.
        let next = ab(i.get_member(&iter, "next"))?;
        let iter_proto = i.extra_protos.get("%IteratorPrototype%").cloned();
        let mut inherits = false;
        let mut cur = iter.clone();
        loop {
            let p = js_get_prototype_of(i, &cur)?;
            match p {
                Value::Obj(pp) => {
                    if iter_proto.as_ref().is_some_and(|ip| Gc::ptr_eq(&pp, ip)) {
                        inherits = true;
                        break;
                    }
                    cur = Value::Obj(pp);
                }
                _ => break,
            }
        }
        if inherits {
            return Ok(iter);
        }
        // Wrap: a %WrapForValidIteratorPrototype% object forwarding next/return to `iter`.
        let obj = Object::new(
            i.extra_protos
                .get("%WrapForValidIteratorPrototype%")
                .cloned(),
        );
        set_builtin(&obj, "__wrap_iter", iter);
        set_builtin(&obj, "__wrap_next", next);
        Ok(Value::Obj(obj))
    });
    it.def_method(&ctor, "zip", 1, |i, _t, a| iterator_zip(i, a, false));
    it.def_method(&ctor, "zipKeyed", 1, |i, _t, a| iterator_zip(i, a, true));
    it.def_method(&ctor, "concat", 0, |i, _t, a| {
        // Each argument must be an object; capture its @@iterator method now, in order.
        let iter_key = i
            .iterator_sym
            .clone()
            .map(|s| Interp::sym_key(&s))
            .unwrap_or_default();
        let mut items = Vec::new();
        let mut methods = Vec::new();
        for v in a {
            if !matches!(v, Value::Obj(_)) {
                return Err(i.make_error("TypeError", "Iterator.concat argument is not an object"));
            }
            let m = ab(i.get_member(v, &iter_key))?;
            if !m.is_callable() {
                return Err(i.make_error("TypeError", "Iterator.concat argument is not iterable"));
            }
            items.push(v.clone());
            methods.push(m);
        }
        let obj = Object::new(i.extra_protos.get("%IteratorPrototype%").cloned());
        let items_arr = i.make_array(items);
        let methods_arr = i.make_array(methods);
        set_builtin(&obj, "__cc_items", items_arr);
        set_builtin(&obj, "__cc_methods", methods_arr);
        set_builtin(&obj, "__cc_idx", Value::Num(0.0));
        set_builtin(&obj, "__cc_cur", Value::Undefined);
        set_builtin(&obj, "__cc_curnext", Value::Undefined);
        set_builtin(&obj, "__cc_done", Value::Bool(false));
        i.def_method(&obj, "next", 0, concat_next);
        // return() closes the currently-open inner iterator (once), then reports done.
        i.def_method(&obj, "return", 0, |i, this, _a| {
            let running = ab(i.get_member(&this, "__cc_running"))?;
            if i.to_boolean(&running) {
                return Err(
                    i.make_error("TypeError", "Iterator.concat iterator is already running")
                );
            }
            let done = ab(i.get_member(&this, "__cc_done"))?;
            if !i.to_boolean(&done) {
                let o = this.as_obj().unwrap().clone();
                let cur = ab(i.get_member(&this, "__cc_cur"))?;
                if matches!(cur, Value::Obj(_)) {
                    let started = ab(i.get_member(&this, "__cc_gstarted"))?;
                    let started = i.to_boolean(&started);
                    if started {
                        // Suspended at a yield: the close runs in the executing state.
                        set_internal(&o, "__cc_running", Value::Bool(true));
                    } else {
                        set_internal(&o, "__cc_done", Value::Bool(true));
                    }
                    let res = i.iterator_close_normal(&cur);
                    if started {
                        set_internal(&o, "__cc_running", Value::Bool(false));
                        set_internal(&o, "__cc_done", Value::Bool(true));
                    }
                    ab(res)?;
                } else {
                    set_internal(&o, "__cc_done", Value::Bool(true));
                }
            }
            Ok(iter_result(i, Value::Undefined, true))
        });
        if let Some(sym) = i.iterator_sym.clone() {
            let itf = i.make_native("[Symbol.iterator]", 0, return_this);
            obj.borrow_mut()
                .props
                .insert(Interp::sym_key(&sym), Property::builtin(Value::Obj(itf)));
        }
        Ok(Value::Obj(obj))
    });
    ctor.borrow_mut().props.insert(
        "prototype",
        Property::data(Value::Obj(proto.clone()), false, false, false),
    );
    // Iterator.prototype.constructor and [@@toStringTag] are accessor pairs: the getter yields
    // the value; the setter throws for the prototype itself as receiver but defines an own data
    // property on any other receiver (SetterThatIgnoresPrototypeProperties).
    {
        it.extra_protos
            .insert("%IteratorProtoMarker%", proto.clone());
        let getter_ctor = it.make_native("get constructor", 0, |i, _t, _a| {
            Ok(i.global
                .borrow()
                .props
                .get("Iterator")
                .map(|p| p.value())
                .unwrap_or(Value::Undefined))
        });
        let getter_tag = it.make_native("get [Symbol.toStringTag]", 0, |_i, _t, _a| {
            Ok(Value::str("Iterator"))
        });
        let set_ctor = it.make_native("set constructor", 1, |i, this, a| {
            iterator_proto_weird_set(i, this, arg(a, 0), "constructor")
        });
        let set_tag = it.make_native("set [Symbol.toStringTag]", 1, |i, this, a| {
            let key = to_string_tag_key(i).unwrap_or_default();
            iterator_proto_weird_set(i, this, arg(a, 0), &key)
        });
        let acc = |get: Gc, set: Gc| {
            Property::accessor_prop(Some(Value::Obj(get)), Some(Value::Obj(set)), false, true)
        };
        proto
            .borrow_mut()
            .props
            .insert("constructor", acc(getter_ctor, set_ctor));
        if let Some(tag) = to_string_tag_key(it) {
            proto
                .borrow_mut()
                .props
                .insert(tag, acc(getter_tag, set_tag));
        }
    }
    set_builtin(&it.global, "Iterator", Value::Obj(ctor));

    // %ArrayIteratorPrototype%: the intermediate prototype of Array iterators (its own [[Prototype]]
    // is %IteratorPrototype%), so getPrototypeOf(getPrototypeOf(arrIter)) lands on %IteratorPrototype%.
    let arr_iter_proto = Object::new(it.extra_protos.get("%IteratorPrototype%").cloned());
    set_to_string_tag(it, &arr_iter_proto, "Array Iterator");
    let array_next: NativeFn = if std::env::var_os("LUMEN_NO_ARRAY_ITERATOR_STATE").is_some() {
        array_iterator::baseline
    } else {
        array_iterator::fast
    };
    it.def_method(&arr_iter_proto, "next", 0, array_next);
    crate::bytecode::array_destructure::remember_next(it, &arr_iter_proto);
    crate::bytecode::array_iterator_step::install(it);
    it.extra_protos
        .insert("%ArrayIteratorPrototype%", arr_iter_proto);

    // %StringIteratorPrototype%: the prototype of `String.prototype[@@iterator]()` iterators, which
    // walk the string lazily by code point.
    let str_iter_proto = Object::new(it.extra_protos.get("%IteratorPrototype%").cloned());
    set_to_string_tag(it, &str_iter_proto, "String Iterator");
    it.def_method(&str_iter_proto, "next", 0, string_iter_next);
    it.extra_protos
        .insert("%StringIteratorPrototype%", str_iter_proto);

    // %RegExpStringIteratorPrototype%: the prototype of the iterator returned by
    // `RegExp.prototype[@@matchAll]` and `String.prototype.matchAll`.
    let rsi_proto = Object::new(it.extra_protos.get("%IteratorPrototype%").cloned());
    set_to_string_tag(it, &rsi_proto, "RegExp String Iterator");
    it.def_method(&rsi_proto, "next", 0, regexp_string_iterator_next);
    it.extra_protos
        .insert("%RegExpStringIteratorPrototype%", rsi_proto);

    // %AsyncIteratorPrototype%: [@@asyncIterator]() returns this, plus [@@asyncDispose] (which calls
    // the iterator's return()). The prototype of every built-in async iterator.
    let async_iter_proto = Object::new(Some(it.object_proto.clone()));
    if let Some(k) = well_known_key(it, "asyncIterator") {
        let f = it.make_native("[Symbol.asyncIterator]", 0, return_this);
        async_iter_proto
            .borrow_mut()
            .props
            .insert(k, Property::builtin(Value::Obj(f)));
    }
    if let Some(k) = well_known_key(it, "asyncDispose") {
        let f = it.make_native("[Symbol.asyncDispose]", 0, async_dispose_via_return);
        async_iter_proto
            .borrow_mut()
            .props
            .insert(k, Property::builtin(Value::Obj(f)));
    }
    it.extra_protos
        .insert("%AsyncIteratorPrototype%", async_iter_proto.clone());

    // %GeneratorPrototype% (proto %IteratorPrototype%) and %AsyncGeneratorPrototype% (proto
    // %AsyncIteratorPrototype%): the [[Prototype]] of a generator function's `.prototype`, carrying
    // next/return/throw (which brand-check the receiver via the generators table).
    let gen_proto = Object::new(it.extra_protos.get("%IteratorPrototype%").cloned());
    set_to_string_tag(it, &gen_proto, "Generator");
    it.def_method(&gen_proto, "next", 1, generator_next);
    it.def_method(&gen_proto, "return", 1, generator_return);
    it.def_method(&gen_proto, "throw", 1, generator_throw);
    // %Generator% (= %GeneratorFunction.prototype%) .prototype === %GeneratorPrototype%, and the
    // latter's .constructor points back — both { writable: false, enumerable: false, configurable: true }.
    link_generator_proto(it, "%GeneratorFunction.prototype%", &gen_proto);
    it.extra_protos.insert("%GeneratorPrototype%", gen_proto);
    let async_gen_proto = Object::new(Some(async_iter_proto));
    set_to_string_tag(it, &async_gen_proto, "AsyncGenerator");
    it.def_method(&async_gen_proto, "next", 1, async_generator_next);
    it.def_method(&async_gen_proto, "return", 1, async_generator_return);
    it.def_method(&async_gen_proto, "throw", 1, async_generator_throw);
    link_generator_proto(it, "%AsyncGeneratorFunction.prototype%", &async_gen_proto);
    it.extra_protos
        .insert("%AsyncGeneratorPrototype%", async_gen_proto);
}

/// Wire the `.prototype` ↔ `.constructor` pair between a `%(Async)GeneratorFunction.prototype%`
/// intrinsic (`%Generator%`/`%AsyncGenerator%`) and its instance prototype.
fn link_generator_proto(it: &mut Interp, gen_ctor_key: &str, inst_proto: &Gc) {
    let Some(gen_ctor) = it.extra_protos.get(gen_ctor_key).cloned() else {
        return;
    };
    gen_ctor.borrow_mut().props.insert(
        "prototype",
        Property::data(Value::Obj(inst_proto.clone()), false, false, true),
    );
    inst_proto.borrow_mut().props.insert(
        "constructor",
        Property::data(Value::Obj(gen_ctor), false, false, true),
    );
}

/// %AsyncIteratorPrototype%[@@asyncDispose]: return a promise that runs the iterator's `return()`
/// (if any) and resolves to undefined.
fn async_dispose_via_return(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    // %AsyncIteratorPrototype%[@@asyncDispose]: every failure — a throwing `return` getter, a
    // throwing call, or a rejected result — surfaces as a rejection of the returned promise, and a
    // fulfilled result is discarded (the promise fulfills with undefined).
    let promise = i.new_promise();
    let ret = match i.get_member(&this, "return") {
        Ok(v) => v,
        Err(e) => {
            let reason = crate::interpreter::abrupt_value(e);
            i.reject_promise(&promise, reason);
            return Ok(promise);
        }
    };
    if !ret.is_callable() {
        i.resolve_promise(&promise, Value::Undefined);
        return Ok(promise);
    }
    // Spec step 6.a: Call(return, O, « ») — no arguments (observable via arguments.length).
    match i.call(ret, this, &[]) {
        Ok(v) => {
            let inner = promise_resolve_value(i, v);
            let on_f = make_bound_len(i, dispose_settle_fulfil, vec![promise.clone()], 1.0);
            let on_r = make_bound_len(i, dispose_settle_reject, vec![promise.clone()], 1.0);
            i.promise_then(&inner, on_f, on_r);
        }
        Err(e) => {
            let reason = crate::interpreter::abrupt_value(e);
            i.reject_promise(&promise, reason);
        }
    }
    Ok(promise)
}

/// Reaction for [@@asyncDispose]: the awaited `return()` result fulfilled — fulfil the dispose
/// promise (`args[0]`) with undefined, dropping the value.
fn dispose_settle_fulfil(i: &mut Interp, _t: Value, args: &[Value]) -> Result<Value, Value> {
    i.resolve_promise(&arg(args, 0), Value::Undefined);
    Ok(Value::Undefined)
}

/// Reaction for [@@asyncDispose]: the awaited `return()` result rejected — reject the dispose
/// promise (`args[0]`) with the same reason (`args[1]`).
fn dispose_settle_reject(i: &mut Interp, _t: Value, args: &[Value]) -> Result<Value, Value> {
    i.reject_promise(&arg(args, 0), arg(args, 1));
    Ok(Value::Undefined)
}

/// CreateRegExpStringIterator: a lazy iterator over a regex's matches in a string. Its state lives in
/// internal properties; `next` drives it via RegExpExec.
fn create_regexp_string_iterator(
    i: &Interp,
    matcher: Value,
    s: Rc<str>,
    global: bool,
    unicode: bool,
) -> Value {
    let obj = Object::new(
        i.extra_protos
            .get("%RegExpStringIteratorPrototype%")
            .cloned(),
    );
    set_internal(&obj, "__rsi_regexp", matcher);
    set_internal(&obj, "__rsi_string", Value::Str(s.into()));
    set_internal(&obj, "__rsi_global", Value::Bool(global));
    set_internal(&obj, "__rsi_unicode", Value::Bool(unicode));
    set_internal(&obj, "__rsi_done", Value::Bool(false));
    Value::Obj(obj)
}

fn regexp_string_iterator_next(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let o = match &this {
        Value::Obj(o) if o.borrow().props.contains("__rsi_regexp") => o.clone(),
        _ => return Err(i.make_error("TypeError", "next called on a non-RegExp-String-Iterator")),
    };
    let done = o
        .borrow()
        .props
        .get("__rsi_done")
        .map(|p| matches!(p.value(), Value::Bool(true)))
        .unwrap_or(true);
    if done {
        return Ok(i.iter_result_obj(Value::Undefined, true));
    }
    let r = o.borrow().props.get("__rsi_regexp").unwrap().value();
    let s = match o.borrow().props.get("__rsi_string").map(|p| p.value()) {
        Some(Value::Str(s)) => s,
        _ => crate::lstr::LStr::from(""),
    };
    let global = matches!(
        o.borrow().props.get("__rsi_global").map(|p| p.value()),
        Some(Value::Bool(true))
    );
    let unicode = matches!(
        o.borrow().props.get("__rsi_unicode").map(|p| p.value()),
        Some(Value::Bool(true))
    );
    let m = regexp_exec_abstract(i, &r, s.clone())?;
    if matches!(m, Value::Null) {
        set_internal(&o, "__rsi_done", Value::Bool(true));
        return Ok(i.iter_result_obj(Value::Undefined, true));
    }
    if global {
        let m0_v = ab(i.get_member(&m, "0"))?;
        let m0 = ab(i.to_string(&m0_v))?;
        if m0.is_empty() {
            let li_v = ab(i.get_member(&r, "lastIndex"))?;
            let li = to_length_val(i, &li_v)?;
            let next = advance_string_index(li, &s, unicode);
            ab(i.set_member(&r, "lastIndex", Value::Num(next as f64)))?;
        }
    } else {
        set_internal(&o, "__rsi_done", Value::Bool(true));
    }
    Ok(i.iter_result_obj(m, false))
}

/// `Array.fromAsync(source, mapFn?, thisArg?)`: build an array from a sync/async iterable or an
/// array-like, awaiting each element, and return a promise of the result. lumen drains microtasks
/// synchronously, so the whole thing runs eagerly and settles the returned promise.
fn array_from_async(i: &mut Interp, this: Value, a: &[Value]) -> Result<Value, Value> {
    // Array.fromAsync runs as a genuine async coroutine: it executes synchronously up to the
    // first await, then parks, so concurrent mutations of the input interleave per spec.
    let promise = i.new_promise();
    let source = arg(a, 0);
    let mapfn = arg(a, 1);
    let this_arg = arg(a, 2);
    let body: Box<dyn FnOnce(&mut Interp) -> crate::coroutine::Suspend> = Box::new(
        move |i: &mut Interp| match from_async_body(i, this, source, mapfn, this_arg) {
            Ok(v) => crate::coroutine::Suspend::Done(v),
            Err(e) => crate::coroutine::Suspend::Throw(e),
        },
    );
    let ptr = i as *mut Interp;
    let coro = match crate::coroutine::spawn_coroutine(ptr, crate::coroutine::SendBody(body)) {
        Ok(c) => c,
        Err(_) => {
            // No threads (wasm32): reject the returned promise rather than trapping.
            let e = i.make_error("Error", crate::coroutine::UNSUPPORTED_MSG);
            i.reject_promise(&promise, e);
            return Ok(promise);
        }
    };
    i.park_async_coro(&promise, coro);
    i.drive_async(
        promise.clone(),
        crate::coroutine::Resume::Next(Value::Undefined),
    );
    Ok(promise)
}

/// Await inside the fromAsync coroutine: parks until the value settles.
fn fa_await(i: &mut Interp, v: Value) -> Result<Value, Value> {
    match crate::coroutine::coroutine_await(i, v) {
        crate::coroutine::Resume::Next(x) => Ok(x),
        crate::coroutine::Resume::Throw(e) => Err(e),
        crate::coroutine::Resume::Return(x) => Ok(x),
    }
}

fn from_async_body(
    i: &mut Interp,
    this: Value,
    source: Value,
    mapfn: Value,
    this_arg: Value,
) -> Result<Value, Value> {
    if !matches!(mapfn, Value::Undefined) && !mapfn.is_callable() {
        return Err(i.make_error("TypeError", "Array.fromAsync: mapFn is not callable"));
    }
    let use_ctor = i.value_is_constructor(&this);
    // Prefer @@asyncIterator, then a sync iterator; otherwise treat `source` as array-like.
    // GetMethod: a present-but-non-callable @@asyncIterator/@@iterator is a TypeError.
    let get_method = |i: &mut Interp, key: &str| -> Result<Value, Value> {
        let m = match well_known_key(i, key) {
            Some(k) if !matches!(source, Value::Undefined | Value::Null) => {
                ab(i.get_member(&source, &k))?
            }
            _ => Value::Undefined,
        };
        if matches!(m, Value::Undefined | Value::Null) {
            Ok(Value::Undefined)
        } else if !m.is_callable() {
            Err(i.make_error("TypeError", "iterator method is not callable"))
        } else {
            Ok(m)
        }
    };
    let async_it = get_method(i, "asyncIterator")?;
    let sync_it = if async_it.is_callable() {
        Value::Undefined
    } else {
        get_method(i, "iterator")?
    };
    // AsyncIteratorClose/IteratorClose with a throw completion: errors are swallowed.
    let close_iter = |i: &mut Interp, iter: &Value, is_async: bool| {
        if !is_async {
            i.iterator_close(iter);
            return;
        }
        if let Ok(ret) = i.get_member(iter, "return") {
            if ret.is_callable() {
                if let Ok(r) = i.call(ret, iter.clone(), &[]) {
                    let _ = fa_await(i, r);
                }
            }
        }
    };
    if async_it.is_callable() || sync_it.is_callable() {
        let is_async = async_it.is_callable();
        // A constructor receiver builds the result via `new C()`; else a plain array.
        let arr = if use_ctor {
            ab(i.construct(this.clone(), &[]))?
        } else {
            i.make_array(Vec::new())
        };
        let method = if is_async { async_it } else { sync_it };
        let iter = ab(i.call(method, source.clone(), &[]))?;
        let next = ab(i.get_member(&iter, "next"))?;
        let mut k = 0u64;
        loop {
            // Step errors (next call / result shape / done read) reject without closing.
            let res = ab(i.call(next.clone(), iter.clone(), &[]))?;
            let res = if is_async { fa_await(i, res)? } else { res };
            if !matches!(res, Value::Obj(_)) {
                return Err(i.make_error("TypeError", "iterator result is not an object"));
            }
            let done = ab(i.get_member(&res, "done"))?;
            if i.to_boolean(&done) {
                break;
            }
            let raw = ab(i.get_member(&res, "value"))?;
            // A sync iterator's value is awaited (async-from-sync); an async iterator's value is
            // used as-is. Mapping results are always awaited. Failures close the iterator.
            let step = (|i: &mut Interp| -> Result<Value, Value> {
                let mut v = if is_async { raw } else { fa_await(i, raw)? };
                if mapfn.is_callable() {
                    let mapped =
                        ab(i.call(mapfn.clone(), this_arg.clone(), &[v, Value::Num(k as f64)]))?;
                    v = fa_await(i, mapped)?;
                }
                Ok(v)
            })(i);
            let v = match step {
                Ok(v) => v,
                Err(e) => {
                    close_iter(i, &iter, is_async);
                    return Err(e);
                }
            };
            if let Err(e) = cdp_or_throw(i, &arr, &k.to_string(), v) {
                close_iter(i, &iter, is_async);
                return Err(e);
            }
            k += 1;
        }
        set_length_throw(i, &arr, k as f64)?;
        Ok(arr)
    } else {
        // Not (async/sync) iterable: treat as array-like. ToObject wraps primitives
        // (a number/boolean/symbol/bigint has no `length`, yielding an empty array);
        // null/undefined throw a TypeError.
        let o = to_object_arg(i, source.clone(), "Array.fromAsync")?;
        let ov = Value::Obj(o.clone());
        let len = ab(i.to_length(&o))?;
        let arr = if use_ctor {
            ab(i.construct(this.clone(), &[Value::Num(len as f64)]))?
        } else {
            if len as u64 > 4294967295 {
                return Err(i.make_error("RangeError", "invalid array length"));
            }
            i.make_array(Vec::new())
        };
        for k in 0..len {
            let raw = ab(i.get_member(&ov, &k.to_string()))?;
            let mut v = fa_await(i, raw)?;
            if mapfn.is_callable() {
                let mapped =
                    ab(i.call(mapfn.clone(), this_arg.clone(), &[v, Value::Num(k as f64)]))?;
                v = fa_await(i, mapped)?;
            }
            cdp_or_throw(i, &arr, &k.to_string(), v)?;
        }
        set_length_throw(i, &arr, len as f64)?;
        Ok(arr)
    }
}

/// CreateDataPropertyOrThrow (trap-aware for proxy targets).
pub(crate) fn cdp_or_throw(
    i: &mut Interp,
    target: &Value,
    key: &str,
    v: Value,
) -> Result<(), Value> {
    defer_trigger_v(i, target, Some(key))?;
    let Value::Obj(o) = target else {
        return Err(i.make_error("TypeError", "cannot define a property on a non-object"));
    };
    // Fast path: a fresh element on a plain, extensible Array with writable length skips the
    // descriptor-object round trip (this is the hot loop of from/map/filter/slice/concat).
    if !i.proxies.contains_key(&(Gc::as_ptr(o) as usize)) {
        let fast = {
            let b = o.borrow();
            matches!(b.exotic, Exotic::Array)
                && b.extensible
                && !b.props.contains(key)
                && b.props.get("length").map(|p| p.writable()).unwrap_or(true)
        };
        if fast {
            if let Ok(idx) = key.parse::<u64>() {
                if idx < 4294967295 {
                    let len = i.array_length(o);
                    o.borrow_mut()
                        .props
                        .insert(key, Property::data(v, true, true, true));
                    if idx as usize >= len {
                        o.borrow_mut().props.insert(
                            "length",
                            Property::data(Value::Num((idx + 1) as f64), true, false, false),
                        );
                    }
                    return Ok(());
                }
            }
        }
    }
    let desc = i.new_object();
    set_data(&desc, "value", v);
    set_data(&desc, "writable", Value::Bool(true));
    set_data(&desc, "enumerable", Value::Bool(true));
    set_data(&desc, "configurable", Value::Bool(true));
    let r = if let Some((t, h)) = proxy_pair(i, target) {
        proxy_define_property(i, &t, &h, key, &Value::Obj(desc))
    } else {
        define_own_property(i, o, key, &Value::Obj(desc))
    };
    match r {
        Ok(true) => Ok(()),
        Ok(false) => Err(i.make_error("TypeError", format!("cannot define element '{key}'"))),
        Err(a) => Err(crate::interpreter::abrupt_value(a)),
    }
}

/// Set(A, "length", n, true): setter errors propagate, a refused write is a TypeError (via the
/// strict-mode write semantics).
fn set_length_throw(i: &mut Interp, arr: &Value, n: f64) -> Result<(), Value> {
    let saved = i.flags.strict;
    i.flags.strict = true;
    let r = i.set_member(arr, "length", Value::Num(n));
    i.flags.strict = saved;
    r.map_err(crate::interpreter::abrupt_value)
}

fn iter_some_every(i: &mut Interp, this: Value, a: &[Value], want: bool) -> Result<Value, Value> {
    require_iterator_object(i, &this)?;
    let f = arg(a, 0);
    if !f.is_callable() {
        // Closes the underlying iterator without reading `next`; the TypeError wins.
        i.iterator_close(&this);
        return Err(i.make_error("TypeError", "predicate is not callable"));
    }
    let next = ab(i.get_member(&this, "next"))?;
    let mut k = 0.0;
    while let Some(v) = step_iter_with(i, &this, &next)? {
        let r = match i.call(f.clone(), Value::Undefined, &[v, Value::Num(k)]) {
            Ok(r) => r,
            Err(e) => {
                i.iterator_close(&this);
                return Err(crate::interpreter::abrupt_value(e));
            }
        };
        if i.to_boolean(&r) == want {
            ab(i.iterator_close_normal(&this))?;
            return Ok(Value::Bool(want));
        }
        k += 1.0;
    }
    Ok(Value::Bool(!want))
}

/// Step an iterator object (`this`) once: `Some(value)` or `None` when done.
/// GetIteratorDirect's receiver check: an Iterator.prototype helper requires an Object `this`.
fn require_iterator_object(i: &Interp, this: &Value) -> Result<(), Value> {
    if matches!(this, Value::Obj(_)) {
        Ok(())
    } else {
        Err(i.make_error("TypeError", "Iterator method called on a non-object"))
    }
}

/// Advance an iterator using an already-captured `next` method (iterator helpers read `next` exactly
/// once at creation per GetIteratorDirect, then reuse it).
fn step_iter_with(i: &mut Interp, src: &Value, next: &Value) -> Result<Option<Value>, Value> {
    if !next.is_callable() {
        return Err(i.make_error("TypeError", "iterator.next is not a function"));
    }
    let res = ab(i.call(next.clone(), src.clone(), &[]))?;
    if !matches!(res, Value::Obj(_)) {
        return Err(i.make_error("TypeError", "iterator result is not an object"));
    }
    let done = ab(i.get_member(&res, "done"))?;
    if i.to_boolean(&done) {
        Ok(None)
    } else {
        Ok(Some(ab(i.get_member(&res, "value"))?))
    }
}

/// Build a lazy iterator-helper (map/filter/take/drop/flatMap) wrapping `source`.
fn make_iter_helper(i: &mut Interp, source: Value, kind: &str, f: Value) -> Result<Value, Value> {
    // GetIteratorDirect requires an Object receiver (checked before the callable/limit checks).
    if !matches!(source, Value::Obj(_)) {
        return Err(i.make_error("TypeError", "Iterator helper called on a non-object"));
    }
    if matches!(kind, "map" | "filter" | "flatMap") && !f.is_callable() {
        // A non-callable mapper/predicate still closes the underlying iterator.
        i.iterator_close(&source);
        return Err(i.make_error("TypeError", "Iterator helper argument is not callable"));
    }
    // take/drop validate the limit (ToNumber → NaN, negative or finite above 2^53 - 1 is a
    // RangeError) before reading the source's `next`; any validation failure closes the
    // underlying iterator (calls its `return`).
    let limit = if matches!(kind, "take" | "drop") {
        let raw = match i.to_number(&f) {
            Ok(n) => n,
            Err(e) => {
                i.iterator_close(&source);
                return Err(crate::interpreter::abrupt_value(e));
            }
        };
        if raw.is_nan() || raw.trunc() < 0.0 || (raw.is_finite() && raw > 9007199254740991.0) {
            i.iterator_close(&source);
            return Err(i.make_error("RangeError", "limit must be a non-negative number"));
        }
        Some(raw.trunc())
    } else {
        None
    };
    let obj = new_iter_helper(i, source, kind, f)?;
    if let Some(n) = limit {
        set_builtin(&obj, "__ih_n", Value::Num(n));
        set_builtin(&obj, "__ih_started", Value::Bool(false));
    }
    Ok(Value::Obj(obj))
}

/// Allocate a %IteratorHelperPrototype% object over an already-validated `source`, reading its
/// `next` method (GetIteratorDirect) exactly once, now.
fn new_iter_helper(i: &mut Interp, source: Value, kind: &str, f: Value) -> Result<Gc, Value> {
    let proto = i
        .extra_protos
        .get("%IteratorHelperPrototype%")
        .or_else(|| i.extra_protos.get("%IteratorPrototype%"))
        .cloned();
    let obj = Object::new(proto);
    let next = ab(i.get_member(&source, "next"))?;
    set_builtin(&obj, "__ih_next", next);
    set_builtin(&obj, "__ih_src", source);
    set_builtin(&obj, "__ih_kind", Value::str(kind));
    set_builtin(&obj, "__ih_fn", f);
    set_builtin(&obj, "__ih_count", Value::Num(0.0));
    set_builtin(&obj, "__ih_done", Value::Bool(false));
    Ok(obj)
}

/// `Iterator.prototype.chunks` / `.windows`: validate the size (a Number, integral, in
/// [1, 2^32 - 1] — no coercion) and, for windows, `undersized`, closing the receiver on any
/// failure before its `next` is read; then build the lazy helper.
fn make_chunking_helper(
    i: &mut Interp,
    source: Value,
    windows: bool,
    size: Value,
    undersized: Value,
) -> Result<Value, Value> {
    if !matches!(source, Value::Obj(_)) {
        return Err(i.make_error("TypeError", "Iterator helper called on a non-object"));
    }
    let name = if windows { "windowSize" } else { "chunkSize" };
    let err = match size {
        Value::Num(n) if n.is_finite() && n.trunc() == n => {
            if (1.0..=4294967295.0).contains(&n) {
                None
            } else {
                Some((
                    "RangeError",
                    format!("{name} must be between 1 and 2^32 - 1"),
                ))
            }
        }
        _ => Some(("TypeError", format!("{name} must be an integral Number"))),
    };
    if let Some((ty, msg)) = err {
        i.iterator_close(&source);
        return Err(i.make_error(ty, msg));
    }
    let partial = match &undersized {
        _ if !windows => false,
        Value::Undefined => false,
        Value::Str(s) if &*s.to_string() == "only-full" => false,
        Value::Str(s) if &*s.to_string() == "allow-partial" => true,
        _ => {
            i.iterator_close(&source);
            return Err(i.make_error(
                "TypeError",
                "undersized must be \"only-full\" or \"allow-partial\"",
            ));
        }
    };
    let kind = if windows { "windows" } else { "chunks" };
    let obj = new_iter_helper(i, source, kind, Value::Undefined)?;
    set_builtin(&obj, "__ih_n", size);
    set_builtin(&obj, "__ih_partial", Value::Bool(partial));
    Ok(Value::Obj(obj))
}

/// %IteratorHelperPrototype%.return: closes the underlying iterator once.
fn iter_helper_return(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    if !matches!(&this, Value::Obj(o) if o.borrow().props.contains("__ih_kind")) {
        return Err(i.make_error("TypeError", "return called on an incompatible receiver"));
    }
    let running = ab(i.get_member(&this, "__ih_running"))?;
    if i.to_boolean(&running) {
        return Err(i.make_error("TypeError", "iterator helper is already running"));
    }
    let done = ab(i.get_member(&this, "__ih_done"))?;
    if !i.to_boolean(&done) {
        let o = this.as_obj().unwrap().clone();
        let started = ab(i.get_member(&this, "__ih_gstarted"))?;
        let started = i.to_boolean(&started);
        if started {
            // Suspended at a yield: the close runs in the executing state.
            set_internal(&o, "__ih_running", Value::Bool(true));
        } else {
            // Suspended-start: the generator completes before the close.
            set_internal(&o, "__ih_done", Value::Bool(true));
        }
        let res = (|i: &mut Interp| -> Result<(), Value> {
            // Suspended at the final undersized chunk/window yield: the source is already
            // exhausted and the closure just returns.
            let exhausted = ab(i.get_member(&this, "__ih_exhausted"))?;
            if i.to_boolean(&exhausted) {
                return Ok(());
            }
            // A helper suspended inside a flatMap inner iterator closes it first.
            let inner = ab(i.get_member(&this, "__ih_inner"))?;
            if matches!(inner, Value::Obj(_)) {
                ab(i.iterator_close_normal(&inner))?;
            }
            let src = ab(i.get_member(&this, "__ih_src"))?;
            // A normal return() propagates an error from the source's return method.
            ab(i.iterator_close_normal(&src))?;
            Ok(())
        })(i);
        if started {
            set_internal(&o, "__ih_running", Value::Bool(false));
            set_internal(&o, "__ih_done", Value::Bool(true));
        }
        res?;
    }
    Ok(iter_result(i, Value::Undefined, true))
}

/// SetterThatIgnoresPrototypeProperties: assigning through Iterator.prototype's accessor throws
/// when the receiver IS the prototype, else creates an own data property on the receiver.
fn iterator_proto_weird_set(
    i: &mut Interp,
    this: Value,
    v: Value,
    key: &str,
) -> Result<Value, Value> {
    if let (Some(h), Value::Obj(t)) = (i.extra_protos.get("%IteratorProtoMarker%"), &this) {
        if Gc::ptr_eq(h, t) {
            return Err(i.make_error(
                "TypeError",
                "cannot assign to a property of Iterator.prototype",
            ));
        }
    }
    match &this {
        Value::Obj(o) => {
            o.borrow_mut()
                .props
                .insert(key, Property::data(v, true, true, true));
            Ok(Value::Undefined)
        }
        _ => Err(i.make_error("TypeError", "cannot create property on a primitive")),
    }
}

pub(crate) fn iter_result(i: &mut Interp, value: Value, done: bool) -> Value {
    // CreateIterResultObject: a fresh ordinary object with exactly `value` then `done` as plain
    // data properties — instantiated from one shared shape instead of two keyed inserts.
    thread_local! {
        // Never dropped: when the worker thread of a coroutine ends, its driver can be using them.
        static TEMPLATE: std::mem::ManuallyDrop<(std::cell::OnceCell<crate::value::Props>, [Rc<str>; 2])> =
            std::mem::ManuallyDrop::new((std::cell::OnceCell::new(), [Rc::from("value"), Rc::from("done")]));
    }
    TEMPLATE.with(|template| {
        let (tmpl, keys) = &**template;
        let map = tmpl.get_or_init(|| {
            let mut p = crate::value::Props::new();
            for k in keys {
                p.insert(k.clone(), Property::plain(Value::Undefined));
            }
            p
        });
        // Inline slots: the two values live in the object's own allocation.
        Value::Obj(Object::new_from_template(
            Some(i.object_proto.clone()),
            map,
            [value, Value::Bool(done)].into_iter(),
        ))
    })
}

/// `Iterator.zip` / `Iterator.zipKeyed`: validate options, open every input iterator eagerly
/// (closing already-open ones, in reverse order, if anything goes wrong), then step them in
/// lockstep per the mode (shortest/longest/strict) with `padding` filling exhausted inputs.
fn iterator_zip(i: &mut Interp, a: &[Value], keyed: bool) -> Result<Value, Value> {
    let input = arg(a, 0);
    if !matches!(input, Value::Obj(_)) {
        return Err(i.make_error("TypeError", "Iterator.zip input is not an object"));
    }
    // GetOptionsObject + mode: undefined -> "shortest"; anything else must be one of the three
    // mode strings exactly (no coercion) or it's a TypeError.
    let options = arg(a, 1);
    let mode = match &options {
        Value::Undefined => "shortest".to_string(),
        Value::Obj(_) => match ab(i.get_member(&options, "mode"))? {
            Value::Undefined => "shortest".to_string(),
            Value::Str(m) if matches!(&*m.to_string(), "shortest" | "longest" | "strict") => {
                m.to_string()
            }
            _ => return Err(i.make_error("TypeError", "invalid Iterator.zip mode")),
        },
        _ => return Err(i.make_error("TypeError", "Iterator.zip options is not an object")),
    };
    // The padding option is read (and type-checked) before the inputs are opened.
    let padding_value = if mode == "longest" && matches!(&options, Value::Obj(_)) {
        let p = ab(i.get_member(&options, "padding"))?;
        if !matches!(p, Value::Undefined | Value::Obj(_)) {
            return Err(i.make_error("TypeError", "Iterator.zip padding is not an object"));
        }
        p
    } else {
        Value::Undefined
    };
    // Open the inputs in order, GetIteratorFlattenable each as it is read.
    let mut keys: Vec<String> = Vec::new();
    let mut iters: Vec<Value> = Vec::new();
    let mut nexts: Vec<Value> = Vec::new();
    let open_one = |i: &mut Interp,
                    v: &Value,
                    iters: &mut Vec<Value>,
                    nexts: &mut Vec<Value>|
     -> Result<(), Value> {
        let iter = get_iterator_flattenable(i, v, false)?;
        let next = ab(i.get_member(&iter, "next"))?;
        iters.push(iter);
        nexts.push(next);
        Ok(())
    };
    // IteratorCloseAll during setup: close the open inputs in reverse order, swallowing close
    // errors (the pending error wins), optionally ending with the outer iterables iterator.
    let close_setup = |i: &mut Interp, iters: &[Value], also: Option<&Value>| {
        for it in iters.iter().rev() {
            i.iterator_close(it);
        }
        if let Some(it) = also {
            i.iterator_close(it);
        }
    };
    if keyed {
        // zipKeyed: each own enumerable non-undefined-valued key of `iterables` is an input.
        let host_keys = window_proxy_enum_keys(i, &input)?;
        let is_host = host_keys.is_some();
        let all_keys: Vec<String> = if let Some(keys) = host_keys {
            keys
        } else if let Some((t, h)) = proxy_pair(i, &input) {
            let mut ks = Vec::new();
            for k in proxy_own_keys(i, &t, &h)? {
                ks.push(ab(i.to_property_key(&k))?.into_string());
            }
            ks
        } else {
            let o = input.as_obj().unwrap();
            ordinary_own_keys_ordered(i, o)
        };
        for k in all_keys {
            // [[GetOwnProperty]] fresh per key: skip missing or non-enumerable properties.
            let enumerable = if is_host {
                true
            } else if let Some((t, h)) = proxy_pair(i, &input) {
                match proxy_gopd_value(i, &t, &h, &k) {
                    Ok(Value::Undefined) => false,
                    Ok(d) => {
                        let ev = ab(i.get_member(&d, "enumerable"))?;
                        i.to_boolean(&ev)
                    }
                    Err(e) => {
                        close_setup(i, &iters, None);
                        return Err(e);
                    }
                }
            } else {
                input
                    .as_obj()
                    .and_then(|o| o.borrow().props.get(&k).map(|p| p.enumerable()))
                    .unwrap_or(false)
            };
            if !enumerable {
                continue;
            }
            let v = match ab(i.get_member(&input, &k)) {
                Ok(v) => v,
                Err(e) => {
                    close_setup(i, &iters, None);
                    return Err(e);
                }
            };
            if matches!(v, Value::Undefined) {
                continue;
            }
            if let Err(e) = open_one(i, &v, &mut iters, &mut nexts) {
                close_setup(i, &iters, None);
                return Err(e);
            }
            keys.push(k);
        }
    } else {
        // zip: step the iterable-of-iterables, opening each input as it is produced. An error
        // opening one closes the already-open inputs (reverse) and then the iterables iterator.
        let (input_iter, input_next) = ab(i.get_iterator(&input))?;
        loop {
            match step_iter_with(i, &input_iter, &input_next) {
                Ok(None) => break,
                Ok(Some(v)) => {
                    if let Err(e) = open_one(i, &v, &mut iters, &mut nexts) {
                        close_setup(i, &iters, Some(&input_iter));
                        return Err(e);
                    }
                }
                Err(e) => {
                    // The failed step already finished the iterables iterator; only the
                    // open inputs are closed.
                    close_setup(i, &iters, None);
                    return Err(e);
                }
            }
        }
    }
    let n_iters = iters.len();
    // `longest` padding, aligned with the inputs: zip iterates the padding iterable at most
    // iterCount times (it may be infinite); zipKeyed reads padding[key] per input key.
    let mut padding = vec![Value::Undefined; n_iters];
    if mode == "longest" && !matches!(padding_value, Value::Undefined) {
        if keyed {
            for (j, k) in keys.iter().enumerate() {
                match ab(i.get_member(&padding_value, k)) {
                    Ok(v) => padding[j] = v,
                    Err(e) => {
                        close_setup(i, &iters, None);
                        return Err(e);
                    }
                }
            }
        } else {
            let (pit, pnext) = match ab(i.get_iterator(&padding_value)) {
                Ok(p) => p,
                Err(e) => {
                    close_setup(i, &iters, None);
                    return Err(e);
                }
            };
            let mut using = true;
            for slot in padding.iter_mut().take(n_iters) {
                if !using {
                    break;
                }
                match step_iter_with(i, &pit, &pnext) {
                    Ok(Some(v)) => *slot = v,
                    Ok(None) => using = false,
                    Err(e) => {
                        close_setup(i, &iters, None);
                        return Err(e);
                    }
                }
            }
            if using {
                // The padding iterator wasn't exhausted: close it (normal completion).
                if let Err(e) = i.iterator_close_normal(&pit) {
                    let e = crate::interpreter::abrupt_value(e);
                    close_setup(i, &iters, None);
                    return Err(e);
                }
            }
        }
    }

    let obj = Object::new(
        i.extra_protos
            .get("%IteratorHelperPrototype%")
            .or_else(|| i.extra_protos.get("%IteratorPrototype%"))
            .cloned(),
    );
    set_builtin(&obj, "__zip_iters", i.make_array(iters));
    set_builtin(&obj, "__zip_nexts", i.make_array(nexts));
    set_builtin(
        &obj,
        "__zip_state",
        i.make_array(vec![Value::Bool(false); n_iters]),
    );
    set_builtin(&obj, "__zip_mode", Value::from_string(mode.clone()));
    set_builtin(&obj, "__zip_pad", i.make_array(padding));
    set_builtin(&obj, "__zip_finished", Value::Bool(false));
    if keyed {
        let karr = i.make_array(keys.into_iter().map(Value::from_string).collect());
        set_builtin(&obj, "__zip_keys", karr);
    }
    i.def_method(&obj, "next", 0, zip_next);
    // return(): close every still-open input in reverse order; the close runs in the executing
    // state, and the first close error wins (later ones are swallowed).
    i.def_method(&obj, "return", 0, |i, this, _a| {
        let finished = ab(i.get_member(&this, "__zip_finished"))?;
        if i.to_boolean(&finished) {
            return Ok(iter_result(i, Value::Undefined, true));
        }
        let running = ab(i.get_member(&this, "__zip_running"))?;
        if i.to_boolean(&running) {
            return Err(i.make_error("TypeError", "Iterator.zip iterator is already running"));
        }
        let o = this.as_obj().unwrap().clone();
        let started = ab(i.get_member(&this, "__zip_started"))?;
        let res = if i.to_boolean(&started) {
            // Suspended at a yield: the close runs in the executing state and the
            // generator completes afterwards.
            set_internal(&o, "__zip_running", Value::Bool(true));
            let res = zip_close_open(i, &this, None);
            set_internal(&o, "__zip_running", Value::Bool(false));
            set_internal(&o, "__zip_finished", Value::Bool(true));
            res
        } else {
            // Suspended-start: the generator completes first, then the inputs close
            // (reentrant next/return during the close see the completed state).
            set_internal(&o, "__zip_finished", Value::Bool(true));
            zip_close_open(i, &this, None)
        };
        res?;
        Ok(iter_result(i, Value::Undefined, true))
    });
    if let Some(sym) = i.iterator_sym.clone() {
        let itf = i.make_native("[Symbol.iterator]", 0, return_this);
        obj.borrow_mut()
            .props
            .insert(Interp::sym_key(&sym), Property::builtin(Value::Obj(itf)));
    }
    Ok(Value::Obj(obj))
}

/// OrdinaryOwnPropertyKeys as internal key strings: array indices ascending, then other string
/// keys in insertion order, then symbol keys in insertion order.
fn ordinary_own_keys_ordered(_i: &Interp, o: &Gc) -> Vec<String> {
    let all = o.borrow().props.ordered_keys();
    let mut indices: Vec<u32> = Vec::new();
    let mut strings: Vec<String> = Vec::new();
    let mut symbols: Vec<String> = Vec::new();
    for k in all {
        if Interp::is_sym_key(&k) {
            symbols.push(k.to_string());
        } else if let Ok(n) = k.parse::<u32>() {
            if n != u32::MAX && n.to_string() == *k {
                indices.push(n);
            } else {
                strings.push(k.to_string());
            }
        } else {
            strings.push(k.to_string());
        }
    }
    indices.sort_unstable();
    let mut out: Vec<String> = indices.into_iter().map(|n| n.to_string()).collect();
    out.extend(strings);
    out.extend(symbols);
    out
}

/// IteratorCloseAll over the zip iterator's still-open inputs, in reverse order. With a pending
/// error (`err`) all close errors are swallowed and the pending error is returned; on a normal
/// completion the first close error wins (later closes still run but are swallowed).
fn zip_close_open(i: &mut Interp, this: &Value, err: Option<Value>) -> Result<(), Value> {
    let iters = ab(i.get_member(this, "__zip_iters"))?;
    let state = ab(i.get_member(this, "__zip_state"))?;
    let n = match &iters {
        Value::Obj(o) => i.array_length(o),
        _ => 0,
    };
    let mut pending = err;
    for j in (0..n).rev() {
        let closed = ab(i.get_member(&state, &j.to_string()))?;
        if i.to_boolean(&closed) {
            continue;
        }
        ab(i.set_member(&state, &j.to_string(), Value::Bool(true)))?;
        let it = ab(i.get_member(&iters, &j.to_string()))?;
        if pending.is_some() {
            i.iterator_close(&it);
        } else if let Err(e) = i.iterator_close_normal(&it) {
            pending = Some(crate::interpreter::abrupt_value(e));
        }
    }
    match pending {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn zip_next(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    // GeneratorValidate: re-entering the running zip iterator throws.
    let running = ab(i.get_member(&this, "__zip_running"))?;
    if i.to_boolean(&running) {
        return Err(i.make_error("TypeError", "Iterator.zip iterator is already running"));
    }
    let finished = ab(i.get_member(&this, "__zip_finished"))?;
    if i.to_boolean(&finished) {
        return Ok(iter_result(i, Value::Undefined, true));
    }
    let Some(o) = this.as_obj().cloned() else {
        return Err(i.make_error("TypeError", "next called on an incompatible receiver"));
    };
    set_internal(&o, "__zip_started", Value::Bool(true));
    set_internal(&o, "__zip_running", Value::Bool(true));
    let res = zip_step(i, this);
    set_internal(&o, "__zip_running", Value::Bool(false));
    let done = match &res {
        Err(_) => true,
        Ok(r) => matches!(r, Value::Obj(ro) if matches!(
            ro.borrow().props.get("done").map(|p| p.value()),
            Some(Value::Bool(true))
        )),
    };
    if done {
        set_internal(&o, "__zip_finished", Value::Bool(true));
    }
    res
}

/// One lockstep round of the zip closure.
fn zip_step(i: &mut Interp, this: Value) -> Result<Value, Value> {
    let iters = ab(i.get_member(&this, "__zip_iters"))?;
    let nexts = ab(i.get_member(&this, "__zip_nexts"))?;
    let state = ab(i.get_member(&this, "__zip_state"))?;
    let pad = ab(i.get_member(&this, "__zip_pad"))?;
    let mode_v = ab(i.get_member(&this, "__zip_mode"))?;
    let mode = ab(i.to_string(&mode_v))?.to_string();
    let n = match &iters {
        Value::Obj(o) => i.array_length(o),
        _ => 0,
    };
    if n == 0 {
        return Ok(iter_result(i, Value::Undefined, true));
    }
    let mark = |i: &mut Interp, state: &Value, j: usize| -> Result<(), Value> {
        ab(i.set_member(state, &j.to_string(), Value::Bool(true)))
    };
    let mut values = vec![Value::Undefined; n];
    for j in 0..n {
        let closed = ab(i.get_member(&state, &j.to_string()))?;
        if i.to_boolean(&closed) {
            // An exhausted input in `longest` mode contributes its padding value.
            values[j] = ab(i.get_member(&pad, &j.to_string()))?;
            continue;
        }
        let it = ab(i.get_member(&iters, &j.to_string()))?;
        let nx = ab(i.get_member(&nexts, &j.to_string()))?;
        match step_iter_with(i, &it, &nx) {
            Ok(Some(v)) => values[j] = v,
            Ok(None) => {
                mark(i, &state, j)?;
                match mode.as_str() {
                    "shortest" => {
                        zip_close_open(i, &this, None)?;
                        return Ok(iter_result(i, Value::Undefined, true));
                    }
                    "strict" => {
                        if j != 0 {
                            let e = i.make_error(
                                "TypeError",
                                "Iterator.zip strict: input iterators have different lengths",
                            );
                            return Err(zip_close_open(i, &this, Some(e)).unwrap_err());
                        }
                        // The first input finished: every other input must be done too
                        // (checked with IteratorStep — `done` is read, values are not).
                        for k in 1..n {
                            let kit = ab(i.get_member(&iters, &k.to_string()))?;
                            let knx = ab(i.get_member(&nexts, &k.to_string()))?;
                            let res = (|i: &mut Interp| -> Result<bool, Value> {
                                if !knx.is_callable() {
                                    return Err(i.make_error(
                                        "TypeError",
                                        "iterator.next is not a function",
                                    ));
                                }
                                let r = ab(i.call(knx.clone(), kit.clone(), &[]))?;
                                if !matches!(r, Value::Obj(_)) {
                                    return Err(i.make_error(
                                        "TypeError",
                                        "iterator result is not an object",
                                    ));
                                }
                                let d = ab(i.get_member(&r, "done"))?;
                                Ok(i.to_boolean(&d))
                            })(i);
                            match res {
                                Err(e) => {
                                    mark(i, &state, k)?;
                                    return Err(zip_close_open(i, &this, Some(e)).unwrap_err());
                                }
                                Ok(true) => mark(i, &state, k)?,
                                Ok(false) => {
                                    let e = i.make_error(
                                        "TypeError",
                                        "Iterator.zip strict: input iterators have different lengths",
                                    );
                                    return Err(zip_close_open(i, &this, Some(e)).unwrap_err());
                                }
                            }
                        }
                        return Ok(iter_result(i, Value::Undefined, true));
                    }
                    _ => {
                        // longest: exhausted inputs are padded; finish when all are done.
                        values[j] = ab(i.get_member(&pad, &j.to_string()))?;
                        let mut any_open = false;
                        for k in 0..n {
                            let c = ab(i.get_member(&state, &k.to_string()))?;
                            if !i.to_boolean(&c) {
                                any_open = true;
                                break;
                            }
                        }
                        if !any_open {
                            return Ok(iter_result(i, Value::Undefined, true));
                        }
                    }
                }
            }
            Err(e) => {
                mark(i, &state, j)?;
                return Err(zip_close_open(i, &this, Some(e)).unwrap_err());
            }
        }
    }
    // finishResults: zip yields an Array; zipKeyed a null-prototype object keyed like the input.
    let keys = ab(i.get_member(&this, "__zip_keys"))?;
    let result = if matches!(keys, Value::Obj(_)) {
        let o = Object::new(None);
        for (j, v) in values.into_iter().enumerate() {
            let k = ab(i.get_member(&keys, &j.to_string()))?;
            let k = match k {
                Value::Str(s) => s.to_string(),
                other => ab(i.to_string(&other))?.to_string(),
            };
            o.borrow_mut()
                .props
                .insert(k, Property::data(v, true, true, true));
        }
        Value::Obj(o)
    } else {
        i.make_array(values)
    };
    Ok(iter_result(i, result, false))
}

/// `Iterator.concat`'s iterator: opens each captured iterable in order and yields its values.
fn concat_next(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    // GeneratorValidate: re-entering the running concat iterator throws.
    let running = ab(i.get_member(&this, "__cc_running"))?;
    if i.to_boolean(&running) {
        return Err(i.make_error("TypeError", "Iterator.concat iterator is already running"));
    }
    let done = ab(i.get_member(&this, "__cc_done"))?;
    if i.to_boolean(&done) {
        return Ok(iter_result(i, Value::Undefined, true));
    }
    let Some(o) = this.as_obj().cloned() else {
        return Err(i.make_error("TypeError", "next called on an incompatible receiver"));
    };
    set_internal(&o, "__cc_gstarted", Value::Bool(true));
    set_internal(&o, "__cc_running", Value::Bool(true));
    let res = concat_step(i, this);
    set_internal(&o, "__cc_running", Value::Bool(false));
    let finished = match &res {
        Err(_) => true,
        Ok(r) => matches!(r, Value::Obj(ro) if matches!(
            ro.borrow().props.get("done").map(|p| p.value()),
            Some(Value::Bool(true))
        )),
    };
    if finished {
        set_internal(&o, "__cc_done", Value::Bool(true));
    }
    res
}

fn concat_step(i: &mut Interp, this: Value) -> Result<Value, Value> {
    loop {
        let cur = ab(i.get_member(&this, "__cc_cur"))?;
        if matches!(cur, Value::Undefined) {
            // Open the next item's iterator (or finish).
            let idx = ab(i.get_member(&this, "__cc_idx"))?;
            let idx = ab(i.to_number(&idx))? as usize;
            let methods = ab(i.get_member(&this, "__cc_methods"))?;
            let mlen = match &methods {
                Value::Obj(o) => i.array_length(o),
                _ => 0,
            };
            if idx >= mlen {
                return Ok(iter_result(i, Value::Undefined, true));
            }
            let items = ab(i.get_member(&this, "__cc_items"))?;
            let item = ab(i.get_member(&items, &idx.to_string()))?;
            let method = ab(i.get_member(&methods, &idx.to_string()))?;
            let iter = ab(i.call(method, item, &[]))?;
            if !matches!(iter, Value::Obj(_)) {
                return Err(i.make_error("TypeError", "@@iterator did not return an object"));
            }
            let next = ab(i.get_member(&iter, "next"))?;
            set_internal(this.as_obj().unwrap(), "__cc_cur", iter);
            set_internal(this.as_obj().unwrap(), "__cc_curnext", next);
            set_internal(
                this.as_obj().unwrap(),
                "__cc_idx",
                Value::Num((idx + 1) as f64),
            );
        }
        let cur = ab(i.get_member(&this, "__cc_cur"))?;
        let next = ab(i.get_member(&this, "__cc_curnext"))?;
        match step_iter_with(i, &cur, &next)? {
            Some(v) => return Ok(iter_result(i, v, false)),
            None => set_internal(this.as_obj().unwrap(), "__cc_cur", Value::Undefined),
        }
    }
}

/// GetIteratorFlattenable returning the iterator object: a string (when allowed) or an object's
/// @@iterator, or the object itself when it has no @@iterator (it's already an iterator).
fn get_iterator_flattenable(
    i: &mut Interp,
    v: &Value,
    allow_strings: bool,
) -> Result<Value, Value> {
    if !(matches!(v, Value::Obj(_)) || (allow_strings && matches!(v, Value::Str(_)))) {
        return Err(i.make_error("TypeError", "value is not iterable"));
    }
    let iter_key = i
        .iterator_sym
        .clone()
        .map(|s| Interp::sym_key(&s))
        .unwrap_or_default();
    let itf = ab(i.get_member(v, &iter_key))?;
    let iter = if matches!(itf, Value::Undefined | Value::Null) {
        v.clone()
    } else if itf.is_callable() {
        ab(i.call(itf, v.clone(), &[]))?
    } else {
        return Err(i.make_error("TypeError", "@@iterator is not callable"));
    };
    if !matches!(iter, Value::Obj(_)) {
        return Err(i.make_error("TypeError", "iterator is not an object"));
    }
    Ok(iter)
}

fn iter_helper_next(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    // Brand check: only real iterator-helper objects carry the [[UnderlyingIterator]] slots (a
    // generator also inherits from %IteratorPrototype% but must be rejected here).
    if !matches!(&this, Value::Obj(o) if o.borrow().props.contains("__ih_kind") || o.borrow().props.contains("__zip_iters"))
    {
        return Err(i.make_error("TypeError", "next called on an incompatible receiver"));
    }
    // GeneratorValidate: re-entering a running helper throws.
    let running = ab(i.get_member(&this, "__ih_running"))?;
    if i.to_boolean(&running) {
        return Err(i.make_error("TypeError", "iterator helper is already running"));
    }
    // A helper that has already finished stays done (and never re-touches the source).
    let done = ab(i.get_member(&this, "__ih_done"))?;
    if i.to_boolean(&done) {
        return Ok(iter_result(i, Value::Undefined, true));
    }
    let Some(o) = this.as_obj().cloned() else {
        return Err(i.make_error("TypeError", "next called on an incompatible receiver"));
    };
    set_internal(&o, "__ih_gstarted", Value::Bool(true));
    set_internal(&o, "__ih_running", Value::Bool(true));
    let res = iter_helper_step(i, this);
    set_internal(&o, "__ih_running", Value::Bool(false));
    // Any completion — a done result or a throw — moves the helper to the completed state.
    let finished = match &res {
        Err(_) => true,
        Ok(r) => matches!(r, Value::Obj(ro) if matches!(
            ro.borrow().props.get("done").map(|p| p.value()),
            Some(Value::Bool(true))
        )),
    };
    if finished {
        set_internal(&o, "__ih_done", Value::Bool(true));
    }
    res
}

fn iter_helper_step(i: &mut Interp, this: Value) -> Result<Value, Value> {
    let src = ab(i.get_member(&this, "__ih_src"))?;
    let inext = ab(i.get_member(&this, "__ih_next"))?;
    let kind_v = ab(i.get_member(&this, "__ih_kind"))?;
    let kind = ab(i.to_string(&kind_v))?;
    let f = ab(i.get_member(&this, "__ih_fn"))?;
    let count_v = ab(i.get_member(&this, "__ih_count"))?;
    let count = ab(i.to_number(&count_v))?;
    match &*kind {
        "map" => match step_iter_with(i, &src, &inext)? {
            None => Ok(iter_result(i, Value::Undefined, true)),
            Some(v) => {
                let mv = match i.call(f, Value::Undefined, &[v, Value::Num(count)]) {
                    Ok(r) => r,
                    Err(e) => {
                        i.iterator_close(&src);
                        return Err(crate::interpreter::abrupt_value(e));
                    }
                };
                set_internal(
                    this.as_obj().unwrap(),
                    "__ih_count",
                    Value::Num(count + 1.0),
                );
                Ok(iter_result(i, mv, false))
            }
        },
        "filter" => {
            let mut k = count;
            loop {
                match step_iter_with(i, &src, &inext)? {
                    None => return Ok(iter_result(i, Value::Undefined, true)),
                    Some(v) => {
                        let r = match i.call(
                            f.clone(),
                            Value::Undefined,
                            &[v.clone(), Value::Num(k)],
                        ) {
                            Ok(r) => r,
                            Err(e) => {
                                i.iterator_close(&src);
                                return Err(crate::interpreter::abrupt_value(e));
                            }
                        };
                        k += 1.0;
                        if i.to_boolean(&r) {
                            set_internal(this.as_obj().unwrap(), "__ih_count", Value::Num(k));
                            return Ok(iter_result(i, v, false));
                        }
                    }
                }
            }
        }
        "take" => {
            let nv = ab(i.get_member(&this, "__ih_n"))?;
            let n = ab(i.to_number(&nv))?;
            if count >= n {
                set_internal(this.as_obj().unwrap(), "__ih_done", Value::Bool(true));
                ab(i.iterator_close_normal(&src))?;
                return Ok(iter_result(i, Value::Undefined, true));
            }
            set_internal(
                this.as_obj().unwrap(),
                "__ih_count",
                Value::Num(count + 1.0),
            );
            match step_iter_with(i, &src, &inext)? {
                None => Ok(iter_result(i, Value::Undefined, true)),
                Some(v) => Ok(iter_result(i, v, false)),
            }
        }
        "drop" => {
            let started_v = ab(i.get_member(&this, "__ih_started"))?;
            let started = i.to_boolean(&started_v);
            if !started {
                let nv = ab(i.get_member(&this, "__ih_n"))?;
                let n = ab(i.to_number(&nv))? as usize;
                for _ in 0..n {
                    if step_iter_with(i, &src, &inext)?.is_none() {
                        // Exhausted while skipping: the helper completes here — no further
                        // step of the underlying iterator.
                        let o = this.as_obj().unwrap();
                        set_internal(o, "__ih_started", Value::Bool(true));
                        set_internal(o, "__ih_done", Value::Bool(true));
                        return Ok(iter_result(i, Value::Undefined, true));
                    }
                }
                set_internal(this.as_obj().unwrap(), "__ih_started", Value::Bool(true));
            }
            match step_iter_with(i, &src, &inext)? {
                None => Ok(iter_result(i, Value::Undefined, true)),
                Some(v) => Ok(iter_result(i, v, false)),
            }
        }
        "flatMap" => {
            let mut c = count;
            loop {
                // Drain the active inner iterator first (lazily — it may be infinite).
                let inner = ab(i.get_member(&this, "__ih_inner"))?;
                if matches!(inner, Value::Obj(_)) {
                    let inext = ab(i.get_member(&this, "__ih_inner_next"))?;
                    match step_iter_with(i, &inner, &inext) {
                        Ok(Some(v)) => return Ok(iter_result(i, v, false)),
                        Ok(None) => {
                            set_internal(this.as_obj().unwrap(), "__ih_inner", Value::Undefined);
                            continue;
                        }
                        Err(e) => {
                            // An abrupt inner step closes the outer iterator with the same error.
                            i.iterator_close(&src);
                            return Err(e);
                        }
                    }
                }
                // Refill: map the next outer value to an iterable and open it.
                match step_iter_with(i, &src, &inext)? {
                    None => return Ok(iter_result(i, Value::Undefined, true)),
                    Some(v) => {
                        let mapped = match i.call(f.clone(), Value::Undefined, &[v, Value::Num(c)])
                        {
                            Ok(m) => m,
                            Err(e) => {
                                i.iterator_close(&src);
                                return Err(crate::interpreter::abrupt_value(e));
                            }
                        };
                        c += 1.0;
                        set_internal(this.as_obj().unwrap(), "__ih_count", Value::Num(c));
                        // GetIteratorFlattenable (reject primitives), fetching `next` once.
                        let opened = (|i: &mut Interp| -> Result<(Value, Value), Value> {
                            let it = get_iterator_flattenable(i, &mapped, false)?;
                            let n = ab(i.get_member(&it, "next"))?;
                            Ok((it, n))
                        })(i);
                        match opened {
                            Ok((it, n)) => {
                                set_internal(this.as_obj().unwrap(), "__ih_inner", it);
                                set_internal(this.as_obj().unwrap(), "__ih_inner_next", n);
                            }
                            Err(e) => {
                                i.iterator_close(&src);
                                return Err(e);
                            }
                        }
                    }
                }
            }
        }
        "chunks" | "windows" => {
            let windows = &*kind == "windows";
            // The final undersized chunk/window was yielded: the closure has returned since.
            let exhausted = ab(i.get_member(&this, "__ih_exhausted"))?;
            if i.to_boolean(&exhausted) {
                return Ok(iter_result(i, Value::Undefined, true));
            }
            let nv = ab(i.get_member(&this, "__ih_n"))?;
            let n = ab(i.to_number(&nv))? as usize;
            // A window slides by one: the previous full window minus its oldest element carries
            // over (a chunk starts empty every time).
            let mut buf = Vec::new();
            let prev = ab(i.get_member(&this, "__ih_buf"))?;
            let had_prev = matches!(prev, Value::Obj(_));
            if let Value::Obj(p) = &prev {
                for j in 1..i.array_length(p) {
                    buf.push(ab(i.get_member(&prev, &j.to_string()))?);
                }
            }
            loop {
                match step_iter_with(i, &src, &inext)? {
                    None => {
                        let partial_v = ab(i.get_member(&this, "__ih_partial"))?;
                        // chunks always yields a non-empty remainder; windows only with
                        // 'allow-partial' and only when no full window was ever produced.
                        let yield_rest = !buf.is_empty()
                            && (!windows || (i.to_boolean(&partial_v) && !had_prev));
                        if !yield_rest {
                            return Ok(iter_result(i, Value::Undefined, true));
                        }
                        set_internal(this.as_obj().unwrap(), "__ih_exhausted", Value::Bool(true));
                        let arr = i.make_array(buf);
                        return Ok(iter_result(i, arr, false));
                    }
                    Some(v) => {
                        buf.push(v);
                        if buf.len() == n {
                            if windows {
                                let keep = i.make_array(buf.clone());
                                set_internal(this.as_obj().unwrap(), "__ih_buf", keep);
                            }
                            // Every yield is a fresh array.
                            let arr = i.make_array(buf);
                            return Ok(iter_result(i, arr, false));
                        }
                    }
                }
            }
        }
        _ => Ok(iter_result(i, Value::Undefined, true)),
    }
}

/// Build an Array Iterator over `target`. `kind`: 0 = values, 1 = keys, 2 = [key, value] entries.
/// State lives in non-enumerable internal slots so `next` can advance it.
/// One intrinsic Array Iterator step (`next()` without its result object) when `f` is the
/// intrinsic `%ArrayIteratorPrototype%.next`; `None` for any other native.
pub(crate) fn array_iterator_step_with(
    i: &mut Interp,
    f: NativeFn,
    this: &Value,
) -> Option<Result<Option<Value>, Value>> {
    array_iterator::is_next(f).then(|| array_iterator::step_with(i, f, this))
}

/// [`make_array_iterator`] for the language fast paths (`eval::fastpaths`).
pub(crate) fn make_array_iterator_pub(i: &Interp, target: Value, kind: u8) -> Value {
    let proto = i
        .extra_protos
        .get("%ArrayIteratorPrototype%")
        .cloned()
        .or_else(|| i.extra_protos.get("%IteratorPrototype%").cloned());
    let obj = Object::new(proto);
    set_internal(&obj, "__ai_target", target);
    set_internal(&obj, "__ai_index", Value::Num(0.0));
    set_internal(&obj, "__ai_kind", Value::Num(kind as f64));
    Value::Obj(obj)
}

fn make_array_iterator(i: &mut Interp, target: Value, kind: u8) -> Value {
    let proto = i
        .extra_protos
        .get("%ArrayIteratorPrototype%")
        .cloned()
        .or_else(|| i.extra_protos.get("%IteratorPrototype%").cloned());
    let obj = Object::new(proto);
    set_internal(&obj, "__ai_target", target);
    set_internal(&obj, "__ai_index", Value::Num(0.0));
    set_internal(&obj, "__ai_kind", Value::Num(kind as f64));
    Value::Obj(obj)
}

/// `next()` for a String Iterator: advance one code point through the iterated string. The
/// `__si_str` slot doubles as the brand check.
fn string_iter_next(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let o = match &this {
        Value::Obj(o) if o.borrow().props.contains("__si_str") => o.clone(),
        _ => {
            return Err(i.make_error(
                "TypeError",
                "String Iterator next called on an incompatible receiver",
            ));
        }
    };
    let s = match o.borrow().props.get("__si_str").map(|p| p.value()) {
        Some(Value::Str(s)) => s,
        _ => return Ok(i.iter_result_obj(Value::Undefined, true)),
    };
    let idx = match o.borrow().props.get("__si_index").map(|p| p.value()) {
        Some(Value::Num(n)) => n as usize,
        _ => 0,
    };
    let mut rest = s[idx.min(s.len())..].chars();
    let Some(ch) = rest.next() else {
        // Exhausted: clear the string so the iterator stays done.
        set_internal(&o, "__si_str", Value::Undefined);
        return Ok(i.iter_result_obj(Value::Undefined, true));
    };
    // A smuggled surrogate pair is one code point: yield both scalars together.
    if let Some(next) = rest.next() {
        if crate::jstr::paired_char(ch, next).is_some() {
            set_internal(
                &o,
                "__si_index",
                Value::Num((idx + ch.len_utf8() + next.len_utf8()) as f64),
            );
            let mut both = String::new();
            both.push(ch);
            both.push(next);
            return Ok(i.iter_result_obj(Value::from_string(both), false));
        }
    }
    set_internal(&o, "__si_index", Value::Num((idx + ch.len_utf8()) as f64));
    Ok(i.iter_result_obj(Value::from_string(ch.to_string()), false))
}

/// `next()` for a generator object built by `make_generator`: walk the buffered values, then throw
/// any stored error, then return `{ value: <return>, done: true }`.
/// Drive a generator's coroutine with a resume signal, returning its `{value, done}` (or propagating
/// a throw). The generators map doubles as the brand check.
fn drive_generator(
    i: &mut Interp,
    this: &Value,
    signal: crate::coroutine::Resume,
) -> Result<Value, Value> {
    use crate::coroutine::{Resume, Suspend};
    use crate::interpreter::GenStep;
    let bare = std::mem::take(&mut i.gen_step) == GenStep::Wanted;
    let key = match this {
        Value::Obj(o) => Gc::as_ptr(o) as usize,
        _ => return Err(i.make_error("TypeError", "Generator method called on a non-generator")),
    };
    let mut coro = match i.generators.remove(&key) {
        Some(c) => c,
        None => return Err(i.make_error("TypeError", "Generator method called on a non-generator")),
    };
    if coro.done() {
        i.generators.insert(key, coro);
        return match signal {
            Resume::Throw(e) => Err(e),
            Resume::Return(v) => Ok(iter_result(i, v, true)),
            Resume::Next(_) => Ok(iter_result(i, Value::Undefined, true)),
        };
    }
    let suspend = coro.resume(i, signal);
    i.generators.insert(key, coro);
    // A `yield*` forwards the inner iterator's result object unwrapped.
    let raw = std::mem::take(&mut i.yield_raw_result);
    match suspend {
        Suspend::Yield(v) if raw && matches!(v, Value::Obj(_)) => Ok(v),
        Suspend::Yield(v) if bare => {
            i.gen_step = GenStep::Yielded;
            Ok(v)
        }
        Suspend::Done(_) if bare => {
            i.gen_step = GenStep::Done;
            Ok(Value::Undefined)
        }
        Suspend::Yield(v) => Ok(iter_result(i, v, false)),
        Suspend::Done(v) => Ok(iter_result(i, v, true)),
        Suspend::Throw(e) => Err(e),
        Suspend::Await(_) => Err(i.make_error("TypeError", "await in a non-async generator")),
    }
}

pub(crate) fn generator_next(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    drive_generator(i, &this, crate::coroutine::Resume::Next(arg(args, 0)))
}

/// `gen.return(v)`: inject a return completion at the suspended `yield` (runs any `finally`).
pub(crate) fn generator_return(
    i: &mut Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    drive_generator(i, &this, crate::coroutine::Resume::Return(arg(args, 0)))
}

/// `gen.throw(e)`: inject a throw at the suspended `yield`.
pub(crate) fn generator_throw(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    drive_generator(i, &this, crate::coroutine::Resume::Throw(arg(args, 0)))
}
fn async_gen_drive(
    i: &mut Interp,
    this: &Value,
    signal: crate::coroutine::Resume,
) -> Result<Value, Value> {
    let r = i.new_promise();
    match this {
        // Brand check: the receiver must be an actual async generator instance; a mismatch
        // rejects the returned promise rather than throwing.
        Value::Obj(o) if i.async_gens.contains(&(Gc::as_ptr(o) as usize)) => {
            i.drive_async_gen(Gc::as_ptr(o) as usize, r.clone(), signal)
        }
        _ => {
            let e = i.make_error(
                "TypeError",
                "AsyncGenerator method called on an incompatible receiver",
            );
            i.reject_promise(&r, e);
        }
    }
    Ok(r)
}
pub(crate) fn async_generator_next(
    i: &mut Interp,
    this: Value,
    a: &[Value],
) -> Result<Value, Value> {
    async_gen_drive(i, &this, crate::coroutine::Resume::Next(arg(a, 0)))
}
pub(crate) fn async_generator_return(
    i: &mut Interp,
    this: Value,
    a: &[Value],
) -> Result<Value, Value> {
    async_gen_drive(i, &this, crate::coroutine::Resume::Return(arg(a, 0)))
}
pub(crate) fn async_generator_throw(
    i: &mut Interp,
    this: Value,
    a: &[Value],
) -> Result<Value, Value> {
    async_gen_drive(i, &this, crate::coroutine::Resume::Throw(arg(a, 0)))
}
/// Microtask reactions that re-drive an async generator when an awaited value settles. `args` is
/// `[keyMarker, resultPromise, settledValue]`.
pub(crate) fn async_gen_react_fulfil(
    i: &mut Interp,
    _t: Value,
    a: &[Value],
) -> Result<Value, Value> {
    let key = match arg(a, 0) {
        Value::Num(n) => n as usize,
        _ => return Ok(Value::Undefined),
    };
    i.drive_async_gen_inner(key, arg(a, 1), crate::coroutine::Resume::Next(arg(a, 2)));
    Ok(Value::Undefined)
}
pub(crate) fn async_gen_react_reject(
    i: &mut Interp,
    _t: Value,
    a: &[Value],
) -> Result<Value, Value> {
    let key = match arg(a, 0) {
        Value::Num(n) => n as usize,
        _ => return Ok(Value::Undefined),
    };
    i.drive_async_gen_inner(key, arg(a, 1), crate::coroutine::Resume::Throw(arg(a, 2)));
    Ok(Value::Undefined)
}
/// AsyncGeneratorAwaitReturn settled: complete the generator and settle the request promise.
/// `args` is `[keyMarker, resultPromise, settledValue]`.
pub(crate) fn async_gen_return_fulfil(
    i: &mut Interp,
    _t: Value,
    a: &[Value],
) -> Result<Value, Value> {
    let key = match arg(a, 0) {
        Value::Num(n) => n as usize,
        _ => return Ok(Value::Undefined),
    };
    let (r, x) = (arg(a, 1), arg(a, 2));
    if let Some(mut coro) = i.generators.remove(&key) {
        if !coro.done() {
            let _ = coro.resume(i, crate::coroutine::Resume::Return(x.clone()));
        }
        i.generators.insert(key, coro);
    }
    let res = i.iter_result_obj(x, true);
    i.resolve_promise(&r, res);
    i.finish_async_gen_step(key);
    Ok(Value::Undefined)
}
pub(crate) fn async_gen_return_reject(
    i: &mut Interp,
    _t: Value,
    a: &[Value],
) -> Result<Value, Value> {
    let key = match arg(a, 0) {
        Value::Num(n) => n as usize,
        _ => return Ok(Value::Undefined),
    };
    let (r, e) = (arg(a, 1), arg(a, 2));
    if let Some(mut coro) = i.generators.remove(&key) {
        if !coro.done() {
            let _ = coro.resume(i, crate::coroutine::Resume::Throw(e.clone()));
        }
        i.generators.insert(key, coro);
    }
    i.reject_promise(&r, e);
    i.finish_async_gen_step(key);
    Ok(Value::Undefined)
}
pub(crate) fn async_iterator_key(i: &Interp) -> Option<Rc<str>> {
    well_known_key(i, "asyncIterator")
}

fn norm_index(n: f64, len: i64) -> i64 {
    // ToIntegerOrInfinity: NaN maps to 0 (undefined args are handled by callers).
    if n.is_nan() {
        return 0;
    }
    let i = if n.is_infinite() {
        if n > 0.0 {
            len
        } else {
            -len - 1
        }
    } else {
        n as i64
    };
    if i < 0 {
        (len + i).max(0)
    } else {
        i.min(len)
    }
}

fn same_value_zero(a: &Value, b: &Value) -> bool {
    if let (Value::Num(x), Value::Num(y)) = (a, b) {
        if x.is_nan() && y.is_nan() {
            return true;
        }
    }
    match (a, b) {
        (Value::Num(x), Value::Num(y)) => x == y,
        _ => same_value(a, b),
    }
}

// ---------------------------------------------------------------------------------------------
// String / Number / Boolean / Math / errors / globals
// ---------------------------------------------------------------------------------------------

/// Canonicalize the locale argument to toLocale{Lower,Upper}Case and return its language subtag
/// (lowercased), or `None` when no locale was supplied. Invalid locales throw RangeError.
#[cfg(feature = "intl")]
fn locale_case_lang(i: &mut Interp, locales: &Value) -> Result<Option<String>, Value> {
    let list = crate::intl::canonicalize_locale_list(i, locales)?;
    Ok(list
        .first()
        .and_then(|l| l.split('-').next())
        .map(|s| s.to_ascii_lowercase()))
}

/// Without ECMA-402 the locale argument is ignored: default (root) case mapping.
#[cfg(not(feature = "intl"))]
fn locale_case_lang(_i: &mut Interp, _locales: &Value) -> Result<Option<String>, Value> {
    Ok(None)
}

/// Language-sensitive lowercasing. Turkish/Azeri map the dotted/dotless I pair specially; all other
/// languages use the default Unicode mapping.
/// The canonical combining class used by the SpecialCasing conditions (0 = base).
fn ccc(cp: u32) -> u8 {
    crate::unicode_norm_impl::ccc(cp)
}

/// From `chars[k+1..]`, the index of a COMBINING DOT ABOVE reachable across marks of combining
/// class other than 0/230 (the SpecialCasing After_I / After_Soft_Dotted scan), if any.
fn absorbable_dot_above(chars: &[char], k: usize) -> Option<usize> {
    let mut j = k + 1;
    while let Some(&m) = chars.get(j) {
        if m == '\u{0307}' {
            return Some(j);
        }
        match ccc(m as u32) {
            0 | 230 => return None,
            _ => j += 1,
        }
    }
    None
}

/// SpecialCasing More_Above: `chars[k]` is followed by a class-230 mark with no intervening
/// class 0/230 character.
fn more_above(chars: &[char], k: usize) -> bool {
    let mut j = k + 1;
    while let Some(&m) = chars.get(j) {
        match ccc(m as u32) {
            230 => return true,
            0 => return false,
            _ => j += 1,
        }
    }
    false
}

/// Unicode Soft_Dotted (the subset with lowercase dots that interact with case mapping).
fn is_soft_dotted(cp: u32) -> bool {
    matches!(
        cp,
        0x69 | 0x6A
            | 0x12F
            | 0x249
            | 0x268
            | 0x29D
            | 0x2B2
            | 0x3F3
            | 0x456
            | 0x458
            | 0x1D62
            | 0x1D96
            | 0x1DA4
            | 0x1DA8
            | 0x1E2D
            | 0x1ECB
            | 0x2071
            | 0x2148..=0x2149
            | 0x2C7C
            | 0x1D422..=0x1D423
            | 0x1D456..=0x1D457
            | 0x1D48A..=0x1D48B
            | 0x1D4BE..=0x1D4BF
            | 0x1D4F2..=0x1D4F3
            | 0x1D526..=0x1D527
            | 0x1D55A..=0x1D55B
            | 0x1D58E..=0x1D58F
            | 0x1D5C2..=0x1D5C3
            | 0x1D5F6..=0x1D5F7
            | 0x1D62A..=0x1D62B
            | 0x1D65E..=0x1D65F
            | 0x1D692..=0x1D693
            | 0x1DF1A
            | 0x1E04C..=0x1E04D
            | 0x1E068
    )
}

fn locale_lower(s: &str, lang: Option<&str>) -> String {
    match lang {
        Some("tr") | Some("az") => {
            let chars: Vec<char> = s.chars().collect();
            let mut out = String::with_capacity(s.len());
            let mut k = 0;
            while k < chars.len() {
                match chars[k] {
                    '\u{0130}' => out.push('i'), // İ → i
                    'I' => {
                        // After_I: a following combining dot above (reachable across non-0/230
                        // marks) is absorbed and I lowercases dotted; otherwise → dotless ı.
                        if let Some(dj) = absorbable_dot_above(&chars, k) {
                            out.push('i');
                            for &m in &chars[k + 1..dj] {
                                out.push(m);
                            }
                            k = dj;
                        } else {
                            out.push('\u{0131}');
                        }
                    }
                    c => out.extend(c.to_lowercase()),
                }
                k += 1;
            }
            out
        }
        Some("lt") => {
            // Lithuanian retains the dot above a lowercased I/J/Į when further above-marks
            // follow, and bakes it into the dotted-accent capitals.
            let chars: Vec<char> = s.chars().collect();
            let mut out = String::with_capacity(s.len());
            for (k, &c) in chars.iter().enumerate() {
                match c {
                    'I' if more_above(&chars, k) => out.push_str("i\u{0307}"),
                    'J' if more_above(&chars, k) => out.push_str("j\u{0307}"),
                    '\u{012E}' if more_above(&chars, k) => out.push_str("\u{012F}\u{0307}"),
                    '\u{00CC}' => out.push_str("i\u{0307}\u{0300}"),
                    '\u{00CD}' => out.push_str("i\u{0307}\u{0301}"),
                    '\u{0128}' => out.push_str("i\u{0307}\u{0303}"),
                    c => out.extend(c.to_lowercase()),
                }
            }
            out
        }
        _ => s.to_lowercase(),
    }
}

/// Language-sensitive uppercasing (Turkish/Azeri dotted-I, Lithuanian dot-above removal).
fn locale_upper(s: &str, lang: Option<&str>) -> String {
    match lang {
        Some("tr") | Some("az") => {
            let mut out = String::with_capacity(s.len());
            for c in s.chars() {
                match c {
                    'i' => out.push('\u{0130}'), // i → İ
                    '\u{0131}' => out.push('I'), // ı → I
                    c => out.extend(c.to_uppercase()),
                }
            }
            out
        }
        Some("lt") => {
            // A combining dot above after a soft-dotted base disappears when uppercasing.
            let chars: Vec<char> = s.chars().collect();
            let mut out = String::with_capacity(s.len());
            let mut k = 0;
            while k < chars.len() {
                let c = chars[k];
                out.extend(c.to_uppercase());
                if is_soft_dotted(c as u32) {
                    if let Some(dj) = absorbable_dot_above(&chars, k) {
                        for &m in &chars[k + 1..dj] {
                            out.push(m);
                        }
                        k = dj;
                    }
                }
                k += 1;
            }
            out
        }
        _ => s.to_uppercase(),
    }
}

/// `String.prototype.charCodeAt`.
pub(crate) fn nf_char_code_at(
    i: &mut crate::interpreter::Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let s = this_string(i, &this)?;
    let n = ab(i.to_number(&arg(args, 0)))?;
    let idx = if n.is_nan() { 0.0 } else { n.trunc() };
    if idx < 0.0 || !idx.is_finite() {
        return Ok(Value::Num(f64::NAN));
    }
    Ok(match i.unit_at(&s, idx as usize) {
        Some(u) => Value::Num(u as f64),
        None => Value::Num(f64::NAN),
    })
}

/// `String.prototype.charAt`.
pub(crate) fn nf_char_at(
    i: &mut crate::interpreter::Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::CharAt, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    let n = ab(i.to_number(&arg(args, 0)))?;
    let idx = if n.is_nan() { 0.0 } else { n.trunc() };
    if idx < 0.0 || !idx.is_finite() {
        return Ok(Value::str(""));
    }
    Ok(match i.unit_at(&s, idx as usize) {
        Some(u) => Value::Str(i.unit_lstr(u)),
        None => Value::str(""),
    })
}

/// `String.prototype.indexOf`.
pub(crate) fn nf_str_index_of(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::IndexOf, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    let needle = ab(i.to_string(&arg(args, 0)))?;
    if s.ascii_hint() {
        // Byte index == unit index; a non-ASCII needle simply can't occur.
        let pos = str_clamp_pos(i, args.get(1), s.len() as i64)?.min(s.len());
        let r = s[pos..].find(&*needle).map(|k| (pos + k) as f64);
        return Ok(Value::Num(r.unwrap_or(-1.0)));
    }
    let len = i.str_len(&s) as i64;
    let pos = str_clamp_pos(i, args.get(1), len)?;
    Ok(Value::Num(
        str_find(i, &s, &needle, pos).map_or(-1.0, |k| k as f64),
    ))
}

/// Whether byte matches of `needle` are exactly its UTF-16 matches: it doesn't begin with a
/// low surrogate or end with a high one, either of which could match half of a pair.
fn needle_bytewise(needle: &str) -> bool {
    let unit = |c: Option<char>| c.and_then(crate::jstr::smuggled).map_or(0, u32::from);
    !(0xDC00..0xE000).contains(&unit(needle.chars().next()))
        && !(0xD800..0xDC00).contains(&unit(needle.chars().next_back()))
}

/// First UTF-16 index `>= pos` (`pos <= length`) where `needle` occurs in `s`.
fn str_find(i: &mut Interp, s: &crate::lstr::LStr, needle: &str, pos: usize) -> Option<usize> {
    if needle.is_empty() {
        return Some(pos);
    }
    if !needle_bytewise(needle) {
        let (h, n) = (crate::jstr::units(s), crate::jstr::units(needle));
        return lumen_common::scan::utf16_find(&h[pos..], &n).map(|k| pos + k);
    }
    let (mut b, mid) = i.unit_pos(s, pos);
    if mid {
        b += 4;
    }
    let k = s[b..].find(needle)?;
    Some(i.unit_of_byte(s, b + k))
}

/// Whether `needle` occurs in `s` at UTF-16 index `pos` (`pos <= length`).
fn str_match_at(i: &mut Interp, s: &crate::lstr::LStr, pos: usize, needle: &str) -> bool {
    let (b, mid) = i.unit_pos(s, pos);
    if !mid && needle_bytewise(needle) {
        return s.as_bytes()[b..].starts_with(needle.as_bytes());
    }
    let mut it = crate::jstr::UnitIter::new(&s[b..]);
    if mid {
        it.next();
    }
    crate::jstr::UnitIter::new(needle).all(|u| it.next() == Some(u))
}

/// `String.prototype.includes`.
pub(crate) fn nf_str_includes(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::Includes, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    if arg_is_regexp(i, &arg(args, 0))? {
        return Err(i.make_error("TypeError", "argument must not be a regular expression"));
    }
    let needle = ab(i.to_string(&arg(args, 0)))?;
    if s.ascii_hint() {
        let pos = str_clamp_pos(i, args.get(1), s.len() as i64)?;
        return Ok(Value::Bool(
            needle.is_ascii() && s[pos..].contains(&*needle),
        ));
    }
    let len = i.str_len(&s) as i64;
    let pos = str_clamp_pos(i, args.get(1), len)?;
    Ok(Value::Bool(str_find(i, &s, &needle, pos).is_some()))
}

/// `String.prototype.startsWith`.
pub(crate) fn nf_str_starts_with(
    i: &mut Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::StartsWith, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    if arg_is_regexp(i, &arg(args, 0))? {
        return Err(i.make_error("TypeError", "argument must not be a regular expression"));
    }
    let needle = ab(i.to_string(&arg(args, 0)))?;
    if s.ascii_hint() {
        let pos = match args.get(1) {
            None | Some(Value::Undefined) => 0,
            v => str_clamp_pos(i, v, s.len() as i64)?,
        };
        return Ok(Value::Bool(
            s.as_bytes()[pos..].starts_with(needle.as_bytes()),
        ));
    }
    let len = i.str_len(&s) as i64;
    let pos = str_clamp_pos(i, args.get(1), len)?;
    Ok(Value::Bool(str_match_at(i, &s, pos, &needle)))
}

/// `String.prototype.endsWith`.
pub(crate) fn nf_str_ends_with(
    i: &mut Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::EndsWith, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    if arg_is_regexp(i, &arg(args, 0))? {
        return Err(i.make_error("TypeError", "argument must not be a regular expression"));
    }
    let needle = ab(i.to_string(&arg(args, 0)))?;
    if s.ascii_hint() {
        let end = match args.get(1) {
            Some(v) if !matches!(v, Value::Undefined) => str_clamp_pos(i, Some(v), s.len() as i64)?,
            _ => s.len(),
        };
        return Ok(Value::Bool(
            s.as_bytes()[..end].ends_with(needle.as_bytes()),
        ));
    }
    let len = i.str_len(&s) as i64;
    // endsWith's optional argument is the END position (default = length).
    let end = match args.get(1) {
        Some(v) if !matches!(v, Value::Undefined) => str_clamp_pos(i, Some(v), len)?,
        _ => len as usize,
    };
    let n = crate::str_index::unit_len(&needle);
    Ok(Value::Bool(
        end >= n && str_match_at(i, &s, end - n, &needle),
    ))
}

/// `String.prototype.toUpperCase`.
pub(crate) fn nf_str_to_upper_case(
    i: &mut Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::ToUpperCase, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    if s.ascii_hint() {
        if !s.bytes().any(|b| b.is_ascii_lowercase()) {
            return Ok(Value::Str(s));
        }
        return Ok(Value::from_string(lumen_common::scan::ascii_case(&s, true)));
    }
    Ok(Value::from_string(s.to_uppercase()))
}

/// `String.prototype.toLowerCase`.
pub(crate) fn nf_str_to_lower_case(
    i: &mut Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::ToLowerCase, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    if s.ascii_hint() {
        if !s.bytes().any(|b| b.is_ascii_uppercase()) {
            return Ok(Value::Str(s));
        }
        return Ok(Value::from_string(lumen_common::scan::ascii_case(
            &s, false,
        )));
    }
    Ok(Value::from_string(s.to_lowercase()))
}

/// `String.prototype.trim`.
pub(crate) fn nf_str_trim(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::Trim, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    Ok(trimmed(&s, true, true))
}

/// `String.prototype.at`.
pub(crate) fn nf_str_at(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::At, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    if s.ascii_hint() {
        let len = s.len() as i64;
        let n = ab(i.to_number(&arg(args, 0)))?;
        let mut idx = if n.is_nan() {
            0
        } else {
            n.trunc().clamp(-1e18, 1e18) as i64
        };
        if idx < 0 {
            idx += len;
        }
        return Ok(if idx < 0 || idx >= len {
            Value::Undefined
        } else {
            Value::Str(i.unit_lstr(s.as_bytes()[idx as usize] as u16))
        });
    }
    let len = i.str_len(&s) as i64;
    let mut idx = ab(i.to_number(&arg(args, 0)))? as i64;
    if idx < 0 {
        idx += len;
    }
    Ok(if idx < 0 || idx >= len {
        Value::Undefined
    } else {
        match i.unit_at(&s, idx as usize) {
            Some(u) => Value::Str(i.unit_lstr(u)),
            None => Value::Undefined,
        }
    })
}

/// `String.prototype.trimStart`.
pub(crate) fn nf_str_trim_start(
    i: &mut Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::TrimStart, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    Ok(trimmed(&s, true, false))
}

/// `String.prototype.trimEnd`.
pub(crate) fn nf_str_trim_end(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::TrimEnd, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    Ok(trimmed(&s, false, true))
}

// ---- String fast paths -----------------------------------------------------------------------

/// The `String.prototype` methods with a pure fast path ([`str_fast`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StrFast {
    At,
    CharAt,
    StartsWith,
    EndsWith,
    Includes,
    IndexOf,
    Slice,
    Trim,
    TrimStart,
    TrimEnd,
    ToUpperCase,
    ToLowerCase,
}

/// The first index of `n` in `h`: a plain scan for a short search (`str::find`'s two-way
/// searcher costs more to set up than that takes), else that searcher.
fn find_str(h: &str, n: &str) -> Option<usize> {
    if n.len() > 8 || h.len() > 256 {
        return h.find(n);
    }
    let (h, n) = (h.as_bytes(), n.as_bytes());
    let Some((&first, rest)) = n.split_first() else {
        return Some(0);
    };
    let last = h.len().checked_sub(n.len())?;
    (0..=last).find(|&k| h[k] == first && &h[k + 1..k + n.len()] == rest)
}

/// The ASCII string `s` in one case. A short one is converted on the stack and copied once into
/// the result, with no intermediate `String`.
fn ascii_case_value(s: &str, upper: bool) -> Value {
    const SMALL: usize = 128;
    if s.len() > SMALL {
        return Value::from_string(lumen_common::scan::ascii_case(s, upper));
    }
    let mut buf = [0u8; SMALL];
    let out = &mut buf[..s.len()];
    out.copy_from_slice(s.as_bytes());
    if upper {
        out.make_ascii_uppercase();
    } else {
        out.make_ascii_lowercase();
    }
    // SAFETY: `s` is ASCII and the conversion keeps it so.
    Value::Str(crate::lstr::LStr::from(unsafe { std::str::from_utf8_unchecked(out) }))
}

fn str_fast_this(k: StrFast, this: &Value, args: &[Value]) -> Option<Value> {
    match this {
        Value::Str(s) => str_fast(k, s, args),
        _ => None,
    }
}

/// ToIntegerOrInfinity of a position argument whose conversion is pure: absent or `undefined`
/// (NaN, so 0) or a Number. `None` for anything else (its conversion may run JS or throw).
fn fast_int_arg(args: &[Value], k: usize) -> Option<f64> {
    match args.get(k) {
        None | Some(Value::Undefined) => Some(0.0),
        Some(Value::Num(n)) if n.is_nan() => Some(0.0),
        Some(Value::Num(n)) => Some(n.trunc()),
        Some(_) => None,
    }
}

/// `s.<k>(...args)` for a primitive String `s` when no argument needs a conversion that could
/// run JS or throw (String needles, Number positions) and `s` is all-ASCII where positions are
/// involved: exactly the method's result, with no observable step skipped. `None` defers to
/// the full method.
pub(crate) fn str_fast(k: StrFast, s: &crate::lstr::LStr, args: &[Value]) -> Option<Value> {
    let len = s.len() as i64;
    let clamp = |n: f64| n.clamp(0.0, len as f64) as usize;
    let needle = || match args.first() {
        Some(Value::Str(n)) => Some(n),
        _ => None,
    };
    Some(match k {
        StrFast::Trim => trimmed(s, true, true),
        StrFast::TrimStart => trimmed(s, true, false),
        StrFast::TrimEnd => trimmed(s, false, true),
        _ if !s.ascii_hint() => return None,
        StrFast::At => {
            let n = fast_int_arg(args, 0)?;
            let idx = if n < 0.0 { n + len as f64 } else { n };
            if idx < 0.0 || idx >= len as f64 {
                Value::Undefined
            } else {
                Value::Str(crate::jstr::unit_lstr(s.as_bytes()[idx as usize] as u16))
            }
        }
        StrFast::CharAt => {
            let n = fast_int_arg(args, 0)?;
            if n < 0.0 || n >= len as f64 {
                Value::str("")
            } else {
                Value::Str(crate::jstr::unit_lstr(s.as_bytes()[n as usize] as u16))
            }
        }
        StrFast::StartsWith => {
            let n = needle()?;
            let pos = clamp(fast_int_arg(args, 1)?);
            Value::Bool(s.as_bytes()[pos..].starts_with(n.as_bytes()))
        }
        StrFast::EndsWith => {
            let n = needle()?;
            let end = match args.get(1) {
                None | Some(Value::Undefined) => s.len(),
                Some(_) => clamp(fast_int_arg(args, 1)?),
            };
            Value::Bool(s.as_bytes()[..end].ends_with(n.as_bytes()))
        }
        StrFast::Includes => {
            let n = needle()?;
            let pos = clamp(fast_int_arg(args, 1)?);
            Value::Bool(n.is_ascii() && find_str(&s[pos..], n).is_some())
        }
        StrFast::IndexOf => {
            let n = needle()?;
            let pos = clamp(fast_int_arg(args, 1)?);
            let at = find_str(&s[pos..], n);
            Value::Num(at.map_or(-1.0, |k| (pos + k) as f64))
        }
        StrFast::Slice => {
            let start = match args.first() {
                None | Some(Value::Undefined) => 0,
                Some(Value::Num(n)) => norm_index(*n, len),
                Some(_) => return None,
            };
            let end = match args.get(1) {
                None | Some(Value::Undefined) => len,
                Some(Value::Num(n)) => norm_index(*n, len),
                Some(_) => return None,
            };
            if start < end {
                Value::Str(s.sub(&s[start as usize..end as usize]))
            } else {
                Value::str("")
            }
        }
        StrFast::ToUpperCase => {
            if s.bytes().any(|b| b.is_ascii_lowercase()) {
                ascii_case_value(s, true)
            } else {
                Value::Str(s.clone())
            }
        }
        StrFast::ToLowerCase => {
            if s.bytes().any(|b| b.is_ascii_uppercase()) {
                ascii_case_value(s, false)
            } else {
                Value::Str(s.clone())
            }
        }
    })
}

fn this_string(i: &mut Interp, this: &Value) -> Result<crate::lstr::LStr, Value> {
    match this {
        Value::Str(s) => Ok(s.clone()),
        Value::Obj(o) => {
            let wrapped = o.borrow().str_wrap();
            match wrapped {
                Some(s) => Ok(s),
                None => ab(i.to_string(this)),
            }
        }
        // String.prototype methods RequireObjectCoercible(this): null/undefined → TypeError.
        Value::Undefined | Value::Null => Err(i.make_error(
            "TypeError",
            "String.prototype method called on null or undefined",
        )),
        _ => ab(i.to_string(this)),
    }
}

/// JS WhiteSpace + LineTerminator (includes U+FEFF, which Rust's char::is_whitespace omits).
pub(crate) fn is_js_ws(c: char) -> bool {
    (c.is_whitespace() && c != '\u{85}') || c == '\u{FEFF}'
}

/// TrimString: the receiver itself when nothing is trimmed (no copy).
fn trimmed(s: &crate::lstr::LStr, start: bool, end: bool) -> Value {
    let mut t: &str = s;
    if start {
        t = t.trim_start_matches(is_js_ws);
    }
    if end {
        t = t.trim_end_matches(is_js_ws);
    }
    Value::Str(s.sub(t))
}

/// IsRegExp(arg): true if it has a truthy `@@match`, or (fallback) is a compiled RegExp object.
fn arg_is_regexp(i: &mut Interp, v: &Value) -> Result<bool, Value> {
    if let Value::Obj(o) = v {
        if let Some(k) = well_known_key(i, "match") {
            let m = ab(i.get_member(v, &k))?;
            if !matches!(m, Value::Undefined | Value::Null) {
                return Ok(i.to_boolean(&m));
            }
        }
        return Ok(i.regexps.contains_key(&(Gc::as_ptr(o) as usize)));
    }
    Ok(false)
}

/// ToIntegerOrInfinity of an optional position argument, clamped to `[0, len]`.
fn str_clamp_pos(i: &mut Interp, v: Option<&Value>, len: i64) -> Result<usize, Value> {
    let n = match v {
        Some(v) if !matches!(v, Value::Undefined) => ab(i.to_number(v))?,
        _ => 0.0,
    };
    let n = if n.is_nan() { 0 } else { n.trunc() as i64 };
    Ok(n.clamp(0, len) as usize)
}

/// CreateHTML (Annex B): wrap the coerced `this` string in `<tag attr="value">…</tag>`.
fn create_html(
    i: &mut Interp,
    this: Value,
    tag: &str,
    attr: &str,
    value: &Value,
) -> Result<Value, Value> {
    let s = this_string(i, &this)?;
    let mut p = format!("<{tag}");
    if !attr.is_empty() {
        let v = ab(i.to_string(value))?;
        p.push_str(&format!(" {attr}=\"{}\"", v.replace('"', "&quot;")));
    }
    Ok(Value::from_string(format!("{p}>{s}</{tag}>")))
}

pub(crate) fn nf_string_replace(
    i: &mut Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    if matches!(this, Value::Undefined | Value::Null) {
        return Err(i.make_error(
            "TypeError",
            "String.prototype.replace called on null or undefined",
        ));
    }
    // An object search value with a @@replace method handles the operation.
    let search = arg(args, 0);
    if matches!(search, Value::Obj(_)) {
        if let Some(r) = regexp::string_replace_pristine(i, &this, args) {
            return r;
        }
        if let Some(key) = well_known_key(i, "replace") {
            let replacer = ab(i.get_member(&search, &key))?;
            if !matches!(replacer, Value::Undefined | Value::Null) {
                if !replacer.is_callable() {
                    return Err(i.make_error("TypeError", "@@replace is not callable"));
                }
                return ab(i.call(replacer, search.clone(), &[this.clone(), arg(args, 1)]));
            }
        }
    }
    let subject = this_string(i, &this)?;
    let s: &str = &subject;
    let pat = ab(i.to_string(&arg(args, 0)))?;
    let repl = prep_repl(i, &arg(args, 1))?;
    match s.find(pat.as_ref()) {
        None => Ok(Value::Str(subject.clone())),
        Some(pos) => {
            let matched = &s[pos..pos + pat.len()];
            let rep = string_replacement(i, &repl, matched, s, pos)?;
            let mut out = String::with_capacity(s.len() - pat.len() + rep.len());
            out.push_str(&s[..pos]);
            out.push_str(&rep);
            out.push_str(&s[pos + pat.len()..]);
            if out.is_ascii() {
                return Ok(Value::from_string(out));
            }
            Ok(Value::from_string(
                crate::jstr::canonicalize(&out).unwrap_or(out),
            ))
        }
    }
}

pub(crate) fn nf_string_match(i: &mut Interp, this: Value, a: &[Value]) -> Result<Value, Value> {
    // RequireObjectCoercible(this), then dispatch to an Object regexp's @@match.
    if matches!(this, Value::Undefined | Value::Null) {
        return Err(i.make_error(
            "TypeError",
            "String.prototype.match called on null or undefined",
        ));
    }
    let regexp = arg(a, 0);
    if matches!(regexp, Value::Obj(_)) {
        // A pristine RegExp's @@match lookup is unobservable: call the intrinsic directly.
        if let Some(r) = regexp::string_match_pristine(i, &this, &regexp) {
            return r;
        }
        if let Some(key) = well_known_key(i, "match") {
            let matcher = ab(i.get_member(&regexp, &key))?;
            if !matches!(matcher, Value::Undefined | Value::Null) {
                if !matcher.is_callable() {
                    return Err(i.make_error("TypeError", "@@match is not callable"));
                }
                return ab(i.call(matcher, regexp.clone(), std::slice::from_ref(&this)));
            }
        }
    }
    // Otherwise build a RegExp from the argument and invoke its @@match.
    let s = this_string(i, &this)?;
    let pattern = if matches!(regexp, Value::Undefined) {
        String::new()
    } else {
        ab(i.to_string(&regexp))?.to_string()
    };
    let rx = ab(i.make_regexp(&pattern, ""))?;
    let key = well_known_key(i, "match").unwrap();
    let matcher = ab(i.get_member(&rx, &key))?;
    ab(i.call(matcher, rx, &[Value::Str(s)]))
}

pub(crate) fn nf_string_split(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    // RequireObjectCoercible(this), then dispatch to an Object separator's @@split.
    if matches!(this, Value::Undefined | Value::Null) {
        return Err(i.make_error(
            "TypeError",
            "String.prototype.split called on null or undefined",
        ));
    }
    let separator = arg(args, 0);
    if matches!(separator, Value::Obj(_)) {
        if let Some(key) = well_known_key(i, "split") {
            let splitter = ab(i.get_member(&separator, &key))?;
            if !matches!(splitter, Value::Undefined | Value::Null) {
                if !splitter.is_callable() {
                    return Err(i.make_error("TypeError", "@@split is not callable"));
                }
                return ab(i.call(splitter, separator.clone(), &[this.clone(), arg(args, 1)]));
            }
        }
    }
    // No bound of its own: a string holds at most `MAX_STR_LEN` units, so the result has at
    // most that many pieces plus one, below `MAX_ARRAY_OP_LEN`.
    let s = this_string(i, &this)?;
    // `limit` (ToUint32) caps the number of pieces; 0 → empty result — but ToString of the
    // separator is observable BEFORE the zero-limit shortcut.
    let limit = match arg(args, 1) {
        Value::Undefined => u32::MAX as usize,
        v => {
            let n = ab(i.to_number(&v))?;
            crate::eval::to_int32(n) as u32 as usize
        }
    };
    let is_live_regexp =
        matches!(&arg(args, 0), Value::Obj(o) if i.regexps.contains_key(&(Gc::as_ptr(o) as usize)));
    let sep_str: Option<Rc<str>> = match &arg(args, 0) {
        Value::Undefined => None,
        _ if is_live_regexp => None,
        v => Some(ab(i.to_string(v))?.into()),
    };
    if limit == 0 {
        return Ok(i.make_array(Vec::new()));
    }
    // Regex separator: split on each match (group captures are inserted between pieces).
    if let Value::Obj(o) = &arg(args, 0) {
        if i.regexps.contains_key(&(Gc::as_ptr(o) as usize)) {
            let re = i.regexps[&(Gc::as_ptr(o) as usize)].clone();
            let text = i.re_text(re.unicode, &s);
            let mut parts = Vec::new();
            let mut last = 0;
            let found = regex_find_all(&re, &text).map_err(|e| regexp::backtrack_error(i, e))?;
            'outer: for caps in found {
                let (a, b) = caps[0].unwrap();
                // Skip a zero-width match at the very start or end of the string.
                if a == b && (b == 0 || a >= text.len()) {
                    continue;
                }
                parts.push(Value::Str(text.slice_str(last, a)));
                if parts.len() >= limit {
                    break;
                }
                for g in 1..=re.ngroups {
                    parts.push(match caps[g] {
                        Some((x, y)) => Value::Str(text.slice_str(x, y)),
                        None => Value::Undefined,
                    });
                    if parts.len() >= limit {
                        break 'outer;
                    }
                }
                last = b;
            }
            if parts.len() < limit {
                parts.push(Value::Str(text.slice_str(last, text.len())));
            }
            parts.truncate(limit);
            return Ok(i.make_array(parts));
        }
    }
    match sep_str {
        None => Ok(i.make_array(vec![Value::Str(s)])),
        Some(sep) => {
            // Splitting on "" yields one piece per UTF-16 code unit (a surrogate pair
            // becomes its two lone halves).
            // A large split on a plain separator comes back as a lazy view over `s` (see
            // `crate::split_view`): same pieces, one u32 each until read.
            if !sep.is_empty() {
                if let Some(view) = crate::split_view::split_offsets(&s, &sep, limit) {
                    return Ok(crate::split_view::make_view(&i.array_proto, view));
                }
            }
            let mut parts: Vec<Value> = if sep.is_empty() {
                crate::jstr::units(&s)
                    .into_iter()
                    .map(|u| Value::Str(crate::jstr::unit_lstr(u)))
                    .collect()
            } else {
                s.split(sep.as_ref())
                    .take(limit)
                    .map(|p| Value::Str(s.sub(p)))
                    .collect()
            };
            parts.truncate(limit);
            Ok(i.make_array(parts))
        }
    }
}

fn install_string(it: &mut Interp) {
    let sp = it.string_proto.clone();
    // It is itself a string object, of the empty string.
    sp.borrow_mut().props.insert("length", Property::data(Value::Num(0.0), false, false, false));
    // String.prototype[@@iterator]: a lazy String Iterator over the receiver, by code point.
    if let Some(sym) = it.iterator_sym.clone() {
        let f = it.make_native("[Symbol.iterator]", 0, |i, this, _| {
            let s = this_string(i, &this)?;
            let obj = Object::new(i.extra_protos.get("%StringIteratorPrototype%").cloned());
            set_internal(&obj, "__si_str", Value::Str(s));
            set_internal(&obj, "__si_index", Value::Num(0.0));
            Ok(Value::Obj(obj))
        });
        sp.borrow_mut()
            .props
            .insert(Interp::sym_key(&sym), Property::builtin(Value::Obj(f)));
    }
    it.def_method(&sp, "toString", 0, |i, this, _| string_this_value(i, &this));
    it.def_method(&sp, "valueOf", 0, |i, this, _| string_this_value(i, &this));
    it.def_method(&sp, "charAt", 1, nf_char_at);
    it.def_method(&sp, "charCodeAt", 1, nf_char_code_at);
    it.def_method(&sp, "indexOf", 1, nf_str_index_of);
    it.def_method(&sp, "lastIndexOf", 1, |i, this, args| {
        let s = this_string(i, &this)?;
        let needle = ab(i.to_string(&arg(args, 0)))?;
        if s.ascii_hint() {
            // Byte index == unit index; a non-ASCII needle simply can't occur.
            let len = s.len();
            let limit = match arg(args, 1) {
                Value::Undefined => len,
                v => {
                    let p = ab(i.to_number(&v))?;
                    if p.is_nan() {
                        len
                    } else {
                        (p.max(0.0) as usize).min(len)
                    }
                }
            };
            if !needle.is_ascii() || needle.len() > len {
                return Ok(Value::Num(-1.0));
            }
            let end = (limit + needle.len()).min(len);
            return Ok(Value::Num(
                s[..end].rfind(&*needle).map_or(-1.0, |k| k as f64),
            ));
        }
        // Optional `position`: search for the last occurrence starting at or before it.
        let len = i.str_len(&s);
        let limit = match arg(args, 1) {
            Value::Undefined => len,
            v => {
                let p = ab(i.to_number(&v))?;
                if p.is_nan() {
                    len
                } else {
                    (p.max(0.0) as usize).min(len)
                }
            }
        };
        if needle.is_empty() {
            return Ok(Value::Num(limit as f64));
        }
        if !needle_bytewise(&needle) {
            let (chars, nchars) = (crate::jstr::units(&s), crate::jstr::units(&needle));
            let mut found = -1.0;
            let mut start = 0;
            while start + nchars.len() <= chars.len() && start <= limit {
                if chars[start..start + nchars.len()] == nchars[..] {
                    found = start as f64;
                }
                start += 1;
            }
            return Ok(Value::Num(found));
        }
        // A match ends by unit `limit + n`; one cannot end inside a surrogate pair.
        let n = crate::str_index::unit_len(&needle);
        let (end, _) = i.unit_pos(&s, (limit + n).min(len));
        Ok(Value::Num(match s[..end].rfind(&*needle) {
            Some(k) => i.unit_of_byte(&s, k) as f64,
            None => -1.0,
        }))
    });
    it.def_method(&sp, "toLocaleLowerCase", 0, |i, this, args| {
        let s = this_string(i, &this)?;
        let lang = locale_case_lang(i, &arg(args, 0))?;
        Ok(Value::from_string(locale_lower(&s, lang.as_deref())))
    });
    it.def_method(&sp, "toLocaleUpperCase", 0, |i, this, args| {
        let s = this_string(i, &this)?;
        let lang = locale_case_lang(i, &arg(args, 0))?;
        Ok(Value::from_string(locale_upper(&s, lang.as_deref())))
    });
    it.def_method(&sp, "normalize", 0, |i, this, args| {
        let s = this_string(i, &this)?;
        let form = match arg(args, 0) {
            Value::Undefined => "NFC".to_string(),
            v => ab(i.to_string(&v))?.to_string(),
        };
        if !matches!(form.as_str(), "NFC" | "NFD" | "NFKC" | "NFKD") {
            return Err(i.make_error(
                "RangeError",
                "The normalization form should be one of NFC, NFD, NFKC, NFKD",
            ));
        }
        let cps = crate::jstr::code_points(&s);
        let out = crate::unicode_norm_impl::normalize(&cps, &form);
        Ok(Value::from_string(crate::jstr::from_code_points(&out)))
    });
    it.def_method(&sp, "includes", 1, nf_str_includes);
    it.def_method(&sp, "startsWith", 1, nf_str_starts_with);
    it.def_method(&sp, "endsWith", 1, nf_str_ends_with);
    it.def_method(&sp, "slice", 2, nf_string_slice);
    string_substring::install(it, &sp);
    // Annex B B.2.3.1 String.prototype.substr(start, length).
    it.def_method(&sp, "substr", 2, |i, this, args| {
        let s = this_string(i, &this)?;
        let size = i.str_len(&s) as i64;
        let n = ab(i.to_number(&arg(args, 0)))?;
        // ToIntegerOrInfinity truncates first, so -0.5 is +0, not a from-the-end index.
        let n = n.trunc();
        let mut start = if n.is_nan() {
            0
        } else if n < 0.0 {
            (size + n as i64).max(0)
        } else {
            (n as i64).min(size)
        };
        let len = match arg(args, 1) {
            Value::Undefined => size,
            v => {
                let l = ab(i.to_number(&v))?;
                if l.is_nan() {
                    0
                } else {
                    (l as i64).max(0)
                }
            }
        };
        let count = len.min(size - start).max(0);
        if count <= 0 {
            return Ok(Value::from_string(String::new()));
        }
        if start < 0 {
            start = 0;
        }
        Ok(i.unit_slice(&s, start as usize, (start + count) as usize))
    });
    // Annex B B.2.3 HTML-wrapper methods (CreateHTML): each wraps the string in a tag.
    it.def_method(&sp, "anchor", 1, |i, t, a| {
        create_html(i, t, "a", "name", &arg(a, 0))
    });
    it.def_method(&sp, "link", 1, |i, t, a| {
        create_html(i, t, "a", "href", &arg(a, 0))
    });
    it.def_method(&sp, "fontcolor", 1, |i, t, a| {
        create_html(i, t, "font", "color", &arg(a, 0))
    });
    it.def_method(&sp, "fontsize", 1, |i, t, a| {
        create_html(i, t, "font", "size", &arg(a, 0))
    });
    it.def_method(&sp, "big", 0, |i, t, _| {
        create_html(i, t, "big", "", &Value::Undefined)
    });
    it.def_method(&sp, "blink", 0, |i, t, _| {
        create_html(i, t, "blink", "", &Value::Undefined)
    });
    it.def_method(&sp, "bold", 0, |i, t, _| {
        create_html(i, t, "b", "", &Value::Undefined)
    });
    it.def_method(&sp, "fixed", 0, |i, t, _| {
        create_html(i, t, "tt", "", &Value::Undefined)
    });
    it.def_method(&sp, "italics", 0, |i, t, _| {
        create_html(i, t, "i", "", &Value::Undefined)
    });
    it.def_method(&sp, "small", 0, |i, t, _| {
        create_html(i, t, "small", "", &Value::Undefined)
    });
    it.def_method(&sp, "strike", 0, |i, t, _| {
        create_html(i, t, "strike", "", &Value::Undefined)
    });
    it.def_method(&sp, "sub", 0, |i, t, _| {
        create_html(i, t, "sub", "", &Value::Undefined)
    });
    it.def_method(&sp, "sup", 0, |i, t, _| {
        create_html(i, t, "sup", "", &Value::Undefined)
    });
    it.def_method(&sp, "toUpperCase", 0, nf_str_to_upper_case);
    it.def_method(&sp, "toLowerCase", 0, nf_str_to_lower_case);
    // lumen strings are valid UTF-8, so they're always well-formed.
    it.def_method(&sp, "isWellFormed", 0, |i, this, _| {
        let s = this_string(i, &this)?;
        Ok(Value::Bool(!crate::jstr::has_lone_surrogate(&s)))
    });
    it.def_method(&sp, "toWellFormed", 0, |i, this, _| {
        let s = this_string(i, &this)?;
        if !crate::jstr::has_lone_surrogate(&s) {
            return Ok(Value::Str(s));
        }
        let fixed: String = s
            .chars()
            .map(|c| {
                if crate::jstr::smuggled(c).is_some() {
                    '\u{FFFD}'
                } else {
                    c
                }
            })
            .collect();
        Ok(Value::from_string(fixed))
    });
    it.def_method(&sp, "trim", 0, nf_str_trim);
    it.def_method(&sp, "localeCompare", 1, |i, this, args| {
        // RequireObjectCoercible + ToString this, then delegate to Intl.Collator.
        let a = this_string(i, &this)?;
        let b = ab(i.to_string(&arg(args, 0)))?;
        #[cfg(feature = "intl")]
        if matches!(arg(args, 2), Value::Undefined) {
            let order = match arg(args, 1) {
                Value::Undefined => Some(crate::intl::collator::compare_default(&a, &b)),
                Value::Str(locale) => Some(crate::intl::collator::compare_in(i, &a, &b, &locale)?),
                _ => None,
            };
            if let Some(order) = order {
                return Ok(Value::Num(order as i32 as f64));
            }
        }
        let (a, b) = (Value::Str(a), Value::Str(b));
        intl_delegate(
            i,
            "Collator",
            arg(args, 1),
            arg(args, 2),
            "compare",
            &[a, b],
        )
    });
    it.def_method(&sp, "toLocaleString", 0, |i, this, _| {
        Ok(Value::Str(this_string(i, &this)?))
    });
    it.def_method(&sp, "concat", 1, |i, this, args| {
        let mut s = this_string(i, &this)?.to_string();
        for a in args {
            s = crate::jstr::concat(&s, &ab(i.to_string(a))?);
            if s.len() > MAX_STR_LEN {
                return Err(i.make_error("RangeError", "Invalid string length"));
            }
        }
        Ok(Value::from_string(s))
    });
    it.def_method(&sp, "repeat", 1, |i, this, args| {
        let s = this_string(i, &this)?;
        let n = ab(i.to_number(&arg(args, 0)))?;
        if n < 0.0 || n.is_infinite() {
            return Err(i.make_error("RangeError", "invalid count value"));
        }
        let count = n as usize;
        if size::repeat(s.len(), count, MAX_STR_LEN).is_err() {
            return Err(i.make_error("RangeError", "Invalid string length"));
        }
        let out = s.repeat(count);
        Ok(Value::from_string(
            crate::jstr::canonicalize(&out).unwrap_or(out),
        ))
    });
    it.def_method(&sp, "split", 2, nf_string_split);
    it.def_method(&sp, "at", 1, nf_str_at);
    it.def_method(&sp, "codePointAt", 1, nf_code_point_at);
    it.def_method(&sp, "trimStart", 0, nf_str_trim_start);
    it.def_method(&sp, "trimEnd", 0, nf_str_trim_end);
    // Annex B aliases: trimLeft/trimRight ARE trimStart/trimEnd (same function objects).
    for (alias, target) in [("trimLeft", "trimStart"), ("trimRight", "trimEnd")] {
        let p = sp.borrow().props.get(target).map(|p| p.clone());
        if let Some(p) = p {
            sp.borrow_mut().props.insert(alias, p);
        }
    }
    it.def_method(&sp, "padStart", 1, |i, this, args| {
        string_pad(i, this, args, true)
    });
    it.def_method(&sp, "padEnd", 1, |i, this, args| {
        string_pad(i, this, args, false)
    });
    it.def_method(&sp, "match", 1, nf_string_match);
    it.def_method(&sp, "search", 1, |i, this, a| {
        // RequireObjectCoercible(this), then dispatch to an Object regexp's @@search.
        if matches!(this, Value::Undefined | Value::Null) {
            return Err(i.make_error(
                "TypeError",
                "String.prototype.search called on null or undefined",
            ));
        }
        let regexp = arg(a, 0);
        if matches!(regexp, Value::Obj(_)) {
            if let Some(key) = well_known_key(i, "search") {
                let searcher = ab(i.get_member(&regexp, &key))?;
                if !matches!(searcher, Value::Undefined | Value::Null) {
                    if !searcher.is_callable() {
                        return Err(i.make_error("TypeError", "@@search is not callable"));
                    }
                    return ab(i.call(searcher, regexp.clone(), std::slice::from_ref(&this)));
                }
            }
        }
        // Otherwise build a RegExp from the argument and invoke its @@search.
        let s = this_string(i, &this)?;
        let pattern = if matches!(regexp, Value::Undefined) {
            String::new()
        } else {
            ab(i.to_string(&regexp))?.to_string()
        };
        let rx = ab(i.make_regexp(&pattern, ""))?;
        let key = well_known_key(i, "search").unwrap();
        let searcher = ab(i.get_member(&rx, &key))?;
        ab(i.call(searcher, rx, &[Value::Str(s)]))
    });
    it.def_method(&sp, "matchAll", 1, |i, this, a| {
        // RequireObjectCoercible(this).
        if matches!(this, Value::Undefined | Value::Null) {
            return Err(i.make_error(
                "TypeError",
                "String.prototype.matchAll called on null or undefined",
            ));
        }
        let regexp = arg(a, 0);
        if !matches!(regexp, Value::Undefined | Value::Null) {
            // A RegExp argument must be global; then dispatch to its @@matchAll if present.
            if arg_is_regexp(i, &regexp)? {
                let flags = ab(i.get_member(&regexp, "flags"))?;
                if matches!(flags, Value::Undefined | Value::Null) {
                    return Err(i.make_error("TypeError", "regexp.flags is null or undefined"));
                }
                let fs = ab(i.to_string(&flags))?;
                if !fs.contains('g') {
                    return Err(i.make_error(
                        "TypeError",
                        "String.prototype.matchAll called with a non-global RegExp",
                    ));
                }
            }
            // Only an Object's @@matchAll is consulted; a primitive goes to the string path.
            if matches!(regexp, Value::Obj(_)) {
                if let Some(key) = well_known_key(i, "matchAll") {
                    let matcher = ab(i.get_member(&regexp, &key))?;
                    if !matches!(matcher, Value::Undefined | Value::Null) {
                        if !matcher.is_callable() {
                            return Err(i.make_error("TypeError", "@@matchAll is not callable"));
                        }
                        return ab(i.call(matcher, regexp.clone(), std::slice::from_ref(&this)));
                    }
                }
            }
        }
        // Otherwise build a global RegExp from the argument and invoke its @@matchAll.
        let s = this_string(i, &this)?;
        let pattern = if matches!(regexp, Value::Undefined) {
            String::new()
        } else {
            ab(i.to_string(&regexp))?.to_string()
        };
        let rx = ab(i.make_regexp(&pattern, "g"))?;
        let key = well_known_key(i, "matchAll").unwrap();
        let matcher = ab(i.get_member(&rx, &key))?;
        ab(i.call(matcher, rx, &[Value::Str(s)]))
    });
    it.def_method(&sp, "replace", 2, nf_string_replace);
    it.def_method(&sp, "replaceAll", 2, |i, this, args| {
        // RequireObjectCoercible(this) — but keep the raw receiver O for @@replace, which runs
        // BEFORE ToString(this).
        if matches!(this, Value::Undefined | Value::Null) {
            return Err(i.make_error(
                "TypeError",
                "String.prototype.replaceAll called on null or undefined",
            ));
        }
        let search = arg(args, 0);
        // Only an *Object* searchValue is inspected for regexp-ness / @@replace; a primitive's
        // Symbol.replace is never accessed.
        if matches!(search, Value::Obj(_)) {
            // A RegExp search value must be global: read `flags`, require it coercible, and check
            // for "g" — a non-global (or missing-flags) regexp is a TypeError.
            if arg_is_regexp(i, &search)? {
                let flags = ab(i.get_member(&search, "flags"))?;
                if matches!(flags, Value::Undefined | Value::Null) {
                    return Err(i.make_error("TypeError", "regexp flags is null or undefined"));
                }
                let flags_str = ab(i.to_string(&flags))?;
                if !flags_str.contains('g') {
                    return Err(i.make_error(
                        "TypeError",
                        "replaceAll must be called with a global RegExp",
                    ));
                }
            }
            // GetMethod(search, @@replace): if present, delegate with the raw receiver O.
            if let Some(key) = well_known_key(i, "replace") {
                let replacer = ab(i.get_member(&search, &key))?;
                if !matches!(replacer, Value::Undefined | Value::Null) {
                    if !replacer.is_callable() {
                        return Err(i.make_error("TypeError", "@@replace is not callable"));
                    }
                    return ab(i.call(replacer, search.clone(), &[this.clone(), arg(args, 1)]));
                }
            }
        }
        let s = this_string(i, &this)?.to_string();
        let pat = ab(i.to_string(&arg(args, 0)))?;
        // ToString(replaceValue) happens exactly once, before any matching.
        let repl = prep_repl(i, &arg(args, 1))?;
        if pat.is_empty() {
            // An empty search matches at every position: insert the replacement between each char.
            let mut out = String::new();
            let mut byte = 0usize;
            for (n, ch) in s.chars().enumerate() {
                out.push_str(&string_replacement(i, &repl, "", &s, byte)?);
                out.push(ch);
                byte += ch.len_utf8();
                if out.len() > MAX_STR_LEN {
                    return Err(i.make_error("RangeError", "Invalid string length"));
                }
                ab(i.poll_native(n))?;
            }
            out.push_str(&string_replacement(i, &repl, "", &s, byte)?);
            return Ok(Value::from_string(out));
        }
        let mut out = String::new();
        let mut rest = s.as_str();
        let mut base = 0usize;
        let mut n = 0usize;
        while let Some(pos) = rest.find(pat.as_ref()) {
            out.push_str(&rest[..pos]);
            let rep = string_replacement(i, &repl, pat.as_ref(), &s, base + pos)?;
            out.push_str(&rep);
            if out.len() > MAX_STR_LEN {
                return Err(i.make_error("RangeError", "Invalid string length"));
            }
            n += 1;
            ab(i.poll_native(n))?;
            rest = &rest[pos + pat.len()..];
            base += pos + pat.len();
        }
        out.push_str(rest);
        Ok(Value::from_string(out))
    });

    let ctor = it.make_native("String", 1, nf_string);
    ctor.borrow_mut().props.insert(
        "prototype",
        Property::data(Value::Obj(sp.clone()), false, false, false),
    );
    sp.borrow_mut()
        .props
        .insert("constructor", Property::builtin(Value::Obj(ctor.clone())));
    it.def_method(&ctor, "fromCharCode", 1, nf_string_from_char_code);
    it.def_method(&ctor, "raw", 1, |i, _this, args| {
        let template = arg(args, 0);
        let raw = ab(i.get_member(&template, "raw"))?;
        let raw_obj = to_object_arg(i, raw.clone(), "String.raw")?;
        let len = ab(i.to_length(&raw_obj))?;
        let mut out = String::new();
        for k in 0..len {
            ab(i.poll_native(k))?;
            let seg = ab(i.get_member(&raw, &k.to_string()))?;
            out.push_str(&ab(i.to_string(&seg))?);
            if k + 1 < len {
                if let Some(sub) = args.get(k + 1) {
                    out.push_str(&ab(i.to_string(sub))?);
                }
            }
        }
        Ok(Value::from_string(out))
    });
    it.def_method(&ctor, "fromCodePoint", 1, nf_string_from_code_point);
    set_builtin(&it.global, "String", Value::Obj(ctor));
}

pub(crate) fn nf_string_from_char_code(i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    // One ASCII unit: the shared single-character string.
    if let [Value::Num(n)] = args {
        let u = if n.is_finite() {
            n.trunc().rem_euclid(65536.0) as u16
        } else {
            0
        };
        if u < 0x100 {
            return Ok(Value::Str(i.unit_lstr(u)));
        }
    }
    let mut units: Vec<u16> = Vec::with_capacity(args.len());
    for a in args {
        // Each argument is ToUint16'd (so -1 -> 0xFFFF, 0x10000 -> 0), not truncated.
        let num = ab(i.to_number(a))?;
        units.push(if num.is_finite() {
            num.trunc().rem_euclid(65536.0) as u16
        } else {
            0
        });
    }
    // UTF-16 decode: a surrogate pair combines into one code point; a lone half is smuggled
    // (see `jstr`), so the resulting string round-trips its exact unit sequence.
    Ok(Value::from_string(crate::jstr::from_units(&units)))
}

pub(crate) fn nf_string_from_code_point(i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if let [Value::Num(n)] = args {
        if *n >= 0.0 && *n < 256.0 && n.fract() == 0.0 {
            return Ok(Value::Str(i.unit_lstr(*n as u16)));
        }
    }
    let mut s = String::new();
    for a in args {
        let n = ab(i.to_number(a))?;
        // Each argument must be an integer code point in [0, 0x10FFFF].
        if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n > 0x10FFFF as f64 {
            return Err(i.make_error("RangeError", "Invalid code point"));
        }
        let cp = n as u32;
        if (0xD800..0xE000).contains(&cp) {
            // A lone surrogate is a valid argument: smuggle it (see `jstr`).
            s.push(crate::jstr::smuggle(cp as u16));
        } else if cp >= crate::jstr::SMUGGLE_BASE {
            crate::jstr::push_char_utf16(&mut s, char::from_u32(cp).unwrap_or('\u{FFFD}'));
        } else {
            s.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
        }
    }
    Ok(Value::from_string(s))
}

/// Named entry so the bytecode call cache can recognize and specialize ASCII string slicing.
pub(crate) fn nf_string_slice(i: &mut Interp, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(v) = str_fast_this(StrFast::Slice, &this, args) {
        return Ok(v);
    }
    let s = this_string(i, &this)?;
    let len = i.str_len(&s) as i64;
    let start = norm_index(ab(i.to_number(&arg(args, 0)))?, len);
    let end = match arg(args, 1) {
        Value::Undefined => len,
        v => norm_index(ab(i.to_number(&v))?, len),
    };
    Ok(i.unit_slice(&s, start as usize, end as usize))
}

/// `Object.keys(target)`: the enumerable own string keys as an array.
pub(crate) fn object_keys_array(i: &mut Interp, target: Value) -> Result<Value, Value> {
    let o = to_object_arg(i, target, "Object.keys")?;
    if let Some(keys) = i.object_keys_fast(&o) {
        return Ok(keys);
    }
    let keys = own_enum_string_keys(i, &o)?;
    Ok(i.make_array(keys))
}

/// The enumerable own string keys of any object.
fn own_enum_string_keys(i: &mut Interp, o: &Gc) -> Result<Vec<Value>, Value> {
    ab(i.defer_trigger(o, None))?;
    if let Some(keys) = window_proxy_enum_string_keys(i, &Value::Obj(o.clone()))? {
        return Ok(keys);
    }
    if proxy_pair(i, &Value::Obj(o.clone())).is_some() {
        return proxy_enum_string_keys(i, &Value::Obj(o.clone()));
    }
    // A TypedArray's enumerable own keys are its integer indices plus string expandos.
    if let Some(info) = ta_info(i, o) {
        let n = i.ta_len(&info).unwrap_or(0);
        let mut keys: Vec<Value> = (0..n).map(|k| Value::from_string(k.to_string())).collect();
        for k in ordered_enum_keys(o) {
            if k.parse::<usize>().is_err() && !TA_META_KEYS.contains(&&*k) {
                keys.push(Value::Str(crate::value::key_value(&k)));
            }
        }
        return Ok(keys);
    }
    let names = ordered_enum_keys(o);
    // A module namespace's Object.keys reads each binding's [[GetOwnProperty]], throwing for an
    // uninitialized export.
    let ptr = Gc::as_ptr(o) as usize;
    if i.is_namespace(ptr) {
        for k in &names {
            if let Some(res) = i.namespace_own_property(ptr, k) {
                ab(res)?;
            }
        }
    }
    Ok(names.into_iter().map(|k| Value::Str(crate::value::key_value(&k))).collect())
}

/// Box a Number/String/Boolean primitive into a wrapper object (right prototype + exotic). Other
/// values pass through unchanged (Symbol/BigInt wrappers are not modeled yet).
pub(crate) fn box_primitive(i: &mut Interp, v: Value) -> Value {
    let (proto, exotic) = match &v {
        Value::Num(_) => (i.number_proto.clone(), Exotic::NumWrap),
        Value::Bool(_) => (i.boolean_proto.clone(), Exotic::BoolWrap),
        Value::Str(_) => (i.string_proto.clone(), Exotic::StrWrap),
        Value::Sym(_) => (i.symbol_proto.clone(), Exotic::SymWrap),
        Value::BigInt(_) => match i.extra_protos.get("BigInt").cloned() {
            Some(p) => (p, Exotic::BigIntWrap),
            None => return v,
        },
        _ => return v,
    };
    let obj = Object::new(Some(proto));
    // A String exotic object exposes each character as an own, enumerable, non-writable,
    // non-configurable index property, plus a non-enumerable `length`.
    if let Value::Str(s) = &v {
        let units = crate::jstr::units(s);
        let mut b = obj.borrow_mut();
        for (idx, u) in units.iter().enumerate() {
            b.props.insert(
                idx.to_string().as_str(),
                Property::data(Value::Str(crate::jstr::unit_lstr(*u)), false, true, false),
            );
        }
        b.props.insert(
            "length",
            Property::data(Value::Num(units.len() as f64), false, false, false),
        );
    }
    obj.borrow_mut().set_exotic(exotic, Some(v));
    Value::Obj(obj)
}

/// Box only when a wrapper constructor is invoked via `new` (`new Number(x)` boxes, `Number(x)` does
/// not). The instance prototype honors newTarget (OrdinaryCreateFromConstructor), falling back to
/// newTarget's *realm's* intrinsic when its `prototype` isn't an object.
fn maybe_box(i: &mut Interp, v: Value) -> Result<Value, Value> {
    if !i.flags.constructing {
        return Ok(v);
    }
    let boxed = box_primitive(i, v);
    let nt = i.new_target.clone();
    if let (Value::Obj(o), Value::Obj(_)) = (&boxed, &nt) {
        let key = match o.borrow().exotic {
            Exotic::NumWrap => "Number",
            Exotic::BoolWrap => "Boolean",
            Exotic::StrWrap => "String",
            _ => "",
        };
        if !key.is_empty() {
            match i.get_member(&nt, "prototype") {
                Ok(Value::Obj(p)) => o.borrow_mut().proto = Some(p),
                Ok(_) => {
                    if let Some(p) = ctor_realm_proto(i, &nt, key)? {
                        o.borrow_mut().proto = Some(p);
                    }
                }
                Err(e) => return Err(crate::interpreter::abrupt_value(e)),
            }
        }
    }
    Ok(boxed)
}

fn string_pad(i: &mut Interp, this: Value, args: &[Value], at_start: bool) -> Result<Value, Value> {
    let subject = this_string(i, &this)?;
    let target = ab(i.to_number(&arg(args, 0)))? as usize;
    let cur = if subject.ascii_hint() {
        subject.len()
    } else {
        crate::jstr::unit_len(&subject)
    };
    if cur >= target {
        return Ok(Value::Str(subject));
    }
    let pad = match arg(args, 1) {
        Value::Undefined => " ".to_string(),
        v => ab(i.to_string(&v))?.to_string(),
    };
    if pad.is_empty() {
        return Ok(Value::Str(subject));
    }
    let need = target - cur;
    if need > MAX_STR_LEN {
        return Err(i.make_error("RangeError", "Invalid string length"));
    }
    if pad.is_ascii() {
        // Units are bytes: repeat the filler and cut it at `need`.
        let mut fill = String::with_capacity(need);
        while fill.len() < need {
            let take = (need - fill.len()).min(pad.len());
            fill.push_str(&pad[..take]);
        }
        let mut out = String::with_capacity(need + subject.len());
        if at_start {
            out.push_str(&fill);
            out.push_str(&subject);
        } else {
            out.push_str(&subject);
            out.push_str(&fill);
        }
        return Ok(Value::from_string(out));
    }
    let s = subject.to_string();
    let pad_units = crate::jstr::units(&pad);
    let fill_units: Vec<u16> = pad_units.iter().copied().cycle().take(need).collect();
    let fill = crate::jstr::from_units(&fill_units);
    Ok(Value::from_string(if at_start {
        format!("{fill}{s}")
    } else {
        format!("{s}{fill}")
    }))
}

/// Compute the replacement text for String.prototype.replace/replaceAll. A function replacer is
/// called with (match, position, whole-string); otherwise `$&` etc. patterns are honored minimally.
/// thisStringValue: a String primitive or wrapper; anything else is a TypeError (the
/// String.prototype toString/valueOf methods are not generic).
fn string_this_value(i: &mut Interp, this: &Value) -> Result<Value, Value> {
    match this {
        Value::Str(s) => Ok(Value::Str(s.clone())),
        Value::Obj(o) => match o.borrow().str_wrap() {
            Some(s) => Ok(Value::Str(s)),
            None => Err(i.make_error("TypeError", "not a String object")),
        },
        _ => Err(i.make_error("TypeError", "not a String object")),
    }
}

/// A prepared replacement: the non-callable form is ToString'd exactly once, up front.
enum Repl {
    Fn(Value),
    Text(Rc<str>),
}

fn prep_repl(i: &mut Interp, v: &Value) -> Result<Repl, Value> {
    if v.is_callable() {
        Ok(Repl::Fn(v.clone()))
    } else {
        Ok(Repl::Text(ab(i.to_string(v))?.into()))
    }
}

fn string_replacement(
    i: &mut Interp,
    repl: &Repl,
    matched: &str,
    whole: &str,
    pos: usize,
) -> Result<String, Value> {
    if let Repl::Fn(f) = repl {
        // The callback's position argument counts UTF-16 code units, not bytes.
        let unit_pos = crate::jstr::unit_len(&whole[..pos.min(whole.len())]);
        let r = ab(i.call(
            f.clone(),
            Value::Undefined,
            &[
                Value::from_string(matched.to_string()),
                Value::Num(unit_pos as f64),
                Value::from_string(whole.to_string()),
            ],
        ))?;
        return Ok(ab(i.to_string(&r))?.to_string());
    }
    {
        let template = match repl {
            Repl::Text(t) => t.clone(),
            Repl::Fn(_) => unreachable!(),
        };
        if !template.contains('$') {
            return Ok(template.to_string());
        }
        // GetSubstitution for a string match: $$ → $, $& → match, $` → preceding, $' → following.
        // (No captures, so $n and $<name> stay literal.) Growth past the engine's string
        // ceiling dies as a RangeError, not an OOM.
        let before = &whole[..pos.min(whole.len())];
        let after = whole.get(pos + matched.len()..).unwrap_or("");
        let tchars: Vec<char> = template.chars().collect();
        let mut out = String::new();
        let mut k = 0;
        while k < tchars.len() {
            if tchars[k] == '$' && k + 1 < tchars.len() {
                match tchars[k + 1] {
                    '$' => {
                        out.push('$');
                        k += 2;
                        continue;
                    }
                    '&' => {
                        out.push_str(matched);
                        k += 2;
                        continue;
                    }
                    '`' => {
                        out.push_str(before);
                        k += 2;
                        continue;
                    }
                    '\'' => {
                        out.push_str(after);
                        k += 2;
                        continue;
                    }
                    _ => {}
                }
            }
            out.push(tchars[k]);
            k += 1;
        }
        Ok(out)
    }
}

fn to_uint32(n: f64) -> u32 {
    if !n.is_finite() || n == 0.0 {
        return 0;
    }
    n.trunc().rem_euclid(4294967296.0) as u32
}

/// `Math.random`: xorshift128+ per thread, seeded from the OS-keyed `RandomState` (std's per-process
/// random SipHash keys) so every process and thread draws its own sequence.
fn next_random() -> f64 {
    use std::cell::Cell;
    use std::hash::{BuildHasher, Hasher};
    thread_local! {
        static STATE: Cell<[u64; 2]> = const { Cell::new([0, 0]) };
    }
    STATE.with(|cell| {
        let mut s = cell.get();
        if s == [0, 0] {
            let seed = |salt: u64| {
                let mut h = std::collections::hash_map::RandomState::new().build_hasher();
                h.write_u64(salt);
                h.finish()
            };
            s = [seed(0x9E37_79B9_7F4A_7C15) | 1, seed(0xBF58_476D_1CE4_E5B9)];
        }
        let mut x = s[0];
        let y = s[1];
        s[0] = y;
        x ^= x << 23;
        s[1] = x ^ y ^ (x >> 17) ^ (y >> 26);
        cell.set(s);
        ((s[1].wrapping_add(y)) >> 11) as f64 / (1u64 << 53) as f64
    })
}

fn this_number(i: &mut Interp, this: &Value) -> Result<f64, Value> {
    // thisNumberValue: only a Number primitive or Number wrapper is acceptable.
    match this {
        Value::Num(n) => Ok(*n),
        Value::Obj(o) => match o.borrow().num_wrap() {
            Some(n) => Ok(n),
            None => Err(i.make_error("TypeError", "Number method called on incompatible receiver")),
        },
        _ => Err(i.make_error("TypeError", "Number method called on incompatible receiver")),
    }
}

/// `Object.isExtensible`.
pub(super) fn nf_object_is_extensible(i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = arg(args, 0);
    // Object.isExtensible returns false for a non-object (ES2015+).
    if !matches!(obj, Value::Obj(_)) {
        return Ok(Value::Bool(false));
    }
    Ok(Value::Bool(js_is_extensible(i, &obj)?))
}

/// `Object.assign`.
pub(super) fn nf_object_assign(i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    // ToObject(target) — throws a TypeError for null/undefined.
    let to = to_object_arg(i, arg(args, 0), "Object.assign")?;
    let to_val = Value::Obj(to.clone());
    for (n, src) in args.iter().skip(1).enumerate() {
        if matches!(src, Value::Undefined | Value::Null) {
            continue;
        }
        // An empty ordinary target and a plain data-only source: one bulk copy.
        if let (0, Value::Obj(so)) = (n, src) {
            if i.assign_props_fast(&to, so) {
                continue;
            }
        }
        let from = Value::Obj(to_object_arg(i, src.clone(), "Object.assign")?);
        if let Some((t, h)) = proxy_pair(i, &from) {
            // Proxy source: enumerate all own keys (string + symbol) via the traps, copying each
            // enumerable one.
            for key in proxy_own_keys(i, &t, &h)? {
                let pk = ab(i.to_property_key(&key))?;
                if proxy_key_enumerable(i, &t, &h, &pk)? {
                    let v = ab(i.get_member(&from, &pk))?;
                    assign_set(i, &to_val, &pk, v)?;
                }
            }
            continue;
        }
        if let Some(keys) = window_proxy_own_property_keys(i, &from)? {
            for key_value in keys {
                let key = ab(i.to_property_key(&key_value))?;
                let descriptor = window_proxy_get_own_property(i, &from, &key)?
                    .expect("WindowProxy descriptor operation remains registered");
                let enumerable = match &descriptor {
                    Value::Obj(descriptor) => matches!(
                        descriptor
                            .borrow()
                            .props
                            .get("enumerable")
                            .map(|property| property.value()),
                        Some(Value::Bool(true))
                    ),
                    _ => false,
                };
                if enumerable {
                    let value = ab(i.get_member(&from, &key))?;
                    assign_set(i, &to_val, &key, value)?;
                }
            }
            continue;
        }
        let o = from.as_obj().unwrap();
        let keys: Vec<Rc<str>> = {
            let b = o.borrow();
            b.props
                .ordered_keys()
                .into_iter()
                .filter(|k| b.props.get(k).map(|p| p.enumerable()).unwrap_or(false))
                .collect()
        };
        for k in keys {
            let v = ab(i.get_member(&from, &k))?;
            assign_set(i, &to_val, &k, v)?;
        }
    }
    Ok(to_val)
}

/// `Object.is`.
pub(super) fn nf_object_is(_i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::Bool(same_value(&arg(args, 0), &arg(args, 1))))
}

/// `Object.keys`.
pub(super) fn nf_object_keys(i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    object_keys_array(i, arg(args, 0))
}

/// `Object.getPrototypeOf`.
pub(super) fn nf_object_get_prototype_of(i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    match arg(args, 0) {
        Value::Obj(o) => js_get_prototype_of(i, &Value::Obj(o)),
        // ToObject coerces a primitive (Object.getPrototypeOf('') → String.prototype).
        Value::Undefined | Value::Empty | Value::Null => {
            Err(i.make_error("TypeError", "Cannot convert undefined or null to object"))
        }
        Value::Str(_) => Ok(Value::Obj(i.string_proto.clone())),
        Value::Num(_) => Ok(Value::Obj(i.number_proto.clone())),
        Value::Bool(_) => Ok(Value::Obj(i.boolean_proto.clone())),
        Value::Sym(_) => Ok(Value::Obj(i.symbol_proto.clone())),
        Value::BigInt(_) => Ok(i
            .extra_protos
            .get("BigInt")
            .cloned()
            .map(Value::Obj)
            .unwrap_or(Value::Null)),
    }
}

/// `Array.isArray`.
pub(super) fn nf_array_is_array(i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    // IsArray unwraps Proxies: a proxy of an array is an array (a revoked proxy throws).
    let mut v = arg(args, 0);
    loop {
        match &v {
            Value::Obj(o) if o.borrow().exotic.is_array() => {
                return Ok(Value::Bool(true));
            }
            Value::Obj(_) => match proxy_pair(i, &v) {
                Some((_, Value::Null)) => {
                    return Err(i.make_error("TypeError", "proxy is revoked"));
                }
                Some((target, _)) => v = target,
                None => return Ok(Value::Bool(json_is_array(i, &v)?)),
            },
            _ => return Ok(Value::Bool(false)),
        }
    }
}

/// `String` as a function and as a constructor.
pub(super) fn nf_string(i: &mut Interp, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = match args.first() {
        None => Value::str(""),
        // `String(sym)` stringifies a symbol to its descriptive string; `new String(sym)`
        // instead throws (via ToString below).
        Some(Value::Sym(s)) if !i.flags.constructing => Value::from_string(format!(
            "Symbol({})",
            s.description.as_deref().unwrap_or("")
        )),
        Some(v) => Value::Str(ab(i.to_string(v))?),
    };
    maybe_box(i, s)
}
