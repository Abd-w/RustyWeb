//! Split out of builtins/mod.rs (behavior-preserving move).

use super::*;

pub(super) fn install_reflect(it: &mut Interp) {
    let r = it.new_object();
    it.def_method(&r, "get", 2, reflect_get);
    it.def_method(&r, "set", 3, reflect_set);
    it.def_method(&r, "has", 2, reflect_has);
    it.def_method(&r, "getOwnPropertyDescriptor", 2, reflect_gopd);
    it.def_method(&r, "deleteProperty", 2, reflect_delete);
    it.def_method(&r, "ownKeys", 1, reflect_own_keys);
    it.def_method(&r, "getPrototypeOf", 1, |i, _t, a| match arg(a, 0) {
        Value::Obj(o) => js_get_prototype_of(i, &Value::Obj(o)),
        _ => Err(i.make_error("TypeError", "Reflect.getPrototypeOf called on non-object")),
    });
    it.def_method(&r, "setPrototypeOf", 2, reflect_set_prototype_of);
    it.def_method(&r, "defineProperty", 3, reflect_define);
    it.def_method(&r, "apply", 3, nf_reflect_apply);
    it.def_method(&r, "construct", 2, |i, _t, a| {
        crate::bytecode::reflect::native_transparent(i);
        let target = arg(a, 0);
        if !is_constructor_value(&target) {
            return Err(i.make_error("TypeError", "Reflect.construct target is not a constructor"));
        }
        // The optional newTarget (3rd arg) must also be a constructor.
        if a.len() >= 3 && !is_constructor_value(&arg(a, 2)) {
            return Err(i.make_error(
                "TypeError",
                "Reflect.construct newTarget is not a constructor",
            ));
        }
        let args = create_list_from_array_like(i, &arg(a, 1))?;
        let new_target = if a.len() >= 3 {
            arg(a, 2)
        } else {
            target.clone()
        };
        ab(i.construct_nt(target, &args, new_target))
    });
    it.def_method(&r, "isExtensible", 1, reflect_is_extensible);
    it.def_method(&r, "preventExtensions", 1, |i, _t, a| {
        let obj = arg(a, 0);
        if !matches!(obj, Value::Obj(_)) {
            return Err(i.make_error(
                "TypeError",
                "Reflect.preventExtensions called on non-object",
            ));
        }
        Ok(Value::Bool(js_prevent_extensions(i, &obj)?))
    });
    set_to_string_tag(it, &r, "Reflect");
    set_builtin(&it.global, "Reflect", Value::Obj(r));
}

pub(crate) fn nf_reflect_apply(i: &mut Interp, _this: Value, a: &[Value]) -> Result<Value, Value> {
    crate::bytecode::reflect::native_transparent(i);
    // IsCallable(target) is checked before the argument list is read.
    if !arg(a, 0).is_callable() {
        return Err(i.make_error("TypeError", "Reflect.apply target is not callable"));
    }
    let args = create_list_from_array_like(i, &arg(a, 2))?;
    ab(i.call(arg(a, 0), arg(a, 1), &args))
}

pub(crate) fn reflect_set_prototype_of(
    i: &mut Interp,
    _this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let obj = arg(args, 0);
    if !matches!(obj, Value::Obj(_)) {
        return Err(i.make_error("TypeError", "Reflect.setPrototypeOf called on non-object"));
    }
    let proto = arg(args, 1);
    if !matches!(proto, Value::Obj(_) | Value::Null) {
        return Err(i.make_error("TypeError", "prototype must be an object or null"));
    }
    Ok(Value::Bool(js_set_prototype_of(i, &obj, &proto)?))
}

pub(crate) fn reflect_get(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    let target = arg(a, 0);
    if !matches!(target, Value::Obj(_)) {
        return Err(i.make_error("TypeError", "Reflect.get called on non-object"));
    }
    if let Some(v) = a.get(1).and_then(|key| i.plain_get(&target, key)) {
        return Ok(v);
    }
    let key = ab(i.to_property_key(&arg(a, 1)))?;
    // Reflect.get(target, key, receiver) — the receiver is the third argument.
    let receiver = if a.len() > 2 {
        arg(a, 2)
    } else {
        target.clone()
    };
    reflect_ordinary_get(i, &target, &key, &receiver)
}

pub(crate) fn reflect_set(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    let target = arg(a, 0);
    if !matches!(target, Value::Obj(_)) {
        return Err(i.make_error("TypeError", "Reflect.set called on non-object"));
    }
    let key = ab(i.to_property_key(&arg(a, 1)))?;
    let value = match a {
        [_, k @ Value::Str(_), v, rest @ ..] => {
            match i.plain_set(&target, k, v.clone(), rest.first().unwrap_or(&target)) {
                Ok(()) => return Ok(Value::Bool(true)),
                Err(v) => v,
            }
        }
        _ => arg(a, 2),
    };
    // A proxy's [[Set]] returns the ToBoolean of its trap result; surface that as Reflect.set's
    // own boolean rather than always reporting success.
    if let Some((ptarget, handler)) = proxy_pair(i, &target) {
        if matches!(handler, Value::Null) {
            return Err(i.make_error("TypeError", "proxy is revoked"));
        }
        let trap = ab(i.proxy_trap(&handler, "set"))?;
        if trap.is_callable() {
            let receiver = if a.len() > 3 {
                arg(a, 3)
            } else {
                target.clone()
            };
            let res = ab(i.call(
                trap,
                handler,
                &[
                    ptarget.clone(),
                    key.clone().into_value(),
                    value.clone(),
                    receiver,
                ],
            ))?;
            let ok = i.to_boolean(&res);
            if ok {
                ab(i.proxy_set_invariant(&ptarget, &key, &value))?;
            }
            return Ok(Value::Bool(ok));
        }
        // Missing/undefined trap: forward to the target's [[Set]] with the original receiver,
        // returning its actual success boolean. [[Set]] reports failure as `false` (never a strict
        // PutValue throw), so evaluate it in a non-strict context.
        let receiver = if a.len() > 3 {
            arg(a, 3)
        } else {
            target.clone()
        };
        let saved = i.flags.strict;
        i.flags.strict = false;
        let r = i.set_member_recv(&ptarget, &key, value, receiver);
        i.flags.strict = saved;
        return Ok(Value::Bool(ab(r)?));
    }
    let receiver = if a.len() > 3 {
        arg(a, 3)
    } else {
        target.clone()
    };
    Ok(Value::Bool(reflect_ordinary_set(
        i, &target, &key, value, &receiver,
    )?))
}

pub(crate) fn reflect_has(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    let target = arg(a, 0);
    if !matches!(target, Value::Obj(_)) {
        return Err(i.make_error("TypeError", "Reflect.has called on non-object"));
    }
    let key = ab(i.to_property_key(&arg(a, 1)))?;
    // Trap-aware [[HasProperty]] so a proxy's `has` trap (and its throws) are honored.
    Ok(Value::Bool(ab(i.js_has_property(&target, &key))?))
}

pub(crate) fn reflect_gopd(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    let o = match arg(a, 0) {
        Value::Obj(o) => {
            let key = ab(i.to_property_key(&arg(a, 1)))?;
            ab(i.defer_trigger(&o, Some(&key)))?;
            o
        }
        _ => {
            return Err(i.make_error(
                "TypeError",
                "Reflect.getOwnPropertyDescriptor on non-object",
            ));
        }
    };
    let key = ab(i.to_property_key(&arg(a, 1)))?;
    i.materialize_lazy_globals(&o, Some(&key))?;
    if Interp::is_private_key(&key) {
        return Ok(Value::Undefined); // private-name slot is not an own property
    }
    if let Some(descriptor) = window_proxy_get_own_property(i, &Value::Obj(o.clone()), &key)? {
        return Ok(descriptor);
    }
    i.materialize(&o);
    // A mapped arguments index reports the live parameter value.
    if let Some(v) = i.mapped_arg_value(Gc::as_ptr(&o) as usize, &key) {
        if let Some(p) = o.borrow_mut().props.get_mut(&key) {
            p.set_value(v);
        }
    }
    // A TypedArray canonical numeric index reads from the buffer (out-of-range → undefined).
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
    // A proxy's [[GetOwnProperty]] goes through its getOwnPropertyDescriptor trap.
    if let Some((target, handler)) = proxy_pair(i, &Value::Obj(o.clone())) {
        return proxy_gopd_value(i, &target, &handler, &key);
    }
    let ptr = Gc::as_ptr(&o) as usize;
    if i.is_namespace(ptr) {
        if let Some(res) = i.namespace_own_property(ptr, &key) {
            return Ok(descriptor_from_prop(i, ab(res)?));
        }
    }
    let prop = o.borrow().props.get(&key).map(|p| p.clone());
    Ok(prop
        .map(|p| descriptor_from_prop(i, p))
        .unwrap_or(Value::Undefined))
}

pub(crate) fn reflect_delete(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    let key = ab(i.to_property_key(&arg(a, 1)))?;
    if let Value::Obj(o) = arg(a, 0) {
        #[cfg(feature = "embed")]
        if i.is_window_proxy(&o) {
            return ab(i.delete_prop_with(Value::Obj(o), &key, false));
        }
        ab(i.defer_trigger(&o, Some(&key)))?;
        if let Some((target, handler)) = proxy_pair(i, &Value::Obj(o.clone())) {
            return Ok(Value::Bool(ab(i.proxy_delete(target, handler, &key))?));
        }
        i.materialize(&o);
        // A TypedArray integer index can't be deleted; a canonical-numeric non-index reports true.
        if let Some(info) = ta_info(i, &o) {
            match i.ta_index_kind(&info, &key) {
                crate::value::TaIndex::Element(_) => return Ok(Value::Bool(false)),
                crate::value::TaIndex::Exotic => return Ok(Value::Bool(true)),
                crate::value::TaIndex::Ordinary => {}
            }
        }
        let configurable = o
            .borrow()
            .props
            .get(&key)
            .map(|p| p.configurable())
            .unwrap_or(true);
        if configurable {
            o.borrow_mut().props.remove(&key);
            return Ok(Value::Bool(true));
        }
        return Ok(Value::Bool(false));
    }
    Err(i.make_error("TypeError", "Reflect.deleteProperty called on non-object"))
}

pub(crate) fn reflect_own_keys(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    let (indices, others) = own_keys(i, &arg(a, 0))?;
    if indices == 0 {
        return Ok(i.make_array(others));
    }
    let mut keys = Vec::with_capacity(indices + others.len());
    keys.extend((0..indices).map(|k| Value::from_string(k.to_string())));
    keys.extend(others);
    Ok(i.make_array(keys))
}

/// The own keys of an object: `(n, others)` where the first ones are the indices `0..n`, all of
/// enumerable properties with a value, and `others` are the ones after them.
pub(crate) fn own_keys(i: &mut Interp, object: &Value) -> Result<(usize, Vec<Value>), Value> {
    let o = match object {
        Value::Obj(o) => o.clone(),
        _ => return Err(i.make_error("TypeError", "Reflect.ownKeys called on non-object")),
    };
    ab(i.defer_trigger(&o, None))?;
    if let Some(keys) = window_proxy_own_property_keys(i, &Value::Obj(o.clone()))? {
        return Ok((0, keys));
    }
    if let Some((target, handler)) = proxy_pair(i, &Value::Obj(o.clone())) {
        let keys = proxy_own_keys(i, &target, &handler)?;
        return Ok((0, keys));
    }
    i.materialize(&o);
    // A TypedArray's integer indices come first (ascending), then string keys, then symbols.
    let (indices, ordered) = if let Some(info) = ta_info(i, &o) {
        (i.ta_len(&info).unwrap_or(0), o.borrow().props.ordered_keys())
    } else {
        o.borrow().props.ordered_keys_after_packed()
    };
    let mut out: Vec<Value> = Vec::with_capacity(ordered.len());
    // Spec [[OwnPropertyKeys]] order: array-index keys ascending, then string keys (insertion
    // order), then symbol keys (insertion order) — exactly what `ordered_keys` produces.
    for k in ordered {
        if Interp::is_sym_key(&k) {
            if let Some(s) = i.sym_from_key(&k) {
                out.push(s);
            }
        } else {
            out.push(Value::Str(crate::value::key_value(&k)));
        }
    }
    Ok((indices, out))
}

pub(crate) fn reflect_define(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    let o = match arg(a, 0) {
        Value::Obj(o) => o,
        _ => return Err(i.make_error("TypeError", "Reflect.defineProperty on non-object")),
    };
    let key = ab(i.to_property_key(&arg(a, 1)))?;
    if let Some((target, handler)) = proxy_pair(i, &Value::Obj(o.clone())) {
        return Ok(Value::Bool(ab(proxy_define_property(
            i,
            &target,
            &handler,
            &key,
            &arg(a, 2),
        ))?));
    }
    let ok = ab(define_own_property(i, &o, &key, &arg(a, 2)))?;
    Ok(Value::Bool(ok))
}

pub(crate) fn reflect_is_extensible(
    i: &mut Interp,
    _t: Value,
    a: &[Value],
) -> Result<Value, Value> {
    let obj = arg(a, 0);
    if !matches!(obj, Value::Obj(_)) {
        return Err(i.make_error("TypeError", "Reflect.isExtensible called on non-object"));
    }
    Ok(Value::Bool(js_is_extensible(i, &obj)?))
}
