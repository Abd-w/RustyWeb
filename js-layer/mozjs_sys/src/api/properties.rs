//! Reading, writing and defining properties.

use std::ffi::{c_char, c_uint, CStr};

use lumen_js::embed::{Ctx, Descriptor, Value};

use crate::cells::{from_js, key, object_value, string_cell};
use crate::context::Cx;
use crate::jsapi::{
    jsid, JSContext, JSErrNum, JSFunction, JSFunctionSpec, JSNative, JSNativeWrapper, JSObject, JSPropertySpec,
    JSPropertySpec_Kind, JSPropertySpec_Name, JSPropertySpec_ValueWrapper_Type, JSString, JS, JSITER_HIDDEN,
    JSITER_OWNONLY, JSITER_SYMBOLS, JSITER_SYMBOLSONLY, JSPROP_ENUMERATE, JSPROP_PERMANENT, JSPROP_READONLY,
};
use crate::jsval::ObjectValue;

use super::collection::{set_owner, take_owner};
use super::objects::function;
use super::strings::{text, well_known};

fn has(attrs: c_uint, flag: u8) -> bool {
    attrs & flag as c_uint != 0
}

fn data(value: Value, attrs: c_uint) -> Descriptor {
    Descriptor {
        value: Some(value),
        writable: Some(!has(attrs, JSPROP_READONLY)),
        enumerable: Some(has(attrs, JSPROP_ENUMERATE)),
        configurable: Some(!has(attrs, JSPROP_PERMANENT)),
        ..Descriptor::default()
    }
}

fn accessor(get: Value, set: Value, attrs: c_uint) -> Descriptor {
    let function = |v| Some(if matches!(v, Value::Null) { Value::Undefined } else { v });
    Descriptor {
        get: function(get),
        set: function(set),
        enumerable: Some(has(attrs, JSPROP_ENUMERATE)),
        configurable: Some(!has(attrs, JSPROP_PERMANENT)),
        ..Descriptor::default()
    }
}

pub(super) unsafe fn from_descriptor(d: &JS::PropertyDescriptor) -> Descriptor {
    let function = |f: *mut JSObject| if f.is_null() { Value::Undefined } else { object_value(f) };
    Descriptor {
        value: d.hasValue_().then(|| from_js(d.value_)),
        writable: d.hasWritable_().then(|| d.writable_()),
        get: d.hasGetter_().then(|| function(d.getter_)),
        set: d.hasSetter_().then(|| function(d.setter_)),
        enumerable: d.hasEnumerable_().then(|| d.enumerable_()),
        configurable: d.hasConfigurable_().then(|| d.configurable_()),
    }
}

pub(super) unsafe fn to_descriptor(cx: Cx, d: &Descriptor) -> JS::PropertyDescriptor {
    let mut out = JS::PropertyDescriptor::default();
    let function = |f: &Value| if matches!(f, Value::Obj(_)) { cx.object(f) } else { std::ptr::null_mut() };
    if let Some(value) = &d.value {
        out.set_hasValue_(true);
        out.value_ = cx.to_js(value);
    }
    if let Some(writable) = d.writable {
        out.set_hasWritable_(true);
        out.set_writable_(writable);
    }
    if let Some(get) = &d.get {
        out.set_hasGetter_(true);
        out.getter_ = function(get);
    }
    if let Some(set) = &d.set {
        out.set_hasSetter_(true);
        out.setter_ = function(set);
    }
    if let Some(enumerable) = d.enumerable {
        out.set_hasEnumerable_(true);
        out.set_enumerable_(enumerable);
    }
    if let Some(configurable) = d.configurable {
        out.set_hasConfigurable_(true);
        out.set_configurable_(configurable);
    }
    out
}

/// Define a property, or throw a TypeError if the object refuses.
unsafe fn define(cx: Cx, object: *mut JSObject, key: Value, descriptor: &Descriptor) -> bool {
    let object = object_value(object);
    if let Value::Str(name) = &key {
        // Servo defines a class while it makes it, which is no reason to make it once more.
        cx.engine().forget_lazy_global(&object, name.as_str());
    }
    let result = cx.with(|ctx| ctx.define_own(&object, &key, descriptor));
    match cx.check(result) {
        Some(true) => true,
        Some(false) => {
            let name = match key {
                Value::Str(name) => name.as_str().to_owned(),
                _ => String::new(),
            };
            cx.throw_error("TypeError", format!("can't redefine property \"{name}\""));
            false
        }
        None => false,
    }
}

unsafe fn named(name: *const c_char) -> Value {
    Value::from_string(text(name))
}

pub unsafe fn JS_DefineProperty(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    name: *const c_char,
    value: JS::Handle<JS::Value>,
    attrs: c_uint,
) -> bool {
    define(Cx::of(cx), *object, named(name), &data(from_js(*value), attrs))
}

pub unsafe fn JS_DefineProperty3(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    name: *const c_char,
    value: JS::Handle<*mut JSObject>,
    attrs: c_uint,
) -> bool {
    define(Cx::of(cx), *object, named(name), &data(object_value(*value), attrs))
}

pub unsafe fn JS_DefineProperty4(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    name: *const c_char,
    value: JS::Handle<*mut JSString>,
    attrs: c_uint,
) -> bool {
    define(Cx::of(cx), *object, named(name), &data(string_cell(*value).value.clone(), attrs))
}

pub unsafe fn JS_DefineProperty5(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    name: *const c_char,
    value: i32,
    attrs: c_uint,
) -> bool {
    define(Cx::of(cx), *object, named(name), &data(Value::Num(value as f64), attrs))
}

pub unsafe fn JS_DefinePropertyById(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    id: JS::Handle<jsid>,
    descriptor: JS::Handle<JS::PropertyDescriptor>,
    result: *mut JS::ObjectOpResult,
) -> bool {
    let (cx, object, key) = (Cx::of(cx), object_value(*object), key(*id));
    let descriptor = from_descriptor(&descriptor);
    let done = cx.with(|ctx| ctx.define_own(&object, &key, &descriptor));
    report(cx, done, result, JSErrNum::JSMSG_CANT_REDEFINE_PROP)
}

/// Store whether an object accepted an operation; the caller decides if that is an error.
unsafe fn report(cx: Cx, done: Result<bool, Value>, result: *mut JS::ObjectOpResult, refused: JSErrNum) -> bool {
    match cx.check(done) {
        Some(true) => (*result).succeed(),
        Some(false) => (*result).fail(refused),
        None => false,
    }
}

pub unsafe fn JS_DefinePropertyById2(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    id: JS::Handle<jsid>,
    value: JS::Handle<JS::Value>,
    attrs: c_uint,
) -> bool {
    define(Cx::of(cx), *object, key(*id), &data(from_js(*value), attrs))
}

pub unsafe fn JS_DefinePropertyById5(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    id: JS::Handle<jsid>,
    value: JS::Handle<*mut JSObject>,
    attrs: c_uint,
) -> bool {
    define(Cx::of(cx), *object, key(*id), &data(object_value(*value), attrs))
}

pub unsafe fn JS_DefineUCProperty2(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    name: *const u16,
    length: usize,
    value: JS::Handle<JS::Value>,
    attrs: c_uint,
) -> bool {
    let units = if length == 0 { &[] } else { std::slice::from_raw_parts(name, length) };
    let name = Value::from_string(lumen_js::embed::from_units(units));
    define(Cx::of(cx), *object, name, &data(from_js(*value), attrs))
}

pub unsafe fn JS_DefineElement(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    index: u32,
    value: JS::Handle<JS::Value>,
    attrs: c_uint,
) -> bool {
    define(Cx::of(cx), *object, Value::Num(index as f64), &data(from_js(*value), attrs))
}

unsafe fn define_function(cx: Cx, object: *mut JSObject, key: Value, native: *mut JSObject, attrs: c_uint) -> bool {
    define(cx, object, key, &data(object_value(native), attrs))
}

pub unsafe fn JS_DefineFunction(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    name: *const c_char,
    native: JSNative,
    nargs: c_uint,
    attrs: c_uint,
) -> *mut JSFunction {
    let cx = Cx::of(cx);
    let made = function(cx, native, nargs, attrs, &text(name), std::ptr::null());
    if define_function(cx, *object, named(name), made, attrs) {
        made as *mut JSFunction
    } else {
        std::ptr::null_mut()
    }
}

pub unsafe fn DefineFunctionWithReserved(
    cx: *mut JSContext,
    object: *mut JSObject,
    name: *const c_char,
    native: JSNative,
    nargs: c_uint,
    attrs: c_uint,
) -> *mut JSFunction {
    let made = super::NewFunctionWithReserved(cx, native, nargs, attrs, name);
    if define_function(Cx::of(cx), object, named(name), made as *mut JSObject, attrs) {
        made
    } else {
        std::ptr::null_mut()
    }
}

/// The property key that a table of Servo's names, and the name of a function under that key. A
/// well-known symbol is written as its code plus one.
unsafe fn spec_key(cx: Cx, name: &JSPropertySpec_Name) -> (Value, String) {
    let code = name.symbol_;
    if code != 0 && code - 1 < JS::SymbolCode::Limit as usize {
        let symbol = well_known(cx, code - 1);
        let Value::Sym(data) = &symbol else { unreachable!("a symbol") };
        let name = format!("[{}]", data.description.as_deref().unwrap_or(""));
        (symbol, name)
    } else {
        let name = text(name.string_);
        (Value::str(name.as_str()), name)
    }
}

/// A function that Servo names by its name in SpiderMonkey's own library.
unsafe fn library_function(cx: Cx, name: &str) -> Value {
    let (kind, member) = match name.trim_start_matches('$') {
        "ArrayValues" => ("Array", "values"),
        "ArrayKeys" => ("Array", "keys"),
        "ArrayEntries" => ("Array", "entries"),
        "ArrayForEach" => ("Array", "forEach"),
        other => super::missing(&format!("the library function {other}")),
    };
    // TODO: this finds what a script put in its place, if the script ran first.
    cx.with(|ctx| {
        let proto = ctx.intrinsic_prototype(kind).expect("every realm has one");
        ctx.reflect_get(&proto, &Value::str(member), &proto)
    })
    .unwrap_or(Value::Undefined)
}

pub unsafe fn JS_DefineFunctions(cx: *mut JSContext, object: JS::Handle<*mut JSObject>, specs: *const JSFunctionSpec) -> bool {
    let cx = Cx::of(cx);
    cx.stay(|| define_functions(cx, *object, specs))
}

unsafe fn define_functions(cx: Cx, object: *mut JSObject, specs: *const JSFunctionSpec) -> bool {
    let mut spec = specs;
    while !(*spec).is_zeroed() {
        let (key, name) = spec_key(cx, &(*spec).name);
        let attrs = (*spec).flags as c_uint;
        let value = if (*spec).selfHostedName.is_null() {
            let JSNativeWrapper { op, info } = (*spec).call;
            object_value(function(cx, op, (*spec).nargs as c_uint, attrs, &name, info))
        } else {
            library_function(cx, &text((*spec).selfHostedName))
        };
        if !define(cx, object, key, &data(value, attrs)) {
            return false;
        }
        spec = spec.add(1);
    }
    true
}

pub unsafe fn JS_DefineProperties(cx: *mut JSContext, object: JS::Handle<*mut JSObject>, specs: *const JSPropertySpec) -> bool {
    let cx = Cx::of(cx);
    cx.stay(|| define_properties(cx, *object, specs))
}

unsafe fn define_properties(cx: Cx, object: *mut JSObject, specs: *const JSPropertySpec) -> bool {
    let mut spec = specs;
    while !(*spec).is_zeroed() {
        let (key, name) = spec_key(cx, &(*spec).name);
        let attrs = (*spec).attributes_ as c_uint;
        let descriptor = match (*spec).kind_ {
            JSPropertySpec_Kind::Value => {
                let value = &(*spec).u.value;
                let constant = match value.type_ {
                    JSPropertySpec_ValueWrapper_Type::String => {
                        let text = CStr::from_ptr(value.__bindgen_anon_1.string).to_string_lossy();
                        Value::str(&*text)
                    }
                    JSPropertySpec_ValueWrapper_Type::Int32 => Value::Num(value.__bindgen_anon_1.int32 as f64),
                    JSPropertySpec_ValueWrapper_Type::Double => Value::Num(value.__bindgen_anon_1.double_),
                };
                data(constant, attrs)
            }
            JSPropertySpec_Kind::NativeAccessor => {
                let make = |native: JSNativeWrapper, nargs, prefix: &str| {
                    if native.op.is_none() {
                        return Value::Undefined;
                    }
                    object_value(function(cx, native.op, nargs, 0, &format!("{prefix} {name}"), native.info))
                };
                let accessors = &(*spec).u.accessors;
                accessor(make(accessors.getter.native, 0, "get"), make(accessors.setter.native, 1, "set"), attrs)
            }
            JSPropertySpec_Kind::SelfHostedAccessor => super::missing("accessors from SpiderMonkey's library"),
        };
        if !define(cx, object, key, &descriptor) {
            return false;
        }
        spec = spec.add(1);
    }
    true
}

unsafe fn get(cx: *mut JSContext, object: *mut JSObject, key: Value, value: JS::MutableHandleValue) -> bool {
    let object = object_value(object);
    Cx::of(cx).eval(value, |ctx| ctx.reflect_get(&object, &key, &object))
}

pub unsafe fn JS_GetProperty(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    name: *const c_char,
    value: JS::MutableHandleValue,
) -> bool {
    get(cx, *object, named(name), value)
}

pub unsafe fn JS_GetPropertyById(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    id: JS::Handle<jsid>,
    value: JS::MutableHandleValue,
) -> bool {
    get(cx, *object, key(*id), value)
}

pub unsafe fn JS_GetElement(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    index: u32,
    value: JS::MutableHandleValue,
) -> bool {
    get(cx, *object, Value::Num(index as f64), value)
}

pub unsafe fn JS_ForwardGetPropertyTo(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    id: JS::Handle<jsid>,
    receiver: JS::Handle<JS::Value>,
    value: JS::MutableHandleValue,
) -> bool {
    let (object, key, receiver) = (object_value(*object), key(*id), from_js(*receiver));
    Cx::of(cx).eval(value, |ctx| ctx.reflect_get(&object, &key, &receiver))
}

/// Set a property. Like sloppy script, this ignores that an object refuses.
unsafe fn set(cx: *mut JSContext, object: *mut JSObject, key: Value, value: JS::Value) -> bool {
    let (cx, object, value) = (Cx::of(cx), object_value(object), from_js(value));
    let result = cx.with(|ctx| ctx.reflect_set(&object, &key, value, &object));
    cx.check(result).is_some()
}

pub unsafe fn JS_SetProperty(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    name: *const c_char,
    value: JS::Handle<JS::Value>,
) -> bool {
    set(cx, *object, named(name), *value)
}

pub unsafe fn JS_SetElement(cx: *mut JSContext, object: JS::Handle<*mut JSObject>, index: u32, value: JS::Handle<JS::Value>) -> bool {
    set(cx, *object, Value::Num(index as f64), *value)
}

pub unsafe fn JS_ForwardSetPropertyTo(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    id: JS::Handle<jsid>,
    value: JS::Handle<JS::Value>,
    receiver: JS::Handle<JS::Value>,
    result: *mut JS::ObjectOpResult,
) -> bool {
    let (cx, object, key) = (Cx::of(cx), object_value(*object), key(*id));
    let (value, receiver) = (from_js(*value), from_js(*receiver));
    let done = cx.with(|ctx| ctx.reflect_set(&object, &key, value, &receiver));
    report(cx, done, result, JSErrNum::JSMSG_READ_ONLY)
}

pub unsafe fn JS_DeletePropertyById(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    id: JS::Handle<jsid>,
    result: *mut JS::ObjectOpResult,
) -> bool {
    let (cx, object, key) = (Cx::of(cx), object_value(*object), key(*id));
    let done = cx.with(|ctx| ctx.reflect_delete(&object, &key));
    report(cx, done, result, JSErrNum::JSMSG_CANT_DELETE)
}

/// Store the answer of the engine for Servo, or keep what it threw.
pub(super) unsafe fn store<T>(cx: Cx, result: Result<T, Value>, out: *mut T) -> bool {
    match cx.check(result) {
        Some(answer) => {
            *out = answer;
            true
        }
        None => false,
    }
}

unsafe fn test(cx: *mut JSContext, found: *mut bool, f: impl FnOnce(&mut Ctx) -> Result<bool, Value>) -> bool {
    let cx = Cx::of(cx);
    let result = cx.with(f);
    store(cx, result, found)
}

pub unsafe fn JS_HasProperty(cx: *mut JSContext, object: JS::Handle<*mut JSObject>, name: *const c_char, found: *mut bool) -> bool {
    let object = object_value(*object);
    test(cx, found, |ctx| ctx.reflect_has(&object, &named(name)))
}

pub unsafe fn JS_HasPropertyById(cx: *mut JSContext, object: JS::Handle<*mut JSObject>, id: JS::Handle<jsid>, found: *mut bool) -> bool {
    let object = object_value(*object);
    test(cx, found, |ctx| ctx.reflect_has(&object, &key(*id)))
}

pub unsafe fn JS_HasOwnProperty(cx: *mut JSContext, object: JS::Handle<*mut JSObject>, name: *const c_char, found: *mut bool) -> bool {
    let object = object_value(*object);
    test(cx, found, |ctx| ctx.has_own_property_value(&object, &named(name)))
}

pub unsafe fn JS_HasOwnPropertyById(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    id: JS::Handle<jsid>,
    found: *mut bool,
) -> bool {
    let object = object_value(*object);
    test(cx, found, |ctx| ctx.has_own_property_value(&object, &key(*id)))
}

/// Unlike `JS_HasOwnPropertyById`, this does not make the object create a lazy property.
pub unsafe fn JS_AlreadyHasOwnPropertyById(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    id: JS::Handle<jsid>,
    found: *mut bool,
) -> bool {
    JS_HasOwnPropertyById(cx, object, id, found)
}

/// Look `key` up on `object`, and on its prototypes if `inherited`.
unsafe fn descriptor(
    cx: *mut JSContext,
    object: *mut JSObject,
    key: Value,
    out: JS::MutableHandle<JS::PropertyDescriptor>,
    holder: Option<JS::MutableHandleObject>,
    is_none: *mut bool,
) -> bool {
    let cx = Cx::of(cx);
    let mut at = object_value(object);
    let inherited = holder.is_some();
    let result = cx.with(|ctx| {
        while matches!(at, Value::Obj(_)) {
            if let Some(found) = ctx.get_own(&at, &key)? {
                return Ok(Some(found));
            }
            if !inherited {
                break;
            }
            at = ctx.reflect_get_prototype_of(&at)?;
        }
        Ok(None)
    });
    let Some(found) = cx.check(result) else { return false };
    *is_none = found.is_none();
    if let Some(found) = &found {
        *out.ptr = to_descriptor(cx, found);
    }
    if let Some(holder) = holder {
        *holder.ptr = if found.is_some() { cx.object(&at) } else { std::ptr::null_mut() };
    }
    true
}

pub unsafe fn JS_GetOwnPropertyDescriptorById(
    cx: *mut JSContext,
    object: JS::HandleObject,
    id: JS::HandleId,
    out: JS::MutableHandle<JS::PropertyDescriptor>,
    is_none: *mut bool,
) -> bool {
    descriptor(cx, *object, key(*id), out, None, is_none)
}

pub unsafe fn JS_GetPropertyDescriptorById(
    cx: *mut JSContext,
    object: JS::HandleObject,
    id: JS::HandleId,
    out: JS::MutableHandle<JS::PropertyDescriptor>,
    holder: JS::MutableHandleObject,
    is_none: *mut bool,
) -> bool {
    descriptor(cx, *object, key(*id), out, Some(holder), is_none)
}

pub unsafe fn JS_GetPropertyDescriptor(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    name: *const c_char,
    out: JS::MutableHandle<JS::PropertyDescriptor>,
    holder: JS::MutableHandle<*mut JSObject>,
    is_none: *mut bool,
) -> bool {
    descriptor(cx, *object, named(name), out, Some(holder), is_none)
}

pub unsafe fn FromPropertyDescriptor(
    cx: *mut JSContext,
    descriptor: JS::Handle<JS::PropertyDescriptor>,
    value: JS::MutableHandleValue,
) -> bool {
    let cx = Cx::of(cx);
    let descriptor = from_descriptor(&descriptor);
    let object = cx.with(|ctx| ctx.descriptor_object(&descriptor));
    *value.ptr = ObjectValue(cx.object(&object));
    true
}

pub unsafe fn SetDataPropertyDescriptor(out: JS::MutableHandle<JS::PropertyDescriptor>, value: JS::HandleValue, attrs: u32) {
    let mut d = JS::PropertyDescriptor::default();
    d.set_hasValue_(true);
    d.value_ = *value;
    d.set_hasWritable_(true);
    d.set_writable_(!has(attrs, JSPROP_READONLY));
    d.set_hasEnumerable_(true);
    d.set_enumerable_(has(attrs, JSPROP_ENUMERATE));
    d.set_hasConfigurable_(true);
    d.set_configurable_(!has(attrs, JSPROP_PERMANENT));
    *out.ptr = d;
}

pub unsafe fn JS_LinkConstructorAndPrototype(
    cx: *mut JSContext,
    constructor: JS::Handle<*mut JSObject>,
    proto: JS::Handle<*mut JSObject>,
) -> bool {
    let cx = Cx::of(cx);
    let fixed = (JSPROP_PERMANENT | JSPROP_READONLY) as c_uint;
    define(cx, *constructor, Value::str("prototype"), &data(object_value(*proto), fixed))
        && define(cx, *proto, Value::str("constructor"), &data(object_value(*constructor), 0))
}

/// The list of property keys behind `PersistentRootedIdVector`.
type Ids = Vec<jsid>;

pub unsafe fn CreateRootedIdVector(cx: *mut JSContext) -> *mut JS::PersistentRootedIdVector {
    let ids = Box::into_raw(Box::new(Ids::new()));
    (*(&raw mut (*Cx::of(cx).0).id_lists)).push(ids);
    set_owner(ids as usize, cx);
    ids as *mut JS::PersistentRootedIdVector
}

pub unsafe fn DestroyRootedIdVector(ids: *mut JS::PersistentRootedIdVector) {
    if let Some(cx) = take_owner(ids as usize) {
        (*(&raw mut (*Cx::of(cx).0).id_lists)).retain(|list| *list != ids as *mut Ids);
    }
    drop(Box::from_raw(ids as *mut Ids));
}

pub unsafe fn GetIdVectorAddress(ids: *mut JS::PersistentRootedIdVector) -> *mut std::ffi::c_void {
    ids as *mut std::ffi::c_void
}

pub unsafe fn SliceRootedIdVector(ids: *const JS::PersistentRootedIdVector, length: *mut usize) -> *const jsid {
    let ids = &*(ids as *const Ids);
    *length = ids.len();
    ids.as_ptr()
}

pub unsafe fn AppendToIdVector(ids: JS::MutableHandleIdVector, id: JS::Handle<jsid>) -> bool {
    let ids = &mut *(ids.ptr as *mut Ids);
    ids.push(*id);
    true
}

pub unsafe fn GetPropertyKeys(cx: *mut JSContext, object: JS::HandleObject, flags: c_uint, out: JS::MutableHandleIdVector) -> bool {
    let cx = Cx::of(cx);
    let mut at = object_value(*object);
    let result = cx.with(|ctx| {
        let mut keys: Vec<Value> = Vec::new();
        // Keys repeat only from object to object of the prototype chain.
        let own = flags & JSITER_OWNONLY != 0;
        let mut seen = std::collections::HashSet::new();
        while matches!(at, Value::Obj(_)) {
            let (indices, others) = ctx.own_keys_after_indices(&at)?;
            if flags & JSITER_SYMBOLSONLY == 0 {
                keys.reserve(indices + others.len());
                for index in 0..indices {
                    if own || seen.insert((0, index.to_string())) {
                        keys.push(Value::Num(index as f64));
                    }
                }
            }
            for key in others {
                let symbol = matches!(key, Value::Sym(_));
                if if symbol { flags & (JSITER_SYMBOLS | JSITER_SYMBOLSONLY) == 0 } else { flags & JSITER_SYMBOLSONLY != 0 } {
                    continue;
                }
                if !own {
                    let name = match &key {
                        Value::Str(text) => (0, text.as_str().to_owned()),
                        Value::Sym(data) => (data.id, String::new()),
                        _ => unreachable!("a property key"),
                    };
                    // A hidden property still hides the ones of the same name further up.
                    if !seen.insert(name) {
                        continue;
                    }
                }
                if flags & JSITER_HIDDEN == 0 {
                    match ctx.get_own(&at, &key)? {
                        Some(found) if found.enumerable == Some(true) => {}
                        _ => continue,
                    }
                }
                keys.push(key);
            }
            if own {
                break;
            }
            at = ctx.reflect_get_prototype_of(&at)?;
        }
        Ok(keys)
    });
    let Some(keys) = cx.check(result) else { return false };
    let out = &mut *(out.ptr as *mut Ids);
    out.extend(keys.iter().map(|key| (*cx.0).cells.id(key)));
    true
}
