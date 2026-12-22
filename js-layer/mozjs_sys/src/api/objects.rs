//! Objects and functions: making them, calling them, and what they are.

use std::ffi::{c_char, c_uint, c_void};
use std::marker::PhantomData;

use lumen_js::embed::Value;

use crate::cells::{class_of, from_js, object_value, realm_of, ObjectCell, RealmCell};
use crate::context::Cx;
use crate::jsapi::{
    JSClass, JSContext, JSFunction, JSJitGetterCallArgs, JSJitInfo, JSJitMethodCallArgs,
    JSJitSetterCallArgs, JSNative, JSObject, JSString, JSType, JS, JSCLASS_IS_GLOBAL, JSFUN_CONSTRUCTOR,
};
use crate::jsval::UndefinedValue;
use crate::natives::{self, Behavior};

use super::strings::text;

pub unsafe fn JS_NewPlainObject(cx: *mut JSContext) -> *mut JSObject {
    let cx = Cx::of(cx);
    let value = cx.with(|ctx| Value::Obj(ctx.new_object()));
    cx.object(&value)
}

pub unsafe fn JS_NewObject(cx: *mut JSContext, class: *const JSClass) -> *mut JSObject {
    if class.is_null() {
        return JS_NewPlainObject(cx);
    }
    let cx = Cx::of(cx);
    let proto = cx.with(|ctx| ctx.intrinsic_prototype("Object")).expect("every realm has one");
    natives::new_object(cx, class, proto)
}

pub unsafe fn JS_NewObjectWithGivenProto(
    cx: *mut JSContext,
    class: *const JSClass,
    proto: JS::Handle<*mut JSObject>,
) -> *mut JSObject {
    let cx = Cx::of(cx);
    let proto = object_value(*proto);
    if class.is_null() {
        let value = cx.with(|ctx| ctx.new_object_with_proto(&proto));
        return cx.object(&value);
    }
    natives::new_object(cx, class, proto)
}

pub unsafe fn JS_NewObjectWithoutMetadata(
    cx: *mut JSContext,
    class: *const JSClass,
    proto: JS::Handle<*mut JSObject>,
) -> *mut JSObject {
    JS_NewObjectWithGivenProto(cx, class, proto)
}

/// The function that Servo asked for with `flags`.
pub(super) unsafe fn function(cx: Cx, native: JSNative, nargs: c_uint, flags: c_uint, name: &str, info: *const JSJitInfo) -> *mut JSObject {
    let construct = if flags & JSFUN_CONSTRUCTOR != 0 { native } else { None };
    natives::new_function(cx, name, nargs as usize, Behavior { call: native, construct }, None, info)
}

pub unsafe fn JS_NewFunction(
    cx: *mut JSContext,
    native: JSNative,
    nargs: c_uint,
    flags: c_uint,
    name: *const c_char,
) -> *mut JSFunction {
    let name = if name.is_null() { String::new() } else { text(name) };
    function(Cx::of(cx), native, nargs, flags, &name, std::ptr::null()) as *mut JSFunction
}

/// The two slots of a function made with `NewFunctionWithReserved`.
const RESERVED: usize = 2;

pub unsafe fn NewFunctionWithReserved(
    cx: *mut JSContext,
    native: JSNative,
    nargs: c_uint,
    flags: c_uint,
    name: *const c_char,
) -> *mut JSFunction {
    let function = JS_NewFunction(cx, native, nargs, flags, name);
    (*(function as *mut ObjectCell)).slots = vec![UndefinedValue(); RESERVED];
    function
}

pub unsafe fn GetFunctionNativeReserved(function: *mut JSObject, which: usize) -> *const JS::Value {
    let slots: &Vec<JS::Value> = &(*(function as *mut ObjectCell)).slots;
    &slots[which]
}

pub unsafe fn SetFunctionNativeReserved(function: *mut JSObject, which: usize, value: *const JS::Value) {
    let slots: &mut Vec<JS::Value> = &mut (*(function as *mut ObjectCell)).slots;
    slots[which] = *value;
}

/// A function is an object like any other here.
pub unsafe fn JS_GetFunctionObject(function: *mut JSFunction) -> *mut JSObject {
    function as *mut JSObject
}

pub unsafe fn JS_ObjectIsFunction(object: *mut JSObject) -> bool {
    IsCallable(object)
}

pub unsafe fn IsCallable(object: *mut JSObject) -> bool {
    object_value(object).is_callable()
}

pub unsafe fn IsConstructor(object: *mut JSObject) -> bool {
    Cx::current().engine().value_is_constructor(&object_value(object))
}

pub unsafe fn JS_ValueToFunction(cx: *mut JSContext, value: JS::HandleValue) -> *mut JSFunction {
    if value.is_object() && IsCallable(value.to_object()) {
        return value.to_object() as *mut JSFunction;
    }
    Cx::of(cx).throw_error("TypeError", "the value is not a function");
    std::ptr::null_mut()
}

/// What `function` says of itself, unless it runs script for that.
unsafe fn function_property(function: *mut JSFunction, name: &str) -> Option<Value> {
    let function = object_value(function as *mut JSObject);
    Cx::current().with(|ctx| ctx.get_own(&function, &Value::str(name))).ok()??.value
}

pub unsafe fn JS_GetFunctionId(
    cx: *mut JSContext,
    function: JS::Handle<*mut JSFunction>,
    name: JS::MutableHandle<*mut JSString>,
) -> bool {
    *name.ptr = match function_property(*function, "name") {
        Some(text @ Value::Str(_)) => (*Cx::of(cx).0).cells.string(text),
        _ => std::ptr::null_mut(),
    };
    true
}

pub unsafe fn JS_GetFunctionDisplayId(
    cx: *mut JSContext,
    function: JS::Handle<*mut JSFunction>,
    name: JS::MutableHandle<*mut JSString>,
) -> bool {
    JS_GetFunctionId(cx, function, name)
}

pub unsafe fn JS_GetFunctionArity(function: *mut JSFunction) -> u16 {
    match function_property(function, "length") {
        Some(Value::Num(length)) => length as u16,
        _ => 0,
    }
}

/// Copy the properties of `from` to `to`, which has none of them yet.
pub unsafe fn JS_InitializePropertiesFromCompatibleNativeObject(
    cx: *mut JSContext,
    to: JS::HandleObject,
    from: JS::HandleObject,
) -> bool {
    let cx = Cx::of(cx);
    let (to, from) = (object_value(*to), object_value(*from));
    let done = cx.with(|ctx| {
        for key in ctx.reflect_own_keys(&from)? {
            if let Some(found) = ctx.get_own(&from, &key)? {
                ctx.define_own(&to, &key, &found)?;
            }
        }
        Ok(())
    });
    cx.check(done).is_some()
}

// Calls of Servo's getters, setters and methods with the object already checked.

pub unsafe fn CallJitGetterOp(
    info: *const JSJitInfo,
    cx: *mut JSContext,
    this: JS::HandleObject,
    native_this: *mut c_void,
    _argc: c_uint,
    vp: *mut JS::Value,
) -> bool {
    let result = JS::MutableHandle { _phantom_0: PhantomData, ptr: vp };
    let getter = (*info).__bindgen_anon_1.getter.expect("a getter");
    getter(cx, this, native_this, JSJitGetterCallArgs { _base: result })
}

pub unsafe fn CallJitSetterOp(
    info: *const JSJitInfo,
    cx: *mut JSContext,
    this: JS::HandleObject,
    native_this: *mut c_void,
    argc: c_uint,
    vp: *mut JS::Value,
) -> bool {
    let mut undefined = UndefinedValue();
    let ptr = if argc == 0 { &mut undefined } else { vp.add(2) };
    let value = JS::MutableHandle { _phantom_0: PhantomData, ptr };
    let setter = (*info).__bindgen_anon_1.setter.expect("a setter");
    setter(cx, this, native_this, JSJitSetterCallArgs { _base: value })
}

pub unsafe fn CallJitMethodOp(
    info: *const JSJitInfo,
    cx: *mut JSContext,
    this: JS::HandleObject,
    native_this: *mut c_void,
    argc: u32,
    vp: *mut JS::Value,
) -> bool {
    // The flags only matter for `new`, which no method is called with.
    let mut args: JSJitMethodCallArgs = std::mem::zeroed();
    args.argv_ = vp.add(2);
    args.argc_ = argc;
    let method = (*info).__bindgen_anon_1.method.expect("a method");
    method(cx, this, native_this, &args)
}

pub unsafe fn RUST_FUNCTION_VALUE_TO_JITINFO(function: JS::Value) -> *const JSJitInfo {
    (*(function.to_object() as *mut ObjectCell)).jit_info
}

pub unsafe fn RUST_SET_JITINFO(function: *mut JSFunction, info: *const JSJitInfo) {
    (*(function as *mut ObjectCell)).jit_info = info;
}

pub unsafe fn JS_GetReservedSlot(object: *mut JSObject, index: u32, value: *mut JS::Value) {
    let slots: &Vec<JS::Value> = &(*(object as *mut ObjectCell)).slots;
    *value = slots[index as usize];
}

pub unsafe fn JS_SetReservedSlot(object: *mut JSObject, index: u32, value: *const JS::Value) {
    let slots: &mut Vec<JS::Value> = &mut (*(object as *mut ObjectCell)).slots;
    slots[index as usize] = *value;
}

pub unsafe fn JS_GetPrototype(cx: *mut JSContext, object: JS::HandleObject, result: JS::MutableHandleObject) -> bool {
    let cx = Cx::of(cx);
    let object = object_value(*object);
    let proto = cx.with(|ctx| ctx.reflect_get_prototype_of(&object));
    let Some(proto) = cx.check(proto) else { return false };
    *result.ptr = if matches!(proto, Value::Null) { std::ptr::null_mut() } else { cx.object(&proto) };
    true
}

pub unsafe fn GetObjectProto(cx: *mut JSContext, object: JS::HandleObject, result: JS::MutableHandleObject) -> bool {
    JS_GetPrototype(cx, object, result)
}

pub unsafe fn JS_SetPrototype(cx: *mut JSContext, object: JS::HandleObject, proto: JS::HandleObject) -> bool {
    let cx = Cx::of(cx);
    let (object, proto) = (object_value(*object), object_value(*proto));
    let result = cx.with(|ctx| ctx.reflect_set_prototype_of(&object, &proto));
    match cx.check(result) {
        Some(true) => true,
        Some(false) => {
            cx.throw_error("TypeError", "can't set prototype of this object");
            false
        }
        None => false,
    }
}

pub(super) unsafe fn arguments(args: *const JS::HandleValueArray) -> Vec<Value> {
    if (*args).length_ == 0 {
        return Vec::new();
    }
    std::slice::from_raw_parts((*args).elements_, (*args).length_).iter().map(|v| from_js(*v)).collect()
}

pub unsafe fn Call(
    cx: *mut JSContext,
    this: JS::Handle<JS::Value>,
    function: JS::Handle<JS::Value>,
    args: *const JS::HandleValueArray,
    rval: JS::MutableHandle<JS::Value>,
) -> bool {
    let (this, function, args) = (from_js(*this), from_js(*function), arguments(args));
    Cx::of(cx).run(rval, |ctx| ctx.invoke(function, this, &args))
}

pub unsafe fn JS_CallFunctionValue(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    function: JS::Handle<JS::Value>,
    args: *const JS::HandleValueArray,
    rval: JS::MutableHandle<JS::Value>,
) -> bool {
    let (this, function, args) = (object_value(*object), from_js(*function), arguments(args));
    Cx::of(cx).run(rval, |ctx| ctx.invoke(function, this, &args))
}

pub unsafe fn JS_CallFunctionName(
    cx: *mut JSContext,
    object: JS::Handle<*mut JSObject>,
    name: *const c_char,
    args: *const JS::HandleValueArray,
    rval: JS::MutableHandle<JS::Value>,
) -> bool {
    let (this, name, args) = (object_value(*object), Value::from_string(text(name)), arguments(args));
    Cx::of(cx).run(rval, |ctx| {
        let function = ctx.reflect_get(&this, &name, &this)?;
        ctx.invoke(function, this, &args)
    })
}

unsafe fn construct(cx: Cx, function: Value, target: Value, args: &[Value], object: JS::MutableHandle<*mut JSObject>) -> bool {
    super::provide_classes(cx, cx.realm());
    let result = cx.with(|ctx| ctx.construct_for(&function, args, &target));
    let Some(value) = cx.check(result) else { return false };
    *object.ptr = cx.object(&value);
    true
}

pub unsafe fn Construct(
    cx: *mut JSContext,
    function: JS::Handle<JS::Value>,
    new_target: JS::Handle<*mut JSObject>,
    args: *const JS::HandleValueArray,
    object: JS::MutableHandle<*mut JSObject>,
) -> bool {
    construct(Cx::of(cx), from_js(*function), object_value(*new_target), &arguments(args), object)
}

pub unsafe fn Construct1(
    cx: *mut JSContext,
    function: JS::Handle<JS::Value>,
    args: *const JS::HandleValueArray,
    object: JS::MutableHandle<*mut JSObject>,
) -> bool {
    construct(Cx::of(cx), from_js(*function), from_js(*function), &arguments(args), object)
}

pub unsafe fn JS_TypeOfValue(_cx: *mut JSContext, value: JS::Handle<JS::Value>) -> JSType {
    match from_js(*value).type_of() {
        "undefined" => JSType::JSTYPE_UNDEFINED,
        "object" => JSType::JSTYPE_OBJECT,
        "function" => JSType::JSTYPE_FUNCTION,
        "string" => JSType::JSTYPE_STRING,
        "number" => JSType::JSTYPE_NUMBER,
        "boolean" => JSType::JSTYPE_BOOLEAN,
        "symbol" => JSType::JSTYPE_SYMBOL,
        "bigint" => JSType::JSTYPE_BIGINT,
        other => unreachable!("typeof is {other}"),
    }
}

pub unsafe fn JS_IsGlobalObject(object: *mut JSObject) -> bool {
    (*class_of(object)).flags & JSCLASS_IS_GLOBAL != 0
}

pub unsafe fn GetNonCCWObjectGlobal(object: *mut JSObject) -> *mut JSObject {
    (*(realm_of(object) as *mut RealmCell)).global
}

pub unsafe fn GetObjectRealmOrNull(object: *mut JSObject) -> *mut JS::Realm {
    realm_of(object)
}
