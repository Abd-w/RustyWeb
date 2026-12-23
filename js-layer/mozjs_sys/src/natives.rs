//! Functions of Servo's that script can call.

use std::any::Any;
use std::cell::Cell;
use std::rc::Rc;

use lumen_js::embed::{Ctx, Value};

use crate::cells::{class_of, from_js, object_value, ObjectCell, RealmCell};
use crate::context::Cx;
use crate::jsapi::{JSClass, JSJitInfo, JSNative, JSObject, JSWhyMagic, JS};
use crate::jsval::{MagicValue, UndefinedValue};

/// What a function object does when it is called and when it is used with `new`.
#[derive(Clone, Copy, Default)]
pub struct Behavior {
    pub call: JSNative,
    pub construct: JSNative,
}

/// A new function object in the active realm. Its class is `class`, or the one for functions.
pub unsafe fn new_function(
    cx: Cx,
    name: &str,
    length: usize,
    behavior: Behavior,
    class: Option<*const JSClass>,
    jit_info: *const JSJitInfo,
) -> *mut JSObject {
    let realm = cx.realm();
    // The function gets to know its own cell once it has one.
    let callee = Rc::new(Cell::new(std::ptr::null_mut()));
    let of_closure = callee.clone();
    let closure = move |engine: &mut Ctx, this: Value, args: &[Value]| {
        let callee = of_closure.get();
        // SAFETY: the engine and its functions live no longer than the context.
        let run = move |engine: &mut Ctx, args: &[Value]| unsafe { call(cx, realm, callee, behavior, engine, &this, args) };
        if engine.is_off_driver() {
            // A generator can run on a thread of its own, but Servo's code belongs to this one.
            let args = args.to_vec();
            return engine.on_driver(move |engine| run(engine, &args));
        }
        run(engine, args)
    };
    let function = cx.with(|ctx| {
        let function = ctx.new_native_fn(name, length, Rc::new(closure));
        if behavior.construct.is_some() {
            ctx.mark_constructor(&function);
        }
        function
    });
    let class = class.unwrap_or_else(|| crate::cells::default_class(&function));
    let object = (*cx.0).cells.new_object(&function, class, realm as *mut JS::Realm);
    (*(object as *mut ObjectCell)).jit_info = jit_info;
    callee.set(object);
    object
}

/// A new object of `class` with the prototype `proto`. It can be called if its class says so.
pub unsafe fn new_object(cx: Cx, class: *const JSClass, proto: Value) -> *mut JSObject {
    let ops = (*class).cOps;
    if !ops.is_null() && ((*ops).call.is_some() || (*ops).construct.is_some()) {
        let behavior = Behavior { call: (*ops).call, construct: (*ops).construct };
        let object = new_function(cx, "", 0, behavior, Some(class), std::ptr::null());
        let value = object_value(object);
        cx.with(|ctx| {
            // Such an object starts without properties, unlike a function.
            for name in ["length", "name"] {
                let _ = ctx.reflect_delete(&value, &Value::str(name));
            }
            let _ = ctx.reflect_set_prototype_of(&value, &proto);
        });
        return object;
    }
    let is_error = crate::api::is_error_class(cx, class);
    let value = cx.with(|ctx| {
        let value = ctx.new_object_with_proto(&proto);
        if is_error {
            ctx.make_into_error(&value);
        }
        value
    });
    (*cx.0).cells.new_object(&value, class, cx.realm() as *mut JS::Realm)
}

/// An object that holds something of this crate, for Servo to pass on without looking inside. It
/// starts with `slots`, and is not seen by scripts.
pub unsafe fn new_holder(
    cx: Cx,
    class: *const JSClass,
    realm: *mut RealmCell,
    held: Box<dyn Any>,
    slots: &[JS::Value],
) -> *mut JSObject {
    let value = cx.with(|ctx| ctx.new_object_with_proto(&Value::Null));
    let object = (*cx.0).cells.new_object(&value, class, realm as *mut JS::Realm);
    let cell = object as *mut ObjectCell;
    (*cell).held = Some(held);
    (*cell).slots = slots.to_vec();
    object
}

/// Let one of Servo's functions handle a call from the engine.
///
/// It gets one array: the callee, `this` or a marker for `new`, the arguments, and `new.target`
/// behind them when constructing. The callee's place is also that of the result.
unsafe fn call(
    cx: Cx,
    realm: *mut RealmCell,
    callee: *mut JSObject,
    behavior: Behavior,
    engine: &mut Ctx,
    this: &Value,
    args: &[Value],
) -> Result<Value, Value> {
    let new_target = engine.is_constructing().then(|| engine.current_new_target());
    let native = if new_target.is_some() { behavior.construct } else { behavior.call };
    let Some(native) = native else {
        let name = std::ffi::CStr::from_ptr((*class_of(callee)).name).to_string_lossy();
        let how = if new_target.is_some() { "constructor" } else { "function" };
        return Err(engine.make_error("TypeError", format!("{name} is not a {how}")));
    };
    let result = cx.native(engine, realm, || {
        cx.safe_point();
        // Most calls have few arguments, and need no memory from the heap for them.
        let (mut few, mut many) = ([UndefinedValue(); 8], Vec::new());
        let count = args.len() + 3;
        let vp = if count <= few.len() {
            &mut few[..count]
        } else {
            many.resize(count, UndefinedValue());
            &mut many[..]
        };
        vp[0] = crate::jsval::ObjectValue(callee);
        vp[1] = match new_target {
            Some(_) => MagicValue(JSWhyMagic::JS_IS_CONSTRUCTING),
            None => cx.to_js(this),
        };
        for (place, arg) in vp[2..].iter_mut().zip(args) {
            *place = cx.to_js(arg);
        }
        if let Some(target) = &new_target {
            vp[count - 1] = cx.to_js(target);
        }
        (*cx.0).frames.push((vp.as_ptr(), vp.len()));
        let done = native(cx.raw(), args.len() as u32, vp.as_mut_ptr());
        (*cx.0).frames.pop();
        if done {
            Ok(from_js(vp[0]))
        } else {
            Err((*cx.0).exception.take().map(|thrown| from_js(thrown)))
        }
    });
    match result {
        Ok(object) => {
            if new_target.is_some_and(|target| !callee.is_null() && !is_same(&target, &object_value(callee))) {
                // `super()` in a class of the page: this object is the instance, not a stand-in to
                // copy from. It fails when `Reflect.construct` brought us here, which needs nothing.
                let _ = engine.replace_current_native_super_result(object.clone());
            }
            Ok(object)
        }
        Err(Some(thrown)) => {
            engine.note_throw(&thrown);
            Err(thrown)
        }
        Err(None) => {
            engine.stop_script();
            Err(engine.make_error("Error", "the script was stopped"))
        }
    }
}

fn is_same(a: &Value, b: &Value) -> bool {
    lumen_js::embed::object_identity(a) == lumen_js::embed::object_identity(b)
}
