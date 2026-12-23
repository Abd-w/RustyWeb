//! Objects whose behaviour Servo defines: collections of the DOM, observable arrays, and the
//! window proxy, which is what scripts see in place of a window.
//!
//! Servo describes a kind of object with a table of functions ("traps"). To the engine all of these
//! objects have one handler, `Proxies`. It finds the table in the object's cell, and does what
//! SpiderMonkey does by default where a table has no function.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr;
use std::rc::Rc;

use lumen_js::embed::{Ctx, Descriptor, HostProxy, Value, WindowProxyOperation, WindowProxyResult};

use crate::cells::{class, class_of, from_js, key, object_value, realm_of, ObjectCell, RealmCell};
use crate::context::Cx;
use crate::glue::ProxyTraps;
use crate::jsapi::{
    jsid, JSClass, JSContext, JSErrNum, JSObject, JSTracer, JS, JSCLASS_IS_GLOBAL, JSCLASS_IS_PROXY,
    JSCLASS_RESERVED_SLOTS_SHIFT,
};
use crate::jsval::{ObjectValue, StringValue, UndefinedValue};

use super::properties::{from_descriptor, to_descriptor};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// All behaviour comes from the traps.
    Base,
    /// What has no trap goes to the object in the private value.
    Forwarding,
    /// The same, and the object stands for the one in the private value: a window proxy.
    Wrapper,
}

/// What Servo's `*const c_void` for a handler points to.
pub struct Handler {
    traps: ProxyTraps,
    extra: *const c_void,
    kind: Kind,
}

/// The part of a cell that only these objects have.
pub struct ProxyCell {
    handler: *const Handler,
    private: JS::Value,
    /// Whether the prototype is asked for each time, instead of being kept in the object.
    lazy_prototype: bool,
}

/// How many slots a proxy has when its class does not say more.
const SLOTS: u32 = 2;

const fn proxy_class() -> JSClass {
    JSClass { flags: JSCLASS_IS_PROXY | SLOTS << JSCLASS_RESERVED_SLOTS_SHIFT, ..class(c"Proxy") }
}

static PROXY_CLASS: JSClass = proxy_class();
static WINDOW_PROXY_CLASS: JSClass = proxy_class();

unsafe fn cell<'a>(object: *mut JSObject) -> Option<&'a ProxyCell> {
    (*(object as *const ObjectCell)).proxy.as_deref()
}

unsafe fn cell_mut<'a>(object: *mut JSObject) -> &'a mut ProxyCell {
    (*(object as *mut ObjectCell)).proxy.as_deref_mut().expect("a proxy")
}

/// The object that a proxy of the kinds with a target has as its target.
unsafe fn target_of(proxy: &ProxyCell) -> *mut JSObject {
    if (*proxy.handler).kind != Kind::Base && proxy.private.is_object() {
        proxy.private.to_object()
    } else {
        ptr::null_mut()
    }
}

pub(crate) unsafe fn trace_proxy(tracer: *mut JSTracer, object: *mut JSObject) {
    if let Some(proxy) = cell(object) {
        crate::heap::trace_value(tracer, proxy.private);
        if let Some(trace) = (*proxy.handler).traps.trace {
            trace(tracer, object);
        }
    }
}

pub(crate) unsafe fn finalize_proxy(object: *mut JSObject) {
    if let Some(finalize) = cell(object).and_then(|proxy| (*proxy.handler).traps.finalize) {
        finalize(ptr::null_mut(), object);
    }
}

// Handlers

unsafe fn new_handler(traps: *const ProxyTraps, extra: *const c_void, kind: Kind) -> *const c_void {
    Box::into_raw(Box::new(Handler { traps: ptr::read(traps), extra, kind })) as *const c_void
}

pub unsafe fn CreateProxyHandler(traps: *const ProxyTraps, extra: *const c_void) -> *const c_void {
    new_handler(traps, extra, Kind::Base)
}

pub unsafe fn CreateForwardingProxyHandler(traps: *const ProxyTraps, extra: *const c_void) -> *const c_void {
    new_handler(traps, extra, Kind::Forwarding)
}

pub unsafe fn CreateWrapperProxyHandler(traps: *const ProxyTraps) -> *const c_void {
    new_handler(traps, ptr::null(), Kind::Wrapper)
}

pub unsafe fn DeleteWrapperProxyHandler(handler: *const c_void) {
    drop(Box::from_raw(handler as *mut Handler));
}

/// An address that only marks Servo's own handlers.
static FAMILY: u8 = 0;

pub unsafe fn GetProxyHandlerFamily() -> *const c_void {
    &FAMILY as *const u8 as *const c_void
}

pub unsafe fn IsProxyHandlerFamily(object: *mut JSObject) -> bool {
    cell(object).is_some_and(|proxy| (*proxy.handler).kind != Kind::Wrapper)
}

pub unsafe fn GetProxyHandlerExtra(object: *mut JSObject) -> *const c_void {
    (*cell(object).expect("a proxy").handler).extra
}

/// SpiderMonkey's JIT asks these about properties that a page put on a DOM object.
pub unsafe fn SetDOMProxyInformation(_family: *const c_void, _shadows: JS::DOMProxyShadowsCheck, _remote: *const c_void) {}

// Objects

unsafe fn new_proxy(cx: Cx, class: *const JSClass, proto: *mut JSObject, proxy: ProxyCell) -> *mut JSObject {
    let proto = object_value(proto);
    let value = cx.with(|ctx| ctx.create_host_proxy(&proto, Rc::new(Proxies(cx))));
    let object = (*cx.0).cells.new_object(&value, class, cx.realm() as *mut JS::Realm);
    (*(object as *mut ObjectCell)).proxy = Some(Box::new(proxy));
    object
}

pub unsafe fn NewProxyObject(
    cx: *mut JSContext,
    handler: *const c_void,
    private: JS::HandleValue,
    proto: *mut JSObject,
    class: *const JSClass,
    lazy_prototype: bool,
) -> *mut JSObject {
    let class = if class.is_null() { &PROXY_CLASS } else { class };
    let proxy = ProxyCell { handler: handler as *const Handler, private: *private, lazy_prototype };
    let handler = &*proxy.handler;
    // The function that Servo generates for its collections looks for an array index, then for a
    // property that a script put on the object, then in the prototypes, and only then for a name
    // of its own. `Location`, which first checks who asks, has a lazy prototype.
    let is_generated = handler.kind == Kind::Base && handler.traps.get.is_some() && !lazy_prototype;
    let object = new_proxy(Cx::of(cx), class, proto, proxy);
    if is_generated {
        Cx::of(cx).engine().read_prototype_first(&object_value(object));
    }
    object
}

pub unsafe fn GetProxyPrivate(object: *mut JSObject, value: *mut JS::Value) {
    *value = cell(object).expect("a proxy").private;
}

pub unsafe fn SetProxyPrivate(object: *mut JSObject, value: *const JS::Value) {
    cell_mut(object).private = *value;
}

pub unsafe fn GetProxyReservedSlot(object: *mut JSObject, index: u32, value: *mut JS::Value) {
    super::JS_GetReservedSlot(object, index, value);
}

pub unsafe fn SetProxyReservedSlot(object: *mut JSObject, index: u32, value: *const JS::Value) {
    super::JS_SetReservedSlot(object, index, value);
}

// Window proxies

pub unsafe fn GetWindowProxyClass() -> *const JSClass {
    &WINDOW_PROXY_CLASS
}

pub unsafe fn SetWindowProxyClass(_cx: *mut JSContext, class: *const JSClass) {
    assert!(ptr::eq(class, &WINDOW_PROXY_CLASS), "the class from GetWindowProxyClass");
}

pub unsafe fn NewWindowProxy(cx: *mut JSContext, window: JS::HandleObject, handler: *const c_void) -> *mut JSObject {
    let private = ObjectValue(*window);
    let proxy = ProxyCell { handler: handler as *const Handler, private, lazy_prototype: true };
    new_proxy(Cx::of(cx), &WINDOW_PROXY_CLASS, ptr::null_mut(), proxy)
}

pub unsafe fn IsWindowProxy(object: *mut JSObject) -> bool {
    ptr::eq(class_of(object), &WINDOW_PROXY_CLASS)
}

/// Let scripts of `global` see `proxy` as their `this` and `globalThis`.
pub unsafe fn SetWindowProxy(cx: *mut JSContext, global: JS::Handle<*mut JSObject>, proxy: JS::Handle<*mut JSObject>) {
    let realm = realm_of(*global) as *mut RealmCell;
    (*realm).window_proxy = *proxy;
    let handle = (*realm).handle.clone();
    let value = object_value(*proxy);
    Cx::of(cx).engine().set_host_global_this(&handle, value).expect("a realm of this engine and a proxy");
    if !(*realm).lacks_classes {
        use_window_directly(Cx::of(cx), realm);
    }
}

/// Let the engine use the window itself when a script of `realm` uses its window proxy. Servo's
/// handler does no more for a page's own window, except with array indices.
pub(super) unsafe fn use_window_directly(cx: Cx, realm: *mut RealmCell) {
    let proxy = (*realm).window_proxy;
    if !proxy.is_null() && cell(proxy).is_some_and(|proxy| target_of(proxy) == (*realm).global) {
        let handle = (*realm).handle.clone();
        cx.engine().stand_for_global(&handle, &object_value(proxy));
    }
}

unsafe fn window_proxy_of(object: *mut JSObject) -> *mut JSObject {
    if (*class_of(object)).flags & JSCLASS_IS_GLOBAL == 0 {
        return ptr::null_mut();
    }
    (*(realm_of(object) as *mut RealmCell)).window_proxy
}

pub unsafe fn IsWindowSlow(object: *mut JSObject) -> bool {
    !window_proxy_of(object).is_null()
}

pub unsafe fn ToWindowProxyIfWindowSlow(object: *mut JSObject) -> *mut JSObject {
    let proxy = window_proxy_of(object);
    if proxy.is_null() { object } else { proxy }
}

/// Turn `old` into what `new` is. Scripts that have `old` then see the new window through it.
pub unsafe fn JS_TransplantObject(cx: *mut JSContext, old: JS::HandleObject, new: JS::HandleObject) -> *mut JSObject {
    let cx = Cx::of(cx);
    let (old, new) = (*old, *new);
    assert!(cell(old).is_some() && cell(new).is_some(), "only proxies can be exchanged");
    (*cx.0).cells.exchange(old, new);
    let engine = cx.engine();
    let (of_old, of_new) = (object_value(old), object_value(new));
    let proto = engine.prototype_of(&of_new);
    engine.set_host_proxy_prototype(&of_old, &proto);
    old
}

// Wrappers. Everything is in one compartment, so window proxies are the only ones.

pub unsafe fn IsWrapper(object: *mut JSObject) -> bool {
    cell(object).is_some_and(|proxy| (*proxy.handler).kind == Kind::Wrapper)
}

pub unsafe fn UncheckedUnwrapObject(object: *mut JSObject, stop_at_window_proxy: bool) -> *mut JSObject {
    if stop_at_window_proxy || !IsWrapper(object) {
        return object;
    }
    target_of(cell(object).expect("a wrapper"))
}

pub unsafe fn UnwrapObjectDynamic(object: *mut JSObject, _cx: *mut JSContext, stop_at_window_proxy: bool) -> *mut JSObject {
    UncheckedUnwrapObject(object, stop_at_window_proxy)
}

/// Without a context to check access with, this stops at window proxies.
pub unsafe fn UnwrapObjectStatic(object: *mut JSObject) -> *mut JSObject {
    object
}

pub unsafe fn CheckedUnwrapStatic(object: *mut JSObject) -> *mut JSObject {
    object
}

pub unsafe fn JS_IsDeadWrapper(_object: *mut JSObject) -> bool {
    false
}

pub unsafe fn JS_WrapObject(_cx: *mut JSContext, object: JS::MutableHandleObject) -> bool {
    if !(*object.ptr).is_null() {
        *object.ptr = ToWindowProxyIfWindowSlow(*object.ptr);
    }
    true
}

pub unsafe fn JS_WrapValue(_cx: *mut JSContext, value: JS::MutableHandleValue) -> bool {
    *value.ptr = window_as_proxy(*value.ptr);
    true
}

unsafe fn window_as_proxy(value: JS::Value) -> JS::Value {
    if value.is_object() { ObjectValue(ToWindowProxyIfWindowSlow(value.to_object())) } else { value }
}

// Prototypes

/// The prototype that the object itself has. A proxy with a lazy one has none.
pub unsafe fn GetStaticPrototype(object: *mut JSObject) -> *mut JSObject {
    let cx = Cx::current();
    match cx.engine().prototype_of(&object_value(object)) {
        Value::Null => ptr::null_mut(),
        proto => cx.object(&proto),
    }
}

pub unsafe fn JS_SetImmutablePrototype(cx: *mut JSContext, object: JS::HandleObject, succeeded: *mut bool) -> bool {
    let lazy = cell(*object).is_some_and(|proxy| proxy.lazy_prototype);
    if !lazy {
        Cx::of(cx).engine().fix_prototype(&object_value(*object));
    }
    *succeeded = !lazy;
    true
}

// Operations

/// The handler that the engine knows for each of these objects.
struct Proxies(Cx);

impl HostProxy for Proxies {
    fn handle(&self, engine: &mut Ctx, object: &Value, operation: &WindowProxyOperation) -> Result<WindowProxyResult, Value> {
        let cx = self.0;
        // SAFETY: the engine lives no longer than the context, and the object has a cell.
        unsafe {
            let global = engine.global_object();
            let realm = match (*cx.0).cells.known(&global) {
                Some(global) => realm_of(global) as *mut RealmCell,
                None => cx.realm(),
            };
            cx.native(engine, realm, || {
                cx.safe_point();
                Operation { cx, object: cx.object(object), value: object }.perform(operation)
            })
        }
    }

    fn array_target(&self, _engine: &mut Ctx, object: &Value) -> Option<Value> {
        // SAFETY: as above.
        unsafe {
            let target = target_of(cell(self.0.object(object))?);
            (!target.is_null()).then(|| object_value(target))
        }
    }

    fn own_named(&self, identity: usize) -> Option<Value> {
        // SAFETY: as above. Such an object keeps the properties of scripts in its private value.
        unsafe {
            let object = (*self.0 .0).cells.at(identity)?;
            let private = cell(object)?.private;
            private.is_object().then(|| object_value(private.to_object()))
        }
    }

    fn enumerable_target(&self, _engine: &mut Ctx, object: &Value) -> Option<Value> {
        // SAFETY: as above.
        unsafe {
            let proxy = cell(self.0.object(object))?;
            let traps = &(*proxy.handler).traps;
            let target = target_of(proxy);
            let asked = traps.ownPropertyKeys.is_some() || traps.getOwnEnumerablePropertyKeys.is_some();
            (!asked && !target.is_null()).then(|| object_value(target))
        }
    }
}

pub(super) fn handle<T>(ptr: &T) -> JS::Handle<T> {
    JS::Handle { _phantom_0: PhantomData, ptr }
}

fn out<T>(ptr: &mut T) -> JS::MutableHandle<T> {
    JS::MutableHandle { _phantom_0: PhantomData, ptr }
}

/// The error of an operation that Servo ended with `false`.
pub(super) unsafe fn failure(cx: Cx) -> Value {
    match (*cx.0).exception.take() {
        Some(thrown) => from_js(thrown),
        None => {
            let engine = cx.engine();
            engine.stop_script();
            engine.make_error("Error", "the script was stopped")
        }
    }
}

/// One operation on one object. Each trap gets handles to variables here, which `frames` and the
/// other lists of the context make known to a collection.
struct Operation<'a> {
    cx: Cx,
    object: *mut JSObject,
    value: &'a Value,
}

impl Operation<'_> {
    unsafe fn proxy(&self) -> &ProxyCell {
        cell(self.object).expect("a proxy")
    }

    unsafe fn traps(&self) -> &ProxyTraps {
        &(*self.proxy().handler).traps
    }

    /// The object that takes the operations without a trap, or `None` for the default behaviour.
    unsafe fn target(&self) -> Option<Value> {
        let target = target_of(self.proxy());
        (!target.is_null()).then(|| object_value(target))
    }

    unsafe fn perform(&self, operation: &WindowProxyOperation) -> Result<WindowProxyResult, Value> {
        use {WindowProxyOperation as Op, WindowProxyResult as Done};
        let target = target_of(self.proxy());
        if !target.is_null() && (*class_of(target)).flags & JSCLASS_IS_GLOBAL != 0 {
            super::provide_classes(self.cx, realm_of(target) as *mut RealmCell);
        }
        Ok(match operation {
            Op::Get { key, receiver } => Done::Get(self.get(key, receiver)?),
            Op::Set { key, value, receiver } => Done::Set(self.set(key, value, receiver)?),
            Op::Has { key } => Done::Has(self.has(key)?),
            Op::Delete { key } => Done::Delete(self.delete(key)?),
            Op::GetOwnProperty { key } => {
                let found = self.own(key)?;
                Done::GetOwnProperty(found.map(|found| self.cx.with(|ctx| ctx.descriptor_object(&found))))
            }
            Op::DefineOwnProperty { key, descriptor } => {
                let descriptor = self.cx.with(|ctx| ctx.descriptor_of(descriptor))?;
                Done::DefineOwnProperty(self.define(key, &descriptor)?)
            }
            Op::OwnPropertyKeys => Done::OwnPropertyKeys(self.keys()?),
            Op::GetPrototypeOf => Done::GetPrototypeOf(self.prototype()?),
            Op::SetPrototypeOf { prototype } => Done::SetPrototypeOf(self.set_prototype(prototype)?),
            Op::IsExtensible => Done::IsExtensible(true),
            Op::PreventExtensions => Done::PreventExtensions(false),
        })
    }

    /// Call one of Servo's functions while `values` are in use.
    unsafe fn call(&self, values: &[JS::Value], trap: impl FnOnce(*mut JSContext, JS::HandleObject) -> bool) -> Result<(), Value> {
        let cx = self.cx;
        let frames = &raw mut (*cx.0).frames;
        (*frames).push((values.as_ptr(), values.len()));
        let done = trap(cx.raw(), handle(&self.object));
        (*frames).pop();
        if done { Ok(()) } else { Err(failure(cx)) }
    }

    /// The same for a function that says whether the object accepts the operation.
    unsafe fn ask(
        &self,
        values: &[JS::Value],
        trap: impl FnOnce(*mut JSContext, JS::HandleObject, *mut JS::ObjectOpResult) -> bool,
    ) -> Result<bool, Value> {
        let mut result = JS::ObjectOpResult::default();
        self.call(values, |cx, object| trap(cx, object, &mut result))?;
        Ok(result.code_ == JS::ObjectOpResult_SpecialCodes::OkCode as usize)
    }

    /// `key` as Servo sees it, and a value that keeps it.
    unsafe fn id(&self, key: &Value) -> (jsid, JS::Value) {
        let id = (*self.cx.0).cells.id(key);
        let root = if id.is_string() { StringValue(&*id.to_string()) } else { UndefinedValue() };
        (id, root)
    }

    unsafe fn own(&self, key: &Value) -> Result<Option<Descriptor>, Value> {
        let Some(trap) = self.traps().getOwnPropertyDescriptor else {
            let target = self.target().expect("a trap or a target");
            return self.cx.with(|ctx| ctx.get_own(&target, key));
        };
        let (id, root) = self.id(key);
        let mut found = JS::PropertyDescriptor::default();
        let mut is_none = true;
        let descriptors = &raw mut (*self.cx.0).descriptors;
        (*descriptors).push(&mut found);
        let done = self.call(&[root], |cx, object| trap(cx, object, handle(&id), out(&mut found), &mut is_none));
        (*descriptors).pop();
        done?;
        Ok((!is_none).then(|| complete(from_descriptor(&found))))
    }

    unsafe fn define(&self, key: &Value, descriptor: &Descriptor) -> Result<bool, Value> {
        let Some(trap) = self.traps().defineProperty else {
            let target = self.target().expect("a trap or a target");
            return self.cx.with(|ctx| ctx.define_own(&target, key, descriptor));
        };
        let (id, root) = self.id(key);
        let mut descriptor = to_descriptor(self.cx, descriptor);
        let descriptors = &raw mut (*self.cx.0).descriptors;
        (*descriptors).push(&mut descriptor);
        let done = self.ask(&[root], |cx, object, result| trap(cx, object, handle(&id), handle(&descriptor), result));
        (*descriptors).pop();
        done
    }

    unsafe fn delete(&self, key: &Value) -> Result<bool, Value> {
        let Some(trap) = self.traps().delete_ else {
            let target = self.target().expect("a trap or a target");
            return self.cx.with(|ctx| ctx.reflect_delete(&target, key));
        };
        let (id, root) = self.id(key);
        self.ask(&[root], |cx, object, result| trap(cx, object, handle(&id), result))
    }

    unsafe fn keys(&self) -> Result<Vec<Value>, Value> {
        let Some(trap) = self.traps().ownPropertyKeys else {
            let target = self.target().expect("a trap or a target");
            return self.cx.with(|ctx| ctx.reflect_own_keys(&target));
        };
        let mut ids: Vec<jsid> = Vec::new();
        let lists = &raw mut (*self.cx.0).id_lists;
        (*lists).push(&mut ids);
        let list = JS::MutableHandleIdVector { ptr: &raw mut ids as *mut _ };
        let done = self.call(&[], |cx, object| trap(cx, object, list));
        (*lists).pop();
        done?;
        let name = |id: &jsid| match key(*id) {
            Value::Num(index) => Value::from_string(index.to_string()),
            key => key,
        };
        Ok(ids.iter().map(name).collect())
    }

    unsafe fn has(&self, key: &Value) -> Result<bool, Value> {
        let traps = self.traps();
        if let Some(trap) = traps.has {
            let (id, root) = self.id(key);
            let mut found = false;
            self.call(&[root], |cx, object| trap(cx, object, handle(&id), &mut found))?;
            return Ok(found);
        }
        if let Some(target) = self.target() {
            return self.cx.with(|ctx| ctx.reflect_has(&target, key));
        }
        let own = match traps.hasOwn {
            Some(trap) => {
                let (id, root) = self.id(key);
                let mut found = false;
                self.call(&[root], |cx, object| trap(cx, object, handle(&id), &mut found))?;
                found
            }
            None => self.own(key)?.is_some(),
        };
        if own {
            return Ok(true);
        }
        match self.prototype()? {
            Value::Null => Ok(false),
            proto => self.cx.with(|ctx| ctx.reflect_has(&proto, key)),
        }
    }

    unsafe fn get(&self, key: &Value, receiver: &Value) -> Result<Value, Value> {
        if let Some(trap) = self.traps().get {
            let (id, root) = self.id(key);
            // The last one takes the result.
            let mut values = [root, window_as_proxy(self.cx.to_js(receiver)), UndefinedValue()];
            let at = values.as_mut_ptr();
            let place = |at| JS::Handle { _phantom_0: PhantomData, ptr: at };
            let result = JS::MutableHandle { _phantom_0: PhantomData, ptr: at.add(2) };
            self.call(std::slice::from_raw_parts(at, 3), |cx, object| {
                trap(cx, object, place(at.add(1)), handle(&id), result)
            })?;
            return Ok(from_js(*at.add(2)));
        }
        if let Some(target) = self.target() {
            return self.cx.with(|ctx| ctx.reflect_get(&target, key, receiver));
        }
        match self.own(key)? {
            None => match self.prototype()? {
                Value::Null => Ok(Value::Undefined),
                proto => self.cx.with(|ctx| ctx.reflect_get(&proto, key, receiver)),
            },
            Some(Descriptor { get: Some(getter), .. }) if getter.is_callable() => {
                self.cx.with(|ctx| ctx.invoke(getter, receiver.clone(), &[]))
            }
            Some(found) => Ok(found.value.unwrap_or(Value::Undefined)),
        }
    }

    unsafe fn set(&self, key: &Value, value: &Value, receiver: &Value) -> Result<bool, Value> {
        if let Some(trap) = self.traps().set {
            let (id, root) = self.id(key);
            let values = [root, self.cx.to_js(value), window_as_proxy(self.cx.to_js(receiver))];
            return self.ask(&values, |cx, object, result| {
                trap(cx, object, handle(&id), handle(&values[1]), handle(&values[2]), result)
            });
        }
        if let Some(target) = self.target() {
            return self.cx.with(|ctx| ctx.reflect_set(&target, key, value.clone(), receiver));
        }
        let own = self.own(key)?;
        Ok(set_after_own(self.cx, self.value, key, value, receiver, own)?.is_ok())
    }

    unsafe fn prototype(&self) -> Result<Value, Value> {
        if !self.proxy().lazy_prototype {
            return Ok(self.cx.engine().prototype_of(self.value));
        }
        let Some(trap) = self.traps().getPrototype else {
            let target = self.target().expect("a trap or a target");
            return self.cx.with(|ctx| ctx.reflect_get_prototype_of(&target));
        };
        let mut objects: Vec<*mut JSObject> = vec![ptr::null_mut()];
        let proto = JS::MutableHandle { _phantom_0: PhantomData, ptr: objects.as_mut_ptr() };
        let lists = &raw mut (*self.cx.0).object_lists;
        (*lists).push(&mut objects);
        let done = self.call(&[], |cx, object| trap(cx, object, proto));
        (*lists).pop();
        done?;
        Ok(object_value(*proto.ptr))
    }

    unsafe fn set_prototype(&self, proto: &Value) -> Result<bool, Value> {
        if self.proxy().lazy_prototype {
            if let Some(trap) = self.traps().setPrototype {
                let proto = if matches!(proto, Value::Null) { ptr::null_mut() } else { self.cx.object(proto) };
                return self.ask(&[], |cx, object, result| trap(cx, object, handle(&proto), result));
            }
            return match self.target() {
                Some(target) => self.cx.with(|ctx| ctx.reflect_set_prototype_of(&target, proto)),
                None => Err(self.cx.engine().make_error("TypeError", "can't set the prototype of this object")),
            };
        }
        let engine = self.cx.engine();
        let same = |a: &Value, b: &Value| lumen_js::embed::same_value(a, b);
        if same(&engine.prototype_of(self.value), proto) {
            return Ok(true);
        }
        if engine.has_fixed_prototype(self.value) {
            return Ok(false);
        }
        let mut at = proto.clone();
        while matches!(at, Value::Obj(_)) {
            if same(&at, self.value) {
                return Ok(false);
            }
            at = engine.prototype_of(&at);
        }
        engine.set_host_proxy_prototype(self.value, proto);
        Ok(true)
    }
}

/// The descriptor of a property that exists: what is absent has its default.
fn complete(mut d: Descriptor) -> Descriptor {
    if d.get.is_some() || d.set.is_some() {
        d.get.get_or_insert(Value::Undefined);
        d.set.get_or_insert(Value::Undefined);
    } else {
        d.value.get_or_insert(Value::Undefined);
        d.writable.get_or_insert(false);
    }
    d.enumerable.get_or_insert(false);
    d.configurable.get_or_insert(false);
    d
}

/// OrdinarySetWithOwnDescriptor: set a property of `object`, whose own one is `own`. The inner
/// error is that of an object that refuses.
unsafe fn set_after_own(
    cx: Cx,
    object: &Value,
    key: &Value,
    value: &Value,
    receiver: &Value,
    own: Option<Descriptor>,
) -> Result<Result<(), JSErrNum>, Value> {
    let own = match own {
        Some(own) => own,
        None => match cx.with(|ctx| ctx.reflect_get_prototype_of(object))? {
            Value::Null => Descriptor { writable: Some(true), ..Descriptor::default() },
            proto => {
                let done = cx.with(|ctx| ctx.reflect_set(&proto, key, value.clone(), receiver))?;
                return Ok(done.then_some(()).ok_or(JSErrNum::JSMSG_READ_ONLY));
            }
        },
    };
    if let Some(setter) = own.set {
        if !setter.is_callable() {
            return Ok(Err(JSErrNum::JSMSG_GETTER_ONLY));
        }
        cx.with(|ctx| ctx.invoke(setter, receiver.clone(), std::slice::from_ref(value)))?;
        return Ok(Ok(()));
    }
    if own.get.is_some() {
        return Ok(Err(JSErrNum::JSMSG_GETTER_ONLY));
    }
    if own.writable != Some(true) {
        return Ok(Err(JSErrNum::JSMSG_READ_ONLY));
    }
    if !matches!(receiver, Value::Obj(_)) {
        return Ok(Err(JSErrNum::JSMSG_SET_NON_OBJECT_RECEIVER));
    }
    let descriptor = match cx.with(|ctx| ctx.get_own(receiver, key))? {
        Some(old) if old.get.is_some() || old.set.is_some() => return Ok(Err(JSErrNum::JSMSG_OVERWRITING_ACCESSOR)),
        Some(old) if old.writable != Some(true) => return Ok(Err(JSErrNum::JSMSG_READ_ONLY)),
        Some(_) => Descriptor { value: Some(value.clone()), ..Descriptor::default() },
        None => Descriptor {
            value: Some(value.clone()),
            writable: Some(true),
            enumerable: Some(true),
            configurable: Some(true),
            ..Descriptor::default()
        },
    };
    let done = cx.with(|ctx| ctx.define_own(receiver, key, &descriptor))?;
    Ok(done.then_some(()).ok_or(JSErrNum::JSMSG_CANT_REDEFINE_PROP))
}

pub unsafe fn SetPropertyIgnoringNamedGetter(
    cx: *mut JSContext,
    object: JS::HandleObject,
    id: JS::HandleId,
    value: JS::HandleValue,
    receiver: JS::HandleValue,
    own: *const JS::Handle<JS::PropertyDescriptor>,
    result: *mut JS::ObjectOpResult,
) -> bool {
    let cx = Cx::of(cx);
    let own = if own.is_null() { None } else { Some(complete(from_descriptor(&**own))) };
    let (value, receiver) = (from_js(*value), from_js(*receiver));
    let done = set_after_own(cx, &object_value(*object), &key(*id), &value, &receiver, own);
    match cx.check(done) {
        Some(Ok(())) => (*result).succeed(),
        Some(Err(refused)) => (*result).fail(refused),
        None => false,
    }
}

