//! Objects whose behaviour Servo defines, window proxies and classes that are made when a script
//! first uses them. Not a test of the original crate.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr;

use mozjs::context::{JSContext, RawJSContext};
use mozjs::conversions::jsstr_to_string;
use mozjs::glue::{
    AppendToIdVector, CreateForwardingProxyHandler, CreateProxyHandler, CreateRustJSPrincipals, CreateWrapperProxyHandler,
    GetProxyHandlerExtra, GetProxyPrivate, GetProxyReservedSlot, GetWindowProxyClass, IsProxyHandlerFamily, IsWrapper,
    JSPrincipalsCallbacks, ProxyTraps, SetProxyReservedSlot, UncheckedUnwrapObject,
};
use mozjs::jsapi::{
    jsid, GCContext, GCReason, GetRealmPrincipals, GetStaticPrototype, Handle, HandleId, HandleObject, IsWindowProxy, JSClass,
    JSClassOps, JSErrNum, JSObject, JSPrincipals, JSTracer, JS_SetReservedSlot, MutableHandle, MutableHandleIdVector,
    MutableHandleObject, ObjectOpResult, OnNewGlobalHookOption, PropertyDescriptor, SetRealmPrincipals, Value,
    JSCLASS_GLOBAL_SLOT_COUNT, JSCLASS_IS_GLOBAL, JSCLASS_RESERVED_SLOTS_MASK, JSCLASS_RESERVED_SLOTS_SHIFT, JSPROP_ENUMERATE,
};
use mozjs::jsval::{Int32Value, ObjectValue, PrivateValue, UndefinedValue};
use mozjs::realm::AutoRealm;
use mozjs::rooted;
use mozjs::rust::wrappers2::{
    self, JS_AtomizeAndPinString, JS_DefineProperty3, JS_DefineProperty5, JS_FireOnNewGlobalObject, JS_GetFunctionId,
    JS_InitDestroyPrincipalsCallback, JS_NewGlobalObject, JS_NewObject, JS_SetImmutablePrototype, JS_SetPrototype,
    JS_TransplantObject, JS_ValueToFunction, NewArrayObject1, NewProxyObject, NewWindowProxy, SetWindowProxy, JS_GC,
};
use mozjs::rust::{evaluate_script, CompileOptionsWrapper, JSEngine, RealmOptions, Runtime, SIMPLE_GLOBAL_CLASS};

thread_local! {
    static ITEMS: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
    static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static FREED: Cell<usize> = const { Cell::new(0) };
}

fn log(text: impl Into<String>) {
    LOG.with(|log| log.borrow_mut().push(text.into()));
}

fn logged() -> String {
    LOG.with(|log| std::mem::take(&mut *log.borrow_mut()).join(" "))
}

/// The key as text, or an empty one for a symbol.
unsafe fn name(cx: *mut RawJSContext, id: jsid) -> String {
    if id.is_int() {
        id.to_int().to_string()
    } else if id.is_string() {
        let cx = JSContext::from_ptr(ptr::NonNull::new(cx).unwrap());
        jsstr_to_string(&cx, ptr::NonNull::new(id.to_string()).unwrap())
    } else {
        String::new()
    }
}

unsafe fn data(desc: MutableHandle<PropertyDescriptor>, value: Value, is_none: *mut bool) {
    mozjs::glue::SetDataPropertyDescriptor(desc, Handle { ptr: &value, _phantom_0: Default::default() }, JSPROP_ENUMERATE as u32);
    *is_none = false;
}

// A list like those of the DOM: numbers by index

unsafe extern "C" fn own(cx: *mut RawJSContext, _: HandleObject, id: HandleId, desc: MutableHandle<PropertyDescriptor>, is_none: *mut bool) -> bool {
    if id.is_int() {
        if let Some(item) = ITEMS.with(|items| items.borrow().get(id.to_int() as usize).copied()) {
            data(desc, Int32Value(item), is_none);
        }
    } else if name(cx, *id) == "bad" {
        mozjs::glue::ReportErrorASCII(cx, c"no bad".as_ptr());
        return false;
    }
    true
}

unsafe extern "C" fn define(cx: *mut RawJSContext, _: HandleObject, id: HandleId, desc: Handle<PropertyDescriptor>, result: *mut ObjectOpResult) -> bool {
    log(format!("define:{}", name(cx, *id)));
    if !id.is_int() {
        return (*result).fail(JSErrNum::JSMSG_CANT_REDEFINE_PROP);
    }
    assert!((*desc).hasValue_());
    ITEMS.with(|items| {
        let mut items = items.borrow_mut();
        let at = id.to_int() as usize;
        if at >= items.len() {
            items.resize(at + 1, 0);
        }
        items[at] = (*desc).value_.to_int32();
    });
    (*result).succeed()
}

unsafe extern "C" fn keys(_: *mut RawJSContext, _: HandleObject, ids: MutableHandleIdVector) -> bool {
    let count = ITEMS.with(|items| items.borrow().len());
    (0..count).all(|at| {
        let id = mozjs::jsid::IntId(at as i32);
        AppendToIdVector(ids, Handle { ptr: &id, _phantom_0: Default::default() })
    })
}

unsafe extern "C" fn delete(_: *mut RawJSContext, _: HandleObject, id: HandleId, result: *mut ObjectOpResult) -> bool {
    if id.is_int() { (*result).fail(JSErrNum::JSMSG_CANT_DELETE) } else { (*result).succeed() }
}

unsafe extern "C" fn ordinary_prototype(_: *mut RawJSContext, proxy: HandleObject, ordinary: *mut bool, proto: MutableHandleObject) -> bool {
    *ordinary = true;
    *proto.ptr = GetStaticPrototype(*proxy);
    true
}

unsafe extern "C" fn prevent(_: *mut RawJSContext, _: HandleObject, result: *mut ObjectOpResult) -> bool {
    (*result).fail(JSErrNum::JSMSG_CANT_PREVENT_EXTENSIONS)
}

unsafe extern "C" fn extensible(_: *mut RawJSContext, _: HandleObject, yes: *mut bool) -> bool {
    *yes = true;
    true
}

unsafe extern "C" fn trace(_: *mut JSTracer, _: *mut JSObject) {}

unsafe extern "C" fn finalize(_: *mut GCContext, proxy: *mut JSObject) {
    let mut slot = UndefinedValue();
    GetProxyReservedSlot(proxy, 0, &mut slot);
    assert_eq!(slot.to_private() as usize, 8);
    FREED.set(FREED.get() + 1);
}

fn list_traps() -> ProxyTraps {
    ProxyTraps {
        getOwnPropertyDescriptor: Some(own),
        defineProperty: Some(define),
        ownPropertyKeys: Some(keys),
        delete_: Some(delete),
        getPrototypeIfOrdinary: Some(ordinary_prototype),
        preventExtensions: Some(prevent),
        isExtensible: Some(extensible),
        trace: Some(trace),
        finalize: Some(finalize),
        ..ProxyTraps::default()
    }
}

// The object behind a window that finds elements by their name

unsafe extern "C" fn named_own(cx: *mut RawJSContext, _: HandleObject, id: HandleId, desc: MutableHandle<PropertyDescriptor>, is_none: *mut bool) -> bool {
    if name(cx, *id) == "button" {
        data(desc, Int32Value(7), is_none);
    }
    true
}

// Classes that a window makes when they are used

unsafe extern "C" fn enumerate(cx: *mut RawJSContext, _: HandleObject, ids: MutableHandleIdVector, _: bool) -> bool {
    let cx = JSContext::from_ptr(ptr::NonNull::new(cx).unwrap());
    [c"Node", c"Event", c"Unused"].iter().all(|name| {
        let id = mozjs::jsid::StringId(JS_AtomizeAndPinString(&cx, name.as_ptr()));
        AppendToIdVector(ids, Handle { ptr: &id, _phantom_0: Default::default() })
    })
}

unsafe extern "C" fn resolve(cx: *mut RawJSContext, global: HandleObject, id: HandleId, resolved: *mut bool) -> bool {
    let text = name(cx, *id);
    log(format!("make:{text}"));
    let mut cx = JSContext::from_ptr(ptr::NonNull::new(cx).unwrap());
    let cx = &mut cx;
    let text = std::ffi::CString::new(text).unwrap();
    rooted!(&in(cx) let class = JS_NewObject(cx, ptr::null()));
    assert!(JS_DefineProperty3(cx, mozjs::rust::HandleObject::from_raw(global), text.as_ptr(), class.handle(), 0));
    *resolved = true;
    true
}

unsafe extern "C" fn may_resolve(_: *const mozjs::jsapi::JSAtomState, _: jsid, _: *mut JSObject) -> bool {
    true
}

static WINDOW_OPS: JSClassOps = JSClassOps {
    addProperty: None,
    delProperty: None,
    enumerate: None,
    newEnumerate: Some(enumerate),
    resolve: Some(resolve),
    mayResolve: Some(may_resolve),
    finalize: None,
    call: None,
    construct: None,
    trace: None,
};

static WINDOW: JSClass = JSClass {
    name: c"Window".as_ptr(),
    flags: JSCLASS_IS_GLOBAL | (((JSCLASS_GLOBAL_SLOT_COUNT + 1) & JSCLASS_RESERVED_SLOTS_MASK) << JSCLASS_RESERVED_SLOTS_SHIFT),
    cOps: &WINDOW_OPS,
    spec: ptr::null(),
    ext: ptr::null(),
    oOps: ptr::null(),
};

macro_rules! run {
    ($cx:expr, $global:expr, $text:expr) => {{
        let cx: &mut JSContext = $cx;
        rooted!(&in(cx) let mut rval = UndefinedValue());
        let options = CompileOptionsWrapper::new(cx, c"test.js".to_owned(), 1);
        let text = format!("(() => {{ try {{ return String({}) }} catch (e) {{ return `${{e.name}}: ${{e.message}}` }} }})()", $text);
        assert!(evaluate_script(cx, $global, &text, rval.handle_mut(), options).is_ok(), "{}", $text);
        jsstr_to_string(cx, ptr::NonNull::new(rval.get().to_string()).unwrap())
    }};
}

#[test]
fn proxies() {
    let engine = JSEngine::init().unwrap();
    let mut runtime = Runtime::new(engine.handle());
    lists(runtime.cx());
    windows(runtime.cx());
}

fn lists(context: &mut JSContext) {
    let options = RealmOptions::default();
    unsafe {
        rooted!(&in(context) let global = JS_NewGlobalObject(
            context, &SIMPLE_GLOBAL_CLASS, ptr::null_mut(), OnNewGlobalHookOption::FireOnNewGlobalHook, &*options,
        ));
        let mut realm = AutoRealm::new_from_handle(context, global.handle());
        let cx: &mut JSContext = &mut realm;
        let global = global.handle();
        macro_rules! check {
            ($($text:expr => $expected:expr),* $(,)?) => { $(assert_eq!(run!(cx, global, $text), $expected, "{}", $text);)* };
        }
        rooted!(&in(cx) let undefined = UndefinedValue());
        run!(cx, global, "(globalThis.proto = { get length() { return this[0] + 100 }, item(i) { return this[i] }, set last(v) { this[1] = v } }, 0)");
        rooted!(&in(cx) let mut proto = UndefinedValue());
        assert!(wrappers2::JS_GetProperty(cx, global, c"proto".as_ptr(), proto.handle_mut()));

        let extra = 5usize as *const c_void;
        let handler = CreateProxyHandler(&list_traps(), extra);
        rooted!(&in(cx) let mut list = NewProxyObject(cx, handler, undefined.handle(), proto.get().to_object(), ptr::null(), false));
        SetProxyReservedSlot(list.get(), 0, &PrivateValue(8 as *const c_void));
        assert_eq!(GetProxyHandlerExtra(list.get()), extra);
        assert!(IsProxyHandlerFamily(list.get()) && !IsWrapper(list.get()) && !IsWindowProxy(list.get()));
        assert!(JS_DefineProperty3(cx, global, c"list".as_ptr(), list.handle(), 0));
        ITEMS.set(vec![10, 20, 30]);
        check!(
            "[list[0], list['1'], list[3], list.length, list.item(2), list.toString()]" => "10,20,,110,30,[object Object]",
            "[0 in list, 5 in list, 'item' in list, Object.hasOwn(list, 0), list.hasOwnProperty('item')]" => "true,false,true,true,false",
            "Object.keys(list) + '|' + Object.entries(list) + '|' + Reflect.ownKeys(list).map(k => typeof k)" => "0,1,2|0,10,1,20,2,30|string,string,string",
            "(() => { let all = []; for (const k in list) all.push(k); return all })()" => "0,1,2,length,item,last",
            "JSON.stringify(list) + JSON.stringify(Object.getOwnPropertyDescriptor(list, 1))" => r#"{"0":10,"1":20,"2":30}{"value":20,"writable":true,"enumerable":true,"configurable":true}"#,
            "[Array.isArray(list), list instanceof Object, typeof list, Object.getPrototypeOf(list) === proto]" => "false,true,object,true",
            "Array.prototype.map.call({ __proto__: list, length: 2 }, x => x + 1)" => "11,21",
            "JSON.stringify([Object.assign({}, list), { ...list }, (({ 0: x, ...rest }) => rest)(list), Array.from(list).slice(0, 3)])"
                => r#"[{"0":10,"1":20,"2":30},{"0":10,"1":20,"2":30},{"1":20,"2":30},[10,20,30]]"#,
            "[list.__lookupGetter__('length') === Object.getOwnPropertyDescriptor(proto, 'length').get, list.__lookupGetter__('0')]" => "true,",
            "[list.propertyIsEnumerable(0), list.propertyIsEnumerable(7), Object.values(list), Object.isFrozen(list)]" => "true,false,10,20,30,false",
            "list.bad" => "Error: no bad",
            "[Object.isExtensible(list), Reflect.preventExtensions(list)]" => "true,false",
            "Object.preventExtensions(list)" => "TypeError: could not prevent extensions",
        );
        assert_eq!(logged(), "");
        check!(
            "(list[0] = 11, list.last = 21, list[4] = 5, [...Array(5).keys()].map(i => list[i]))" => "11,21,30,0,5",
            "(() => { 'use strict'; list.other = 1 })()" => "TypeError: cannot assign to property 'other'",
            "[Reflect.set(list, 'other', 1), Reflect.defineProperty(list, '0', { value: 12 }), list[0]]" => "false,true,12",
            "[delete list[0], delete list.nothing]" => "false,true",
            "(() => { 'use strict'; delete list[0] })()" => "TypeError: cannot delete property '0'",
        );
        assert_eq!(logged(), "define:0 define:1 define:4 define:other define:other define:0");
        // An object that inherits from the list
        check!(
            "(() => { const o = Object.create(list); o[1] = 6; o.last = 9; return [o[0], o[1], list[1], Object.keys(o), o.length] })()" => "12,9,21,1,112",
            // Hot code, where properties are cached
            "(() => { let sum = 0; for (let i = 0; i < 20000; i++) sum += list[i % 2] + list.item(0); return sum })()" => (20000 * 12 + 10000 * 33).to_string(),
            "(() => { function f(o) { return o.item } let n = 0; for (let i = 0; i < 20000; i++) n += f(i & 1 ? proto : list) === proto.item; return n })()" => "20000",
            // On another thread
            "(() => { function* g() { eval(''); yield list[1]; yield 1 in list; yield Array.isArray(list) } return [...g()] })()" => "21,true,false",
            // Prototypes
            "Reflect.setPrototypeOf(list, Object.create(list))" => "false",
            "[Reflect.setPrototypeOf(list, { item: 3 }), list.item, list.length]" => "true,3,",
        );
        let mut fixed = false;
        assert!(JS_SetImmutablePrototype(cx, list.handle(), &mut fixed) && fixed);
        assert!(JS_SetImmutablePrototype(cx, global, &mut fixed) && fixed);
        check!(
            "[Reflect.setPrototypeOf(list, proto), Reflect.setPrototypeOf(list, Object.getPrototypeOf(list))]" => "false,true",
            "[Reflect.setPrototypeOf(globalThis, {}), Object.getPrototypeOf(globalThis) === Object.prototype]" => "false,true",
            "Reflect.ownKeys(globalThis).filter(k => String(k).includes('fixed')).length" => "0",
        );

        // A proxy in front of an array
        let handler = CreateForwardingProxyHandler(&ProxyTraps::default(), ptr::null());
        rooted!(&in(cx) let target = ObjectValue(NewArrayObject1(cx, 0)));
        rooted!(&in(cx) let array = NewProxyObject(cx, handler, target.handle(), ptr::null_mut(), ptr::null(), true));
        let mut private = UndefinedValue();
        GetProxyPrivate(array.get(), &mut private);
        assert_eq!(private.to_object(), target.get().to_object());
        assert!(JS_DefineProperty3(cx, global, c"array".as_ptr(), array.handle(), 0));
        check!(
            "(array.push(3, 1, 2), array.sort(), [Array.isArray(array), array.length, array, JSON.stringify(array), [].concat(array).length])" => "true,3,1,2,3,[1,2,3],3",
            "[Object.getPrototypeOf(array) === Array.prototype, array instanceof Array, 2 in array, delete array[2], 2 in array]" => "true,true,true,true,false",
            "(() => { 'use strict'; array.length = 1; return [...array] })()" => "1",
        );

        // Functions
        rooted!(&in(cx) let mut item = UndefinedValue());
        assert!(wrappers2::JS_GetProperty(cx, global, c"parseInt".as_ptr(), item.handle_mut()));
        rooted!(&in(cx) let function = JS_ValueToFunction(cx, item.handle()));
        rooted!(&in(cx) let mut text = ptr::null_mut::<mozjs::jsapi::JSString>());
        assert!(JS_GetFunctionId(cx, function.handle(), text.handle_mut()));
        assert_eq!(jsstr_to_string(cx, ptr::NonNull::new(text.get()).unwrap()), "parseInt");
        assert_eq!(mozjs::jsapi::JS_GetFunctionArity(function.get()), 2);

        // Freeing
        JS_GC(cx, GCReason::API);
        assert_eq!(FREED.get(), 0);
        run!(cx, global, "(Object.defineProperty(globalThis, 'list', { value: 1 }), 0)");
        list.set(ptr::null_mut());
        JS_GC(cx, GCReason::API);
        assert_eq!(FREED.get(), 1);
    }
}

unsafe extern "C" fn destroy(principals: *mut JSPrincipals) {
    log(format!("destroy:{}", mozjs::glue::GetRustJSPrincipalsPrivate(principals) as usize));
    mozjs::glue::DestroyRustJSPrincipals(principals);
}

static CALLBACKS: JSPrincipalsCallbacks = JSPrincipalsCallbacks { write: None, isSystemPrincipal: None, isAddonPrincipal: None };

fn windows(context: &mut JSContext) {
    let options = RealmOptions::default();
    unsafe {
        JS_InitDestroyPrincipalsCallback(context, Some(destroy));
        wrappers2::SetWindowProxyClass(context, GetWindowProxyClass());
        let handler = CreateWrapperProxyHandler(&ProxyTraps::default());
        rooted!(&in(context) let mut proxy = ptr::null_mut::<JSObject>());
        rooted!(&in(context) let mut first = ptr::null_mut::<JSObject>());
        for number in 1..3 {
            let principals = CreateRustJSPrincipals(&CALLBACKS, number as *mut c_void);
            rooted!(&in(context) let window =
                JS_NewGlobalObject(context, &WINDOW, principals, OnNewGlobalHookOption::DontFireOnNewGlobalHook, &*options));
            JS_SetReservedSlot(window.get(), 0, &PrivateValue(ptr::null()));
            let mut realm = AutoRealm::new_from_handle(context, window.handle());
            let cx: &mut JSContext = &mut realm;
            JS_FireOnNewGlobalObject(cx, window.handle());
            let global = window.handle();
            assert_eq!(GetRealmPrincipals(mozjs::rust::get_object_realm(window.get())), principals);
            rooted!(&in(cx) let mut new = NewWindowProxy(cx, window.handle(), handler));
            assert!(IsWindowProxy(new.get()) && IsWrapper(new.get()));
            if number == 1 {
                first.set(window.get());
                proxy.set(new.get());
            } else {
                new.set(JS_TransplantObject(cx, proxy.handle(), new.handle()));
                assert_eq!(new.get(), proxy.get());
            }
            SetWindowProxy(cx, window.handle(), proxy.handle());
            assert_eq!(UncheckedUnwrapObject(proxy.get(), false), window.get());
            assert_eq!(UncheckedUnwrapObject(proxy.get(), true), proxy.get());
            assert_eq!(mozjs::rust::get_object_realm(proxy.get()), mozjs::rust::get_object_realm(window.get()));
            rooted!(&in(cx) let mut wrapped = window.get());
            assert!(wrappers2::JS_WrapObject(cx, wrapped.handle_mut()));
            assert_eq!(wrapped.get(), proxy.get());

            // Elements by name, behind the window's prototype
            let traps = ProxyTraps { getOwnPropertyDescriptor: Some(named_own), finalize: None, ..list_traps() };
            rooted!(&in(cx) let undefined = UndefinedValue());
            rooted!(&in(cx) let named = NewProxyObject(
                cx, CreateProxyHandler(&traps, ptr::null()), undefined.handle(), ptr::null_mut(), ptr::null(), false,
            ));
            assert!(JS_SetPrototype(cx, window.handle(), named.handle()));
            assert!(JS_DefineProperty3(cx, window.handle(), c"window".as_ptr(), proxy.handle(), 0));
            assert!(JS_DefineProperty5(cx, window.handle(), c"number".as_ptr(), number, 0));
            assert_eq!(logged(), "");

            macro_rules! check {
                ($($text:expr => $expected:expr),* $(,)?) => { $(assert_eq!(run!(cx, global, $text), $expected, "{}", $text);)* };
            }
            check!(
                "[this === window, globalThis === window, window.window === window, (function () { return this })() === window]" => "true,true,true,true",
                "[number, window.number, typeof nothing, window.nothing, button, window.button, 'button' in window]" => format!("{number},{number},undefined,,7,7,true"),
                "nothing" => "ReferenceError: nothing is not defined",
            );
            run!(cx, global, "((0, eval)('var a = 1; function f() { return this } let b = 2; function button() { return 1 }'), 0)");
            check!(
                "[a, window.a, window.b, f() === window, window.f() === window, typeof button]" => "1,1,,true,true,function",
                "(window.a = 5, window.c = 6, [a, c, delete window.c, typeof c, Object.keys(window)])" => "5,6,true,undefined,a,f,button",
                "(() => { let n = 0; for (let i = 0; i < 20000; i++) { window.a = i; n += a === i && window.a === i } return n })()" => "20000",
            );

            // Classes
            check!(
                "['Node' in window, Object.getOwnPropertyNames === undefined]" => "true,false",
                "[typeof Node, Node === window.Node]" => "object,true",
            );
            assert_eq!(logged(), "make:Node");
            check!(
                "JSON.stringify(Object.getOwnPropertyDescriptor(window, 'Event'))" => r#"{"value":{},"writable":true,"enumerable":false,"configurable":true}"#,
            );
            assert_eq!(logged(), "make:Event");
            rooted!(&in(cx) let own = JS_NewObject(cx, ptr::null()));
            assert!(JS_DefineProperty3(cx, window.handle(), c"Unused".as_ptr(), own.handle(), 0));
            check!("Object.getOwnPropertyNames(window).filter(n => /^[NEU][a-z]+$/.test(n)).sort()" => "Error,Event,Node,Number,Unused");
            assert_eq!(logged(), "");

            if number == 2 {
                // What the first window's functions see now
                rooted!(&in(cx) let first = first.get());
                let mut realm = AutoRealm::new_from_handle(cx, first.handle());
                let global = first.handle();
                assert_eq!(run!(&mut realm, global, "[number, this.number, window.number, a]"), "1,2,2,19999");
            }
        }
        let principals = CreateRustJSPrincipals(&CALLBACKS, 3 as *mut c_void);
        SetRealmPrincipals(mozjs::rust::get_object_realm(first.get()), principals);
        assert_eq!(logged(), "destroy:1");
        first.set(ptr::null_mut());
        JS_GC(context, GCReason::API);
        assert_eq!(logged(), "destroy:3");
        proxy.set(ptr::null_mut());
        JS_GC(context, GCReason::API);
        assert_eq!(logged(), "destroy:2");
    }
}
