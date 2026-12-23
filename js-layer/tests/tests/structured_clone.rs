//! Structured clone, with the calls that Servo makes. Not a test of the original crate.

use std::ffi::{c_char, c_void};
use std::ptr;

use mozjs::context::{JSContext, RawJSContext};
use mozjs::glue::{JS_GetReservedSlot, CopyJSStructuredCloneData, GetLengthOfJSStructuredCloneData, WriteBytesToJSStructuredCloneData};
use mozjs::jsapi::{
    CallArgs, CloneDataPolicy, Handle, JSClass, JSObject, JSStructuredCloneCallbacks, JSStructuredCloneReader,
    JSStructuredCloneWriter, JS_ReadUint32Pair, JS_SetReservedSlot, JS_WriteUint32PairUnchecked, MutableHandle, OnNewGlobalHookOption,
    StructuredCloneScope, TransferableOwnership, Value, JSCLASS_RESERVED_SLOTS_SHIFT, JS_STRUCTURED_CLONE_VERSION,
};
use mozjs::jsval::{Int32Value, UndefinedValue};
use mozjs::realm::AutoRealm;
use mozjs::rooted;
use mozjs::rust::wrappers2::{
    JS_ClearPendingException, JS_DefineFunction, JS_NewGlobalObject, JS_NewObject,
    JS_ReadStructuredClone, JS_WriteStructuredClone,
};
use mozjs::rust::{
    evaluate_script, get_object_class, CompileOptionsWrapper, HandleValue, JSAutoStructuredCloneBufferWrapper,
    JSEngine, RealmOptions, Runtime, SIMPLE_GLOBAL_CLASS,
};

const POINT_TAG: u32 = 0xFFFF8001;
const PORT_TAG: u32 = 0xFFFF8002;

const fn class(name: &'static std::ffi::CStr) -> JSClass {
    JSClass {
        name: name.as_ptr(),
        flags: 1 << JSCLASS_RESERVED_SLOTS_SHIFT,
        cOps: ptr::null(),
        spec: ptr::null(),
        ext: ptr::null(),
        oOps: ptr::null(),
    }
}

static POINT: JSClass = class(c"Point");
static PORT: JSClass = class(c"Port");

unsafe fn number(object: *mut JSObject) -> i32 {
    let mut slot = UndefinedValue();
    JS_GetReservedSlot(object, 0, &mut slot);
    slot.to_int32()
}

unsafe fn new(cx: &mut JSContext, class: &'static JSClass, number: i32) -> *mut JSObject {
    let object = JS_NewObject(cx, class);
    JS_SetReservedSlot(object, 0, &Int32Value(number));
    object
}

unsafe fn context(cx: *mut RawJSContext) -> JSContext {
    JSContext::from_ptr(ptr::NonNull::new(cx).unwrap())
}

unsafe extern "C" fn write(
    _: *mut RawJSContext,
    writer: *mut JSStructuredCloneWriter,
    object: Handle<*mut JSObject>,
    _: *mut bool,
    _: *mut c_void,
) -> bool {
    ptr::eq(get_object_class(*object), &POINT)
        && JS_WriteUint32PairUnchecked(writer, POINT_TAG, 0)
        && JS_WriteUint32PairUnchecked(writer, 1, number(*object) as u32)
}

unsafe extern "C" fn read(
    cx: *mut RawJSContext,
    reader: *mut JSStructuredCloneReader,
    _: *const CloneDataPolicy,
    tag: u32,
    _: u32,
    _: *mut c_void,
) -> *mut JSObject {
    assert_eq!(tag, POINT_TAG);
    let (mut a, mut b) = (0, 0);
    assert!(JS_ReadUint32Pair(reader, &mut a, &mut b));
    assert_eq!(a, 1);
    new(&mut context(cx), &POINT, b as i32)
}

unsafe extern "C" fn can_transfer(_: *mut RawJSContext, object: Handle<*mut JSObject>, _: *mut bool, _: *mut c_void) -> bool {
    ptr::eq(get_object_class(*object), &PORT)
}

unsafe extern "C" fn write_transfer(
    _: *mut RawJSContext,
    object: Handle<*mut JSObject>,
    _: *mut c_void,
    tag: *mut u32,
    ownership: *mut TransferableOwnership,
    _: *mut *mut c_void,
    extra: *mut u64,
) -> bool {
    *tag = PORT_TAG;
    *ownership = TransferableOwnership::SCTAG_TMO_CUSTOM;
    *extra = number(*object) as u64;
    true
}

unsafe extern "C" fn read_transfer(
    cx: *mut RawJSContext,
    _: *mut JSStructuredCloneReader,
    _: *const CloneDataPolicy,
    tag: u32,
    _: *mut c_void,
    extra: u64,
    _: *mut c_void,
    object: MutableHandle<*mut JSObject>,
) -> bool {
    assert_eq!(tag, PORT_TAG);
    *object.ptr = new(&mut context(cx), &PORT, extra as i32);
    true
}

unsafe extern "C" fn report(_: *mut RawJSContext, code: u32, closure: *mut c_void, _: *const c_char) {
    *(closure as *mut Option<u32>) = Some(code);
}

static CALLBACKS: JSStructuredCloneCallbacks = JSStructuredCloneCallbacks {
    read: Some(read),
    write: Some(write),
    reportError: Some(report),
    readTransfer: Some(read_transfer),
    writeTransfer: Some(write_transfer),
    freeTransfer: None,
    canTransfer: Some(can_transfer),
    sabCloned: None,
};

/// `clone(value, transfer)`: the clone, or the code of the error, or "thrown".
unsafe extern "C" fn clone(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let cx = &mut context(cx);
    let policy = CloneDataPolicy { allowIntraClusterClonableSharedObjects_: false, allowSharedMemoryObjects_: false };
    let scope = StructuredCloneScope::DifferentProcess;
    let mut error: Option<u32> = None;
    let closure = &raw mut error as *mut c_void;

    let buffer = JSAutoStructuredCloneBufferWrapper::new(scope, &CALLBACKS);
    let data = &raw mut (*buffer.as_raw_ptr()).data_;
    let (value, transfer) = (HandleValue::from_raw(args.get(0)), HandleValue::from_raw(args.get(1)));
    if !JS_WriteStructuredClone(cx, value, data, scope, &policy, &CALLBACKS, closure, transfer) {
        JS_ClearPendingException(cx);
        args.rval().set(Int32Value(error.map_or(-1, |code| code as i32)));
        return true;
    }
    let mut bytes = vec![0; GetLengthOfJSStructuredCloneData(data)];
    CopyJSStructuredCloneData(data, bytes.as_mut_ptr());

    let buffer = JSAutoStructuredCloneBufferWrapper::new(scope, &CALLBACKS);
    let data = &raw mut (*buffer.as_raw_ptr()).data_;
    WriteBytesToJSStructuredCloneData(bytes.as_ptr(), bytes.len(), data);
    rooted!(&in(cx) let mut result = UndefinedValue());
    let version = JS_STRUCTURED_CLONE_VERSION;
    assert!(JS_ReadStructuredClone(cx, data, version, scope, result.handle_mut(), &policy, &CALLBACKS, closure));
    args.rval().set(result.get());
    true
}

unsafe extern "C" fn point(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let object = new(&mut context(cx), &POINT, args.get(0).to_int32());
    args.rval().set(mozjs::jsval::ObjectValue(object));
    true
}

unsafe extern "C" fn port(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let object = new(&mut context(cx), &PORT, args.get(0).to_int32());
    args.rval().set(mozjs::jsval::ObjectValue(object));
    true
}

/// `slot(object)`: the class of one of our objects and its number.
unsafe extern "C" fn slot(_: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let object = args.get(0).to_object();
    let base = if ptr::eq(get_object_class(object), &POINT) { 1000 } else { 2000 };
    args.rval().set(Int32Value(base + number(object)));
    true
}

const SCRIPT: &str = r#"
    let checks = 0;
    function same(a, b, what) {
        checks++;
        if (!Object.is(a, b)) throw new Error(`${what}: ${String(a)} is not ${String(b)}`);
    }
    // Primitive values
    for (const value of [undefined, null, true, false, 0, -0, 1.5, -7, 2 ** 40, NaN, Infinity, "", "text",
        "größer 😀", "\ud800", 12345678901234567890123n, -1n, 0n]) {
        same(clone(value), value, "primitive");
    }
    // Objects, arrays, and references that come again
    const shared = { a: 1 };
    const value = { shared, again: shared, list: [1, , "x", [2]], "key with ü": null, 5: "five" };
    value.self = value;
    value.list.extra = shared;
    const copy = clone(value);
    same(copy !== value, true, "a new object");
    same(copy.shared === copy.again, true, "one object twice");
    same(copy.self === copy, true, "a cycle");
    same(copy.list.length, 4, "length");
    same(1 in copy.list, false, "hole");
    same(copy.list.extra === copy.shared, true, "a named property of an array");
    same(copy.list[3][0], 2, "nested");
    same(copy["key with ü"], null, "wide key");
    same(Object.keys(copy).join(), Object.keys(value).join(), "keys");
    same(clone(Array(3)).length, 3, "only holes");
    same(clone([1, 2, 3].concat(Array(2))).length, 5, "holes at the end");
    // Getters are read; what they remove is not there any more.
    const lazy = { get a() { delete this.b; return 1; }, b: 2, c: 3 };
    same(JSON.stringify(clone(lazy)), '{"a":1,"c":3}', "getter");
    // Built-in objects
    same(clone(new Date(12345)).getTime(), 12345, "date");
    same(clone(new Date(NaN)).getTime(), NaN, "invalid date");
    same(String(clone(/a\/b+/gi)), "/a\\/b+/gi", "regexp");
    same(typeof clone(new String("s")), "object", "boxed");
    same(clone(new String("s")).valueOf(), "s", "boxed string");
    same(clone(new Boolean(false)).valueOf(), false, "boxed boolean");
    same(clone(Object(3n)).valueOf(), 3n, "boxed bigint");
    const map = new Map([["a", shared], [shared, 2]]);
    map.set("map", map);
    const map2 = clone(map);
    same(map2.size, 3, "map");
    same(map2.get(map2.get("a")), 2, "object as key");
    same(map2.get("map") === map2, true, "map in itself");
    same([...clone(new Set([3, 1, "x"]))].join(), "3,1,x", "set");
    const error = clone(new RangeError("too far"));
    same(error instanceof RangeError, true, "error");
    same(error.message, "too far", "message");
    same(Object.hasOwn(clone(new Error()), "message"), false, "no message");
    const thrown = (function thrower() { return new TypeError("deep"); })();
    same(clone(thrown).stack, thrown.stack, "stack");
    same(thrown.stack.includes("thrower"), true, "stack with functions");
    same(clone(clone(thrown)).stack, thrown.stack, "stack of a clone");
    thrown.stack = "changed";
    same(clone(thrown).stack, "changed", "changed stack");
    thrown.stack = { toString() { throw 1; } };
    same(clone(thrown).stack, undefined, "stack that is no string");
    const reason = [1];
    const caused = clone(new RangeError("because", { cause: { reason, again: reason } }));
    same(caused.cause.reason[0], 1, "cause");
    same(caused.cause.again, caused.cause.reason, "objects in a cause");
    same(Object.getOwnPropertyDescriptor(caused, "cause").enumerable, false, "cause is hidden");
    same("cause" in clone(new Error("alone")), false, "no cause");
    const itself = new Error("itself");
    itself.cause = itself;
    const circle = clone(itself);
    same(circle.cause, circle, "an error that caused itself");
    const growing = new ArrayBuffer(8, { maxByteLength: 64 });
    const views = clone({ words: new Uint16Array(growing, 2), fixed: new Uint8Array(growing, 0, 8), data: new DataView(growing) });
    same(views.words.length, 3, "length of a view that follows its buffer");
    views.data.buffer.resize(16);
    same([views.words.length, views.fixed.length, views.data.byteLength].join(), "7,8,16", "views after their buffer grew");
    const taken = clone(growing, [growing]);
    same([growing.byteLength, taken.byteLength, taken.maxByteLength].join(), "0,8,64", "a resizable buffer moves");
    // Binary data
    const bytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const parts = clone({ whole: bytes.buffer, part: new Uint16Array(bytes.buffer, 2, 2), view: new DataView(bytes.buffer, 1, 3) });
    same(parts.part.buffer === parts.whole, true, "one buffer");
    same(parts.part.length, 2, "part");
    same(parts.part[0], 3 | 4 << 8, "element");
    same(parts.view.getUint8(0), 2, "data view");
    same(parts.view.byteLength, 3, "data view length");
    same(clone(new ArrayBuffer(4, { maxByteLength: 16 })).maxByteLength, 16, "resizable");
    // Transfer
    const moved = new Uint8Array([9, 8, 7]);
    const received = clone({ moved, port: null, list: [moved.buffer] }, [moved.buffer]);
    same(received.moved[1], 8, "transferred");
    same(received.list[0] === received.moved.buffer, true, "transferred once");
    same(moved.length, 0, "detached");
    same(clone(moved), 5, "a detached array cannot be cloned");
    const p = port(7);
    const withPort = clone({ p, q: p }, [p]);
    same(slot(withPort.p), 2007, "port");
    same(withPort.p === withPort.q, true, "one port");
    same(clone(p), 3, "a port has to be transferred");
    same(clone(1, [p, p]), 2, "twice");
    same(clone(1, [{}]), 1, "not transferable");
    same(clone(1, [5]), 1, "not an object");
    // Servo's objects
    const p5 = point(5);
    const points = clone([p5, p5, point(6)]);
    same(slot(points[0]), 1005, "point");
    same(points[0] === points[1], true, "one point");
    same(slot(points[2]), 1006, "another point");
    // Errors
    same(clone(() => 1), 3, "function");
    same(clone(Symbol()), 3, "symbol");
    same(clone(new Proxy({}, {})), 3, "proxy");
    same(clone(new WeakMap()), 3, "weak map");
    const uncloneable = {
        generator: (function* () {})(), asyncGenerator: (async function* () {})(), arguments: (function () { return arguments; })(),
        array: [1].values(), string: ""[Symbol.iterator](), map: new Map().values(), set: new Set().values(),
        matches: "a".matchAll(/a/g), helper: [1].values().map(x => x), format: new Intl.NumberFormat("en"),
    };
    for (const name in uncloneable) same(clone(uncloneable[name]), 3, name);
    same(clone(Object.defineProperty({ a: 1 }, "__proto", { value: 1 })).a, 1, "a plain object with a similar name");
    same(clone({ get x() { throw 1; } }), -1, "a getter that throws");
    let deep = [];
    for (let i = 0; i < 100; i++) deep = [deep];
    same(clone(deep).length, 1, "deep");
    checks
"#;

#[test]
fn structured_clone() {
    let engine = JSEngine::init().unwrap();
    let mut runtime = Runtime::new(engine.handle());
    let context = runtime.cx();
    let hook = OnNewGlobalHookOption::FireOnNewGlobalHook;
    unsafe {
        rooted!(&in(context) let global =
            JS_NewGlobalObject(context, &SIMPLE_GLOBAL_CLASS, ptr::null_mut(), hook, &*RealmOptions::default()));
        let mut realm = AutoRealm::new_from_handle(context, global.handle());
        let context: &mut JSContext = &mut realm;
        for (name, native) in [
            (c"clone", clone as unsafe extern "C" fn(*mut RawJSContext, u32, *mut Value) -> bool),
            (c"point", point),
            (c"port", port),
            (c"slot", slot),
        ] {
            assert!(!JS_DefineFunction(context, global.handle(), name.as_ptr(), Some(native), 1, 0).is_null());
        }
        rooted!(&in(context) let mut result = UndefinedValue());
        let options = CompileOptionsWrapper::new(&context, c"test".to_owned(), 1);
        if evaluate_script(context, global.handle(), SCRIPT, result.handle_mut(), options).is_err() {
            rooted!(&in(context) let mut thrown = UndefinedValue());
            mozjs::rust::wrappers2::JS_GetPendingException(context, thrown.handle_mut());
            let text = mozjs::rust::ToString(context, thrown.handle());
            panic!("{}", mozjs::conversions::jsstr_to_string(context, ptr::NonNull::new(text).unwrap()));
        }
        assert_eq!(result.get().to_int32(), 93);
    }
}
