//! What Servo and scripts can reach stays, and the rest is freed. Not a test of the original
//! crate: the engine frees memory in its own way.

use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use mozjs::jsapi::{
    GCContext, GCReason, JS_SetReservedSlot, JSClass, JSClassOps, JSObject, JSTracer, OnNewGlobalHookOption, JSCLASS_FOREGROUND_FINALIZE,
    JSCLASS_RESERVED_SLOTS_SHIFT, JSPROP_ENUMERATE,
};
use mozjs::jsval::{ObjectValue, UndefinedValue};
use mozjs::realm::AutoRealm;
use mozjs::rooted;
use mozjs::rust::wrappers2::{
    EncodeStringToUTF8, JS_DefineProperty3, JS_GetProperty, JS_NewGlobalObject, JS_NewObject, JS_NewStringCopyN,
    JS_GC,
};
use mozjs::rust::{evaluate_script, CompileOptionsWrapper, JSEngine, RealmOptions, Runtime, SIMPLE_GLOBAL_CLASS};

static FREED: AtomicUsize = AtomicUsize::new(0);
static TRACED: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn finalize(_: *mut GCContext, _: *mut JSObject) {
    FREED.fetch_add(1, Ordering::Relaxed);
}

unsafe extern "C" fn trace(_: *mut JSTracer, _: *mut JSObject) {
    TRACED.fetch_add(1, Ordering::Relaxed);
}

static CLASS_OPS: JSClassOps = JSClassOps {
    addProperty: None,
    delProperty: None,
    enumerate: None,
    newEnumerate: None,
    resolve: None,
    mayResolve: None,
    finalize: Some(finalize),
    call: None,
    construct: None,
    trace: Some(trace),
};

static CLASS: JSClass = JSClass {
    name: c"Node".as_ptr(),
    flags: JSCLASS_FOREGROUND_FINALIZE | (1 << JSCLASS_RESERVED_SLOTS_SHIFT),
    cOps: &CLASS_OPS,
    spec: ptr::null(),
    ext: ptr::null(),
    oOps: ptr::null(),
};

#[test]
fn collection() {
    let engine = JSEngine::init().unwrap();
    let mut runtime = Runtime::new(engine.handle());
    let context = runtime.cx();
    let options = RealmOptions::default();
    let freed = || FREED.swap(0, Ordering::Relaxed);

    unsafe {
        rooted!(&in(context) let global = JS_NewGlobalObject(
            context, &SIMPLE_GLOBAL_CLASS, ptr::null_mut(), OnNewGlobalHookOption::FireOnNewGlobalHook, &*options,
        ));
        let mut realm = AutoRealm::new_from_handle(context, global.handle());
        let cx = &mut realm;
        macro_rules! run {
            ($text:expr) => {{
                rooted!(&in(cx) let mut rval = UndefinedValue());
                let options = CompileOptionsWrapper::new(cx, c"test.js".to_owned(), 1);
                assert!(evaluate_script(cx, global.handle(), $text, rval.handle_mut(), options).is_ok());
            }};
        }

        // Nobody has these.
        for _ in 0..10 {
            assert!(!JS_NewObject(cx, &CLASS).is_null());
        }
        JS_GC(cx, GCReason::API);
        assert_eq!(freed(), 10);

        // One is a variable here, and a second one is in its slot.
        rooted!(&in(cx) let mut outer = JS_NewObject(cx, &CLASS));
        rooted!(&in(cx) let mut inner = JS_NewObject(cx, &CLASS));
        JS_SetReservedSlot(outer.get(), 0, &ObjectValue(inner.get()));
        inner.set(ptr::null_mut());
        TRACED.store(0, Ordering::Relaxed);
        JS_GC(cx, GCReason::API);
        assert_eq!(freed(), 0);
        assert_eq!(TRACED.load(Ordering::Relaxed), 2);

        // A weak map has them as keys, and each entry's value refers back to its key.
        for _ in 0..3 {
            rooted!(&in(cx) let key = JS_NewObject(cx, &CLASS));
            assert!(JS_DefineProperty3(cx, global.handle(), c"key".as_ptr(), key.handle(), JSPROP_ENUMERATE as u32));
            run!("globalThis.map ??= new WeakMap(); map.set(key, { key }); globalThis.kept ??= key; delete globalThis.key");
        }
        JS_GC(cx, GCReason::API);
        assert_eq!(freed(), 2);
        run!("if (map.get(kept).key !== kept) throw 0; kept = null");
        JS_GC(cx, GCReason::API);
        assert_eq!(freed(), 1);

        // A script has them, and they refer to each other.
        assert!(JS_DefineProperty3(cx, global.handle(), c"node".as_ptr(), outer.handle(), 0));
        run!("globalThis.kept = { node, back: null }; node.kept = kept; kept.back = node;");
        outer.set(ptr::null_mut());
        JS_GC(cx, GCReason::API);
        assert_eq!(freed(), 0);
        run!("node = undefined");
        JS_GC(cx, GCReason::API);
        assert_eq!(freed(), 0);

        // Nobody has the cycle, which goes through both the script's objects and the slots.
        run!("kept = undefined");
        JS_GC(cx, GCReason::API);
        assert_eq!(freed(), 2);

        // Strings: one of these many is still in use.
        rooted!(&in(cx) let name = JS_NewStringCopyN(cx, c"kept text".as_ptr(), 9));
        for _ in 0..200_000 {
            JS_NewStringCopyN(cx, c"other text".as_ptr(), 10);
        }
        JS_GC(cx, GCReason::API);
        unsafe extern "C" fn check(text: *const std::ffi::c_char) {
            assert_eq!(std::ffi::CStr::from_ptr(text), c"kept text");
        }
        EncodeStringToUTF8(cx, name.handle(), check);

        // The global's own properties are still there.
        rooted!(&in(cx) let mut value = UndefinedValue());
        assert!(JS_GetProperty(cx, global.handle(), c"Array".as_ptr(), value.handle_mut()));
        assert!(value.is_object());
    }
    // An object that is still there goes with the context.
    drop(runtime);
}
