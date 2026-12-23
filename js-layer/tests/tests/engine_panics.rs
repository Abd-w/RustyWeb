//! A panic in the engine reaches the caller, through scripts and Servo's functions, instead of ending the program.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::{self, NonNull};

use mozjs::context::{JSContext, RawJSContext};
use mozjs::glue::JS_GetPositiveInfinityValue;
use mozjs::jsapi::{OnNewGlobalHookOption, Value};
use mozjs::jsval::UndefinedValue;
use mozjs::panic::{maybe_resume_unwind, wrap_panic};
use mozjs::realm::AutoRealm;
use mozjs::rooted;
use mozjs::rust::wrappers2::{JS_DefineFunction, JS_NewGlobalObject};
use mozjs::rust::{evaluate_script, CompileOptionsWrapper};
use mozjs::rust::{JSEngine, RealmOptions, Runtime, SIMPLE_GLOBAL_CLASS};

const EXPECTED: &str = "JS_GetPositiveInfinityValue";

/// No program needs this function, so the engine does not have it.
unsafe fn ask_for_a_missing_function(cx: *mut RawJSContext) {
    let mut value = UndefinedValue();
    JS_GetPositiveInfinityValue(cx, &mut value);
}

fn message(panic: Box<dyn std::any::Any + Send>) -> String {
    *panic.downcast::<String>().expect("a panic with a text")
}

#[test]
fn a_panic_reaches_the_caller() {
    let engine = JSEngine::init().unwrap();
    let mut runtime = Runtime::new(engine.handle());
    let context = runtime.cx();
    let options = RealmOptions::default();

    unsafe {
        let raw = context.raw_cx();
        let direct = catch_unwind(|| ask_for_a_missing_function(raw)).unwrap_err();
        assert!(message(direct).contains(EXPECTED));

        rooted!(&in(context) let global = JS_NewGlobalObject(
            context,
            &SIMPLE_GLOBAL_CLASS,
            ptr::null_mut(),
            OnNewGlobalHookOption::FireOnNewGlobalHook,
            &*options,
        ));
        let mut realm = AutoRealm::new_from_handle(context, global.handle());
        let global = global.handle();
        assert!(!JS_DefineFunction(&mut realm, global.into(), c"test".as_ptr(), Some(test), 0, 0).is_null());

        let through_script = catch_unwind(AssertUnwindSafe(|| {
            rooted!(&in(&mut realm) let mut result = UndefinedValue());
            let options = CompileOptionsWrapper::new(&mut realm, c"test.js".to_owned(), 0);
            // A script can neither catch it nor go on after it.
            let script = "globalThis.after = 'before'; try { [1].map(() => test()) } catch { after = 'caught' } after = 'on'";
            let ended = evaluate_script(&mut realm, global, script, result.handle_mut(), options);
            assert!(ended.is_err());
            maybe_resume_unwind();
        }));
        assert!(message(through_script.unwrap_err()).contains(EXPECTED));

        rooted!(&in(&mut realm) let mut result = UndefinedValue());
        let options = CompileOptionsWrapper::new(&mut realm, c"test.js".to_owned(), 0);
        evaluate_script(&mut realm, global, "after === 'before'", result.handle_mut(), options).unwrap();
        assert!(result.is_boolean() && result.to_boolean());
    }
}

unsafe extern "C" fn test(cx: *mut RawJSContext, _argc: u32, _vp: *mut Value) -> bool {
    let cx = JSContext::from_ptr(NonNull::new(cx).unwrap());
    let mut is_done = false;
    wrap_panic(&mut || {
        ask_for_a_missing_function(cx.raw_cx_no_gc());
        is_done = true;
    });
    is_done
}
