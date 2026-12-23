//! Scripts: who runs, what went wrong, stopping them, and rules for code made from text. Not a
//! test of the original crate.

use std::cell::RefCell;
use std::ptr::{self, NonNull};
use std::time::Duration;

use mozjs::context::{JSContext, RawJSContext};
use mozjs::conversions::jsstr_to_string;
use mozjs::glue::{DescribeScriptedCaller, JS_GetScriptedCallerPrivate};
use mozjs::jsapi::{
    CallArgs, CompilationType, Handle, HandleValueArray, JSClass, JSObject, JSSecurityCallbacks, JSString, MutableHandle,
    HideScriptedCaller, OnNewGlobalHookOption, RuntimeCode, SetScriptPrivate, StackGCVector, SupportUnscopables,
    UnhideScriptedCaller, Value,
};
use mozjs::jsapi::js::{DOMCallbacks, TempAllocPolicy};
use mozjs::jsval::{Int32Value, ObjectValue, StringValue, UndefinedValue};
use mozjs::realm::AutoRealm;
use mozjs::rooted;
use mozjs::rust::wrappers2::{
    Compile1, CompileFunction, JS_AddInterruptCallback, JS_CallFunctionValue, JS_DefineFunction, JS_ExecuteScript,
    JS_GetPendingException, JS_NewGlobalObject, JS_NewObject, JS_NewStringCopyN, JS_SetPendingException,
    JS_SetSecurityCallbacks, SetDOMCallbacks,
};
use mozjs::rust::{
    error_info_from_exception_stack, evaluate_script, transform_str_to_source_text, transform_u16_to_source_text,
    CompileOptionsWrapper, EnvironmentChain, HandleObject, HandleValue, JSEngine, RealmOptions, Runtime,
    SIMPLE_GLOBAL_CLASS,
};

thread_local! {
    static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn log(text: impl Into<String>) {
    LOG.with(|log| log.borrow_mut().push(text.into()));
}

fn logged() -> String {
    LOG.with(|log| std::mem::take(&mut *log.borrow_mut()).join(" "))
}

unsafe fn text_of(cx: &mut JSContext, value: HandleValue) -> String {
    let text = mozjs::rust::ToString(cx, value);
    jsstr_to_string(cx, NonNull::new(text).unwrap())
}

unsafe extern "C" fn log_native(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let cx = &mut JSContext::from_ptr(NonNull::new(cx).unwrap());
    log(text_of(cx, HandleValue::from_raw(args.get(0))));
    args.rval().set(UndefinedValue());
    true
}

unsafe extern "C" fn append(text: *const std::ffi::c_char, length: usize, target: *mut std::ffi::c_void) {
    let bytes = std::slice::from_raw_parts(text as *const u8, length);
    (*(target as *mut String)).push_str(std::str::from_utf8(bytes).unwrap());
}

unsafe fn caller(cx: *mut RawJSContext) -> String {
    let (mut file, mut line, mut column) = (String::new(), 0, 0);
    if !DescribeScriptedCaller(cx, Some(append), &raw mut file as *mut _, &mut line, &mut column) {
        return "nobody".into();
    }
    let mut private = UndefinedValue();
    JS_GetScriptedCallerPrivate(cx, MutableHandle::from_marked_location(&mut private));
    let private = if private.is_int32() { private.to_int32().to_string() } else { "none".into() };
    format!("{file}:{line}:{column}/{private}")
}

/// `who(f)`: the caller, the caller while it is hidden, and `f` called while it is hidden.
unsafe extern "C" fn who(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    log(caller(cx));
    HideScriptedCaller(cx);
    log(caller(cx));
    let done = args.get(0).is_undefined() || {
        let cx = &mut JSContext::from_ptr(NonNull::new(cx).unwrap());
        rooted!(&in(cx) let mut result = UndefinedValue());
        let args = HandleValueArray::empty();
        JS_CallFunctionValue(cx, HandleObject::null(), HandleValue::from_raw(CallArgs::from_vp(vp, argc).get(0)), &args, result.handle_mut())
    };
    UnhideScriptedCaller(cx);
    args.rval().set(UndefinedValue());
    done
}

/// Stands for Servo's `DOMException`.
static REFUSAL: JSClass = JSClass {
    name: c"Refusal".as_ptr(),
    flags: 0,
    cOps: ptr::null(),
    spec: ptr::null(),
    ext: ptr::null(),
    oOps: ptr::null(),
};

unsafe extern "C" fn is_refusal(class: *const JSClass) -> bool {
    ptr::eq(class, &REFUSAL)
}

static CALLBACKS: DOMCallbacks =
    DOMCallbacks { instanceClassMatchesProto: None, instanceClassIsError: Some(is_refusal), extractExceptionInfo: None };

/// Throws its argument or 4, and with two arguments a `Refusal`.
unsafe extern "C" fn refuse(cx: *mut RawJSContext, argc: u32, vp: *mut Value) -> bool {
    let args = CallArgs::from_vp(vp, argc);
    let cx = &mut JSContext::from_ptr(NonNull::new(cx).unwrap());
    rooted!(&in(cx) let thrown = match argc {
        0 => Int32Value(4),
        1 => args.get(0).get(),
        _ => ObjectValue(JS_NewObject(cx, &REFUSAL)),
    });
    JS_SetPendingException(cx, thrown.handle(), mozjs::jsapi::ExceptionStackBehavior::Capture);
    false
}

unsafe fn run(cx: &mut JSContext, global: HandleObject, script: &str) -> Result<(), ()> {
    rooted!(&in(cx) let mut result = UndefinedValue());
    let options = CompileOptionsWrapper::new(cx, c"page".to_owned(), 10);
    evaluate_script(cx, global, script, result.handle_mut(), options)
}

/// What an uncaught exception is reported as.
unsafe fn failure(cx: &mut JSContext, global: HandleObject, script: &str) -> String {
    assert!(run(cx, global, script).is_err());
    rooted!(&in(cx) let mut error = UndefinedValue());
    let info = error_info_from_exception_stack(cx, error.handle_mut()).unwrap();
    format!("{}|{}:{}:{}", info.message, info.filename, info.line, info.col)
}

unsafe extern "C" fn stop(_: *mut RawJSContext) -> bool {
    log("stop");
    false
}

unsafe extern "C" fn code_for_eval(cx: *mut RawJSContext, code: Handle<*mut JSObject>, out: MutableHandle<*mut JSString>) -> bool {
    // An object with a `trusted` property stands for its text.
    let cx = &mut JSContext::from_ptr(NonNull::new(cx).unwrap());
    rooted!(&in(cx) let mut text = UndefinedValue());
    let code = mozjs::rust::Handle::from_raw(code);
    assert!(mozjs::rust::wrappers2::JS_GetProperty(cx, code, c"trusted".as_ptr(), text.handle_mut()));
    if text.is_string() {
        out.set(text.to_string());
    }
    true
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn allows(
    cx: *mut RawJSContext,
    _: RuntimeCode,
    code: Handle<*mut JSString>,
    kind: CompilationType,
    params: Handle<StackGCVector<*mut JSString, TempAllocPolicy>>,
    body: Handle<*mut JSString>,
    args: Handle<StackGCVector<Value, TempAllocPolicy>>,
    body_arg: Handle<Value>,
    allowed: *mut bool,
) -> bool {
    let cx = &mut JSContext::from_ptr(NonNull::new(cx).unwrap());
    let text = |string: *mut JSString| jsstr_to_string(cx, NonNull::new(string).unwrap());
    let params = mozjs::rust::Handle::from_raw(params);
    let names: Vec<String> = (0..params.len()).map(|at| text(params.at(at).unwrap().get())).collect();
    assert_eq!(mozjs::rust::Handle::from_raw(args).len(), params.len());
    let kind = match kind {
        CompilationType::DirectEval => "direct",
        CompilationType::IndirectEval => "indirect",
        _ => "function",
    };
    let body = text(body.get());
    log(format!("{kind}({}){{{body}}}{}", names.join(","), if body_arg.is_object() { "!" } else { "" }));
    *allowed = !text(code.get()).contains("bad");
    true
}

static SECURITY: JSSecurityCallbacks =
    JSSecurityCallbacks { contentSecurityPolicyAllows: Some(allows), codeForEvalGets: Some(code_for_eval), subsumes: None };

#[test]
fn scripts() {
    let engine = JSEngine::init().unwrap();
    let mut runtime = Runtime::new(engine.handle());
    let remote = runtime.thread_safe_js_context();
    let context = runtime.cx();
    let hook = OnNewGlobalHookOption::FireOnNewGlobalHook;
    unsafe {
        rooted!(&in(context) let global =
            JS_NewGlobalObject(context, &SIMPLE_GLOBAL_CLASS, ptr::null_mut(), hook, &*RealmOptions::default()));
        let mut realm = AutoRealm::new_from_handle(context, global.handle());
        let cx = &mut *realm;
        let global = global.handle();
        JS_DefineFunction(cx, global, c"log".as_ptr(), Some(log_native), 1, 0);
        JS_DefineFunction(cx, global, c"who".as_ptr(), Some(who), 1, 0);
        JS_DefineFunction(cx, global, c"refuse".as_ptr(), Some(refuse), 0, 0);

        // Who runs
        assert_eq!(caller(cx.raw_cx()), "nobody");
        let options = CompileOptionsWrapper::new(cx, c"first".to_owned(), 5);
        let mut text = transform_str_to_source_text("function f(g) {\n  who(g); }\nf()");
        rooted!(&in(cx) let script = Compile1(cx, options.ptr, &mut text));
        SetScriptPrivate(script.get(), &Int32Value(7));
        rooted!(&in(cx) let mut value = UndefinedValue());
        assert!(JS_ExecuteScript(cx, script.handle(), value.handle_mut()));
        assert_eq!(logged(), "first:6:2/7 nobody");
        assert!(run(cx, global, "f(() => who())").is_ok());
        assert_eq!(logged(), "first:6:2/7 nobody page:10:8/none nobody");
        assert!(run(cx, global, "f(() => { throw 5 })").is_err());
        mozjs::rust::wrappers2::JS_ClearPendingException(cx);
        logged();

        // Errors
        let info = failure(cx, global, "log(1);\n  function g() { h(); }\n  function h() { throw new TypeError('text') }\n g()");
        assert_eq!(info, "text|page:12:24");
        logged();
        assert_eq!(failure(cx, global, "\n\nlet x = ;"), "Unexpected token ';'|page:12:9");
        assert_eq!(failure(cx, global, "throw 'plain'"), "uncaught exception: plain|page:10:1");
        assert_eq!(failure(cx, global, "throw { toString() { throw 1 } }"), "uncaught exception: unknown (can't convert to string)|page:10:1");
        assert_eq!(failure(cx, global, "function r() {\n  refuse() }\nr()"), "uncaught exception: 4|page:11:3");
        assert_eq!(failure(cx, global, "1;\n refuse()"), "uncaught exception: 4|page:11:2");
        let info = failure(cx, global, "var page = { refuse };\nfunction m(x) { page.refuse(x) }\nfunction n() {\n m(1) }\nn()");
        assert_eq!(info, "uncaught exception: 1|page:11:22");
        SetDOMCallbacks(cx, &CALLBACKS);
        let info = failure(cx, global, "function d() { try {\n refuse(1, 2) } catch (e) { throw e } }\nd()");
        assert_eq!(info, "uncaught exception: [object Error]|page:11:2");
        assert_eq!(failure(cx, global, "\n nothing()"), "nothing is not defined|page:11:2");
        assert_eq!(failure(cx, global, "let empty = null;\nempty.name"), "Cannot read properties of null (reading 'name')|page:11:7");

        // Event handlers: the last object is asked first.
        let text: Vec<u16> = "log(a); log(b); log(typeof event); log(this.a); return b".encode_utf16().collect();
        for (name, value) in [(c"outer", "({ a: 'outer', b: 'outer' })"), (c"inner", "({ a: 'inner' })")] {
            assert!(run(cx, global, &format!("var {} = {value}", name.to_str().unwrap())).is_ok());
        }
        let chain = EnvironmentChain::new(cx, SupportUnscopables::Yes);
        rooted!(&in(cx) let mut object = UndefinedValue());
        for name in [c"outer", c"inner"] {
            assert!(mozjs::rust::wrappers2::JS_GetProperty(cx, global, name.as_ptr(), object.handle_mut()));
            chain.append(object.to_object());
        }
        let options = CompileOptionsWrapper::new(cx, c"handler".to_owned(), 3);
        let params = [c"event".as_ptr()];
        let function = CompileFunction(cx, chain.get(), options.ptr, c"onclick".as_ptr(), 1, params.as_ptr(), &mut transform_u16_to_source_text(&text));
        rooted!(&in(cx) let function = ObjectValue(mozjs::jsapi::JS_GetFunctionObject(function)));
        rooted!(&in(cx) let this = object.to_object());
        rooted!(&in(cx) let mut result = UndefinedValue());
        let args = [Int32Value(1)];
        assert!(JS_CallFunctionValue(cx, this.handle(), function.handle(), &HandleValueArray { length_: 1, elements_: args.as_ptr() }, result.handle_mut()));
        assert_eq!(text_of(cx, result.handle()), "outer");
        assert_eq!(logged(), "inner outer number inner");
        // Text that closes the function is refused.
        let text: Vec<u16> = "} log('escaped'); {".encode_utf16().collect();
        assert!(CompileFunction(cx, chain.get(), options.ptr, c"onclick".as_ptr(), 1, params.as_ptr(), &mut transform_u16_to_source_text(&text)).is_null());
        rooted!(&in(cx) let mut error = UndefinedValue());
        assert!(JS_GetPendingException(cx, error.handle_mut()));
        assert!(text_of(cx, error.handle()).starts_with("SyntaxError"));
        mozjs::rust::wrappers2::JS_ClearPendingException(cx);
        drop(chain);

        // Rules for code made from text
        JS_SetSecurityCallbacks(cx, &SECURITY);
        assert!(run(cx, global, "log(eval('1 + 1')); log((0, eval)('2 + 2')); log(eval({ trusted: '3 + 3' })); log(typeof eval({}))").is_ok());
        assert_eq!(logged(), "direct(){1 + 1} 2 indirect(){2 + 2} 4 direct(){3 + 3}! 6 object");
        assert!(run(cx, global, "log(new Function('a', 'b', 'return a + b')(3, 4)); log(Function()())").is_ok());
        assert_eq!(logged(), "function(a,b){return a + b} 7 function(){} undefined");
        let refused = "for (const f of [() => eval('bad'), () => (0, eval)('bad'), () => Function('bad'), () => (function* () {}).constructor('bad')])
            try { f(); log('no') } catch (error) { log(error.name) }";
        assert!(run(cx, global, refused).is_ok());
        assert_eq!(logged(), "direct(){bad} EvalError indirect(){bad} EvalError function(){bad} EvalError function(){bad} EvalError");

        // Stopping a script from another thread. It cannot catch that.
        assert!(JS_AddInterruptCallback(cx, Some(stop)));
        for script in [
            "for (;;) {}",
            "try { for (;;) {} } catch { log('caught') } finally { log('finally') }",
            "function f() { try { f() } catch {} for (;;) {} } f()",
            "for (;;) { [1, 2].forEach(() => {}) }",
        ] {
            let remote = remote.clone();
            let other = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(30));
                remote.request_interrupt_callback();
            });
            assert!(run(cx, global, script).is_err(), "{script}");
            assert!(!JS_GetPendingException(cx, error.handle_mut()), "there is nothing to report");
            other.join().unwrap();
            assert_eq!(logged(), "stop", "{script}");
        }
        assert!(run(cx, global, "log('goes on')").is_ok());
        assert_eq!(logged(), "goes on");
        let text = "unused";
        let _ = StringValue(&*JS_NewStringCopyN(cx, text.as_ptr() as *const _, text.len()));
    }
}
