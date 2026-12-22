//! Compiling and running scripts.

use std::any::Any;
use std::borrow::Cow;
use std::cell::{Cell, OnceCell};
use std::ffi::{c_char, c_uint, CStr};
use std::ptr;
use std::rc::Rc;

use lumen_js::embed::{
    from_units, precompile_script, HostModule, HostScript, HostSource, ScriptCode, SyntaxFailure, Value,
};

use crate::cells::{class, held, object_value, RealmCell};
use crate::context::{clear, Cx};
use crate::jsapi::mozilla::Utf8Unit;
use crate::jsapi::{
    already_AddRefed, JSClass, JSContext, JSFunction, JSObject, JSRuntime, JSScript, JS,
};
use crate::jsval::UndefinedValue;

// Options

pub unsafe fn NewCompileOptions(_cx: *mut JSContext, file: *const c_char, line: c_uint) -> *mut JS::ReadOnlyCompileOptions {
    // SAFETY: every field is a flag, a number, a null pointer or an enum with a zero variant.
    let mut options: Box<JS::ReadOnlyCompileOptions> = Box::new(std::mem::zeroed());
    // The caller keeps the name for as long as the options.
    options._base.filename_ = JS::ConstUTF8CharsZ { data_: file };
    options.lineno = line;
    options.column = JS::ColumnNumberOneOrigin { _base: 1 };
    Box::into_raw(options)
}

pub unsafe fn DeleteCompileOptions(options: *mut JS::ReadOnlyCompileOptions) {
    drop(Box::from_raw(options));
}

/// A copy with a file name of its own.
pub unsafe fn OwningCompileOptions_for_fc(
    _fc: *mut JS::FrontendContext,
    options: *const JS::ReadOnlyCompileOptions,
) -> *mut JS::OwningCompileOptions {
    let mut copy = Box::new(ptr::read(options));
    let file = copy._base.filename_.data_;
    if !file.is_null() {
        copy._base.filename_ = JS::ConstUTF8CharsZ { data_: CStr::from_ptr(file).to_owned().into_raw() };
    }
    Box::into_raw(copy) as *mut JS::OwningCompileOptions
}

pub unsafe fn DeleteOwningCompileOptions(options: *mut JS::OwningCompileOptions) {
    let options = Box::from_raw(options as *mut JS::ReadOnlyCompileOptions);
    let file = options._base.filename_.data_;
    if !file.is_null() {
        drop(std::ffi::CString::from_raw(file as *mut c_char));
    }
}

/// The text and its place, as the engine wants to know them.
unsafe fn source<'a>(
    options: *const JS::ReadOnlyCompileOptions,
    text: &'a str,
    data: Option<Rc<ScriptData>>,
) -> (Cow<'a, str>, impl FnOnce(&'a str) -> HostSource<'a>) {
    let file = (*options)._base.filename_.data_;
    let name = if file.is_null() { Cow::Borrowed("") } else { CStr::from_ptr(file).to_string_lossy() };
    let (line, column) = ((*options).lineno, (*options).column._base.max(1));
    let data = data.map(|data| data as Rc<dyn Any>);
    (name, move |name| HostSource { text, name, line, column, data })
}

unsafe fn is_strict(options: *const JS::ReadOnlyCompileOptions) -> bool {
    (*options)._base.forceStrictMode_
}

pub(crate) unsafe fn utf8_text<'a>(source: *const JS::SourceText<Utf8Unit>) -> Cow<'a, str> {
    let bytes = std::slice::from_raw_parts((*source).units_ as *const u8, (*source).length_ as usize);
    String::from_utf8_lossy(bytes)
}

// What Servo keeps with a script

type ReferenceHook = JS::ScriptPrivateReferenceHook;

/// The functions with which Servo counts its data that scripts refer to.
#[derive(Clone, Copy, Default)]
pub struct ReferenceHooks {
    add: ReferenceHook,
    release: ReferenceHook,
}

/// What belongs to a script or a module. All of its functions lead back to this.
pub struct ScriptData {
    /// Servo's own data. A pointer or undefined, so it needs no tracing.
    private: Cell<JS::Value>,
    hooks: Rc<Cell<ReferenceHooks>>,
    /// The realm it was compiled in. It lives as long as any code of it.
    pub realm: *mut RealmCell,
    pub module: OnceCell<HostModule>,
}

impl ScriptData {
    pub unsafe fn new(cx: Cx, realm: *mut RealmCell) -> Rc<ScriptData> {
        let hooks = (*(&raw const (*cx.0).script_hooks)).clone();
        Rc::new(ScriptData { private: Cell::new(UndefinedValue()), hooks, realm, module: OnceCell::new() })
    }

    pub fn private(&self) -> JS::Value {
        self.private.get()
    }

    pub unsafe fn set_private(&self, value: JS::Value) {
        let hooks = self.hooks.get();
        let old = self.private.replace(value);
        if let Some(release) = hooks.release.filter(|_| !old.is_undefined()) {
            release(&old);
        }
        if let Some(add) = hooks.add.filter(|_| !value.is_undefined()) {
            add(&value);
        }
    }
}

impl Drop for ScriptData {
    fn drop(&mut self) {
        // SAFETY: Servo's hook gets back the reference that it counted for us.
        unsafe { self.set_private(UndefinedValue()) };
    }
}

/// What `*mut JSScript` leads to. Several of them can stand for one script.
struct Script {
    data: Rc<ScriptData>,
    /// `None` when it only says which script an import comes from.
    code: Option<HostScript>,
}

static SCRIPT_CLASS: JSClass = class(c"Script");

unsafe fn new_script(cx: Cx, data: Rc<ScriptData>, code: Option<HostScript>) -> *mut JSScript {
    let realm = data.realm;
    crate::natives::new_holder(cx, &SCRIPT_CLASS, realm, Box::new(Script { data, code }), &[]) as *mut JSScript
}

/// The script or module that an import comes from.
pub(crate) unsafe fn referrer(cx: Cx, data: Rc<ScriptData>) -> *mut JSScript {
    new_script(cx, data, None)
}

unsafe fn script<'a>(script: *mut JSScript) -> &'a Script {
    held(script as *mut JSObject).expect("a script")
}

pub(crate) unsafe fn script_data<'a>(of: *mut JSScript) -> &'a Rc<ScriptData> {
    &script(of).data
}

pub unsafe fn SetScriptPrivateReferenceHooks(cx: *mut JSRuntime, add: ReferenceHook, release: ReferenceHook) {
    (*(&raw const (*Cx::of(cx as *mut JSContext).0).script_hooks)).set(ReferenceHooks { add, release });
}

pub unsafe fn SetScriptPrivate(of: *mut JSScript, value: *const JS::Value) {
    script(of).data.set_private(*value);
}

pub unsafe fn JS_GetScriptPrivate(of: *mut JSScript, dest: JS::MutableHandleValue) {
    *dest.ptr = script(of).data.private();
}

pub unsafe fn JS_GetGlobalFromScript(of: *mut JSScript) -> *mut JSObject {
    (*script(of).data.realm).global
}

// Classic scripts

unsafe fn compile(cx: Cx, options: *const JS::ReadOnlyCompileOptions, text: &str) -> *mut JSScript {
    let data = ScriptData::new(cx, cx.realm());
    let (name, source) = source(options, text, Some(data.clone()));
    let source = source(&name);
    let code = cx.with(|ctx| ctx.compile_host_script(&source, is_strict(options)));
    match cx.check(code) {
        Some(code) => new_script(cx, data, Some(code)),
        None => ptr::null_mut(),
    }
}

pub unsafe fn Compile1(
    cx: *mut JSContext,
    options: *const JS::ReadOnlyCompileOptions,
    source: *mut JS::SourceText<Utf8Unit>,
) -> *mut JSScript {
    compile(Cx::of(cx), options, &utf8_text(source))
}

pub unsafe fn Compile(
    cx: *mut JSContext,
    options: *const JS::ReadOnlyCompileOptions,
    source: *mut JS::SourceText<u16>,
) -> *mut JSScript {
    let units = std::slice::from_raw_parts((*source).units_, (*source).length_ as usize);
    compile(Cx::of(cx), options, &from_units(units))
}

pub unsafe fn JS_ExecuteScript(
    cx: *mut JSContext,
    of: JS::Handle<*mut JSScript>,
    rval: JS::MutableHandle<JS::Value>,
) -> bool {
    let cx = Cx::of(cx);
    clear(rval);
    let _script = object_value(*of as *mut JSObject);
    let code = script(*of).code.as_ref().expect("a script with code");
    cx.eval(rval, |ctx| ctx.run_host_script(code))
}

unsafe fn evaluate(
    cx: *mut JSContext,
    options: *const JS::ReadOnlyCompileOptions,
    text: &str,
    rval: JS::MutableHandle<JS::Value>,
) -> bool {
    let cx = Cx::of(cx);
    clear(rval);
    let data = ScriptData::new(cx, cx.realm());
    let (name, source) = source(options, text, Some(data));
    let source = source(&name);
    cx.eval(rval, |ctx| {
        let code = ctx.compile_host_script(&source, is_strict(options))?;
        ctx.run_host_script(&code)
    })
}

pub unsafe fn Evaluate(
    cx: *mut JSContext,
    options: *const JS::ReadOnlyCompileOptions,
    source: *mut JS::SourceText<u16>,
    rval: JS::MutableHandle<JS::Value>,
) -> bool {
    let units = std::slice::from_raw_parts((*source).units_, (*source).length_ as usize);
    evaluate(cx, options, &from_units(units), rval)
}

pub unsafe fn Evaluate2(
    cx: *mut JSContext,
    options: *const JS::ReadOnlyCompileOptions,
    source: *mut JS::SourceText<Utf8Unit>,
    rval: JS::MutableHandle<JS::Value>,
) -> bool {
    evaluate(cx, options, &utf8_text(source), rval)
}

// Functions from text

/// What `*mut JS::EnvironmentChain` points to: objects whose properties the code of an event
/// handler sees like variables.
type Scopes = Vec<Value>;

pub unsafe fn NewEnvironmentChain(_cx: *mut JSContext, _unscopables: JS::SupportUnscopables) -> *mut JS::EnvironmentChain {
    Box::into_raw(Box::new(Scopes::new())) as *mut JS::EnvironmentChain
}

pub unsafe fn AppendToEnvironmentChain(chain: *mut JS::EnvironmentChain, object: *mut JSObject) -> bool {
    (*(chain as *mut Scopes)).push(object_value(object));
    true
}

pub unsafe fn DeleteEnvironmentChain(chain: *mut JS::EnvironmentChain) {
    drop(Box::from_raw(chain as *mut Scopes));
}

/// `function name(params) { source }`, inside the scopes of `chain`, of which Servo added the
/// outermost one first.
pub unsafe fn CompileFunction(
    cx: *mut JSContext,
    chain: *const JS::EnvironmentChain,
    options: *const JS::ReadOnlyCompileOptions,
    name: *const c_char,
    count: c_uint,
    params: *const *const c_char,
    source_text: *mut JS::SourceText<u16>,
) -> *mut JSFunction {
    let cx = Cx::of(cx);
    let units = std::slice::from_raw_parts((*source_text).units_, (*source_text).length_ as usize);
    let text = from_units(units);
    let name = if name.is_null() { Cow::Borrowed("") } else { CStr::from_ptr(name).to_string_lossy() };
    let params: Vec<_> = (0..count as usize).map(|at| CStr::from_ptr(*params.add(at)).to_string_lossy()).collect();
    let params: Vec<&str> = params.iter().map(|name| &**name).collect();
    let data = ScriptData::new(cx, cx.realm());
    let (file, source) = source(options, &text, Some(data));
    let source = source(&file);
    let scopes = &*(chain as *const Scopes);
    let function = cx.with(|ctx| ctx.compile_host_function(&source, &name, &params, scopes));
    cx.check(function).map_or(ptr::null_mut(), |function| cx.object(&function) as *mut JSFunction)
}

// Parsing on another thread

/// What `*mut JS::FrontendContext` points to.
#[derive(Default)]
struct Frontend {
    failure: Option<SyntaxFailure>,
}

/// What `*mut JS::Stencil` points to: a script that belongs to no context yet.
struct Stencil {
    text: String,
    name: String,
    line: u32,
    column: u32,
    code: ScriptCode,
}

pub unsafe fn NewFrontendContext(_options: *const JS::FrontendContextCreationOptions) -> *mut JS::FrontendContext {
    Box::into_raw(Box::<Frontend>::default()) as *mut JS::FrontendContext
}

pub unsafe fn DestroyFrontendContext(fc: *mut JS::FrontendContext) {
    drop(Box::from_raw(fc as *mut Frontend));
}

/// The engine finds the end of the native stack itself.
pub unsafe fn SetNativeStackQuota(_fc: *mut JS::FrontendContext, _size: JS::NativeStackSize) {}

pub unsafe fn ThreadStackQuotaForSize(size: usize) -> JS::NativeStackSize {
    size
}

pub unsafe fn CompileGlobalScriptToStencil_C(
    fc: *mut JS::FrontendContext,
    options: *const JS::ReadOnlyCompileOptions,
    text: *mut JS::SourceText<Utf8Unit>,
    stencil: *mut already_AddRefed<JS::Stencil>,
) {
    let text = utf8_text(text);
    let (name, source) = source(options, &text, None);
    let source = source(&name);
    (*stencil).mRawPtr = match precompile_script(&source, is_strict(options)) {
        Ok(code) => {
            let (line, column) = (source.line, source.column);
            let made = Stencil { name: name.to_string(), line, column, code, text: text.to_string() };
            Box::into_raw(Box::new(made)) as *mut JS::Stencil
        }
        Err(failure) => {
            (*(fc as *mut Frontend)).failure = Some(failure);
            ptr::null_mut()
        }
    };
}

/// There is one reference to a stencil: Servo does not share them.
pub unsafe fn StencilRelease(stencil: *mut JS::Stencil) {
    drop(Box::from_raw(stencil as *mut Stencil));
}

/// There is nothing that another thread could prepare.
pub unsafe fn PrepareForInstantiate(
    _fc: *mut JS::FrontendContext,
    _stencil: *mut JS::Stencil,
    _storage: *mut JS::InstantiationStorage,
) -> bool {
    true
}

pub unsafe fn InstantiateGlobalStencil(
    cx: *mut JSContext,
    _options: *const JS::InstantiateOptions,
    stencil: *mut JS::Stencil,
    _storage: *mut JS::InstantiationStorage,
) -> *mut JSScript {
    let cx = Cx::of(cx);
    let Stencil { text, name, line, column, code } = &*(stencil as *mut Stencil);
    let data = ScriptData::new(cx, cx.realm());
    let source = HostSource { text, name, line: *line, column: *column, data: Some(data.clone()) };
    let code = cx.with(|ctx| ctx.load_host_script(&source, code));
    match cx.check(code) {
        Some(code) => new_script(cx, data, Some(code)),
        None => ptr::null_mut(),
    }
}

pub unsafe fn HadFrontendErrors(fc: *mut JS::FrontendContext) -> bool {
    (*(fc as *mut Frontend)).failure.is_some()
}

/// Throw what went wrong on the other thread.
pub unsafe fn ConvertFrontendErrorsToRuntimeErrors(
    cx: *mut JSContext,
    fc: *mut JS::FrontendContext,
    options: *const JS::ReadOnlyCompileOptions,
) -> bool {
    let cx = Cx::of(cx);
    if let Some(failure) = (*(fc as *mut Frontend)).failure.take() {
        let (name, _) = source(options, "", None);
        let error = cx.with(|ctx| ctx.host_syntax_error(&name, &failure));
        cx.throw(&error);
    }
    true
}
