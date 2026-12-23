//! Which functions are running, and where an error comes from.

use std::ffi::{c_char, c_uint, c_void, CStr, CString};
use std::ptr;
use std::rc::Rc;

use lumen_js::embed::{StackFrame, Value};

use super::scripts::ScriptData;
use crate::cells::{class, class_of, held, object_value, ObjectCell};
use crate::context::Cx;
use crate::glue::StringCallback;
use crate::jsapi::{js, JSClass, JSContext, JSErrorReport, JSObject, JSPrincipals, JSString, JS};
use crate::jsval::UndefinedValue;
use crate::natives::new_holder;

// The running script

/// The script whose code is running, or `None` if Servo hid it or none runs.
unsafe fn caller(cx: *mut JSContext) -> Option<Rc<ScriptData>> {
    let cx = Cx::of(cx);
    let hidden = (*(&raw const (*cx.0).hidden)).last().copied().unwrap_or(0);
    cx.engine().current_host_data(hidden)?.downcast().ok()
}

/// Let nobody see what runs now, until the matching call of the next function. What starts to run
/// in the meantime can be seen.
pub unsafe fn HideScriptedCaller(cx: *mut JSContext) {
    let cx = Cx::of(cx);
    let depth = cx.engine().stack_depth();
    (*(&raw mut (*cx.0).hidden)).push(depth);
}

pub unsafe fn UnhideScriptedCaller(cx: *mut JSContext) {
    (*(&raw mut (*Cx::of(cx).0).hidden)).pop();
}

pub unsafe fn GetScriptedCallerGlobal(cx: *mut JSContext) -> *mut JSObject {
    caller(cx).map_or(ptr::null_mut(), |script| (*script.realm).global)
}

pub unsafe fn JS_GetScriptedCallerPrivate(cx: *mut JSContext, dest: JS::MutableHandleValue) {
    *dest.ptr = caller(cx).map_or(UndefinedValue(), |script| script.private());
}

/// The place in the script that is running. The column counts from 0.
pub unsafe fn DescribeScriptedCaller(
    cx: *mut JSContext,
    callback: StringCallback,
    target: *mut c_void,
    line: *mut u32,
    column: *mut u32,
) -> bool {
    if caller(cx).is_none() {
        return false;
    }
    let frames = Cx::of(cx).engine().host_stack(1);
    let Some(frame) = frames.first() else { return false };
    send(callback, target, &frame.file);
    *line = frame.line;
    *column = frame.column.saturating_sub(1);
    true
}

unsafe fn send(callback: StringCallback, target: *mut c_void, text: &str) {
    callback.expect("a callback")(text.as_ptr() as *const c_char, text.len(), target);
}

// Captured stacks

static FRAME_CLASS: JSClass = class(c"SavedFrame");

/// What a stack object holds: the frames, and which of them it stands for.
struct SavedFrame {
    frames: Rc<Vec<StackFrame>>,
    at: usize,
}

impl SavedFrame {
    fn frame(&self) -> &StackFrame {
        &self.frames[self.at]
    }
}

/// `StackCapture` is opaque. Its first word is the most frames to capture.
pub unsafe fn JS_StackCapture_AllFrames(capture: *mut JS::StackCapture) {
    JS_StackCapture_MaxFrames(u32::MAX, capture);
}

pub unsafe fn JS_StackCapture_MaxFrames(max: u32, capture: *mut JS::StackCapture) {
    *(capture as *mut u64) = max as u64;
}

unsafe fn saved(cx: Cx, frames: Rc<Vec<StackFrame>>, at: usize) -> *mut JSObject {
    if at >= frames.len() {
        return ptr::null_mut();
    }
    new_holder(cx, &FRAME_CLASS, cx.realm(), Box::new(SavedFrame { frames, at }), &[])
}

/// Null if no script is running.
pub unsafe fn CaptureCurrentStack(
    cx: *mut JSContext,
    stack: JS::MutableHandleObject,
    capture: *mut JS::StackCapture,
    _start_after: JS::HandleObject,
) -> bool {
    let cx = Cx::of(cx);
    let limit = *(capture as *const u64);
    let frames = cx.engine().host_stack(limit as usize);
    *stack.ptr = saved(cx, Rc::new(frames), 0);
    true
}

pub unsafe fn BuildStackString(
    cx: *mut JSContext,
    _principals: *mut JSPrincipals,
    stack: JS::HandleObject,
    text: JS::MutableHandleString,
    indent: usize,
    format: js::StackFormat,
) -> bool {
    let mut lines = String::new();
    if let Some(stack) = held::<SavedFrame>(*stack) {
        for StackFrame { function, file, line, column } in &stack.frames[stack.at..] {
            let indent = " ".repeat(indent);
            let line = match (format, function.as_str()) {
                (js::StackFormat::V8, "") => format!("{indent}    at {file}:{line}:{column}\n"),
                (js::StackFormat::V8, _) => format!("{indent}    at {function} ({file}:{line}:{column})\n"),
                _ => format!("{indent}{function}@{file}:{line}:{column}\n"),
            };
            lines.push_str(&line);
        }
    }
    *text.ptr = (*Cx::of(cx).0).cells.string(Value::from_string(lines));
    true
}

/// Store what `read` finds in a frame, or say that there is none to look at.
unsafe fn read_frame(object: *mut JSObject, read: impl FnOnce(&SavedFrame)) -> JS::SavedFrameResult {
    match held::<SavedFrame>(object) {
        Some(frame) => {
            read(frame);
            JS::SavedFrameResult::Ok
        }
        None => JS::SavedFrameResult::AccessDenied,
    }
}

pub unsafe fn GetSavedFrameSource(
    cx: *mut JSContext,
    _principals: *mut JSPrincipals,
    frame: JS::Handle<*mut JSObject>,
    source: JS::MutableHandle<*mut JSString>,
    _self_hosted: JS::SavedFrameSelfHosted,
) -> JS::SavedFrameResult {
    let cells = &raw mut (*Cx::of(cx).0).cells;
    *source.ptr = (*cells).string(Value::str(""));
    read_frame(*frame, |saved| *source.ptr = (*cells).string(Value::str(saved.frame().file.as_str())))
}

pub unsafe fn GetSavedFrameLine(
    _cx: *mut JSContext,
    _principals: *mut JSPrincipals,
    frame: JS::Handle<*mut JSObject>,
    line: *mut u32,
    _self_hosted: JS::SavedFrameSelfHosted,
) -> JS::SavedFrameResult {
    *line = 0;
    read_frame(*frame, |saved| *line = saved.frame().line)
}

pub unsafe fn GetSavedFrameColumn(
    _cx: *mut JSContext,
    _principals: *mut JSPrincipals,
    frame: JS::Handle<*mut JSObject>,
    column: *mut JS::TaggedColumnNumberOneOrigin,
    _self_hosted: JS::SavedFrameSelfHosted,
) -> JS::SavedFrameResult {
    (*column).value_ = 1;
    read_frame(*frame, |saved| (*column).value_ = saved.frame().column.max(1))
}

/// Null for code outside of functions and for functions without a name.
pub unsafe fn GetSavedFrameFunctionDisplayName(
    cx: *mut JSContext,
    _principals: *mut JSPrincipals,
    frame: JS::Handle<*mut JSObject>,
    name: JS::MutableHandle<*mut JSString>,
    _self_hosted: JS::SavedFrameSelfHosted,
) -> JS::SavedFrameResult {
    *name.ptr = ptr::null_mut();
    read_frame(*frame, |saved| {
        let function = saved.frame().function.as_str();
        if !function.is_empty() {
            *name.ptr = (*Cx::of(cx).0).cells.string(Value::str(function));
        }
    })
}

pub unsafe fn GetSavedFrameParent(
    cx: *mut JSContext,
    _principals: *mut JSPrincipals,
    frame: JS::Handle<*mut JSObject>,
    parent: JS::MutableHandle<*mut JSObject>,
    _self_hosted: JS::SavedFrameSelfHosted,
) -> JS::SavedFrameResult {
    *parent.ptr = ptr::null_mut();
    read_frame(*frame, |saved_frame| {
        *parent.ptr = saved(Cx::of(cx), saved_frame.frames.clone(), saved_frame.at + 1);
    })
}

pub unsafe fn DumpJSStack(cx: *mut JSContext, _args: bool, _locals: bool, _this: bool) {
    for StackFrame { function, file, line, column } in Cx::of(cx).engine().host_stack(usize::MAX) {
        println!("{function}@{file}:{line}:{column}");
    }
}

// Errors

/// The report for an error, which lives as long as the error object.
struct Report {
    report: JSErrorReport,
    _message: CString,
    _file: CString,
}

/// The text without what C cannot take.
fn c_text(text: &str) -> CString {
    CString::new(text.replace('\0', "")).expect("no zeros are left")
}

/// The text of a property of `error`, without running any script.
unsafe fn text_of(cx: Cx, error: &Value, name: &str) -> Option<String> {
    let name = Value::str(name);
    cx.with(|ctx| {
        let mut object = error.clone();
        // An error has its message itself, and its name from the prototype.
        while matches!(object, Value::Obj(_)) {
            if ctx.is_proxy_value(&object) {
                return None;
            }
            if let Some(found) = ctx.get_own(&object, &name).ok()? {
                return match found.value {
                    Some(Value::Str(text)) => Some(text.to_string()),
                    _ => None,
                };
            }
            object = ctx.prototype_of(&object);
        }
        None
    })
}

/// The report of `object` if that is an Error, and no `DOMException`.
unsafe fn report(cx: Cx, object: *mut JSObject) -> Option<*mut JSErrorReport> {
    let error = object_value(object);
    if !cx.engine().is_error_value(&error) || super::is_error_class(cx, class_of(object)) {
        return None;
    }
    let message = c_text(&text_of(cx, &error, "message").unwrap_or_default());
    let place = cx.engine().error_stack(&error).into_iter().next();
    let file = c_text(place.as_ref().map_or("", |place| &place.file));
    // SAFETY: numbers, flags and null pointers.
    let mut report: JSErrorReport = std::mem::zeroed();
    report._base.message_ = JS::ConstUTF8CharsZ { data_: message.as_ptr() };
    report._base.filename = JS::ConstUTF8CharsZ { data_: file.as_ptr() };
    report._base.lineno = place.as_ref().map_or(0, |place| place.line);
    report._base.column = JS::ColumnNumberOneOrigin { _base: place.map_or(1, |place| place.column.max(1)) };
    report.exnType = super::errors::exception_type(&text_of(cx, &error, "name").unwrap_or_default());
    let cell = object as *mut ObjectCell;
    // An earlier report may still be in use, and it says the same unless a script changed the error.
    if held::<Report>(object).is_none() {
        (*cell).held = Some(Box::new(Report { report, _message: message, _file: file }));
    }
    held::<Report>(object).map(|held| &raw const held.report as *mut JSErrorReport)
}

pub unsafe fn JS_ErrorFromException(
    cx: *mut JSContext,
    object: JS::HandleObject,
    dest: *mut JS::BorrowedErrorReport,
) -> bool {
    let Some(report) = report(Cx::of(cx), *object) else { return false };
    (*dest).owner_.data = *object;
    (*dest).report_ = report;
    true
}

/// Take the pending exception and say what it is about.
pub unsafe fn PendingExceptionStackInfo(
    cx: *mut JSContext,
    callback: StringCallback,
    message: *mut c_void,
    file: *mut c_void,
    line: *mut u32,
    column: *mut u32,
    dest: JS::MutableHandleValue,
) -> bool {
    let cx = Cx::of(cx);
    let Some(thrown) = (*cx.0).exception.take() else { return false };
    let _root = crate::cells::from_js(thrown);
    let found = if thrown.is_object() { report(cx, thrown.to_object()) } else { None };
    if let Some(report) = found {
        let base = &(*report)._base;
        send(callback, message, &CStr::from_ptr(base.message_.data_).to_string_lossy());
        send(callback, file, &CStr::from_ptr(base.filename.data_).to_string_lossy());
        *line = base.lineno;
        *column = base.column._base as c_uint;
    } else {
        // `throw 1` and such, or a `DOMException`, which knows where it was made.
        let made_at = || cx.engine().error_stack(&_root).into_iter().find(|frame| frame.line != 0);
        let place = cx.engine().throw_place(&_root).or_else(made_at);
        // The conversion can run script, and fail.
        let text = cx.with(|ctx| ctx.coerce_string(&_root));
        let text = text.unwrap_or_else(|_| "unknown (can't convert to string)".into());
        send(callback, message, &format!("uncaught exception: {text}"));
        send(callback, file, place.as_ref().map_or("", |place| &place.file));
        *line = place.as_ref().map_or(0, |place| place.line);
        *column = place.map_or(1, |place| place.column.max(1));
    }
    *dest.ptr = thrown;
    true
}
