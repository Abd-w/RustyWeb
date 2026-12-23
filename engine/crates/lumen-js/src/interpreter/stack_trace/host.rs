//! For a host that loads scripts itself: compiling apart from running, what the host keeps with
//! the code, and the stack as data.

use std::any::Any;
use std::rc::Rc;

use super::{val_str, Interp, LineTable, Src, Value, F_NATIVE, F_PSEUDO, RAW_KEY, SLOTS, STACK_KEY};
use crate::ast::{FnSource, Stmt};
use crate::interpreter::new_with_scope;
use crate::parser::{last_error_span, parse_classic_script, parse_dynamic_function, parse_script, ParseError};
use crate::value::{Exotic, Object};

/// What the host keeps with a script. All functions of the script lead back to it.
pub type HostData = Rc<dyn Any>;

/// The text of a script or a module, or the body of a function.
pub struct HostSource<'a> {
    pub text: &'a str,
    /// The name of the file, as stack traces show it.
    pub name: &'a str,
    /// Where in the file the text starts. Both count from 1.
    pub line: u32,
    pub column: u32,
    pub data: Option<HostData>,
}

/// A script that can run, more than once.
pub struct HostScript {
    body: Rc<Vec<Stmt>>,
    source: Option<Src>,
    strict: bool,
}

/// A script that was parsed on another thread.
pub struct ScriptCode {
    bytes: Vec<u8>,
    strict: bool,
}

/// Why a text is no script, and where in the file.
#[derive(Clone, Debug)]
pub struct SyntaxFailure {
    pub message: String,
    pub line: u32,
    pub column: u32,
}

impl SyntaxFailure {
    /// `error` is what the parser just said of `source`. The first `extra` lines of its text are
    /// not in the file.
    pub(crate) fn new(source: &HostSource, error: ParseError, extra: u32) -> SyntaxFailure {
        let (at, _) = last_error_span();
        let place = LineTable::build(source.text).line_col(at).unwrap_or((error.line.max(1), 0));
        Self::in_line(source, error.message, place, extra)
    }

    /// For a mistake at the byte `at` of the text.
    pub(crate) fn at(source: &HostSource, message: String, at: usize) -> SyntaxFailure {
        let place = LineTable::build(source.text).line_col(at as u32).unwrap_or((1, 0));
        Self::in_line(source, message, place, 0)
    }

    /// `place` is a line, counted from 1, and a column, counted from 0.
    fn in_line(source: &HostSource, message: String, (line, column): (u32, u32), extra: u32) -> SyntaxFailure {
        let column = if line == extra + 1 { column + source.column } else { column + 1 };
        SyntaxFailure { message, line: (line + source.line).saturating_sub(extra + 1), column }
    }
}

/// ParseScript on any thread, for [`Interp::load_host_script`].
pub fn precompile_script(source: &HostSource, strict: bool) -> Result<ScriptCode, SyntaxFailure> {
    let (body, strict) = parse(source.text, strict).map_err(|error| SyntaxFailure::new(source, error, 0))?;
    drop(super::take_parsed_source());
    Ok(ScriptCode { bytes: crate::snapshot::encode(&body, source.text), strict })
}

/// The statements of a script, and whether it is in strict mode, which `strict` turns on whatever
/// the text says.
fn parse(text: &str, strict: bool) -> Result<(Vec<Stmt>, bool), ParseError> {
    if strict {
        parse_script(text, true).map(|body| (body, true))
    } else {
        parse_classic_script(text)
    }
}

/// A script function that is running, or was when an error was made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StackFrame {
    /// Empty for top-level code and for functions without a name.
    pub function: String,
    pub file: String,
    /// Zero if unknown, like the column.
    pub line: u32,
    pub column: u32,
}

impl Interp {
    /// ParseScript. `strict` turns on strict mode whatever the text says.
    pub fn compile_host_script(&mut self, source: &HostSource, strict: bool) -> Result<HostScript, Value> {
        let parsed = parse(source.text, strict).map_err(|error| SyntaxFailure::new(source, error, 0));
        let (body, strict) = parsed.map_err(|failure| self.host_syntax_error(source.name, &failure))?;
        Ok(HostScript { body: Rc::new(body), source: self.adopt_host_source(source), strict })
    }

    /// The script that `code` was made from, whose text is that of `source`.
    pub fn load_host_script(&mut self, source: &HostSource, code: &ScriptCode) -> Result<HostScript, Value> {
        let body = crate::snapshot::decode_shared(&code.bytes, Rc::<str>::from(source.text).into());
        let body = body.map_err(|message| self.make_error("Error", message))?;
        Ok(HostScript { body: Rc::new(body), source: self.adopt_host_source(source), strict: code.strict })
    }

    /// ScriptEvaluation, in the active realm.
    pub fn run_host_script(&mut self, script: &HostScript) -> Result<Value, Value> {
        let (body, source) = (script.body.clone(), script.source.clone());
        let outer = std::mem::replace(&mut self.in_host_script, true);
        let result = self.guard_host_script(script.strict, |i| i.with_script_frame(source, false, |i| i.run_program(&body)));
        self.in_host_script = outer;
        result
    }

    /// The function `function name(params) { text }`, called in the global scope of the active
    /// realm with `scopes` around it as `with` has them, the outermost first.
    pub fn compile_host_function(
        &mut self,
        source: &HostSource,
        name: &str,
        params: &[&str],
        scopes: &[Value],
    ) -> Result<Value, Value> {
        let head = format!("function {name}({}) {{\n", params.join(", "));
        let text = format!("{head}{}\n}}", source.text);
        let parsed = parse_dynamic_function(&text).and_then(|body| match &body[..] {
            [Stmt::FuncDecl(function)] => function.ensure_body().map(|_| Some(function.clone())),
            // The text closed the function and went on behind it.
            _ => Ok(None),
        });
        // The head is a line of its own, before the first one of `source`.
        let whole = HostSource { text: &text, name: source.name, line: source.line, column: source.column, data: None };
        let function = parsed.map_err(|error| SyntaxFailure::new(&whole, error, 1));
        let function = function.map_err(|failure| self.host_syntax_error(source.name, &failure))?;
        let Some(function) = function else {
            return Err(self.make_error("SyntaxError", "unexpected token '}'"));
        };
        if let FnSource::Range { src, .. } = &function.source {
            self.name_host_source(src, source, head.len() as u32);
        }
        let scope = scopes.iter().fold(self.global_env.clone(), |scope, object| new_with_scope(scope, object.clone()));
        Ok(self.make_function(function, scope))
    }

    /// Register the text that the parser just read as `source`.
    pub(crate) fn adopt_host_source(&mut self, source: &HostSource) -> Option<Src> {
        let src = self.adopt_parsed_source(None, 0)?;
        self.name_host_source(&src, source, 0);
        Some(src)
    }

    fn name_host_source(&mut self, src: &Src, source: &HostSource, body_start: u32) {
        self.register_source(src, Some(source.name), Some(body_start), 0, None);
        let mut sources = self.sources.borrow_mut();
        let entry = sources.entry(src);
        entry.offsets = (source.line as i32 - 1, source.column as i32 - 1);
        entry.host = source.data.clone();
    }

    /// Drop the host's data of the scripts that are gone.
    pub(crate) fn drop_dead_sources(&mut self) {
        let dead: Vec<_> = {
            let mut sources = self.sources.borrow_mut();
            sources.map.extract_if(|_, entry| entry.src.strong_count() == 0).collect()
        };
        drop(dead);
    }

    /// Code that a script makes from text belongs to that script.
    pub(crate) fn inherit_host_data(&self, src: &Src) {
        if let Some(data) = self.current_host_data(0) {
            self.sources.borrow_mut().entry(src).host = Some(data);
        }
    }

    pub(crate) fn host_data_of(&self, src: &Src) -> Option<HostData> {
        self.sources.borrow().map.get(&src.key())?.host.clone()
    }

    /// Stop the running script: it throws from here on and cannot catch that, until the host calls
    /// [`Interp::end_stop`] once nothing of it runs any more.
    pub fn stop_script(&mut self) {
        self.terminating = true;
    }

    pub fn is_stopping(&self) -> bool {
        self.terminating
    }

    pub fn end_stop(&mut self) {
        self.terminating = false;
    }

    /// How many scripts and script functions are running.
    pub fn stack_depth(&self) -> usize {
        self.fn_frames.len()
    }

    /// What the host keeps with the innermost running script, not looking at the first `hidden`
    /// entries of the stack.
    pub fn current_host_data(&self, hidden: usize) -> Option<HostData> {
        self.fn_frames.get(hidden..)?.iter().rev().find_map(|frame| self.host_data_of(&Self::frame_source(frame)?))
    }

    /// The error for `failure` in the file `name`. Its stack starts at that place.
    pub fn host_syntax_error(&self, name: &str, failure: &SyntaxFailure) -> Value {
        let value = self.make_error("SyntaxError", failure.message.as_str());
        if let Value::Obj(object) = &value {
            let below = object.borrow().exotic_payload().and_then(|raw| self.dense_array_values(raw.as_obj()?));
            let mut raw = vec![
                Value::Undefined,
                Value::Num(failure.line as f64),
                Value::Num(failure.column as f64),
                Value::Num(F_PSEUDO as f64),
                Value::str(name),
            ];
            raw.extend(below.unwrap_or_default());
            debug_assert_eq!(raw.len() % SLOTS, 0);
            object.borrow_mut().set_exotic(Exotic::Error, Some(Value::Obj(Object::new_array_from_vec(None, raw))));
        }
        value
    }

    /// The running functions, the innermost first, without those of the engine and of the host.
    pub fn host_stack(&self, limit: usize) -> Vec<StackFrame> {
        self.stack_frames(&self.capture_frames(None, limit))
    }

    /// The functions that were running when `error`, an Error object, was made.
    pub fn error_stack(&self, error: &Value) -> Vec<StackFrame> {
        let Some(object) = error.as_obj() else { return Vec::new() };
        let object = object.borrow();
        if let Some(raw) = object.props.get(RAW_KEY) {
            return self.stack_frames(&raw.value());
        }
        match object.props.get(STACK_KEY).map(|text| text.value()) {
            // Once a script has read the stack, only its text is left.
            Some(Value::Str(text)) => text.lines().filter_map(parse_frame).collect(),
            Some(_) => Vec::new(),
            None if object.exotic == Exotic::Error => {
                object.exotic_payload().map_or(Vec::new(), |raw| self.stack_frames(&raw))
            }
            None => Vec::new(),
        }
    }

    /// What the `stack` of `error` reads as when no script changed it.
    pub fn error_stack_text(&mut self, error: &Value) -> Result<Value, Value> {
        match error {
            Value::Obj(o) => self.read_stack(o, error),
            _ => Ok(Value::Undefined),
        }
    }

    /// Give `error`, a clone, the stack that the original had: a string, or `undefined`.
    pub fn set_error_stack(&mut self, error: &Value, stack: Value) {
        let Value::Obj(o) = error else { return };
        let mut o = o.borrow_mut();
        o.props.remove(RAW_KEY);
        o.props.insert(STACK_KEY, crate::value::Property::data(stack, false, false, false));
    }

    fn stack_frames(&self, raw: &Value) -> Vec<StackFrame> {
        let frames = self.resolve_raw(raw);
        let frames = frames.iter().filter(|frame| frame.flags & F_NATIVE == 0).map(|frame| {
            let (line, column) = frame.line.unwrap_or_default();
            StackFrame { function: frame.name.clone().unwrap_or_default(), file: val_str(&frame.file), line, column }
        });
        frames.collect()
    }
}

/// A line of the text of a stack: `    at name (file:line:column)`, or without a name.
fn parse_frame(line: &str) -> Option<StackFrame> {
    let frame = line.trim_start().strip_prefix("at ")?;
    let (function, place) = match frame.strip_suffix(')').and_then(|frame| frame.rsplit_once(" (")) {
        Some((function, place)) => (function, place),
        None => ("", frame),
    };
    let mut parts = place.rsplitn(3, ':');
    let (column, line, file) = (parts.next()?, parts.next()?, parts.next()?);
    Some(StackFrame {
        function: function.strip_prefix("new ").unwrap_or(function).into(),
        file: file.into(),
        line: line.parse().ok()?,
        column: column.parse().ok()?,
    })
}
