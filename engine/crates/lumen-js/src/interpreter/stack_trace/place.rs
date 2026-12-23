//! Where an error was made that no call made.
//!
//! Calls and `throw` statements record their position. Nothing else does, since that would cost
//! memory for every function. So the frame of an error keeps the instruction that failed, and when
//! somebody asks for the place, the text is searched for what the instruction names: the property
//! of `a.b.c`, or the variable. The search starts at the last call before the instruction, and
//! skips as many places as other instructions in between name the same.

use super::{num, Interp, Value, F_PSEUDO, NO_SITE, SITE_PC};
use crate::ast::{FnSource, NO_POS};
use crate::bytecode::{Chunk, Op};
use crate::value::{Callable, Exotic, Gc, Property, WeakGc};
#[cfg(feature = "embed")]
use super::host::StackFrame;

/// What the text has at an instruction.
#[derive(PartialEq, Eq, Clone, Copy)]
pub(crate) enum Named<'a> {
    Variable(&'a str),
    /// The name of a property, behind a dot or in a pattern.
    Property(&'a str),
}

impl Named<'_> {
    /// The place of the occurrence after `skip` others in `text`, or of the last one.
    pub(crate) fn find(self, text: &str, skip: usize) -> Option<usize> {
        let (Named::Variable(name) | Named::Property(name)) = self;
        if name.is_empty() {
            return None;
        }
        let part = |c: char| c.is_alphanumeric() || matches!(c, '_' | '$' | '#' | '\u{200c}' | '\u{200d}');
        let places = || {
            text.match_indices(name).map(|(at, _)| at).filter(|&at| {
                !text[..at].ends_with(part) && !text[at + name.len()..].starts_with(part)
            })
        };
        let behind_dot = |at: &usize| {
            let before = text[..*at].trim_end();
            before.ends_with('.') && !before.ends_with("...")
        };
        let nth = |mut places: Box<dyn Iterator<Item = usize> + '_>| {
            let first = places.next()?;
            Some(places.take(skip).last().unwrap_or(first))
        };
        match self {
            Named::Variable(_) => nth(Box::new(places().filter(|at| !behind_dot(at)))),
            Named::Property(_) => nth(Box::new(places().filter(behind_dot))).or_else(|| nth(Box::new(places()))),
        }
    }
}

/// The end of the arguments of the call at `at` of `text`: what runs next comes after them.
fn behind_call(text: &str, at: usize) -> usize {
    let Some(call) = text.get(at..) else { return at };
    let name = call.find(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '$' | '#'))).unwrap_or(call.len());
    let arguments = name + (call[name..].len() - call[name..].trim_start().len());
    if !call[arguments..].starts_with('(') {
        return at + name;
    }
    let (mut depth, mut quote, mut escaped) = (0, None, false);
    for (index, byte) in call.bytes().enumerate().skip(arguments) {
        match (quote, byte) {
            _ if escaped => escaped = false,
            (Some(_), b'\\') => escaped = true,
            (Some(end), _) if end == byte => quote = None,
            (Some(_), _) => {}
            (None, b'"' | b'\'' | b'`') => quote = Some(byte),
            (None, b'(') => depth += 1,
            (None, b')') if depth == 1 => return at + index + 1,
            (None, b')') => depth -= 1,
            _ => {}
        }
    }
    // Not understood, such as a quote in a regular expression.
    at + name
}

/// Where a value was thrown that is no error, and so has no stack of its own.
pub(crate) struct Thrown {
    value: Identity,
    place: Place,
}

enum Place {
    /// A function, which this does not keep alive, and the site in it.
    Function(WeakGc, u32),
    /// File, line and column.
    Script(Value, u32, u32),
}

/// Enough to tell the thrown value from others, without keeping it alive.
#[derive(PartialEq)]
enum Identity {
    At(usize),
    Number(u64),
    Other,
}

impl Identity {
    fn of(value: &Value) -> Identity {
        match value {
            Value::Obj(object) => Identity::At(Gc::as_ptr(object) as usize),
            Value::Num(number) => Identity::Number(number.to_bits()),
            _ => Identity::Other,
        }
    }
}

impl Chunk {
    /// The position in `text`, the text of the source, of the instruction at `pc` of a function
    /// that takes `range` of it.
    pub(crate) fn position(&self, pc: usize, text: &str, range: std::ops::Range<usize>) -> u32 {
        let recorded = self.call_site_pos(pc);
        let Some(named) = self.named(pc) else { return recorded };
        let ops = self.ops();
        let call = (0..pc).rev().find(|&at| self.call_site_pos(at) != NO_POS);
        let from = call.map_or(range.start, |at| behind_call(text, self.call_site_pos(at) as usize));
        let skip = (call.unwrap_or(0)..pc).filter(|&at| at < ops.len() && self.named(at) == Some(named)).count();
        let found = text.get(from..range.end.max(from)).and_then(|text| named.find(text, skip));
        found.map_or(from as u32, |at| (from + at) as u32)
    }
}

/// The item of a function's frame that is set once the place of the error is certain.
const PLACED: &str = "2";

/// Whether `chunk` is the code of `function`, and not that of a function inlined in it.
fn runs(function: &Gc, chunk: &Chunk) -> bool {
    match &function.borrow().call {
        Callable::User(user) => matches!(user.func.code.get(), Some(Some(code)) if std::ptr::eq(&**code, chunk)),
        _ => false,
    }
}

impl Interp {
    /// The instruction at `pc` of `chunk`, which the innermost function runs, throws `value`.
    #[cold]
    pub(crate) fn thrown_at(&mut self, value: &Value, chunk: &Chunk, pc: usize) {
        let thrown = matches!(chunk.ops().get(pc), Some(Op::Throw));
        if thrown && chunk.call_site_pos(pc) != NO_POS {
            self.cur_site = SITE_PC | pc as u32;
            self.note_throw(value);
        }
        if !thrown && chunk.named(pc).is_none() {
            return;
        }
        let Value::Obj(object) = value else { return };
        if object.borrow().exotic != Exotic::Error {
            return;
        }
        let Some(Value::Obj(frames)) = object.borrow().exotic_payload() else { return };
        let Some(running) = self.fn_frames.last().map(|frame| frame.fn_ptr) else { return };
        let mut frames = frames.borrow_mut();
        let item = |key| frames.props.get(key).map(|item| item.value()).unwrap_or_default();
        // An error that was thrown before has its place. A frame that is not of the running
        // function says that this instruction called the one that made the error.
        let made_here = num(&item(PLACED)) == 0.0
            && num(&item("3")) as u32 & F_PSEUDO == 0
            && matches!(&item("0"), Value::Obj(callee) if Gc::as_ptr(callee) as usize == running && runs(callee, chunk));
        if made_here {
            let mut set = |key, number| frames.props.insert(key, Property::data(Value::Num(number), true, true, true));
            set(PLACED, 1.0);
            if !thrown {
                set("1", (SITE_PC | pc as u32) as f64);
            }
        }
    }

    /// The innermost function throws `value` at the site it is at.
    #[cold]
    pub fn note_throw(&mut self, value: &Value) {
        if matches!(value, Value::Obj(object) if object.borrow().exotic == Exotic::Error) {
            return;
        }
        // The first frames can be of our own functions, which have no place.
        let Value::Obj(raw) = self.capture_frames(None, 8) else { return };
        let frames = self.dense_array_values(&raw).unwrap_or_default();
        let place = frames.chunks_exact(5).find_map(|frame| match frame {
            [Value::Obj(function), site, ..] => Some(Place::Function(Gc::downgrade(function), num(site) as u32)),
            [_, line, column, _, file] if num(line) >= 0.0 => {
                Some(Place::Script(file.clone(), num(line) as u32, num(column) as u32))
            }
            _ => None,
        });
        let Some(place) = place else { return };
        self.thrown = Some(Thrown { value: Identity::of(value), place });
    }

    /// Where `value` was thrown, if nothing else was thrown since.
    #[cfg(feature = "embed")]
    pub fn throw_place(&self, value: &Value) -> Option<StackFrame> {
        let thrown = self.thrown.as_ref().filter(|thrown| thrown.value == Identity::of(value))?;
        let frame = match &thrown.place {
            Place::Function(function, site) => self.resolve_fn(&Value::Obj(function.upgrade()?), *site, 0),
            Place::Script(file, line, column) => {
                let file = super::val_str(file);
                return Some(StackFrame { function: String::new(), file, line: *line, column: *column });
            }
        };
        let (line, column) = frame.line?;
        Some(StackFrame { function: frame.name.unwrap_or_default(), file: super::val_str(&frame.file), line, column })
    }

    /// Code that runs without instructions, as the statements of a script do, may be about to throw an
    /// error about `named`: let its frame be at that place.
    #[cold]
    pub(crate) fn site_of(&mut self, named: Named) {
        let (Some(frame), Some(source)) = (self.fn_frames.last(), self.innermost_source()) else { return };
        let function = (frame.fn_ptr != 0).then(|| frame.callee());
        let range = match function.as_ref().map(|function| function.borrow()).as_deref().map(|function| &function.call) {
            Some(Callable::User(user)) => match user.func.source {
                FnSource::Range { start, end, .. } => start as usize..end as usize,
                _ => return,
            },
            Some(_) => return,
            None => 0..source.len(),
        };
        let from = match self.cur_site {
            NO_SITE => range.start,
            site if super::site_is_native(site) || site & SITE_PC != 0 => return,
            site => behind_call(&source.text(), site as usize),
        };
        let text = source.text();
        let found = text.get(from..range.end.max(from)).and_then(|text| named.find(text, 0));
        self.cur_site = (from + found.unwrap_or(0)) as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::{behind_call, Named};
    use crate::{bytecode::Tier, Completion, Engine};

    #[test]
    fn finds_names() {
        let text = "xa = a.b + a . b; b(...b)";
        assert_eq!(Named::Variable("a").find(text, 0), Some(5));
        assert_eq!(Named::Variable("a").find(text, 1), Some(11));
        assert_eq!(Named::Property("b").find(text, 1), Some(15));
        assert_eq!(Named::Variable("b").find(text, 1), Some(23));
        assert_eq!(Named::Variable("b").find(text, 9), Some(23));
        assert_eq!(Named::Property("a").find("let { a } = c", 0), Some(6));
        assert_eq!(Named::Variable("c").find(text, 0), None);
        assert_eq!(&"a(')\\')', (b)).c"[behind_call("a(')\\')', (b)).c", 0)..], ".c");
        assert_eq!(behind_call("ab.c", 0), 2);
    }

    /// Run `source` in each tier. It throws, and the error's stack starts at `place`.
    #[track_caller]
    fn throws_at(source: &str, place: &str) {
        for tier in [Tier::Interp, Tier::Bytecode] {
            let mut engine = Engine::new();
            engine.set_tier(tier);
            engine.set_tier_threshold(0);
            let source = format!("var stack; try {{ (() => {{{source}\n}})() }} catch (e) {{ stack = e.stack }} stack.split('\\n')[1]");
            match engine.eval(&source, false).unwrap() {
                Completion::Value(line) => {
                    let found = line.trim_end_matches(')').rsplit_once(':').and_then(|(line, column)| Some((line.rsplit_once(':')?.1, column)));
                    let (line, column) = found.expect(&line);
                    assert_eq!(format!("{line}:{column}"), place, "{tier:?}");
                }
                Completion::Throw { name, message } => panic!("{name}: {message}"),
            }
        }
    }

    #[test]
    fn errors_without_a_call() {
        throws_at("\nlet a = {};\n  a.b.c;", "3:7");
        throws_at("\nlet a = {b: 1};\nString(a.b);\na.x;\na.c.b;", "5:5");
        throws_at("\nString(1);\n\n  missing + 1;", "4:3");
        throws_at("\nnull.x = 1", "2:6");
        throws_at("\n  let { y } = null;", "2:9");
        throws_at("\n  z;\nlet z = 1;", "2:3");
    }

    #[test]
    fn other_errors_keep_their_place() {
        throws_at("\nconst e = new Error;\nthrow e;", "2:11");
        throws_at("\nlet e; try { null.x } catch (x) { e = x }\n\n({ get a() { throw e } }).a", "2:19");
        throws_at("\ntry { null.x } finally {\n String(1) }", "2:12");
        throws_at("\nlet o = { get a() {\n return null.b } };\no.a", "3:14");
    }

    #[cfg(feature = "embed")]
    #[test]
    fn values_that_are_no_errors() {
        use crate::interpreter::stack_trace::host::HostSource;
        let mut engine = Engine::new();
        let mut place = |text: &str| {
            let source = HostSource { text, name: "a.js", line: 10, column: 5, data: None };
            let script = engine.interp.compile_host_script(&source, false).ok().expect("a script");
            let thrown = engine.interp.run_host_script(&script).map(|_| ()).unwrap_err();
            let place = engine.interp.throw_place(&thrown).expect("a place");
            (place.function, place.file, place.line, place.column)
        };
        assert_eq!(place("throw 1"), (String::new(), "a.js".into(), 10, 5));
        assert_eq!(place("\n\n throw {}"), (String::new(), "a.js".into(), 12, 2));
        assert_eq!(place("function f() {\n throw 'x' }\nf()"), ("f".into(), "a.js".into(), 11, 2));
        assert_eq!(place("function g() { try {\n throw 2 } finally { String(3) } }\ng()"), ("g".into(), "a.js".into(), 11, 2));
    }
}
