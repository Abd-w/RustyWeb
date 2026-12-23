//! A compiled module with its bytes: Wasmtime does not tell about custom sections or the numbers of
//! functions.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use wasmtime::{ExternType, FuncType, Module, Mutability};

use crate::exceptions;
use crate::machine::engine;
use crate::strings;
use crate::values;

/// A compiled module. It can go to another thread, and copies share the code.
#[derive(Clone)]
pub struct Compiled {
    pub(crate) module: Module,
    bytes: Arc<[u8]>,
    options: Arc<Options>,
}

/// `WebAssemblyCompileOptions`: what a module gets without a script's import object. The names are
/// in the engine's form.
#[derive(Clone, Default, PartialEq)]
pub struct Options {
    /// The sets of functions: `js-string`, and names that we do not know, which count for nothing.
    pub builtins: Vec<String>,
    /// The name of the module whose globals are strings, each its own name.
    pub string_constants: Option<String>,
}

/// An import: its module, its name and its type.
pub(crate) type Import = (String, String, ExternType);

/// Where an import comes from.
pub(crate) enum Source {
    Script,
    /// A function of [`strings`].
    Builtin,
    /// The import's name.
    Constant,
}

impl Options {
    fn source(&self, (module, name, _): &Import) -> Source {
        if self.string_constants.as_ref() == Some(module) {
            Source::Constant
        } else if module == strings::MODULE && self.builtins.iter().any(|set| set == strings::SET) && strings::signature(name).is_some() {
            Source::Builtin
        } else {
            Source::Script
        }
    }

    /// Check what the module wants of us.
    fn check(&self, module: &Module) -> Result<(), String> {
        if (1..self.builtins.len()).any(|at| self.builtins[..at].contains(&self.builtins[at])) {
            return Err("a set of built-in functions is named twice".into());
        }
        for import in imports(module) {
            let (module, name, ty) = &import;
            let fits = match self.source(&import) {
                Source::Script => true,
                Source::Builtin => {
                    let ours = strings::signature(name).expect("a built-in function");
                    ty.func().is_some_and(|wanted| FuncType::eq(&ours, wanted))
                }
                Source::Constant => {
                    ty.global().is_some_and(|ty| ty.mutability() == Mutability::Const && strings::constant().matches(ty.content()))
                }
            };
            if !fits {
                return Err(format!("the built-in import \"{module}\" \"{name}\" has another type"));
            }
        }
        Ok(())
    }
}

fn imports(module: &Module) -> impl Iterator<Item = Import> + '_ {
    module.imports().map(|import| (values::name(import.module()), values::name(import.name()), import.ty()))
}

static SHARED: Mutex<VecDeque<(u64, Compiled)>> = Mutex::new(VecDeque::new());

impl Compiled {
    /// Compile a module, or say what is wrong with it.
    pub fn new(bytes: &[u8], options: &Options) -> Result<Compiled, String> {
        let module = Module::from_binary(engine(), bytes).or_else(|error| match modern(bytes, &error) {
            Some(modern) => Module::from_binary(engine(), &modern),
            None => Err(error),
        });
        let module = module.map_err(|error| format!("{error:#}"))?;
        options.check(&module)?;
        Ok(Compiled { module, bytes: bytes.into(), options: options.clone().into() })
    }

    /// The module's own bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// What it was compiled with.
    pub fn options(&self) -> &Options {
        &self.options
    }

    /// The imports, and where each comes from.
    pub(crate) fn imports(&self) -> impl Iterator<Item = (Import, Source)> + '_ {
        imports(&self.module).map(|import| {
            let source = self.options.source(&import);
            (import, source)
        })
    }

    /// Remember the module for [`Compiled::shared`], for a while. Another thread can then have it
    /// without compiling it again.
    pub fn share(&self) -> u64 {
        let mut shared = SHARED.lock().unwrap();
        if let Some((number, _)) = shared.iter().find(|(_, module)| Module::same(&module.module, &self.module) && module.options == self.options) {
            return *number;
        }
        let number = shared.back().map_or(1, |(last, _)| last + 1);
        shared.push_back((number, self.clone()));
        if shared.len() > 16 {
            shared.pop_front();
        }
        number
    }

    /// The module that [`Compiled::share`] numbered, if it is still remembered.
    pub fn shared(number: u64) -> Option<Compiled> {
        SHARED.lock().unwrap().iter().find(|(of, _)| *of == number).map(|(_, module)| module.clone())
    }

    pub(crate) fn is_valid(bytes: &[u8], options: &Options) -> bool {
        if *options != Options::default() {
            // Wasmtime does not tell the types of a module that it only checks.
            return Compiled::new(bytes, options).is_ok();
        }
        let valid = Module::validate(engine(), bytes);
        valid.or_else(|error| modern(bytes, &error).map_or(Err(error), |modern| Module::validate(engine(), &modern))).is_ok()
    }

    /// The contents of the custom sections called `name`, in the engine's form of it.
    pub(crate) fn custom_sections(&self, name: &str) -> Vec<&[u8]> {
        let named = |body| {
            let mut reader = Reader(body);
            let found = std::str::from_utf8(reader.name()?).ok()?;
            (values::name(found) == name).then_some(reader.0)
        };
        self.sections().filter(|(id, _)| *id == 0).filter_map(|(_, body)| named(body)).collect()
    }

    /// The numbers of the exported functions, in the order of the exports.
    pub(crate) fn exported_functions(&self) -> Vec<u32> {
        let read = |body| {
            let mut reader = Reader(body);
            let mut functions = Vec::new();
            for _ in 0..reader.number()? {
                reader.name()?;
                let kind = reader.byte()?;
                let index = reader.number()?;
                if kind == 0 {
                    functions.push(index);
                }
            }
            Some(functions)
        };
        self.sections().find(|(id, _)| *id == 7).and_then(|(_, body)| read(body)).unwrap_or_default()
    }

    /// The sections, by number. The module is valid, so there are no errors to tell of.
    fn sections(&self) -> impl Iterator<Item = (u8, &[u8])> {
        let mut reader = Reader(self.bytes.get(8..).unwrap_or_default());
        std::iter::from_fn(move || {
            let id = reader.byte()?;
            let length = reader.number()?;
            Some((id, reader.take(length as usize)?))
        })
    }
}

/// The module in the form that Wasmtime runs, if `error` is about the first form of exceptions.
fn modern(bytes: &[u8], error: &wasmtime::Error) -> Option<Vec<u8>> {
    // It has no code of its own.
    if !format!("{error:#}").contains("legacy_exceptions") {
        return None;
    }
    exceptions::modernize(bytes).ok()
}

/// The rest of the bytes to read.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(length)?;
        self.0 = rest;
        Some(taken)
    }

    fn byte(&mut self) -> Option<u8> {
        self.take(1).map(|bytes| bytes[0])
    }

    /// An unsigned LEB128 number.
    fn number(&mut self) -> Option<u32> {
        let mut number = 0;
        for shift in (0..35).step_by(7) {
            let byte = self.byte()?;
            number |= u32::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Some(number);
            }
        }
        None
    }

    fn name(&mut self) -> Option<&'a [u8]> {
        let length = self.number()?;
        self.take(length as usize)
    }
}
