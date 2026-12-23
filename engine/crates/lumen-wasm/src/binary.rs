//! A compiled module with its bytes: Wasmtime does not tell about custom sections or the numbers of
//! functions.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use wasmtime::Module;

use crate::exceptions;
use crate::machine::engine;
use crate::values;

/// A compiled module. It can go to another thread, and copies share the code.
#[derive(Clone)]
pub struct Compiled {
    pub(crate) module: Module,
    bytes: Arc<[u8]>,
}

static SHARED: Mutex<VecDeque<(u64, Compiled)>> = Mutex::new(VecDeque::new());

impl Compiled {
    /// Compile a module, or say what is wrong with it.
    pub fn new(bytes: &[u8]) -> Result<Compiled, String> {
        let module = Module::from_binary(engine(), bytes).or_else(|error| match modern(bytes, &error) {
            Some(modern) => Module::from_binary(engine(), &modern),
            None => Err(error),
        });
        let module = module.map_err(|error| format!("{error:#}"))?;
        Ok(Compiled { module, bytes: bytes.into() })
    }

    /// The module's own bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Remember the module for [`Compiled::shared`], for a while. Another thread can then have it
    /// without compiling it again.
    pub fn share(&self) -> u64 {
        let mut shared = SHARED.lock().unwrap();
        if let Some((number, _)) = shared.iter().find(|(_, module)| Module::same(&module.module, &self.module)) {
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

    pub(crate) fn is_valid(bytes: &[u8]) -> bool {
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
