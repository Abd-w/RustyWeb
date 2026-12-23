//! What a host needs from the built-in objects, such as the layer under Servo: the operations of
//! the specification on the objects themselves, whatever a script did to their prototypes.

use std::rc::Rc;

use lumen_common::buffer::ByteStore;

use crate::builtins::collection_data::{CollectionData, CollectionKind};
use crate::eval::Hint;
use crate::interpreter::{abrupt_value, shared_mem_get, Interp};
use crate::value::{Exotic, Gc, NativeFn, Object, TaKind, Value};

/// The type that ToPrimitive is asked for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PrimitiveHint {
    Default,
    Number,
    String,
}

/// The part of a buffer that a TypedArray or a DataView shows.
pub struct BufferView {
    /// `None` for a DataView.
    pub kind: Option<TaKind>,
    pub buffer: Value,
    /// Zero, like the length, when the buffer is detached or has become too small.
    pub byte_offset: usize,
    pub byte_length: usize,
}

/// The memory of a buffer. It moves when a script resizes the buffer.
#[derive(Clone, Copy)]
pub struct BufferMemory {
    pub address: *mut u8,
    pub length: usize,
    /// Other threads may be using it.
    pub shared: bool,
}

/// SameValue.
pub fn same_value(a: &Value, b: &Value) -> bool {
    crate::builtins::same_value_pub(a, b)
}

/// Whether `text` is an IdentifierName.
pub fn is_identifier(text: &str) -> bool {
    crate::lexer::is_identifier(text)
}

/// The BigInt with this sign and these 64-bit digits, the lowest first.
pub fn bigint_from_words(negative: bool, words: Vec<u64>) -> Value {
    Value::BigInt(crate::bigint::JsBigInt::from_words(negative, words))
}

fn identity(value: &Value) -> usize {
    crate::embed_clone::object_identity(value)
}

fn string(value: &Value) -> &crate::lstr::LStr {
    let Value::Str(text) = value else { panic!("not a string") };
    text
}

impl Interp {
    /// Give the realm an error class of the host's, such as `WebAssembly.LinkError`, and return its
    /// constructor: it works as the built-in ones do, called without `new` too. `construct` calls
    /// [`Interp::construct_error`] with the same name. [`Interp::make_error`] knows the class then.
    pub fn new_error_class(&mut self, name: &'static str, construct: NativeFn) -> Value {
        crate::builtins::host_error_class(self, name, construct)
    }

    /// What the constructor of error class `kind` does ([`Interp::new_error_class`]).
    pub fn construct_error(&mut self, kind: &str, args: &[Value]) -> Result<Value, Value> {
        crate::builtins::construct_error(self, kind, args)
    }

    /// Make `object` an error to `Error.isError`, with the stack as of now.
    pub fn make_into_error(&mut self, object: &Value) {
        let stack = self.capture_trace(None);
        if let Value::Obj(object) = object {
            object.borrow_mut().set_exotic(Exotic::Error, Some(stack));
        }
    }

    /// ToBigInt: numbers throw.
    pub fn coerce_bigint(&mut self, value: &Value) -> Result<Value, Value> {
        self.to_bigint(value).map(Value::BigInt).map_err(abrupt_value)
    }

    /// The number of UTF-16 units of the string `text`; no other value may be given to this and to
    /// the functions below.
    pub fn string_length(&mut self, text: &Value) -> usize {
        self.str_len(string(text))
    }

    /// Unit `at` of `text`.
    pub fn string_unit(&mut self, text: &Value, at: usize) -> Option<u16> {
        self.unit_at(string(text), at)
    }

    /// All units of `text`.
    pub fn string_units(&self, text: &Value) -> Vec<u16> {
        crate::jstr::units(string(text))
    }

    /// Units `from` to `to` of `text`, which it has.
    pub fn string_slice(&mut self, text: &Value, from: usize, to: usize) -> Value {
        self.unit_slice(string(text), from, to)
    }

    /// The strings one after the other, unless that is too long.
    pub fn string_concat(&mut self, parts: &[Value]) -> Option<Value> {
        crate::bytecode::concat_strs(self, parts).ok()
    }

    /// The order of `<` on strings.
    pub fn string_compare(&self, a: &Value, b: &Value) -> std::cmp::Ordering {
        crate::jstr::cmp_units(string(a), string(b))
    }

    /// The string of one unit.
    pub fn string_from_unit(&mut self, unit: u16) -> Value {
        Value::Str(self.unit_lstr(unit))
    }

    /// `JSON.stringify`: a string, or undefined.
    pub fn json_stringify(&mut self, value: Value, replacer: Value, space: Value) -> Result<Value, Value> {
        crate::builtins::json::stringify(self, &[value, replacer, space])
    }

    /// ToPrimitive.
    pub fn to_primitive_value(&mut self, value: &Value, hint: PrimitiveHint) -> Result<Value, Value> {
        let hint = match hint {
            PrimitiveHint::Default => Hint::Default,
            PrimitiveHint::Number => Hint::Number,
            PrimitiveHint::String => Hint::String,
        };
        self.to_primitive(value, hint).map_err(abrupt_value)
    }

    /// Whether `value` is the `arguments` of a function.
    pub fn is_arguments_object(&self, value: &Value) -> bool {
        value.as_obj().is_some_and(|object| matches!(object.borrow().exotic, Exotic::Arguments))
    }

    /// GetIterator: the iterator and its `next`, or `None` if `value` has no iterator method.
    pub fn open_iterator(&mut self, value: &Value) -> Result<Option<(Value, Value)>, Value> {
        if !matches!(value, Value::Str(_)) {
            let key = crate::builtins::well_known_key(self, "iterator").expect("a well-known symbol");
            let method = self.get_member(value, &key).map_err(abrupt_value)?;
            if matches!(method, Value::Undefined | Value::Null) {
                return Ok(None);
            }
            if !method.is_callable() {
                return Err(self.make_error("TypeError", "the iterator method is not a function"));
            }
            return self.get_iterator_from_method(value, method).map(Some).map_err(abrupt_value);
        }
        self.get_iterator(value).map(Some).map_err(abrupt_value)
    }

    /// IteratorStepValue.
    pub fn next_of_iterator(&mut self, iterator: &Value, next: &Value) -> Result<Option<Value>, Value> {
        self.iterator_step(iterator, next).map_err(abrupt_value)
    }

    /// The matches of `regexp` in `text`, searched from the UTF-16 unit `start`: the whole match
    /// and then each group, as ranges of UTF-16 units. Neither `lastIndex` nor what `RegExp.$1`
    /// shows changes.
    #[allow(clippy::type_complexity)]
    pub fn regexp_find(
        &mut self,
        regexp: &Value,
        text: &str,
        start: usize,
    ) -> Result<Option<Vec<Option<(usize, usize)>>>, Value> {
        let Some(program) = self.regexps.get(&identity(regexp)).cloned() else {
            return Err(self.make_error("TypeError", "not a regular expression"));
        };
        let text = self.re_text(program.unicode, &text.into());
        if start > text.unit_index(text.len()) {
            return Ok(None);
        }
        let found = program
            .exec_text_shared(&text, text.elem_at_unit(start))
            .map_err(|e| crate::builtins::regexp::backtrack_error(self, e))?;
        let units = |(a, b)| (text.unit_index(a), text.unit_index(b));
        Ok(found.map(|spans| spans.iter().map(|span| span.map(units)).collect()))
    }

    /// How many entries a Map or a Set has.
    pub fn collection_size(&self, value: &Value) -> Option<usize> {
        self.map_data.get(&identity(value)).map(|data| data.len())
    }

    pub fn new_weak_map(&mut self) -> Value {
        let object = Object::new(self.extra_protos.get("WeakMap").cloned());
        self.gc_pin(&object);
        self.map_data.insert(Gc::as_ptr(&object) as usize, CollectionData::new(CollectionKind::WeakMap));
        Value::Obj(object)
    }

    pub fn is_weak_map(&self, value: &Value) -> bool {
        self.map_data.get(&identity(value)).is_some_and(|data| data.kind() == CollectionKind::WeakMap)
    }

    /// The value for `key`, or undefined.
    pub fn weak_map_get(&self, map: &Value, key: &Value) -> Value {
        self.map_data.get(&identity(map)).and_then(|data| data.lookup(key)).unwrap_or(Value::Undefined)
    }

    /// Whether `key` can be a key; if so it now has `value`.
    pub fn weak_map_set(&mut self, map: &Value, key: Value, value: Value) -> bool {
        if !crate::builtins::can_be_held_weakly(self, &key) {
            return false;
        }
        if let Some(data) = self.map_data.get_mut(&identity(map)) {
            data.insert(key, value);
        }
        true
    }

    /// `value` as a TypedArray or a DataView.
    pub fn buffer_view(&self, value: &Value) -> Option<BufferView> {
        use crate::embed_clone::CloneBrand;
        let (kind, buffer, byte_offset, byte_length) = match self.clone_brand(value) {
            CloneBrand::TypedArray { kind, buffer, byte_offset, length } => {
                (Some(kind), buffer, byte_offset, length.map(|n| n * kind.elsize()))
            }
            CloneBrand::DataView { buffer, byte_offset, byte_length } => (None, buffer, byte_offset, byte_length),
            _ => return None,
        };
        Some(match byte_length {
            Some(byte_length) => BufferView { kind, buffer, byte_offset, byte_length },
            None => BufferView { kind, buffer, byte_offset: 0, byte_length: 0 },
        })
    }

    /// The memory of an ArrayBuffer or a SharedArrayBuffer, or `None` for anything else and for a
    /// detached one.
    pub fn buffer_memory(&mut self, buffer: &Value) -> Option<BufferMemory> {
        let id = identity(buffer);
        if let Some(shared) = self.shared_buffers.get(&id) {
            let memory = shared_mem_get(*shared)?;
            let mut bytes = memory.lock().unwrap();
            return Some(BufferMemory { address: bytes.as_mut_ptr(), length: bytes.len(), shared: true });
        }
        let store = self.array_buffers.get(&id)?;
        Some(BufferMemory { address: store.as_ptr_escaping(), length: store.len(), shared: false })
    }

    /// A new ArrayBuffer, which can grow to `limit` bytes if that is given.
    pub fn new_array_buffer(&mut self, bytes: Vec<u8>, limit: Option<usize>) -> Value {
        match limit {
            None => self.make_array_buffer_from(bytes),
            Some(limit) => {
                let store = ByteStore::new(bytes).with_max_len(limit);
                self.make_array_buffer_from_store(Rc::new(store))
            }
        }
    }

    /// How many bytes an ArrayBuffer can grow to, or `None` if its size is fixed.
    pub fn array_buffer_limit(&self, buffer: &Value) -> Option<usize> {
        let store = self.array_buffers.get(&identity(buffer))?;
        store.is_resizable().then(|| store.max_len())
    }

    /// Detach an ArrayBuffer and return its bytes, or throw if it has to stay.
    pub fn take_buffer_bytes(&mut self, buffer: &Value) -> Result<Vec<u8>, Value> {
        let id = identity(buffer);
        let free = self.array_buffers.get(&id).is_some_and(|store| !store.is_readonly() && store.can_detach());
        if !free || self.shared_buffers.contains_key(&id) {
            return Err(self.make_error("TypeError", "the buffer cannot be detached"));
        }
        let store = self.array_buffers.remove(&id).expect("an attached buffer");
        store.detach().map_err(|_| self.make_error("TypeError", "the buffer is in use"))
    }

    /// `value` as program text, for people to read.
    pub fn source_of(&mut self, value: &Value) -> String {
        match value {
            Value::Undefined | Value::Empty => "(void 0)".into(),
            Value::Str(text) => lumen_common::json::json_string(text),
            Value::Num(n) if *n == 0.0 && n.is_sign_negative() => "-0".into(),
            Value::Sym(symbol) => match &symbol.description {
                Some(text) => format!("Symbol({})", lumen_common::json::json_string(text)),
                None => "Symbol()".into(),
            },
            Value::Obj(_) if value.is_callable() => format!("({})", self.function_source_text(value)),
            Value::Obj(_) => {
                let text = self.console_format(std::slice::from_ref(value));
                format!("({})", text.as_deref().unwrap_or("{}"))
            }
            Value::BigInt(_) => format!("{}n", self.to_string(value).map(|text| text.to_string()).unwrap_or_default()),
            _ => self.to_string(value).map(|text| text.to_string()).unwrap_or_default(),
        }
    }
}
