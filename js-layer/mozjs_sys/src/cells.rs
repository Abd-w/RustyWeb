//! What Servo's pointers point to.
//!
//! Servo holds engine objects as `*mut JSObject` and `*mut JSString`, compares them by address and
//! reads an object's class through its first word. The engine's own handles are counted
//! references, so each object and string that Servo gets to see is given a cell that keeps it.
//! An object has one cell for as long as either side knows it.

use std::any::Any;
use std::cell::{Cell, OnceCell};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ptr;

use lumen_js::embed::{array_index, object_identity, units, RealmHandle, Value};

use crate::jsapi::JS::shadow::{BaseShape, Shape};
use crate::api::ProxyCell;
use crate::jsapi::{
    jsid, JSClass, JSJitInfo, JSObject, JSPrincipals, JSString, JS, JSCLASS_RESERVED_SLOTS_MASK, JSCLASS_RESERVED_SLOTS_SHIFT,
};
use crate::{jsid as ids, jsval};

pub const fn class(name: &'static std::ffi::CStr) -> JSClass {
    JSClass { name: name.as_ptr(), flags: 0, cOps: ptr::null(), spec: ptr::null(), ext: ptr::null(), oOps: ptr::null() }
}

/// The classes of the objects that Servo gave none.
static PLAIN_CLASS: JSClass = class(c"Object");
static FUNCTION_CLASS: JSClass = class(c"Function");

pub fn default_class(value: &Value) -> *const JSClass {
    if value.is_callable() { &FUNCTION_CLASS } else { &PLAIN_CLASS }
}

/// The part of an object that Servo reads itself (`mozjs::rust::get_object_class`).
struct ShapeCell {
    shape: Shape,
    base: BaseShape,
}

#[repr(C)]
pub struct ObjectCell {
    shape: *mut Shape,
    pub value: Value,
    pub slots: Vec<JS::Value>,
    /// What Servo attached to a native function of its own.
    pub jit_info: *const JSJitInfo,
    /// The bytes that Servo keeps for this object.
    pub associated: usize,
    /// What Servo noted on a promise.
    pub user_input: JS::PromiseUserInputEventHandlingState,
    /// What this crate keeps in the object. Script values in it would not be found: those belong
    /// into `slots`.
    pub held: Option<Box<dyn Any>>,
    /// Set if Servo defines what the object does.
    pub proxy: Option<Box<ProxyCell>>,
}

pub struct StringCell {
    pub value: Value,
    /// The UTF-16 code units, made when Servo first reads them.
    units: OnceCell<Vec<u16>>,
    /// Found by the collection that is running.
    pub marked: Cell<bool>,
    /// Kept for as long as the context.
    pub pinned: Cell<bool>,
}

impl StringCell {
    fn new(value: Value) -> Box<StringCell> {
        Box::new(StringCell { value, units: OnceCell::new(), marked: Cell::new(false), pinned: Cell::new(false) })
    }

    /// The string in the engine's encoding.
    pub fn text(&self) -> &str {
        match &self.value {
            Value::Str(s) => s.as_str(),
            _ => unreachable!("a string cell holds a string"),
        }
    }

    pub fn units(&self) -> &[u16] {
        self.units.get_or_init(|| units(self.text()))
    }

    /// Whether Servo is told that each character is one byte. True for ASCII only: the engine has
    /// no Latin-1 strings.
    pub fn is_narrow(&self) -> bool {
        self.text().is_ascii()
    }
}

/// `*mut JS::Symbol` and `*mut JS::BigInt` point to one of these.
pub struct ValueCell {
    pub value: Value,
    /// Found by the collection that is running.
    pub marked: Cell<bool>,
}

impl ValueCell {
    fn new(value: &Value) -> Box<ValueCell> {
        Box::new(ValueCell { value: value.clone(), marked: Cell::new(false) })
    }
}

/// A page's global object and what belongs to it. `*mut JS::Realm` points to one.
pub struct RealmCell {
    pub handle: RealmHandle,
    pub global: *mut JSObject,
    /// What scripts see in place of the global, if Servo gave it such an object.
    pub window_proxy: *mut JSObject,
    pub principals: *mut JSPrincipals,
    /// Traces what Servo's side of the global refers to.
    pub trace_global: crate::jsapi::JSTraceOp,
    /// Whether scripts still have to get accessors for the classes that Servo makes on demand.
    pub lacks_classes: bool,
}

/// Spreads the bits of an address. Every object that passes between a script and Servo is looked
/// up by its address, and scripts cannot choose those.
#[derive(Default)]
struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn write(&mut self, _bytes: &[u8]) {
        unreachable!("the keys are addresses");
    }

    fn write_usize(&mut self, address: usize) {
        self.0 = (address as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// The cells of one context.
#[derive(Default)]
pub struct Cells {
    objects: HashMap<usize, Box<ObjectCell>, BuildHasherDefault<AddressHasher>>,
    strings: Vec<Box<StringCell>>,
    /// Cells without a string, for the next ones. A script that reads text from the page makes a
    /// string for each read.
    spare_strings: Vec<Box<StringCell>>,
    atoms: HashMap<Box<str>, Box<StringCell>>,
    symbols: HashMap<u64, Box<ValueCell>>,
    bigints: Vec<Box<ValueCell>>,
    /// How many strings there may be before a collection is due.
    string_limit: usize,
    shapes: HashMap<(usize, usize), Box<ShapeCell>>,
}

/// `JSCLASS_RESERVED_SLOTS`: how many slots an object of `class` has for Servo.
fn slot_count(class: &JSClass) -> usize {
    (class.flags >> JSCLASS_RESERVED_SLOTS_SHIFT & JSCLASS_RESERVED_SLOTS_MASK) as usize
}

impl Cells {
    fn shape(&mut self, class: *const JSClass, realm: *mut JS::Realm) -> *mut Shape {
        let cell = self.shapes.entry((class as usize, realm as usize)).or_insert_with(|| {
            let mut cell = Box::new(ShapeCell {
                shape: Shape { base: ptr::null_mut(), immutableFlags: 0 },
                base: BaseShape { clasp: class, realm },
            });
            cell.shape.base = &mut cell.base;
            cell
        });
        &mut cell.shape
    }

    /// The cell of the object `value`, if Servo has seen it.
    pub fn known(&mut self, value: &Value) -> Option<*mut JSObject> {
        self.at(object_identity(value))
    }

    /// Give the object `value`, which has no cell yet, one of class `class`.
    ///
    /// Servo's classes are statics, or live as long as the program.
    pub fn new_object(&mut self, value: &Value, class: *const JSClass, realm: *mut JS::Realm) -> *mut JSObject {
        let shape = self.shape(class, realm);
        // SAFETY: see above.
        let slots = vec![jsval::UndefinedValue(); slot_count(unsafe { &*class })];
        let mut cell = Box::new(ObjectCell { shape, value: value.clone(), slots, jit_info: ptr::null(), associated: 0, user_input: JS::PromiseUserInputEventHandlingState::DontCare, held: None, proxy: None });
        let at = &mut *cell as *mut ObjectCell as *mut JSObject;
        let old = self.objects.insert(object_identity(value), cell);
        assert!(old.is_none(), "the object already has a class");
        at
    }

    /// The cell of the object with this identity, if Servo has seen it.
    pub fn at(&mut self, identity: usize) -> Option<*mut JSObject> {
        Some(&mut **self.objects.get_mut(&identity)? as *mut ObjectCell as *mut JSObject)
    }

    /// Let `a` and `b` exchange all that Servo knows of them, except for which object each one is.
    ///
    /// # Safety
    /// Both have live cells.
    pub unsafe fn exchange(&mut self, a: *mut JSObject, b: *mut JSObject) {
        let (a, b) = (a as *mut ObjectCell, b as *mut ObjectCell);
        ptr::swap(a, b);
        ptr::swap(&raw mut (*a).value, &raw mut (*b).value);
    }

    pub fn remove(&mut self, identity: usize) {
        self.objects.remove(&identity);
    }

    /// `realm` and all of its objects are gone.
    pub fn forget_realm(&mut self, realm: *mut JS::Realm) {
        self.shapes.retain(|(_, of), _| *of != realm as usize);
    }

    /// The end of a collection: free the strings and BigInts that it did not find.
    pub fn sweep(&mut self) {
        for mut cell in self.strings.extract_if(.., |cell| !cell.marked.take()) {
            cell.value = Value::Undefined;
            cell.units.take();
            if self.spare_strings.len() < Self::MIN_STRINGS {
                self.spare_strings.push(cell);
            }
        }
        self.atoms.retain(|_, cell| cell.marked.take() || cell.pinned.get());
        self.bigints.retain(|cell| cell.marked.take());
        self.string_limit = (self.strings.len() * 2).max(Self::MIN_STRINGS);
    }

    /// With fewer strings than this, a collection is not worth its time.
    const MIN_STRINGS: usize = 50_000;

    pub fn is_full(&self) -> bool {
        self.strings.len() > self.string_limit.max(Self::MIN_STRINGS)
    }

    /// All objects that Servo has seen.
    pub fn objects(&mut self) -> impl Iterator<Item = *mut ObjectCell> + '_ {
        self.objects.values_mut().map(|cell| &mut **cell as *mut ObjectCell)
    }

    pub fn string(&mut self, value: Value) -> *mut JSString {
        debug_assert!(matches!(value, Value::Str(_)));
        let mut cell = match self.spare_strings.pop() {
            Some(mut cell) => {
                cell.value = value;
                cell
            }
            None => StringCell::new(value),
        };
        let at = &mut *cell as *mut StringCell as *mut JSString;
        self.strings.push(cell);
        at
    }

    /// The one cell for `text` that property keys use. Equal keys have to be equal pointers.
    pub fn atom(&mut self, text: &str) -> *mut JSString {
        let cell = match self.atoms.get_mut(text) {
            Some(cell) => cell,
            None => self.atoms.entry(text.into()).or_insert_with(|| StringCell::new(Value::str(text))),
        };
        &mut **cell as *mut StringCell as *mut JSString
    }

    /// The cell of `value`, which is a symbol.
    pub fn symbol(&mut self, value: &Value) -> *mut JS::Symbol {
        let Value::Sym(data) = value else { unreachable!("a symbol") };
        let cell = self.symbols.entry(data.id).or_insert_with(|| ValueCell::new(value));
        &mut **cell as *mut ValueCell as *mut JS::Symbol
    }

    fn bigint(&mut self, value: &Value) -> *mut JS::BigInt {
        let mut cell = ValueCell::new(value);
        let at = &mut *cell as *mut ValueCell as *mut JS::BigInt;
        self.bigints.push(cell);
        at
    }

    /// The property key for a string: a number if it is an array index that fits.
    pub fn string_id(&mut self, text: &str) -> jsid {
        match array_index(text).and_then(|index| i32::try_from(index).ok()) {
            Some(index) => ids::IntId(index),
            None => ids::StringId(self.atom(text)),
        }
    }

    /// The property key for `key`: a string, a symbol or an array index.
    pub fn id(&mut self, key: &Value) -> jsid {
        match key {
            Value::Str(text) => self.string_id(text.as_str()),
            Value::Sym(_) => ids::SymbolId(self.symbol(key)),
            Value::Num(index) if *index <= i32::MAX as f64 => ids::IntId(*index as i32),
            Value::Num(index) => self.string_id(&index.to_string()),
            _ => unreachable!("a property key"),
        }
    }

    /// `value`, which is not an object, as Servo sees it.
    pub fn primitive(&mut self, value: &Value) -> JS::Value {
        match value {
            Value::Undefined | Value::Empty => jsval::UndefinedValue(),
            Value::Null => jsval::NullValue(),
            Value::Bool(b) => jsval::BooleanValue(*b),
            Value::Num(n) => number(*n),
            // SAFETY: the cells are alive.
            Value::Str(_) => jsval::StringValue(unsafe { &*self.string(value.clone()) }),
            Value::Sym(_) => jsval::SymbolValue(unsafe { &mut *self.symbol(value) }),
            Value::BigInt(_) => jsval::BigIntValue(unsafe { &mut *self.bigint(value) }),
            Value::Obj(_) => unreachable!("not a primitive value"),
        }
    }
}

/// A number as Servo sees it: whole numbers travel as integers, except -0.
pub fn number(n: f64) -> JS::Value {
    if n as i32 as f64 == n && (n != 0.0 || n.is_sign_positive()) {
        jsval::Int32Value(n as i32)
    } else {
        // One NaN: the others would read as values of another type.
        jsval::DoubleValue(if n.is_nan() { f64::NAN } else { n })
    }
}

/// The engine's value for one of Servo's.
///
/// # Safety
/// An object or a string in `value` has a live cell.
pub unsafe fn from_js(value: JS::Value) -> Value {
    if value.is_undefined() {
        Value::Undefined
    } else if value.is_null() {
        Value::Null
    } else if value.is_boolean() {
        Value::Bool(value.to_boolean())
    } else if value.is_int32() {
        Value::Num(value.to_int32() as f64)
    } else if value.is_double() {
        Value::Num(value.to_double())
    } else if value.is_string() {
        string_cell(value.to_string()).value.clone()
    } else if value.is_object() {
        object_value(value.to_object())
    } else if value.is_symbol() {
        (*(value.to_symbol() as *const ValueCell)).value.clone()
    } else if value.is_bigint() {
        (*(value.to_bigint() as *const ValueCell)).value.clone()
    } else {
        panic!("a value of the engine's private kinds: {:#x}", value.asBits_)
    }
}

/// # Safety
/// `string` has a live cell.
pub unsafe fn string_cell<'a>(string: *mut JSString) -> &'a StringCell {
    &*(string as *mut StringCell)
}

/// # Safety
/// `object` has a live cell or is null.
pub unsafe fn object_value(object: *mut JSObject) -> Value {
    if object.is_null() {
        return Value::Null;
    }
    (*(object as *mut ObjectCell)).value.clone()
}

/// What this crate keeps in `object`, if it is a `T`.
///
/// # Safety
/// `object` has a live cell or is null.
pub unsafe fn held<'a, T: 'static>(object: *mut JSObject) -> Option<&'a T> {
    (*(object as *mut ObjectCell).as_ref()?.held.as_ref()?).downcast_ref()
}

/// The engine's value for a property key.
///
/// # Safety
/// A string or a symbol in `id` has a live cell.
pub unsafe fn key(id: jsid) -> Value {
    if id.is_int() {
        Value::Num(id.to_int() as f64)
    } else if id.is_symbol() {
        (*(id.to_symbol() as *const ValueCell)).value.clone()
    } else {
        assert!(id.is_string(), "a property key");
        string_cell(id.to_string()).value.clone()
    }
}

/// The class of an object.
///
/// # Safety
/// `object` has a live cell.
pub unsafe fn class_of(object: *mut JSObject) -> *const JSClass {
    (*(*(*(object as *mut ObjectCell)).shape).base).clasp
}

/// The realm of an object.
///
/// # Safety
/// `object` has a live cell.
pub unsafe fn realm_of(object: *mut JSObject) -> *mut JS::Realm {
    (*(*(*(object as *mut ObjectCell)).shape).base).realm
}
