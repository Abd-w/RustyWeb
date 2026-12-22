//! What Servo's pointers point to.
//!
//! Servo holds engine objects as `*mut JSObject` and `*mut JSString`, compares them by address and
//! reads an object's class through its first word. The engine's own handles are counted
//! references, so each object and string that Servo gets to see is given a cell that keeps it.
//! An object has one cell for as long as either side knows it.

use std::collections::HashMap;
use std::ptr;

use lumen_js::embed::{object_identity, RealmHandle, Value};

use crate::jsapi::JS::shadow::{BaseShape, Shape};
use crate::jsapi::{JSClass, JSObject, JSString, JS, JSCLASS_RESERVED_SLOTS_MASK, JSCLASS_RESERVED_SLOTS_SHIFT};
use crate::jsval;

/// The class of every object that Servo gave none.
static PLAIN_CLASS: JSClass = JSClass {
    name: c"Object".as_ptr(),
    flags: 0,
    cOps: ptr::null(),
    spec: ptr::null(),
    ext: ptr::null(),
    oOps: ptr::null(),
};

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
}

pub struct StringCell {
    pub value: Value,
}

/// A page's global object and what belongs to it. `*mut JS::Realm` points to one.
pub struct RealmCell {
    pub handle: RealmHandle,
    pub global: *mut JSObject,
}

/// The cells of one context.
#[derive(Default)]
pub struct Cells {
    // TODO: cells are only freed with their context. They have to be traced from Servo's roots.
    objects: HashMap<usize, Box<ObjectCell>>,
    strings: Vec<Box<StringCell>>,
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

    /// The cell of `value`, which is an object.
    pub fn object(&mut self, value: &Value, realm: *mut JS::Realm) -> *mut JSObject {
        let key = object_identity(value);
        if let Some(cell) = self.objects.get_mut(&key) {
            return &mut **cell as *mut ObjectCell as *mut JSObject;
        }
        self.new_object(value, &PLAIN_CLASS, realm)
    }

    /// Give the object `value`, which has no cell yet, one of class `class`.
    ///
    /// Servo's classes are statics, or live as long as the program.
    pub fn new_object(&mut self, value: &Value, class: *const JSClass, realm: *mut JS::Realm) -> *mut JSObject {
        let shape = self.shape(class, realm);
        // SAFETY: see above.
        let slots = vec![jsval::UndefinedValue(); slot_count(unsafe { &*class })];
        let mut cell = Box::new(ObjectCell { shape, value: value.clone(), slots });
        let at = &mut *cell as *mut ObjectCell as *mut JSObject;
        let old = self.objects.insert(object_identity(value), cell);
        assert!(old.is_none(), "the object already has a class");
        at
    }

    fn string(&mut self, value: &Value) -> *mut JSString {
        let mut cell = Box::new(StringCell { value: value.clone() });
        let at = &mut *cell as *mut StringCell as *mut JSString;
        self.strings.push(cell);
        at
    }

    /// `value` as Servo sees it.
    pub fn to_js(&mut self, value: &Value, realm: *mut JS::Realm) -> JS::Value {
        match value {
            Value::Undefined | Value::Empty => jsval::UndefinedValue(),
            Value::Null => jsval::NullValue(),
            Value::Bool(b) => jsval::BooleanValue(*b),
            // Whole numbers travel as integers, except -0.
            Value::Num(n) if *n as i32 as f64 == *n && (*n != 0.0 || n.is_sign_positive()) => {
                jsval::Int32Value(*n as i32)
            }
            // One NaN: the others would read as values of another type.
            Value::Num(n) => jsval::DoubleValue(if n.is_nan() { f64::NAN } else { *n }),
            Value::Str(_) => {
                let cell = self.string(value);
                // SAFETY: the cell was just made.
                jsval::StringValue(unsafe { &*cell })
            }
            Value::Obj(_) => jsval::ObjectValue(self.object(value, realm)),
            Value::Sym(_) => crate::api::missing("symbols outside the engine"),
            Value::BigInt(_) => crate::api::missing("BigInts outside the engine"),
        }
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
        (*(value.to_string() as *mut StringCell)).value.clone()
    } else if value.is_object() {
        (*(value.to_object() as *mut ObjectCell)).value.clone()
    } else {
        crate::api::missing("symbols and BigInts from outside the engine")
    }
}

/// The realm of an object.
///
/// # Safety
/// `object` has a live cell.
pub unsafe fn realm_of(object: *mut JSObject) -> *mut JS::Realm {
    (*(*(*(object as *mut ObjectCell)).shape).base).realm
}
