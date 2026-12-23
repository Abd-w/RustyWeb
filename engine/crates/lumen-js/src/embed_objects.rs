//! The object operations of the specification for hosts that hold engine values directly, such as
//! the layer under Servo. None of them reads anything that a script could have replaced.

use crate::builtins::reflect;
use crate::interpreter::{abrupt_value, Interp};
use crate::value::{Exotic, Gc, Property, Value};

/// A property descriptor. A field that is `None` is absent.
#[derive(Clone, Default)]
pub struct Descriptor {
    pub value: Option<Value>,
    pub writable: Option<bool>,
    pub get: Option<Value>,
    pub set: Option<Value>,
    pub enumerable: Option<bool>,
    pub configurable: Option<bool>,
}

/// Marks an object whose prototype cannot be changed. Scripts do not see it.
pub(crate) const FIXED_PROTOTYPE_SLOT: &str = "#\u{0}fixed-prototype";

impl Interp {
    /// ToPropertyDescriptor.
    pub fn descriptor_of(&mut self, object: &Value) -> Result<Descriptor, Value> {
        crate::builtins::to_descriptor(self, object)
    }

    /// [[GetPrototypeOf]].
    pub fn reflect_get_prototype_of(&mut self, target: &Value) -> Result<Value, Value> {
        crate::builtins::js_get_prototype_of(self, target)
    }

    /// Keep the prototype that `target` has now, as `Object.prototype` does.
    pub fn fix_prototype(&mut self, target: &Value) {
        if let Some(object) = target.as_obj() {
            let mark = Property::data(Value::Undefined, false, false, false);
            object.borrow_mut().props.insert(FIXED_PROTOTYPE_SLOT, mark);
        }
    }

    pub fn has_fixed_prototype(&self, target: &Value) -> bool {
        target.as_obj().is_some_and(|object| object.borrow().props.contains(FIXED_PROTOTYPE_SLOT))
    }

    /// FromPropertyDescriptor.
    pub fn descriptor_object(&self, descriptor: &Descriptor) -> Value {
        let object = self.new_object();
        let flag = |b: Option<bool>| b.map(Value::Bool);
        for (name, value) in [
            ("value", descriptor.value.clone()),
            ("writable", flag(descriptor.writable)),
            ("get", descriptor.get.clone()),
            ("set", descriptor.set.clone()),
            ("enumerable", flag(descriptor.enumerable)),
            ("configurable", flag(descriptor.configurable)),
        ] {
            if let Some(value) = value {
                object.borrow_mut().props.insert(name, Property::data(value, true, true, true));
            }
        }
        Value::Obj(object)
    }

    /// [[DefineOwnProperty]]: whether the object accepted it.
    pub fn define_own(&mut self, target: &Value, key: &Value, descriptor: &Descriptor) -> Result<bool, Value> {
        if self.define_new(target, key, descriptor) {
            return Ok(true);
        }
        let descriptor = self.descriptor_object(descriptor);
        self.reflect_define_property(target, key, &descriptor)
    }

    /// Define a property that a plain object does not have yet, as when a host makes its classes.
    /// `false`: it is not that simple, and nothing happened.
    fn define_new(&mut self, target: &Value, key: &Value, descriptor: &Descriptor) -> bool {
        let (Value::Obj(object), Value::Str(name)) = (target, key) else { return false };
        let name = name.as_str();
        let plain = {
            let object = object.borrow();
            matches!(object.exotic, Exotic::None)
                && object.ic_plain.get()
                && object.extensible
                && !object.props.is_marked_proto()
                && !object.props.contains(name)
        };
        // Names that the engine writes in a way of its own, and the keys of symbols.
        if !plain || self.is_window_proxy(object) || name.starts_with(['#', '\0']) || !self.deferred_ns.is_empty() {
            return false;
        }
        let flag = |b: Option<bool>| b.unwrap_or(false);
        let (enumerable, configurable) = (flag(descriptor.enumerable), flag(descriptor.configurable));
        let property = if descriptor.get.is_some() || descriptor.set.is_some() {
            let function = |f: &Option<Value>| f.clone().filter(|f| !matches!(f, Value::Undefined));
            Property::accessor_prop(function(&descriptor.get), function(&descriptor.set), enumerable, configurable)
        } else {
            let value = descriptor.value.clone().unwrap_or(Value::Undefined);
            Property::data(value, flag(descriptor.writable), enumerable, configurable)
        };
        crate::embed_convert::retain_identity_receiver(self, target);
        object.borrow_mut().props.insert(name, property);
        true
    }

    /// [[GetOwnProperty]].
    pub fn get_own(&mut self, target: &Value, key: &Value) -> Result<Option<Descriptor>, Value> {
        let object = self.reflect_get_own_property_descriptor(target, key)?;
        let Some(object) = object.as_obj() else { return Ok(None) };
        // The object is new and plain, so its own properties are all there is to read.
        let object = object.borrow();
        let field = |name: &str| object.props.get(name).map(|p| p.value());
        let flag = |name: &str| field(name).map(|v| matches!(v, Value::Bool(true)));
        Ok(Some(Descriptor {
            value: field("value"),
            writable: flag("writable"),
            get: field("get"),
            set: field("set"),
            enumerable: flag("enumerable"),
            configurable: flag("configurable"),
        }))
    }

    /// [[Set]]: whether the object accepted the value.
    pub fn reflect_set(&mut self, target: &Value, key: &Value, value: Value, receiver: &Value) -> Result<bool, Value> {
        if let (Value::Obj(object), Value::Str(name)) = (target, key) {
            // A lazy global is an accessor until it is made, which must not take the value.
            if Gc::ptr_eq(object, &self.global) {
                self.materialize_lazy_globals(object, Some(name.as_str()))?;
            }
        }
        let done = reflect::reflect_set(self, Value::Undefined, &[target.clone(), key.clone(), value, receiver.clone()])?;
        Ok(matches!(done, Value::Bool(true)))
    }

    /// [[Delete]]: whether the property is gone.
    pub fn reflect_delete(&mut self, target: &Value, key: &Value) -> Result<bool, Value> {
        let done = reflect::reflect_delete(self, Value::Undefined, &[target.clone(), key.clone()])?;
        Ok(matches!(done, Value::Bool(true)))
    }

    /// [[Construct]] with an explicit `new.target`.
    pub fn construct_for(&mut self, callee: &Value, args: &[Value], new_target: &Value) -> Result<Value, Value> {
        self.construct_nt(callee.clone(), args, new_target.clone()).map_err(abrupt_value)
    }

    /// The prototype that the active realm gives to new objects of a kind: `"Object"`,
    /// `"Function"`, `"Array"`, an error's name, or a name in the engine's own table.
    pub fn intrinsic_prototype(&self, kind: &str) -> Option<Value> {
        let proto = match kind {
            "Object" => &self.object_proto,
            "Function" => &self.function_proto,
            "Array" => &self.array_proto,
            "String" => &self.string_proto,
            _ => self.error_protos.get(kind).or_else(|| self.extra_protos.get(kind))?,
        };
        Some(Value::Obj(proto.clone()))
    }

    /// Make a function made by [`Interp::new_native_fn`] usable with `new`.
    pub fn mark_constructor(&self, function: &Value) {
        if let Some(object) = function.as_obj() {
            object.borrow_mut().is_constructor = true;
        }
    }
}
