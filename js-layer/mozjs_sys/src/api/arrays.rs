//! Arrays and iteration.

use lumen_js::embed::{CloneBrand, Value};

use crate::cells::{from_js, object_value};
use crate::context::Cx;
use crate::jsapi::{JSContext, JSObject, JS};
use crate::jsval::{ObjectValue, UndefinedValue};

use super::objects::arguments;
use super::properties::store;

pub unsafe fn NewArrayObject(cx: *mut JSContext, contents: *const JS::HandleValueArray) -> *mut JSObject {
    let (cx, items) = (Cx::of(cx), arguments(contents));
    let array = cx.with(|ctx| ctx.make_array(items));
    cx.object(&array)
}

pub unsafe fn NewArrayObject1(cx: *mut JSContext, length: usize) -> *mut JSObject {
    let cx = Cx::of(cx);
    let array = cx.with(|ctx| ctx.make_array(Vec::new()));
    let made = cx.object(&array);
    // An array without elements that only has its length.
    if length != 0 && !set_length(cx, &array, length as f64) {
        return std::ptr::null_mut();
    }
    made
}

unsafe fn set_length(cx: Cx, array: &Value, length: f64) -> bool {
    let done = cx.with(|ctx| ctx.reflect_set(array, &Value::str("length"), Value::Num(length), array));
    cx.check(done).is_some()
}

pub unsafe fn SetArrayLength(cx: *mut JSContext, object: JS::Handle<*mut JSObject>, length: u32) -> bool {
    set_length(Cx::of(cx), &object_value(*object), length as f64)
}

/// The length of an array or of an object that looks like one.
pub unsafe fn GetArrayLength(cx: *mut JSContext, object: JS::Handle<*mut JSObject>, length: *mut u32) -> bool {
    let (cx, object) = (Cx::of(cx), object_value(*object));
    let found = cx.with(|ctx| {
        let value = ctx.reflect_get(&object, &Value::str("length"), &object)?;
        ctx.coerce_number(&value)
    });
    // ToLength, and then the part that fits.
    let found = found.map(|n| if n.is_nan() || n <= 0.0 { 0 } else { n.min(9007199254740991.0) as u64 as u32 });
    store(cx, found, length)
}

/// Whether `value` is an array, but not a proxy of one.
pub unsafe fn IsArrayObject(cx: *mut JSContext, value: JS::Handle<JS::Value>, is_array: *mut bool) -> bool {
    let (cx, value) = (Cx::of(cx), from_js(*value));
    *is_array = matches!(cx.engine().clone_brand(&value), CloneBrand::Array);
    true
}

/// Begin to iterate over `iterable`. Its `iterator` stays null if that is no iterable, unless
/// this then has to throw.
pub unsafe fn JS_ForOfIteratorInit(
    iterator: *mut JS::ForOfIterator,
    iterable: JS::HandleValue,
    behavior: JS::ForOfIterator_NonIterableBehavior,
) -> bool {
    let (cx, value) = (Cx::of((*iterator).cx_), from_js(*iterable));
    let opened = cx.with(|ctx| ctx.open_iterator(&value));
    match cx.check(opened) {
        Some(Some((object, next))) => {
            (*iterator).iterator.data = cx.object(&object);
            (*iterator).nextMethod.data = cx.to_js(&next);
            true
        }
        Some(None) if behavior == JS::ForOfIterator_NonIterableBehavior::AllowNonIterable => {
            (*iterator).iterator.data = std::ptr::null_mut();
            true
        }
        Some(None) => {
            cx.throw_error("TypeError", "the value is not iterable");
            false
        }
        None => false,
    }
}

pub unsafe fn JS_ForOfIteratorValueIsIterable(iterator: *const JS::ForOfIterator) -> bool {
    !(*iterator).iterator.data.is_null()
}

pub unsafe fn JS_ForOfIteratorNext(iterator: *mut JS::ForOfIterator, value: JS::MutableHandleValue, done: *mut bool) -> bool {
    let cx = Cx::of((*iterator).cx_);
    let (object, next) = (object_value((*iterator).iterator.data), from_js((*iterator).nextMethod.data));
    let step = cx.with(|ctx| ctx.next_of_iterator(&object, &next));
    match cx.check(step) {
        Some(item) => {
            *done = item.is_none();
            *value.ptr = item.map_or(UndefinedValue(), |item| cx.to_js(&item));
            true
        }
        None => false,
    }
}

/// An iterator over the entries of a Map, like its `entries()`.
pub unsafe fn MapEntries(cx: *mut JSContext, map: JS::HandleObject, entries: JS::MutableHandleValue) -> bool {
    let (cx, map) = (Cx::of(cx), object_value(*map));
    // An array of the entries of this moment serves as well: its only caller goes through them.
    let list = cx.with(|ctx| {
        let entries = ctx.collection_entries(&map)?;
        let entries = entries.into_iter().map(|(key, value)| ctx.make_array(vec![key, value])).collect();
        Some(ctx.make_array(entries))
    });
    match list {
        Some(list) => {
            *entries.ptr = ObjectValue(cx.object(&list));
            true
        }
        None => {
            cx.throw_error("TypeError", "the object is not a Map");
            false
        }
    }
}

unsafe fn size(cx: *mut JSContext, collection: *mut JSObject) -> u32 {
    let collection = object_value(collection);
    Cx::of(cx).with(|ctx| ctx.collection_size(&collection)).unwrap_or(0) as u32
}

pub unsafe fn MapSize(cx: *mut JSContext, map: JS::HandleObject) -> u32 {
    size(cx, *map)
}

pub unsafe fn SetSize(cx: *mut JSContext, set: JS::HandleObject) -> u32 {
    size(cx, *set)
}

pub unsafe fn NewMapObject(cx: *mut JSContext) -> *mut JSObject {
    let cx = Cx::of(cx);
    let map = cx.with(|ctx| ctx.new_collection_value(false));
    cx.object(&map)
}

pub unsafe fn MapSet(cx: *mut JSContext, map: JS::HandleObject, key: JS::HandleValue, value: JS::HandleValue) -> bool {
    let (map, key, value) = (object_value(*map), from_js(*key), from_js(*value));
    Cx::of(cx).with(|ctx| ctx.collection_insert(&map, key, value));
    true
}

pub unsafe fn NewWeakMapObject(cx: *mut JSContext) -> *mut JSObject {
    let cx = Cx::of(cx);
    let map = cx.with(|ctx| ctx.new_weak_map());
    cx.object(&map)
}

pub unsafe fn IsWeakMapObject(object: *mut JSObject) -> bool {
    Cx::current().engine().is_weak_map(&object_value(object))
}

pub unsafe fn GetWeakMapEntry(
    cx: *mut JSContext,
    map: JS::HandleObject,
    key: JS::HandleValue,
    value: JS::MutableHandleValue,
) -> bool {
    let (cx, map, key) = (Cx::of(cx), object_value(*map), from_js(*key));
    let found = cx.engine().weak_map_get(&map, &key);
    *value.ptr = cx.to_js(&found);
    true
}

pub unsafe fn SetWeakMapEntry(cx: *mut JSContext, map: JS::HandleObject, key: JS::HandleValue, value: JS::HandleValue) -> bool {
    let (cx, map, key, value) = (Cx::of(cx), object_value(*map), from_js(*key), from_js(*value));
    if !cx.engine().weak_map_set(&map, key, value) {
        cx.throw_error("TypeError", "the value cannot be a key of a weak map");
        return false;
    }
    true
}
