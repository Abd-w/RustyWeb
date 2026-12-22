//! Base-class views of type-erased instances. A host that stores an instance as `dyn Any`
//! (Python, Luau) borrows a subclass instance as its base class through the subclass's
//! [`Class::view`]; the subclass registers its view functions when its class object is built
//! (`#[class(extends = ..)]` does this in [`crate::Inheritance::base_class`]).

use crate::host::Class;
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

type ViewRef = fn(&dyn Any, TypeId) -> Option<&dyn Any>;
type ViewMut = fn(&mut dyn Any, TypeId) -> Option<&mut dyn Any>;

fn registry() -> &'static RwLock<HashMap<TypeId, (ViewRef, ViewMut)>> {
    static R: OnceLock<RwLock<HashMap<TypeId, (ViewRef, ViewMut)>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

/// Make instances of `T` viewable as their base classes through [`class_view`].
pub fn register_class<T: Class>() {
    let id = TypeId::of::<T>();
    if registry().read().unwrap().contains_key(&id) {
        return;
    }
    registry().write().unwrap().insert(
        id,
        (
            |a, ty| a.downcast_ref::<T>().and_then(|t| t.view(ty)),
            |a, ty| a.downcast_mut::<T>().and_then(|t| t.view_mut(ty)),
        ),
    );
}

/// `data` (an instance of any registered class) as class `T`: itself, or the base-class part
/// of a subclass instance.
pub fn class_view<T: Class>(data: &dyn Any) -> Option<&T> {
    if let Some(t) = data.downcast_ref::<T>() {
        return Some(t);
    }
    let f = registry().read().unwrap().get(&(*data).type_id()).map(|f| f.0)?;
    f(data, TypeId::of::<T>())?.downcast_ref::<T>()
}

/// [`class_view`], exclusively.
pub fn class_view_mut<T: Class>(data: &mut dyn Any) -> Option<&mut T> {
    if data.is::<T>() {
        return data.downcast_mut::<T>();
    }
    let f = registry().read().unwrap().get(&(*data).type_id()).map(|f| f.1)?;
    f(data, TypeId::of::<T>())?.downcast_mut::<T>()
}
