//! Hash-free lexical resolution through guarded scope paths, including fresh activations.
use super::{Chunk, IcState, PROP_IC_WAYS};
use crate::interpreter::{Abrupt, Binding, BindingLayout, Env, Interp, Scope};
use crate::value::{Exotic, Gc, Value};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

const MAX_DEPTH: usize = 8;

enum ScopeGuard {
    Layout(Weak<BindingLayout>),
    Exact {
        scope: Weak<RefCell<Scope>>,
        generation: u32,
    },
}

impl ScopeGuard {
    fn new(env: &Env, scope: &Scope) -> Self {
        match scope.vars.template_layout() {
            Some(layout) => Self::Layout(Rc::downgrade(layout)),
            None => Self::Exact {
                scope: Rc::downgrade(env),
                generation: scope.vars.generation(),
            },
        }
    }

    fn matches(&self, pointer: *const RefCell<Scope>, scope: &Scope) -> bool {
        if scope.with_obj().is_some() {
            return false;
        }
        match self {
            Self::Layout(expected) => scope
                .vars
                .template_layout()
                .is_some_and(|layout| Rc::as_ptr(layout) == expected.as_ptr()),
            Self::Exact {
                scope: expected,
                generation,
            } => pointer == expected.as_ptr() && scope.vars.generation() == *generation,
        }
    }
}

enum Holder {
    /// The final exact-scope guard proves this entry has not moved.
    Binding(*const Binding),
    /// The final layout guard proves the index names the same binding in a fresh activation.
    Slot(usize),
    Global {
        object: crate::value::WeakGc,
        shape: u32,
        slot: usize,
    },
    /// The global scope lacks the name, and the global object or its prototypes have a getter
    /// for it, or a data property that is not the object's own: `window` and `document` are such
    /// names in a page. The site's caches for `global.<name>`.
    Inherited([Cell<IcState>; PROP_IC_WAYS]),
}

pub(super) struct NamePath {
    guards: Vec<ScopeGuard>,
    holder: Holder,
}

impl NamePath {
    /// The scope the path ends in, when every guard on the way still holds.
    fn resolve(&self, env: &Env) -> Option<*const RefCell<Scope>> {
        let mut pointer = Rc::as_ptr(env);
        for (index, guard) in self.guards.iter().enumerate() {
            let scope = unsafe { &*pointer }.try_borrow().ok()?;
            if !guard.matches(pointer, &scope) {
                return None;
            }
            if index + 1 == self.guards.len() {
                return Some(pointer);
            }
            pointer = Rc::as_ptr(scope.parent.as_ref()?);
        }
        None
    }

    /// The binding a scope-holder path resolves to, when it is initialized, no import, and (for
    /// `write`) mutable. Its address is stable until JS runs (only JS restructures a scope).
    fn binding_ptr(&self, env: &Env, write: bool) -> Option<*mut Binding> {
        let pointer = self.resolve(env)?;
        let b: *mut Binding = match &self.holder {
            Holder::Binding(p) => *p as *mut Binding,
            Holder::Slot(slot) => {
                let mut scope = unsafe { &*pointer }.try_borrow_mut().ok()?;
                let layout = scope.vars.template_layout()?.clone();
                scope.vars.layout_binding_mut(&layout, *slot)? as *mut Binding
            }
            Holder::Global { .. } | Holder::Inherited(_) => return None,
        };
        let bd = unsafe { &*b };
        (bd.initialized && !bd.import && (!write || bd.mutable)).then_some(b)
    }

    /// The global object's entry slot a global-holder path resolves to, while it is a data
    /// property at the recorded shape.
    fn global_slot(&self, interp: &Interp, env: &Env) -> Option<usize> {
        let Holder::Global {
            object,
            shape,
            slot,
        } = &self.holder
        else {
            return None;
        };
        let pointer = self.resolve(env)?;
        if pointer != Rc::as_ptr(&interp.global_env)
            || object.as_ptr() != Gc::as_ptr(&interp.global)
        {
            return None;
        }
        global_data_entry(interp, &interp.global, *shape, *slot).then_some(*slot)
    }

    fn read(&self, interp: &Interp, env: &Env) -> Option<Value> {
        // The caller's strong env handle owns the entire parent chain. No JS, GC or scope
        // mutation occurs during this walk, so borrowed pointers avoid per-hop Rc churn.
        let mut pointer = Rc::as_ptr(env);
        for (index, guard) in self.guards.iter().enumerate() {
            let scope = unsafe { &*pointer }.borrow();
            if !guard.matches(pointer, &scope) {
                return None;
            }
            if index + 1 == self.guards.len() {
                return self.read_holder(interp, pointer, &scope);
            }
            pointer = Rc::as_ptr(scope.parent.as_ref()?);
        }
        None
    }

    fn read_holder(
        &self,
        interp: &Interp,
        scope_pointer: *const RefCell<Scope>,
        scope: &Scope,
    ) -> Option<Value> {
        let binding = match &self.holder {
            Holder::Binding(pointer) => unsafe { &**pointer },
            Holder::Slot(slot) => scope.vars.template_binding(*slot)?,
            Holder::Global {
                object,
                shape,
                slot,
            } => {
                if scope_pointer != Rc::as_ptr(&interp.global_env)
                    || object.as_ptr() != Gc::as_ptr(&interp.global)
                {
                    return None;
                }
                return global_value(interp, &interp.global, *shape, *slot);
            }
            Holder::Inherited(_) => return None,
        };
        (binding.initialized && !binding.import).then(|| binding.value.clone())
    }

    fn build(interp: &Interp, env: &Env, name: &str) -> Option<(Self, Value)> {
        let mut guards = Vec::new();
        let mut current = env.clone();
        for depth in 0..MAX_DEPTH {
            let scope = current.borrow();
            if scope.with_obj().is_some() {
                return None;
            }
            guards.push(ScopeGuard::new(&current, &scope));
            if let Some(binding) = scope.vars.get(name) {
                // Direct bindings already have a native NameIc path. This is the fallback for
                // deeper resolutions, including depth one when the reader has no activation.
                if depth == 0 || !binding.initialized || binding.import {
                    return None;
                }
                let holder = match scope.vars.template_layout() {
                    Some(layout) => Holder::Slot(layout.slot(name)?),
                    None => Holder::Binding(binding as *const Binding),
                };
                return Some((Self { guards, holder }, binding.value.clone()));
            }
            if Rc::ptr_eq(&current, &interp.global_env) {
                if depth == 0 || interp.global_proxy.is_some() {
                    return None;
                }
                let global = interp.global.borrow();
                let slot = global.props.slot_of(name)?;
                let shape = global.props.shape();
                drop(global);
                let value = global_value(interp, &interp.global, shape, slot)?;
                let holder = Holder::Global {
                    object: Gc::downgrade(&interp.global),
                    shape,
                    slot,
                };
                return Some((Self { guards, holder }, value));
            }
            let parent = scope.parent.clone()?;
            drop(scope);
            current = parent;
        }
        None
    }
}

/// Guards for the way from `env` to the global scope, if no scope on it has `name`.
fn guards_to_global(interp: &Interp, env: &Env, name: &str) -> Option<Vec<ScopeGuard>> {
    let mut guards = Vec::new();
    let mut current = env.clone();
    while guards.len() < MAX_DEPTH {
        let scope = current.borrow();
        if scope.with_obj().is_some() || scope.vars.contains_key(name) {
            return None;
        }
        guards.push(ScopeGuard::new(&current, &scope));
        if Rc::ptr_eq(&current, &interp.global_env) {
            return Some(guards);
        }
        let parent = scope.parent.clone()?;
        drop(scope);
        current = parent;
    }
    None
}

/// Read `name` of the active global object through the caches `ways`, which `fill` lets grow.
/// `None`: the caches do not know it.
fn read_inherited(interp: &mut Interp, name: &str, ways: &[Cell<IcState>; PROP_IC_WAYS], fill: bool) -> Option<Result<Value, Abrupt>> {
    let global = interp.global.clone();
    let mut getter = interp.try_ic_getter(&global, name, &ways[0]);
    if getter.is_none() {
        if let Some(value) = interp.try_ic_get(&global, name, &ways[0]) {
            // `undefined` can also mean that there is no such property, which is an error.
            return (!matches!(value, Value::Undefined)).then_some(Ok(value));
        }
        if fill {
            interp.ic_long_fill(&global, name, &ways[0], false);
        }
        getter = interp.try_ic_getter(&global, name, &ways[0]);
    }
    let (getter, this) = (getter?, interp.global_this.clone());
    Some(if interp.is_window_getter(&getter) { Ok(this) } else { interp.call(getter, this, &[]) })
}

fn global_value(interp: &Interp, object: &Gc, shape: u32, slot: usize) -> Option<Value> {
    if !interp.ordinary_get_ptr(Gc::as_ptr(object) as usize) {
        return None;
    }
    let object = object.borrow();
    if !matches!(object.exotic, Exotic::None) || object.props.shape() != shape {
        return None;
    }
    let property = object.props.entry_at(slot)?;
    (!property.accessor()).then(|| property.value())
}

/// [`global_value`] without producing the value: whether `slot` is still a data property of an
/// ordinary `object` at `shape`.
fn global_data_entry(interp: &Interp, object: &Gc, shape: u32, slot: usize) -> bool {
    if !interp.ordinary_get_ptr(Gc::as_ptr(object) as usize) {
        return false;
    }
    let object = object.borrow();
    matches!(object.exotic, Exotic::None)
        && object.props.shape() == shape
        && object.props.entry_at(slot).is_some_and(|p| !p.accessor())
}

/// Write `value` to the global object's entry `slot` when it is a writable data property of an
/// ordinary global; `Err(value)` otherwise.
pub(super) fn global_store(interp: &Interp, slot: usize, value: Value) -> Result<(), Value> {
    if !interp.ordinary_get_ptr(Gc::as_ptr(&interp.global) as usize) {
        return Err(value);
    }
    let Ok(mut g) = interp.global.try_borrow_mut() else {
        return Err(value);
    };
    if !matches!(g.exotic, Exotic::None) {
        return Err(value);
    }
    match g.props.entry_at_mut(slot) {
        Some(p) if !p.accessor() && p.writable() => {
            p.set_value(value);
            Ok(())
        }
        _ => Err(value),
    }
}

impl Chunk {
    /// A cached free-name write through the guarded path (see [`Chunk::name_path_hit`]);
    /// `Err(value)` when the path does not prove a plain writable target.
    pub(super) fn name_path_store(
        &self,
        interp: &Interp,
        env: &Env,
        cache: u32,
        value: Value,
    ) -> Result<(), Value> {
        let paths = self.name_paths[cache as usize].borrow();
        let Some(path) = paths.as_ref() else {
            return Err(value);
        };
        if let Some(b) = path.binding_ptr(env, true) {
            drop(paths);
            // SAFETY: the path's guards prove the binding live and unmoved.
            unsafe { (*b).value = value };
            return Ok(());
        }
        match path.global_slot(interp, env) {
            Some(slot) => {
                drop(paths);
                global_store(interp, slot, value)
            }
            None => Err(value),
        }
    }

    /// Whether cache `cache` holds a path, and whether it ends at the global object.
    #[cfg(feature = "jit")]
    pub(crate) fn name_path_kind(&self, cache: u32) -> Option<bool> {
        let paths = self.name_paths.get(cache as usize)?.borrow();
        Some(matches!(paths.as_ref()?.holder, Holder::Global { .. }))
    }

    pub(super) fn name_path_hit(&self, interp: &Interp, env: &Env, cache: u32) -> Option<Value> {
        self.name_paths[cache as usize]
            .borrow()
            .as_ref()?
            .read(interp, env)
    }

    pub(super) fn name_path_fill(
        &self,
        interp: &Interp,
        env: &Env,
        name: u32,
        cache: u32,
    ) -> Option<Value> {
        let (path, value) = NamePath::build(interp, env, &self.names[name as usize])?;
        if let Holder::Global { shape, slot, .. } = path.holder {
            self.seed_static_global(interp, env, cache, shape, slot);
        }
        *self.name_paths[cache as usize].borrow_mut() = Some(path);
        Some(value)
    }

    /// A free name that the global object has, though not as a data property of its own. `None`:
    /// only the full lookup can tell.
    pub(super) fn load_inherited(&self, interp: &mut Interp, env: &Env, name: u32, cache: u32) -> Option<Result<Value, Abrupt>> {
        let (name, cache) = (&self.names[name as usize], cache as usize);
        if interp.global_proxy.is_some() {
            return None;
        }
        // The getter can run this code again: it finds the cache empty, and fills it itself.
        let path = self.name_paths[cache].take();
        if let Some(path) = path {
            let Holder::Inherited(ways) = &path.holder else {
                *self.name_paths[cache].borrow_mut() = Some(path);
                return None;
            };
            if path.resolve(env).is_some_and(|scope| scope == Rc::as_ptr(&interp.global_env)) {
                let value = read_inherited(interp, name, ways, false);
                if value.is_some() {
                    *self.name_paths[cache].borrow_mut() = Some(path);
                    return value;
                }
            }
        }
        if interp.global.borrow().props.get(name).is_some_and(|property| !property.accessor()) {
            return None;
        }
        let guards = guards_to_global(interp, env, name)?;
        let ways: [_; PROP_IC_WAYS] = std::array::from_fn(|_| Cell::new(IcState::EMPTY));
        let value = read_inherited(interp, name, &ways, true)?;
        *self.name_paths[cache].borrow_mut() = Some(NamePath { guards, holder: Holder::Inherited(ways) });
        Some(value)
    }

    /// Seed the static-path mode of cache `cache` (see [`crate::bytecode::NameIc`]) when the
    /// guarded path just built ends in a chain of at most `STATIC_CHAIN` plain scopes under the
    /// global scope, starting at the anchor (the pristine activation's parent, for a chunk with
    /// an activation).
    fn seed_static_global(&self, interp: &Interp, env: &Env, cache: u32, shape: u32, slot: usize) {
        let anchor = if self.activation_layout.is_some() {
            let activation = env.borrow();
            if activation.vars.generation() != 0 || activation.vars.template_layout().is_none() {
                return;
            }
            match &activation.parent {
                Some(parent) => parent.clone(),
                None => return,
            }
        } else {
            env.clone()
        };
        let mut chain = super::NameChain::EMPTY;
        let mut anchor_gen = 0;
        let mut current = anchor.clone();
        loop {
            let parent = {
                let Ok(scope) = current.try_borrow() else {
                    return;
                };
                if scope.with_obj().is_some() {
                    return;
                }
                let generation = scope.vars.generation();
                match chain.depth {
                    0 => anchor_gen = generation,
                    hop => chain.gens[hop as usize - 1] = generation,
                }
                chain.depth += 1;
                match &scope.parent {
                    Some(parent) => parent.clone(),
                    None => return,
                }
            };
            if Rc::ptr_eq(&parent, &interp.global_env) {
                break;
            }
            if chain.depth as usize == super::STATIC_CHAIN {
                return;
            }
            current = parent;
        }
        let Ok(global) = interp.global_env.try_borrow() else {
            return;
        };
        self.name_chains[cache as usize].set(chain);
        self.name_caches[cache as usize].set(super::NameIc {
            env: Rc::as_ptr(&anchor) as usize | 4,
            binding: ((shape as u64) << 32) | slot as u64,
            gen: anchor_gen,
            act_gen: global.vars.generation(),
        });
        drop(global);
        self.name_pins.borrow_mut()[cache as usize] = Some(Rc::downgrade(&anchor));
    }
}

#[cfg(test)]
mod tests {
    use super::NamePath;
    use crate::interpreter::{
        new_scope, new_var_scope_with_bindings, Binding, BindingLayout, VarMap,
    };
    use crate::value::Value;
    use crate::Engine;
    use std::rc::Rc;

    #[test]
    fn paths_follow_live_values_and_reject_shadowing_and_different_ancestors() {
        let engine = Engine::new();
        let parent = new_scope(Some(engine.interp.global_env.clone()));
        parent
            .borrow_mut()
            .vars
            .insert("x", Binding::data(Value::Num(7.0), true, true));
        let layout = BindingLayout::new([Rc::from("local")]);
        let first =
            new_var_scope_with_bindings(Some(parent.clone()), VarMap::from_layout(layout.clone()));
        let (path, value) = NamePath::build(&engine.interp, &first, "x").unwrap();
        assert!(matches!(value, Value::Num(7.0)));
        let second =
            new_var_scope_with_bindings(Some(parent.clone()), VarMap::from_layout(layout.clone()));
        parent.borrow_mut().vars.get_mut("x").unwrap().value = Value::Num(9.0);
        assert!(matches!(
            path.read(&engine.interp, &second),
            Some(Value::Num(9.0))
        ));
        let other = new_scope(Some(engine.interp.global_env.clone()));
        other
            .borrow_mut()
            .vars
            .insert("x", Binding::data(Value::Num(11.0), true, true));
        let third = new_var_scope_with_bindings(Some(other), VarMap::from_layout(layout));
        assert!(path.read(&engine.interp, &third).is_none());
        second
            .borrow_mut()
            .vars
            .insert("x", Binding::data(Value::Num(13.0), true, true));
        assert!(path.read(&engine.interp, &second).is_none());
        parent.borrow_mut().vars.remove("x");
        assert!(path.read(&engine.interp, &first).is_none());
    }

    #[test]
    fn layout_holders_read_the_current_activation_and_tdz_flag() {
        let engine = Engine::new();
        let layout = BindingLayout::new([Rc::from("x")]);
        let parent = new_var_scope_with_bindings(
            Some(engine.interp.global_env.clone()),
            VarMap::from_layout(layout.clone()),
        );
        let child_layout = BindingLayout::new([Rc::from("local")]);
        let child =
            new_var_scope_with_bindings(Some(parent), VarMap::from_layout(child_layout.clone()));
        let (path, _) = NamePath::build(&engine.interp, &child, "x").unwrap();
        let fresh = new_var_scope_with_bindings(
            Some(engine.interp.global_env.clone()),
            VarMap::from_layout(layout.clone()),
        );
        fresh
            .borrow_mut()
            .vars
            .layout_binding_mut(&layout, 0)
            .unwrap()
            .value = Value::Num(17.0);
        let reader =
            new_var_scope_with_bindings(Some(fresh.clone()), VarMap::from_layout(child_layout));
        assert!(matches!(
            path.read(&engine.interp, &reader),
            Some(Value::Num(17.0))
        ));
        fresh
            .borrow_mut()
            .vars
            .layout_binding_mut(&layout, 0)
            .unwrap()
            .initialized = false;
        assert!(path.read(&engine.interp, &reader).is_none());
        assert!(NamePath::build(&engine.interp, &reader, "x").is_none());
    }

    #[test]
    fn nested_global_reads_follow_shadowing_and_writes() {
        let mut engine = Engine::new();
        let src = "globalThis.GV = 1; (function () { function get() { return GV; } const o = []; \
                   for (let i = 0; i < 3; i++) o.push(get()); globalThis.GV = 2; o.push(get()); \
                   eval('var GV = 5'); o.push(get()); return o.join(); })()";
        assert!(
            matches!(engine.eval(src, false).unwrap(), crate::Completion::Value(v) if v == "1,1,1,2,5")
        );
    }

    #[test]
    fn global_paths_reject_accessors_deletion_and_other_realms() {
        let mut engine = Engine::new();
        engine.eval("globalThis.pathValue=3", false).unwrap();
        let env = new_scope(Some(engine.interp.global_env.clone()));
        let (path, _) = NamePath::build(&engine.interp, &env, "pathValue").unwrap();
        engine.eval("globalThis.pathValue=5", false).unwrap();
        assert!(matches!(
            path.read(&engine.interp, &env),
            Some(Value::Num(5.0))
        ));
        let other = Engine::new();
        assert!(path.read(&other.interp, &env).is_none());
        engine.eval("globalThis.getterCalls=0; Object.defineProperty(globalThis,'pathValue',{configurable:true,get(){getterCalls++;return 7}})", false).unwrap();
        assert!(path.read(&engine.interp, &env).is_none());
        assert!(NamePath::build(&engine.interp, &env, "pathValue").is_none());
        assert!(
            matches!(engine.eval("getterCalls", false).unwrap(), crate::Completion::Value(v) if v == "0")
        );
        engine.eval("delete globalThis.pathValue", false).unwrap();
        assert!(path.read(&engine.interp, &env).is_none());
    }
}
