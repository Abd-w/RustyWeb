//! The JS side of the cycle collector: `lumen_vm::collect` runs the collection over the object
//! heap, and [`JsCollect`] (its `CollectHost`) adds what only the interpreter knows.
//!
//! Scopes (`Env`) are a second node kind: a closure's captured environment references objects
//! (its bindings) and vice versa (`Callable::User`), so cycles routinely pass through them. They
//! are walked in place through the scope registry, with their scratch in 16 bits of padding of
//! their binding map. Pointer-keyed side tables (`map_data`, `proxies`, `module_ns`, ...) report
//! their entries as edges of the object they belong to, WeakMap / WeakSet entries are traced as
//! ephemerons, and garbage objects are evicted from every table before they are cleared.
use super::{Callable, Env, Exotic, Interp, RealmState, Scope};
use crate::fasthash::{FastMap, FastSet};
use crate::value::{self, Gc, ObjCell, Object, Value};
use lumen_vm::collect::{CollectHost, Counter, Marker, Stats};
use std::cell::{Cell, RefCell};
use std::mem::ManuallyDrop;
use std::rc::Rc;

type ScopePtr = *const RefCell<Scope>;

const SCOPE_MARK: u16 = 1 << 15;
const SCOPE_COUNT_MAX: u16 = SCOPE_MARK - 1;

/// The scratch word of a scope.
///
/// # Safety
/// `p` points at a live scope.
#[inline]
unsafe fn scope_scratch<'a>(p: ScopePtr) -> &'a Cell<u16> {
    (*(*p).as_ptr()).vars.gc_scratch()
}

/// Whether the scope is in the registry the collector walks (`register_scope` numbers it).
///
/// # Safety
/// `p` points at a live scope.
#[inline]
unsafe fn scope_registered(p: ScopePtr) -> bool {
    (*(*p).as_ptr()).serial != 0
}

enum Edge<'a> {
    Obj(&'a Gc),
    Scope(&'a Env),
}

fn visit_scope_edges(scope: &Scope, f: &mut impl FnMut(Edge)) {
    if let Some(parent) = &scope.parent {
        f(Edge::Scope(parent));
    }
    if let Some(Value::Obj(o)) = scope.with_obj() {
        f(Edge::Obj(o));
    }
    for bind in scope.vars.values() {
        if let Value::Obj(o) = &bind.value {
            f(Edge::Obj(o));
        }
    }
    for import in scope.import_envs() {
        f(Edge::Scope(import));
    }
}

/// Internal reference counts of scopes: 15 bits in the scope itself, the rest (a scope shared
/// by tens of thousands of closures) here.
#[derive(Default)]
struct ScopeCounts {
    overflow: FastMap<usize, u32>,
}

impl ScopeCounts {
    #[inline]
    fn add(&mut self, p: ScopePtr) {
        // SAFETY: edges lead to live scopes.
        unsafe {
            if !scope_registered(p) {
                return;
            }
            let c = scope_scratch(p);
            let v = c.get();
            if v & SCOPE_COUNT_MAX == SCOPE_COUNT_MAX {
                *self.overflow.entry(p as usize).or_insert(0) += 1;
            } else {
                c.set(v + 1);
            }
        }
    }

    fn get(&self, p: ScopePtr) -> usize {
        // SAFETY: `p` is a live registry entry.
        let n = unsafe { scope_scratch(p).get() & SCOPE_COUNT_MAX } as usize;
        if n == SCOPE_COUNT_MAX as usize {
            n + self.overflow.get(&(p as usize)).copied().unwrap_or(0) as usize
        } else {
            n
        }
    }
}

/// Queue a scope for tracing unless it is marked (or not a registered node).
#[inline]
fn mark_scope(scopes: &mut Vec<ScopePtr>, p: ScopePtr) {
    // SAFETY: edges lead to live scopes.
    unsafe {
        if !scope_registered(p) {
            return;
        }
        let c = scope_scratch(p);
        let v = c.get();
        if v & SCOPE_MARK == 0 {
            c.set(v | SCOPE_MARK);
            scopes.push(p);
        }
    }
}

/// One collection's interpreter state (see the module docs).
struct JsCollect<'a> {
    interp: &'a mut Interp,
    /// Embedder host-identity owners (their pins count as internal edges; they are anchors).
    host_owners: Vec<usize>,
    counts: ScopeCounts,
    /// Scopes marked but not yet traced.
    scopes: Vec<ScopePtr>,
    /// Native callable dispatch identifies its realm through Function.prototype: preserve that
    /// reverse edge only when the prototype is actually reached.
    realm_function_prototypes: FastMap<usize, usize>,
    /// Objects some per-object side table (proxies, host identity owners, class caches,
    /// intrinsic caches, WindowProxies, realms) can produce edges for. Marking runs no author
    /// code, so the set built before it starts stays complete.
    anchors: FastSet<usize>,
    /// The embedder's part of the collection, taken out of the interpreter while it runs.
    #[cfg(feature = "embed")]
    host_heap: Option<Box<dyn crate::embed_heap::HostHeap>>,
    /// Live WeakMap / WeakSet objects, traced as ephemerons.
    weak_live: Vec<usize>,
    /// Collectable VM / host realms exist.
    vm_realms: bool,
    /// `LUMEN_GC_RETAIN`: report the retainers of ArrayBuffers at least this large.
    retain_min: Option<usize>,
    /// `LUMEN_GC_RETAIN_REALMS`: report the retainers of collectable realms that stay alive.
    retain_realms: bool,
    // Held until the garbage is released: a garbage object must not be freed before its
    // side-table entries are evicted.
    removed: Vec<(Value, Value)>,
    dead_scopes: Vec<Env>,
    dead_realms: Vec<RealmState>,
    /// Module maps of dead realms, dropped with the host (after the whole collection).
    dead_maps: Vec<Box<dyn std::any::Any>>,
}

impl JsCollect<'_> {
    /// Record `parent` as the first holder of the scopes queued since `from`.
    fn note_scope_parents(&self, m: &mut Marker<Object>, from: usize, parent: usize) {
        if let Some(parents) = m.parents_mut() {
            for c in &self.scopes[from.min(self.scopes.len())..] {
                parents.entry(*c as usize | 1).or_insert(parent);
            }
        }
    }

    /// Debug: `LUMEN_GC_DUMP=1` prints each external-rooted node's shape (its first prop names)
    /// with strong/internal counts — the fastest way to see WHAT pins a leaked graph.
    fn gc_dump_roots(&self) {
        let limit=std::env::var("LUMEN_GC_DUMP_LIMIT").ok()
            .and_then(|value|value.parse::<usize>().ok()).unwrap_or(60).min(65_536);
        let mut shown = 0;
        value::gc_for_each_live(|o| {
            if !o.gc_marked() || Gc::strong_count(o) <= o.gc_refs() as usize || shown >= limit {
                return;
            }
            let b = o.borrow();
            let keys: Vec<Rc<str>> = b.props.iter().take(4).map(|(k, _)| k).collect();
            let name = b
                .props
                .get("name")
                .filter(|p| !p.accessor())
                .and_then(|p| match p.value() { Value::Str(n) => Some(format!("{n:?}")), _ => None });
            eprintln!(
                "[gc-dump] root identity={:#x} strong={} internal={} props={keys:?}{}",
                Gc::as_ptr(o) as usize,
                Gc::strong_count(o),
                o.gc_refs(),
                name.map(|n| format!(" name={n}")).unwrap_or_default(),
            );
            shown += 1;
        });
        let mut shown = 0;
        value::scope_registry_view(|reg| {
            for w in reg {
                let internal = self.counts.get(w.as_ptr());
                let strong = w.strong_count();
                if strong <= internal || shown >= limit {
                    continue;
                }
                let b = unsafe { &*w.as_ptr() }.borrow();
                let vars: Vec<&str> = b.vars.keys().take(6).map(|k| &**k).collect();
                eprintln!("[gc-dump] scope-root identity={:#x} strong={strong} internal={internal} vars={vars:?}",w.as_ptr() as usize);
                shown += 1;
            }
        });
    }
}

impl CollectHost<Object> for JsCollect<'_> {
    fn record_parents(&self) -> bool {
        self.retain_min.is_some() || self.retain_realms
    }

    fn reset_scratch(&mut self) {
        value::scope_registry_with(|reg| {
            for w in reg {
                // SAFETY: the registry holds only live scopes.
                unsafe { scope_scratch(w.as_ptr()) }.set(0);
            }
        });
    }

    fn count_node(&mut self, o: &Gc, c: &mut Counter<Object>) {
        let counts = &mut self.counts;
        self.interp.visit_object_scopes(o, &mut |e| counts.add(Rc::as_ptr(e)));
        let _ = c;
    }

    fn extra_edges(&mut self, c: &mut Counter<Object>) {
        let counts = &mut self.counts;
        // The first registry walk purges dead entries; the later ones rely on that.
        value::scope_registry_with(|reg| {
            for w in reg {
                // SAFETY: the registry holds only live scopes and nothing releases one here.
                let b = unsafe { &*w.as_ptr() }.borrow();
                visit_scope_edges(&b, &mut |edge| match edge {
                    Edge::Obj(o) => c.edge(o),
                    Edge::Scope(e) => counts.add(Rc::as_ptr(e)),
                });
            }
        });
        #[cfg(feature = "embed")]
        if let Some(heap) = &mut self.host_heap {
            heap.references(&mut |value| {
                if let Value::Obj(object) = value {
                    c.edge(object);
                }
            });
        }
        let interp = &mut *self.interp;
        // A typed array's buffer object is one of its edges (traced when the view is marked).
        for buffer in interp.ta_buffer.values() {
            if let Value::Obj(o) = buffer {
                c.edge(o);
            }
        }
        // A pin is bookkeeping, not a real holder: count it like an internal reference so a
        // pinned-but-unreachable object is still collectable (the sweep evicts its entries).
        for o in interp.gc_pins.values() {
            c.edge(o);
        }
        // These are physical handles in settings-owned maps, not external VM
        // roots. A reached global traces its own map; a reached namespace traces
        // its bindings through visit_object_scopes / trace_node.
        for record in interp.module_recs.all_values() {
            counts.add(Rc::as_ptr(record.environment()));
            record.visit_values(|value| {
                if let Value::Obj(object) = value { c.edge(object); }
            });
        }
        for value in interp.deferred_ns_objs.all_values() {
            if let Value::Obj(object) = value { c.edge(object); }
        }
        for value in interp.modules.all_values() {
            if let Value::Obj(object) = value { c.edge(object); }
        }
        for bindings in interp.module_ns.values() {
            for binding in bindings.values() {
                if let crate::modules::NsBinding::Static(Value::Obj(object)) = binding { c.edge(object); }
            }
        }
        interp.lang.count_intrinsic_edges(&mut |object| c.edge(object));
        #[cfg(feature = "embed")]
        crate::embed_convert::count_host_class_cache_edges(interp, &mut |object| c.edge(object));
        #[cfg(feature = "embed")]
        crate::embed_convert::count_host_identity_owner_pins(interp, &self.host_owners, &mut |value| {
            if let Value::Obj(object) = value {
                c.edge(object);
            }
        });
        // A proxy's target and handler are edges of the proxy object (traced when it is marked),
        // so a cycle through them (a `vm` context's global proxy) is collectable.
        for (t, h) in interp.proxies.values() {
            for v in [t, h] {
                if let Value::Obj(o) = v {
                    c.edge(o);
                }
            }
        }
        // A WindowProxy registry entry owns exactly one strong RealmHandle global. Count that
        // reference as an internal edge here and trace it only when its holder is marked; the
        // holder's gc_pins entry is separately counted above and is removed in the same sweep.
        #[cfg(feature = "embed")]
        if let Some(registry) = interp
            .host_state
            .get::<crate::embed_realms::WindowProxyRegistry>()
        {
            for entry in registry.entries.values() {
                if let Value::Obj(target) = entry.target.global() {
                    c.edge(&target);
                }
            }
        }
        // VM/host realm registry entries are bookkeeping too: they are traced from reachable
        // globals/scopes and dropped with them.
        self.vm_realms = interp.multi_realm() && interp.realms.values().any(|r| r.collectable);
        if self.vm_realms {
            // Per-realm `arguments` templates are rebuilt on demand; they must not pin a realm.
            interp.args_tpls.clear();
            interp.legacy_fn_cache.borrow().visit_object_refs(&mut |o| c.edge(o));
            // So must the last match, which its realm's RegExp constructor can take over.
            let free = |last: &super::RegexpLastMatch| last.ctor.try_borrow_mut().is_ok();
            if interp.regexp_last.as_ref().is_some_and(free) {
                crate::builtins::flush_regexp_legacy(interp);
            }
            // A map of a realm holds its objects once, however many share it. While the running
            // code does, the map is no bookkeeping, and its objects stay.
            let mut holders: FastMap<usize, usize> = FastMap::default();
            for r in interp.realms.values().filter(|r| r.collectable) {
                for map in r.proto_maps() {
                    let (id, all) = map.shared();
                    let known = holders.entry(id).or_default();
                    *known += 1;
                    if *known == all {
                        map.values().for_each(|o| c.edge(o));
                    }
                }
                r.for_each_own_handle(|o| c.edge(o));
                counts.add(Rc::as_ptr(&r.global_env));
            }
        }
        // A Map/Set/WeakMap/WeakSet's entries are edges of the collection object (the table is
        // its [[MapData]] slot), not external holders: a collection in a cycle, and whatever a
        // weak collection holds, must not root its entries. Strong collections trace them when
        // marked; weak ones as ephemerons (`fixpoint`).
        for data in interp.map_data.values() {
            // A Set holds one reference per entry: its value is the key itself.
            let values = data.has_values();
            for (k, v) in data.iter() {
                if let Value::Obj(o) = &*k.get() {
                    c.edge(o);
                }
                if let (true, Value::Obj(o)) = (values, &*v.get()) {
                    c.edge(o);
                }
            }
        }
    }

    fn extra_roots(&mut self, m: &mut Marker<Object>) {
        // Roots besides objects with an external holder: scopes with one, and the units the
        // snapshot / native loaders keep (the Rust call stack, the Interp's own fields,
        // module / realm registries and coroutine threads count through strong counts).
        self.anchors = self.interp.gc_anchors(&self.host_owners);
        if self.vm_realms {
            self.realm_function_prototypes.extend(self.interp.realms.iter().filter(|(_, realm)|realm.collectable)
                .map(|(key, realm)|(Gc::as_ptr(&realm.function_proto) as usize,*key)));
        }
        let scopes = &mut self.scopes;
        let counts = &self.counts;
        value::scope_registry_view(|reg| {
            for w in reg {
                let p = w.as_ptr();
                if w.strong_count() > counts.get(p) {
                    mark_scope(scopes, p);
                }
            }
        });
        if std::env::var_os("LUMEN_GC_DUMP").is_some() {
            self.gc_dump_roots();
        }
        self.counts = ScopeCounts::default();
        #[cfg(feature = "embed")]
        if let Some(heap) = &mut self.host_heap {
            heap.roots(&mut |value| {
                if let Value::Obj(object) = value {
                    m.mark(object);
                }
            });
        }
        let _ = m;
    }

    fn trace_node(&mut self, o: &Gc, m: &mut Marker<Object>) {
        let ptr = Gc::as_ptr(o) as usize;
        #[cfg(feature = "embed")]
        if let Some(heap) = &mut self.host_heap {
            heap.trace(ptr, &mut |value| {
                if let Value::Obj(object) = value {
                    m.mark(object);
                }
            });
        }
        let scopes_from = self.scopes.len();
        let interp = &*self.interp;
        if let Some(realm) = self.realm_function_prototypes.get(&ptr).and_then(|key| interp.realms.get(key)) {
            m.mark(&realm.global);
        }
        if !interp.map_data.is_empty() {
            if let Some(data) = interp.map_data.get(&ptr) {
                use crate::builtins::collection_data::CollectionKind as K;
                if matches!(data.kind(), K::WeakMap | K::WeakSet) {
                    self.weak_live.push(ptr);
                } else {
                    for (k, v) in data.iter() {
                        for x in [k, v] {
                            if let Value::Obj(c) = &*x.get() {
                                m.mark(c);
                            }
                        }
                    }
                }
            }
        }
        let scopes = &mut self.scopes;
        interp.visit_object_scopes(o, &mut |e| mark_scope(scopes, Rc::as_ptr(e)));
        for record in interp.module_recs.for_settings(ptr) {
            mark_scope(scopes, Rc::as_ptr(record.environment()));
            record.visit_values(|value| {
                if let Value::Obj(object) = value { m.mark(object); }
            });
        }
        for value in interp.deferred_ns_objs.for_settings(ptr) {
            if let Value::Obj(object) = value { m.mark(object); }
        }
        for value in interp.modules.for_settings(ptr) {
            if let Value::Obj(object) = value { m.mark(object); }
        }
        if let Some(bindings) = interp.module_ns.get(&ptr) {
            for binding in bindings.values() {
                if let crate::modules::NsBinding::Static(Value::Obj(object)) = binding { m.mark(object); }
            }
        }
        if self.anchors.contains(&ptr) {
            interp.trace_anchor_edges(ptr, m, scopes);
        }
        self.note_scope_parents(m, scopes_from, ptr);
    }

    fn mark_step(&mut self, m: &mut Marker<Object>) -> bool {
        let Some(p) = self.scopes.pop() else {
            return false;
        };
        let (queued, scopes_from) = (m.queued(), self.scopes.len());
        let scopes = &mut self.scopes;
        // SAFETY: a marked scope is alive and nothing is released during marking.
        let b = unsafe { &*p }.borrow();
        visit_scope_edges(&b, &mut |edge| match edge {
            Edge::Obj(o) => m.mark(o),
            Edge::Scope(e) => mark_scope(scopes, Rc::as_ptr(e)),
        });
        drop(b);
        m.note_parents_since(queued, p as usize | 1);
        self.note_scope_parents(m, scopes_from, p as usize | 1);
        true
    }

    fn fixpoint(&mut self, m: &mut Marker<Object>) -> bool {
        let interp = &*self.interp;
        // A retained closure may keep a retired realm's global environment alive after its
        // WindowProxy has navigated to another global. Preserve that realm's intrinsics when
        // its root environment is reached, even though the old backing global is no longer
        // reachable from the proxy.
        if self.vm_realms {
            let mut retained_realm = false;
            for realm in interp.realms.values() {
                if realm.collectable && !realm.global.gc_marked() {
                    // SAFETY: the scope belongs to a live RealmState in this registry.
                    let global_env_marked = unsafe {
                        scope_scratch(Rc::as_ptr(&realm.global_env)).get() & SCOPE_MARK != 0
                    };
                    if global_env_marked {
                        m.mark(&realm.global);
                        retained_realm = true;
                    }
                }
            }
            if retained_realm {
                return true;
            }
        }
        // Ephemerons: mark the values of live weak collections whose keys are marked; marking
        // then resumes from them until nothing changes. A WeakMap value (a WeakSet member) is
        // reachable only while its key is, however the value refers back to the key.
        for ptr in &self.weak_live {
            for (k, v) in interp.map_data[ptr].iter() {
                let key_live = match &*k.get() {
                    Value::Obj(ko) => ko.gc_marked(),
                    _ => true,
                };
                if let (true, Value::Obj(vo)) = (key_live, &*v.get()) {
                    m.mark(vo);
                }
            }
        }
        for (view, buffer) in interp.ta_buffer.iter() {
            if let Value::Obj(b) = buffer {
                // SAFETY: a view with a side-table entry is pinned, so it is alive.
                let view = ManuallyDrop::new(unsafe { Gc::from_raw(*view as *const ObjCell) });
                if view.gc_marked() {
                    let queued = m.queued();
                    m.mark(b);
                    m.note_parents_since(queued, Gc::as_ptr(&view) as usize);
                }
            }
        }
        m.has_work()
    }

    fn weak_pass(&mut self, m: &Marker<Object>) {
        if let (Some(min), Some(parents)) = (self.retain_min, m.parents()) {
            self.interp.gc_dump_retainers(min, parents);
        }
        if let (true, Some(parents)) = (self.retain_realms, m.parents()) {
            self.interp.gc_dump_realm_retainers(parents);
        }
        let interp = &mut *self.interp;
        // Realms whose global died go with their objects (held until the sweep is over).
        if self.vm_realms {
            let dead: Vec<usize> = interp
                .realms
                .iter()
                .filter(|(_, r)| r.collectable && !r.global.gc_marked())
                .map(|(k, _)| *k)
                .collect();
            for k in dead {
                interp.module_fetch_loaders.remove(&k);
                interp.import_maps.remove(&k);
                interp.module_api_bases.remove(&k);
                interp.module_synthetic_factories.remove(&k);
                interp.async_module_import_handlers.remove(&k);
                if let Some(map) = interp.module_recs.remove_settings(k) { self.dead_maps.push(Box::new(map)); }
                if let Some(map) = interp.deferred_ns_objs.remove_settings(k) { self.dead_maps.push(Box::new(map)); }
                if let Some(map) = interp.modules.remove_settings(k) { self.dead_maps.push(Box::new(map)); }
                if let Some(r) = interp.realms.remove(&k) {
                    if let Some(ef) = &r.eval_fn {
                        interp.eval_realm_fns.remove(&(Gc::as_ptr(ef) as usize));
                    }
                    crate::bytecode::reflect::release_getters(&r.extra_protos);
                    interp.legacy_fn_cache.get_mut().forget_realm(&r.function_proto);
                    self.dead_realms.push(r);
                }
            }
        }

        // Entries of live weak collections whose key died go now: the key (and a value only
        // it kept alive) is swept, and nothing may observe it through the table. The removed
        // entries are held until the garbage is released.
        for ptr in &self.weak_live {
            let data = interp.map_data.get_mut(ptr).unwrap();
            let first = self.removed.len();
            self.removed.extend(
                data.iter()
                    .filter(|(k, _)| matches!(&*k.get(), Value::Obj(ko) if !ko.gc_marked()))
                    .map(|(k, v)| (k.unpack(), v.unpack())),
            );
            for (k, _) in &self.removed[first..] {
                data.remove(k);
            }
        }

        // Garbage scopes are held like the garbage objects; every scope's scratch is reset for
        // the next collection.
        let dead_scopes = &mut self.dead_scopes;
        value::scope_registry_view(|reg| {
            for w in reg {
                // SAFETY: the registry holds only live scopes.
                let c = unsafe { scope_scratch(w.as_ptr()) };
                if c.get() & SCOPE_MARK == 0 {
                    dead_scopes.extend(w.upgrade());
                }
                c.set(0);
            }
        });
    }

    fn evict_all(&mut self, garbage: &[Gc]) {
        #[cfg(feature = "embed")]
        crate::embed_convert::sweep_host_class_cache(self.interp, garbage);
        self.interp.lang.sweep_intrinsics(garbage);
        self.interp.ta_cache_clear();
    }

    fn evict(&mut self, o: &Gc) {
        let ptr = Gc::as_ptr(o) as usize;
        #[cfg(feature = "embed")]
        if let Some(heap) = &mut self.host_heap {
            heap.free(ptr);
        }
        let interp = &mut *self.interp;
        #[cfg(feature = "embed")]
        crate::embed_convert::sweep_host_identity_owner_pin(interp, ptr);
        // Most tables are empty in most programs: skip them without hashing.
        macro_rules! evict {
            ($($t:ident),*) => {$(
                if !interp.$t.is_empty() {
                    interp.$t.remove(&ptr);
                }
            )*};
        }
        evict!(
            class_info,
            map_data,
            typed_arrays,
            data_views,
            regexps,
            proxies,
            proxy_realms,
            temporal,
            array_buffers,
            ta_buffer,
            shared_buffers,
            generators,
            async_gens,
            async_gen_busy,
            async_gen_queue,
            mapped_arguments,
            deferred_ns,
            module_ns,
            gc_pins
        );
        #[cfg(feature = "embed")]
        if let Some(registry) = interp
            .host_state
            .get_mut::<crate::embed_realms::WindowProxyRegistry>()
        {
            registry.sweep(ptr);
        }
        #[cfg(feature = "embed")]
        if let Some(hooks) = interp.host_state.get_mut::<super::LazyGlobalHooks>() {
            hooks.sweep(ptr);
        }
    }

    fn after_clear(&mut self) {
        self.interp.shrink_side_tables();
        // Sweep garbage scopes the same way: emptying them breaks env-involving cycles.
        for e in &self.dead_scopes {
            let imports = {
                let mut b = e.borrow_mut();
                b.vars.clear();
                b.parent = None;
                b.clear_rare_edges()
            };
            drop(imports);
        }
    }

    fn after_drop(&mut self) {
        drop(std::mem::take(&mut self.dead_scopes));
        drop(std::mem::take(&mut self.removed));
        drop(std::mem::take(&mut self.dead_realms));
        // Class instances whose objects were just collected still hold their Rust payloads until
        // the next sweep, which creation alone defers until the table has grown by half.
        #[cfg(feature = "embed")]
        self.interp.sweep_host_objects();
        // FinalizationRegistry targets may have died: the next checkpoint scans for them.
        self.interp.weak_note_collection();
    }

    fn after_sweep(&mut self, stats: &Stats) {
        // Function bodies that ran (a module initialiser, a one-shot setup path) and then sat
        // untouched for a whole collection interval are released here and re-parsed if they
        // are ever called again. This runs on every collection rather than only the ones that
        // trim: the pass is a flat loop over one `Weak` per lazily-parsed function (sub-
        // millisecond at 100k entries), and the bodies it frees are the bulk of a bundle's
        // retained AST, which no other pass would reclaim.
        let flushed = value::flush_cold_lazy_bodies();
        if flushed > 0 && std::env::var_os("LUMEN_GC_LOG").is_some() {
            eprintln!("[gc] released {flushed} cold function bodies");
        }
        if std::env::var_os("LUMEN_HEAP_CENSUS").is_some() {
            self.interp.heap_census();
        }
        // Rate-limited: a steady cyclic-garbage churn collects every few milliseconds, and
        // draining the allocator cache each time turned every later allocation into a system
        // heap call until the cache refilled.
        #[cfg(not(target_arch = "wasm32"))]
        if (stats.garbage >= 50_000 || flushed >= 512) && value::gc_allocator_trim_due() {
            crate::fastalloc::trim();
        }
        #[cfg(target_arch = "wasm32")]
        let _ = stats;
        // An OOM-killed guest cannot print the normal-exit memory report. Opt-in
        // checkpoints expose retained structures while the process is still alive.
        if crate::memstats::enabled() && std::env::var_os("LUMEN_MEM_GC").is_some() {
            self.interp.mem_report();
        }
    }
}

impl Interp {
    /// The scopes `o` refers to: a user function's closure environment, a mapped `arguments`
    /// object's aliased parameter scope, and a class constructor's field-initializer environment.
    fn visit_object_scopes(&self, o: &Gc, f: &mut impl FnMut(&Env)) {
        if let Some(bindings) = self.module_ns.get(&(Gc::as_ptr(o) as usize)) {
            for binding in bindings.values() {
                if let crate::modules::NsBinding::Live(environment, _) = binding { f(environment); }
            }
        }
        // Only a user function (a class constructor) can have `class_info`, and only an
        // arguments exotic object `mapped_arguments`: the rest of the heap skips both probes.
        let (user, arguments) = {
            let b = o.borrow();
            let user = if let Callable::User(user) = &b.call {
                f(&user.env);
                true
            } else {
                false
            };
            (user, matches!(b.exotic, Exotic::Arguments))
        };
        if !(user && !self.class_info.is_empty() || arguments && !self.mapped_arguments.is_empty())
        {
            return;
        }
        let ptr = Gc::as_ptr(o) as usize;
        if let Some((env, _)) = self.mapped_arguments.get(&ptr) {
            f(env);
        }
        if let Some(ci) = self.class_info.get(&ptr) {
            f(&ci.field_env);
        }
    }

    fn trace_anchor_edges(&self, ptr: usize, m: &mut Marker<Object>, scopes: &mut Vec<ScopePtr>) {
        if let Some((t, h)) = self.proxies.get(&ptr) {
            for v in [t, h] {
                if let Value::Obj(c) = v {
                    m.mark(c);
                }
            }
        }
        #[cfg(feature = "embed")]
        crate::embed_convert::trace_host_identity_owner(self, ptr, &mut |value| {
            if let Value::Obj(object) = value {
                m.mark(object);
            }
        });
        #[cfg(feature = "embed")]
        crate::embed_convert::trace_host_class_cache(self, ptr, &mut |object| m.mark(object));
        self.lang.trace_intrinsic_edges(ptr, &mut |object| m.mark(object));
        #[cfg(feature = "embed")]
        if let Some(target) = self.window_proxy_target(ptr) {
            if let Value::Obj(target) = target {
                m.mark(&target);
            }
        }
        if self.multi_realm() {
            if let Some(r) = self.realms.get(&ptr).filter(|r| r.collectable) {
                r.for_each_object(|c| m.mark(c));
                mark_scope(scopes, Rc::as_ptr(&r.global_env));
            }
        }
    }

    fn gc_anchors(&self, host_owners: &[usize]) -> FastSet<usize> {
        let mut out = Vec::new();
        out.extend(self.proxies.keys().copied());
        self.lang.intrinsic_anchors(&mut out);
        if self.multi_realm() {
            out.extend(self.realms.iter().filter(|(_, r)| r.collectable).map(|(k, _)| *k));
        }
        #[cfg(feature = "embed")]
        {
            out.extend_from_slice(host_owners);
            crate::embed_convert::host_class_cache_anchors(self, &mut out);
            self.window_proxy_anchors(&mut out);
        }
        #[cfg(not(feature = "embed"))]
        let _ = host_owners;
        out.into_iter().collect()
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn gc_collect(&mut self) {
        self.gc_collect_cycles();
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gc_collect(&mut self) {
        use crate::gc_log::{GcEvent, GcObserver};
        let Some(epoch) = self.host_state.get::<GcObserver>().map(|o| o.epoch) else {
            return self.gc_collect_cycles();
        };
        let start = web_time::Instant::now();
        self.gc_collect_cycles();
        let duration = start.elapsed();
        let Some(observer) = self.host_state.get_mut::<GcObserver>() else {
            return;
        };
        let forced = std::mem::take(&mut observer.forced_next);
        observer.events.push(GcEvent {
            start: start.saturating_duration_since(epoch),
            duration,
            forced,
        });
        if !std::mem::replace(&mut observer.queued, true) {
            let callback = observer.callback.clone();
            self.queue_microtask(callback);
        }
    }

    fn gc_collect_cycles(&mut self) {
        #[cfg(feature = "embed")]
        if self.host_heap.is_some() && self.is_off_driver() {
            let _ = self.on_driver(|engine| {
                engine.gc_collect_cycles();
                Ok(Value::Undefined)
            });
            return;
        }
        let _phase = crate::cpuprof::phase(crate::cpuprof::Phase::Gc);
        #[cfg(feature = "embed")]
        crate::embed_convert::retain_host_identities(self);
        self.str_units.clear();
        #[cfg(feature = "embed")]
        let host_owners = {
            let mut owners = Vec::new();
            crate::embed_convert::host_identity_owner_keys(self, &mut owners);
            owners
        };
        #[cfg(not(feature = "embed"))]
        let host_owners: Vec<usize> = Vec::new();
        super::GC_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut host = JsCollect {
            interp: self,
            host_owners,
            counts: ScopeCounts::default(),
            scopes: Vec::new(),
            realm_function_prototypes: FastMap::default(),
            anchors: FastSet::default(),
            #[cfg(feature = "embed")]
            host_heap: None,
            weak_live: Vec::new(),
            vm_realms: false,
            retain_min: std::env::var("LUMEN_GC_RETAIN").ok().and_then(|v| v.parse::<usize>().ok()),
            retain_realms: std::env::var_os("LUMEN_GC_RETAIN_REALMS").is_some(),
            removed: Vec::new(),
            dead_scopes: Vec::new(),
            dead_realms: Vec::new(),
            dead_maps: Vec::new(),
        };
        #[cfg(feature = "embed")]
        {
            host.host_heap = host.interp.host_heap.take();
        }
        value::with_gc_heap(|heap| lumen_vm::collect::collect(heap, &mut host));
        #[cfg(feature = "embed")]
        if let Some(mut heap) = host.host_heap.take() {
            heap.done();
            host.interp.host_heap = Some(heap);
        }
    }

    /// Pointer-keyed side tables keep their peak capacity after a burst of short-lived buffers
    /// or views; give the space back once they are mostly empty.
    fn shrink_side_tables(&mut self) {
        use lumen_common::fasthash::shrink_sparse as shrink;
        shrink(&mut self.array_buffers);
        shrink(&mut self.typed_arrays);
        shrink(&mut self.ta_buffer);
        shrink(&mut self.data_views);
        shrink(&mut self.gc_pins);
        shrink(&mut self.class_info);
        shrink(&mut self.map_data);
        shrink(&mut self.proxies);
        shrink(&mut self.proxy_realms);
        shrink(&mut self.generators);
        shrink(&mut self.regexps);
        shrink(&mut self.temporal);
        shrink(&mut self.shared_buffers);
        shrink(&mut self.mapped_arguments);
        shrink(&mut self.deferred_ns);
        shrink(&mut self.module_ns);
        shrink(&mut self.async_gen_queue);
        lumen_common::fasthash::shrink_sparse_set(&mut self.async_gens);
        lumen_common::fasthash::shrink_sparse_set(&mut self.async_gen_busy);
    }

    /// Debug: `LUMEN_GC_RETAIN=<bytes>` prints, for every live ArrayBuffer of at least that many
    /// bytes, the chain of holders that kept it reachable in the last mark (first-found path).
    fn gc_dump_retainers(&self, min: usize, parents: &FastMap<usize, usize>) {
        for (ptr, store) in self.array_buffers.iter() {
            if store.len() >= min {
                eprintln!("[gc-retain] ArrayBuffer {ptr:#x} {} bytes", store.len());
                Self::gc_dump_chain(*ptr, parents);
            }
        }
    }

    /// `LUMEN_GC_RETAIN_REALMS=1`: the retainers of every collectable realm's global that is
    /// still reachable.
    fn gc_dump_realm_retainers(&self, parents: &FastMap<usize, usize>) {
        for (k, r) in self.realms.iter() {
            if r.collectable && r.global.gc_marked() {
                eprintln!("[gc-retain] realm {k} global {:#x}", Gc::as_ptr(&r.global) as usize);
                Self::gc_dump_chain(Gc::as_ptr(&r.global) as usize, parents);
            }
        }
    }

    fn gc_dump_chain(start: usize, parents: &FastMap<usize, usize>) {
        fn describe_obj(p: usize) -> String {
            // SAFETY: a marked object is alive and nothing is released during marking.
            let o = ManuallyDrop::new(unsafe { Gc::from_raw(p as *const ObjCell) });
            let b = o.borrow();
            let keys: Vec<Rc<str>> = b.props.iter().take(5).map(|(k, _)| k).collect();
            let name = b.props.get("name").map(|pr| pr.value());
            let kind = match &b.call {
                Callable::None => "object",
                Callable::User(_) => "function",
                _ => "native",
            };
            match name {
                Some(Value::Str(n)) if kind != "object" => format!("{kind} {n} {p:#x}"),
                _ => format!("{kind} {p:#x} keys={keys:?}"),
            }
        }
        {
            let mut cur = start;
            for _ in 0..80 {
                let Some(&parent) = parents.get(&cur) else {
                    eprintln!("[gc-retain]   <- root (external strong reference)");
                    break;
                };
                if parent & 1 == 1 {
                    // SAFETY: a marked scope is alive.
                    let b = unsafe { &*((parent & !1) as ScopePtr) }.borrow();
                    let via = b.vars.iter().find_map(|(k, bind)| match &bind.value {
                        Value::Obj(o) if Gc::as_ptr(o) as usize == cur => Some(k.to_string()),
                        _ => None,
                    });
                    let vars: Vec<&str> = b.vars.keys().take(8).map(|k| &**k).collect();
                    eprintln!("[gc-retain]   <- scope {:#x} var {via:?} (vars {vars:?})", parent & !1);
                } else {
                    // SAFETY: as above.
                    let o = ManuallyDrop::new(unsafe { Gc::from_raw(parent as *const ObjCell) });
                    let via = o.borrow().props.iter().find_map(|(k, pr)| match pr.value() {
                        Value::Obj(c) if Gc::as_ptr(&c) as usize == cur => Some(k.to_string()),
                        _ => None,
                    });
                    eprintln!("[gc-retain]   <- {} prop {via:?}", describe_obj(parent));
                }
                cur = parent;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(interp: &mut Interp, src: &str) {
        let body = crate::parser::parse_script(src, false).expect("parse");
        assert!(interp.run_program_parsed(&body).is_ok(), "script threw");
    }

    /// Side-table names with an entry whose key is no live object. `regexps` is exempt: its
    /// entries are tied to a weak handle and pruned lazily.
    fn stale_side_tables(interp: &Interp) -> Vec<&'static str> {
        let mut live = std::collections::HashSet::new();
        value::gc_for_each_live(|o| {
            live.insert(Gc::as_ptr(o) as usize);
        });
        let mut stale = Vec::new();
        macro_rules! check {
            ($($table:ident),*) => {$(
                if interp.$table.keys().any(|k| !live.contains(k)) {
                    stale.push(stringify!($table));
                }
            )*};
        }
        check!(
            class_info,
            map_data,
            typed_arrays,
            data_views,
            proxies,
            proxy_realms,
            temporal,
            array_buffers,
            ta_buffer,
            shared_buffers,
            generators,
            mapped_arguments,
            deferred_ns,
            module_ns,
            gc_pins
        );
        stale
    }

    /// A sweep frees a marked object only when a garbage object's own entry or closure was its
    /// sole holder; such an object has no entries of its own, because anything with a side-table
    /// entry is pinned (`gc_pin`) and so dies only in a sweep that evicts the entries first.
    #[test]
    fn objects_freed_with_their_garbage_holder_leave_no_side_table_entries() {
        let mut interp = Interp::new();
        run(
            &mut interp,
            "(function () {
               for (let round = 0; round < 3; round++) {
                 for (let i = 0; i < 200; i++) {
                   const m = new Map([[i, i]]), s = new Set([m]), w = new WeakMap([[m, s]]);
                   const px = new Proxy(m, {});
                   const ta = new Uint8Array(new ArrayBuffer(8));
                   const dv = new DataView(ta.buffer);
                   const arrayBuffer = new ArrayBuffer(4), view = new Int8Array(arrayBuffer);
                   function* g() { yield px; }
                   const it = g(); it.next();
                   class C { static #p = m; x = s; }
                   const args = (function (a) { return arguments; })(1);
                   const bound = function () {}.bind(null, m, px, ta, dv);
                   const hold = { m, s, w, px, ta, dv, it, C, args, bound, view };
                   hold.self = hold; m.set('hold', hold); px.hold = hold;
                 }
                 $262.gc();
               }
             })();",
        );
        for _ in 0..3 {
            interp.gc_collect();
        }
        assert_eq!(stale_side_tables(&interp), Vec::<&str>::new());
    }

    #[test]
    fn anchored_side_table_edges_survive_collection() {
        let mut interp = Interp::new();
        run(
            &mut interp,
            "globalThis.px = (function () {
               const target = { value: 41, self: null }, handler = { get(t, k) { return t[k]; } };
               target.self = target; handler.target = target;
               return new Proxy(target, handler);
             })();
             for (const x of [1, 2, 3]) {}
             [1, 2].map(function (x) { return x; });
             globalThis.done = 0;
             Promise.resolve(1).then(function () { globalThis.done = 1; });",
        );
        for _ in 0..3 {
            interp.gc_collect();
        }
        run(
            &mut interp,
            "if (px.value !== 41 || px.self.value !== 41) throw new Error('proxy edges lost');
             let sum = 0;
             for (const x of [1, 2, 3]) sum += x;
             if (sum !== 6 || [1, 2].map(function (x) { return x * 2; })[1] !== 4) throw new Error('array caches lost');
             Promise.resolve(2).then(function () { globalThis.done = 2; });",
        );
        for _ in 0..3 {
            interp.gc_collect();
        }
        run(&mut interp, "Promise.resolve().then(function () { if (!(done >= 1)) throw new Error('promise lost'); });");
    }
}
