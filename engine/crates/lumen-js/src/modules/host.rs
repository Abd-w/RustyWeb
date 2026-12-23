//! Modules for a host that loads them itself, one at a time: it makes a module from its text, says
//! which module each of its requests led to, and then has the graph linked and evaluated.

use std::collections::HashMap;
use std::rc::Rc;

use super::{dep_map_key, deferred_specifiers, module_dependency_specifiers, ModuleKey};
use crate::ast::Stmt;
use crate::interpreter::{abrupt_value, stack_trace::host::{HostData, HostSource, SyntaxFailure}, Interp};
use crate::value::{Gc, Value};

/// A module that the host made. The engine keeps modules for as long as their realm.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostModule {
    key: ModuleKey,
    /// The identity of its realm's global object.
    realm: usize,
}

/// What an `import` or an `export … from` names.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostModuleRequest {
    pub specifier: String,
    /// The `type` attribute.
    pub module_type: Option<String>,
}

impl HostModuleRequest {
    fn key(&self) -> ModuleKey {
        dep_map_key(&self.specifier, self.module_type.as_deref())
    }
}

/// An `import()` that a script ran. The host settles `promise`.
pub struct HostImport {
    pub request: HostModuleRequest,
    pub promise: Value,
    /// What the host keeps with the script or module that ran it.
    pub data: Option<HostData>,
}

/// Called on the engine's own thread, in the realm of the script.
pub type HostImportHook = Rc<dyn Fn(&mut Interp, HostImport)>;

impl Interp {
    /// Let `hook` handle `import()`, in place of the engine's own loaders.
    pub fn set_host_import_hook(&mut self, hook: Option<HostImportHook>) {
        self.host_import_hook = hook;
    }

    /// The promise of an `import()`, if the host handles it.
    pub(super) fn host_import(&mut self, specifier: &str, module_type: Option<&str>) -> Option<Value> {
        let hook = self.host_import_hook.clone()?;
        let promise = self.new_promise();
        let request = HostModuleRequest { specifier: specifier.into(), module_type: module_type.map(Into::into) };
        let import = HostImport { request, promise: promise.clone(), data: self.current_host_data(0) };
        if self.is_off_driver() {
            let _ = self.on_driver(move |engine| {
                hook(engine, import);
                Ok(Value::Undefined)
            });
        } else {
            hook(self, import);
        }
        Some(promise)
    }

    /// ParseModule, in the active realm.
    pub fn compile_host_module(&mut self, source: &HostSource) -> Result<HostModule, Value> {
        let parsed = crate::parser::parse_module(source.text);
        let body = parsed.map_err(|error| self.host_syntax_error(source.name, &SyntaxFailure::new(source, error, 0)))?;
        let src = self.adopt_host_source(source);
        let module = self.new_host_module(source.name);
        let meta = Value::Obj(crate::value::Object::new(None));
        self.register_record(&module.key, Rc::new(body), src, meta, None, None);
        Ok(module)
    }

    /// CreateDefaultExportSyntheticModule, in the active realm.
    pub fn new_default_export_module(&mut self, default: Value) -> HostModule {
        let module = self.new_host_module("");
        self.register_record(&module.key, Rc::new(Vec::new()), None, Value::Undefined, Some(default), None);
        module
    }

    /// The default export of the JSON module with this text.
    pub fn parse_json_module(&mut self, source: &HostSource) -> Result<Value, Value> {
        crate::builtins::json::parse_file(self, source)
    }

    /// Modules can have the same URL, so each gets a number behind it.
    fn new_host_module(&mut self, name: &str) -> HostModule {
        self.host_module_count += 1;
        let key = ModuleKey::from(format!("{name}\0{}", self.host_module_count));
        HostModule { key, realm: Gc::as_ptr(&self.global) as usize }
    }

    fn check_realm(&self, module: &HostModule) {
        assert_eq!(module.realm, Gc::as_ptr(&self.global) as usize, "the realm of the module is active");
    }

    /// The modules that `module` needs, each once.
    pub fn host_module_requests(&self, module: &HostModule) -> Vec<HostModuleRequest> {
        self.check_realm(module);
        let mut requests = Vec::new();
        for (specifier, module_type) in module_dependency_specifiers(&self.module_recs[&module.key].body) {
            let request = HostModuleRequest { specifier, module_type };
            if !requests.contains(&request) {
                requests.push(request);
            }
        }
        requests
    }

    /// The module that the host found for `request`, if it did.
    pub fn host_module_dependency(&self, module: &HostModule, request: &HostModuleRequest) -> Option<HostModule> {
        self.check_realm(module);
        let key = self.module_recs[&module.key].resolved.get(&request.key())?;
        Some(HostModule { key: key.clone(), realm: module.realm })
    }

    pub fn set_host_module_dependency(&mut self, module: &HostModule, request: &HostModuleRequest, found: &HostModule) {
        self.check_realm(module);
        self.check_realm(found);
        let record = self.module_recs.get_mut(&module.key).expect("a module of this realm");
        record.resolved.insert(request.key(), found.key.clone());
    }

    /// What the host keeps with a module that it compiled.
    pub fn host_module_data(&self, module: &HostModule) -> Option<HostData> {
        self.check_realm(module);
        self.host_data_of(self.module_recs[&module.key].src.as_ref()?)
    }

    /// Whether linking is behind the module. Its requests are not needed any more then.
    pub fn is_host_module_linked(&self, module: &HostModule) -> bool {
        self.check_realm(module);
        self.module_recs[&module.key].linked
    }

    /// Link, after each request in the graph has led to a module. Returns the modules that may ask
    /// for `import.meta` and were not linked before.
    pub fn link_host_module(&mut self, module: &HostModule) -> Result<Vec<HostModule>, Value> {
        self.check_realm(module);
        let mut graph = Vec::new();
        self.connect(&module.key, &mut graph).map_err(abrupt_value)?;
        let linked: Vec<bool> = graph.iter().map(|key| self.module_recs[key].linked).collect();
        for key in &graph {
            // All of them, as a failure in a cycle leaves some of its modules linked.
            self.link_module(key).map_err(abrupt_value)?;
        }
        let new = graph.into_iter().zip(linked).filter(|(_, linked)| !linked).map(|(key, _)| key);
        let asking = new.filter(|key| {
            self.module_recs[key].src.as_ref().is_some_and(|src| {
                let text = src.text();
                text.contains("import") && text.contains("meta")
            })
        });
        Ok(asking.map(|key| HostModule { key, realm: module.realm }).collect())
    }

    /// Tell the records of `key` and of what it needs which modules their requests led to.
    fn connect(&mut self, key: &ModuleKey, graph: &mut Vec<ModuleKey>) -> Result<(), crate::interpreter::Abrupt> {
        let record = &self.module_recs[key];
        if graph.contains(key) || record.evaluated || record.started {
            return Ok(());
        }
        graph.push(key.clone());
        let mut needed = record.dep_keys.clone();
        if !record.linked {
            let body: Rc<Vec<Stmt>> = record.body.clone();
            let resolved: HashMap<ModuleKey, ModuleKey> = record.resolved.clone();
            needed.clear();
            for (specifier, module_type) in module_dependency_specifiers(&body) {
                let Some(found) = resolved.get(&dep_map_key(&specifier, module_type.as_deref())) else {
                    return Err(self.throw("TypeError", format!("the module '{specifier}' was not loaded")));
                };
                if !needed.contains(found) {
                    needed.push(found.clone());
                }
            }
            let deferred = deferred_specifiers(&body);
            let deferred = resolved.iter().filter(|(specifier, _)| deferred.get(specifier) == Some(&true));
            let deferred = deferred.map(|(_, found)| found.clone()).collect();
            let record = self.module_recs.get_mut(key).expect("still there");
            record.set_dependencies(resolved, needed.clone(), deferred);
        }
        needed.iter().try_for_each(|key| self.connect(key, graph))
    }

    /// Evaluate, after linking. The promise settles when the module and all it needs are done.
    pub fn evaluate_host_module(&mut self, module: &HostModule) -> Value {
        self.check_realm(module);
        let mut graph = Vec::new();
        self.collect_eager_graph(&module.key, &mut graph);
        for key in &graph[1..] {
            let record = &self.module_recs[key];
            if !record.evaluated && record.top_promise.is_none() {
                // Its failure is the failure of `module`, and reported as that alone.
                let promise = self.new_promise();
                self.mark_promise_handled(&promise);
                self.module_recs.get_mut(key).expect("still there").top_promise = Some(promise);
            }
        }
        self.evaluate_module_dynamic(&module.key)
    }

    /// The namespace object of a linked module.
    pub fn host_module_namespace(&self, module: &HostModule) -> Value {
        self.check_realm(module);
        self.module_recs[&module.key].ns.clone()
    }

    /// `import.meta`, which starts empty. The host fills it in before the module runs.
    pub fn host_module_meta(&self, module: &HostModule) -> Value {
        self.check_realm(module);
        self.module_recs[&module.key].meta.clone()
    }
}
