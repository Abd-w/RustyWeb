//! The web platform's own WebAssembly tests (<https://github.com/web-platform-tests/wpt>), without a
//! page. `WPT` is where they are, `WPT_ONLY` a part of the names of the files to run.
//!
//! `known-failures.txt` lists what fails: a new failure and a line that is no longer true both fail
//! this test.

use std::collections::BTreeSet;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use lumen_js::embed::Value;
use lumen_js::{Completion, Engine};
use lumen_wasm::NoHost;

/// Before testharness.js: what it wants of a shell.
const BEFORE: &str = "var self = globalThis; var console = { log() {}, error() {}, warn() {} };";
/// After testharness.js.
const AFTER: &str = r#"
var results = [];
setup({ output: false, explicit_done: true });
add_result_callback(test => { if (test.status !== 0) results.push(test.name + "\n" + test.message); });
var harness = "The tests did not finish.";
var count = 0;
add_completion_callback((tests, status) => { count = tests.length; harness = status.status === 0 ? "" : String(status.message); });
"#;
/// What scripts of a page have that the tests of WebAssembly use.
const SHELL: &str = "var location = { search: '', pathname: '/', href: 'http://web-platform.test/' };";

fn known_failures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/known-failures.txt")
}

fn files(directory: &Path, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, found);
        } else if path.to_string_lossy().ends_with(".any.js") || path.to_string_lossy().ends_with(".wast.js.html") {
            found.push(path);
        }
    }
}

/// The scripts of a test, in their order.
fn scripts(root: &Path, file: &Path) -> Vec<PathBuf> {
    let text = std::fs::read_to_string(file).expect("a test");
    let is_script = file.extension().is_some_and(|extension| extension == "js");
    let mark = if is_script { "// META: script=" } else { "<script src=\"" };
    let mut scripts: Vec<PathBuf> = text
        .lines()
        .filter_map(|line| line.trim().strip_prefix(mark))
        .map(|name| name.split('"').next().unwrap_or(name))
        .filter(|name| !name.starts_with("/resources/testharness"))
        .map(|name| match name.strip_prefix('/') {
            Some(name) => root.join(name),
            None => file.parent().expect("a directory").join(name),
        })
        .collect();
    if is_script {
        scripts.push(file.to_owned());
    }
    scripts
}

fn text(engine: &mut Engine, name: &str) -> Vec<String> {
    let global = engine.global_this();
    let value = engine.ctx().get_member(&global, name).unwrap_or(Value::Undefined);
    let list = match engine.ctx().iterable_to_list(&value, 1 << 20) {
        Ok(list) if !matches!(value, Value::Str(_)) => list,
        _ => vec![value],
    };
    list.iter().map(|value| engine.ctx().coerce_string(value).map_or_else(|_| "?".into(), |text| text.to_string())).collect()
}

/// Run one file: how many tests it has, and the names and messages of those that failed.
fn run(root: &Path, file: &Path) -> (usize, Vec<String>) {
    let mut engine = Engine::new();
    lumen_wasm::install(engine.ctx(), Rc::new(NoHost));
    let harness = std::fs::read_to_string(root.join("resources/testharness.js")).expect("testharness.js");
    let mut sources = vec![BEFORE.to_owned(), harness, AFTER.to_owned(), SHELL.to_owned()];
    for script in scripts(root, file) {
        sources.push(std::fs::read_to_string(&script).unwrap_or_else(|error| format!("throw new Error({:?});", format!("{script:?}: {error}"))));
    }
    let mut failed = Vec::new();
    for source in sources {
        match engine.eval(&source, false) {
            Ok(Completion::Value(_)) => {}
            Ok(Completion::Throw { name, message }) => failed.push(format!("(script)\n{name}: {message}")),
            Err(error) => failed.push(format!("(script)\n{}", error.message)),
        }
    }
    let _ = engine.eval("done();", false);
    failed.extend(text(&mut engine, "results"));
    for message in text(&mut engine, "harness") {
        if !message.is_empty() {
            failed.push(format!("(harness)\n{message}"));
        }
    }
    let count = text(&mut engine, "count").first().and_then(|count| count.parse().ok()).unwrap_or(0);
    (count, failed)
}

#[test]
fn web_platform_tests() {
    let Some(root) = std::env::var_os("WPT").map(PathBuf::from) else {
        eprintln!("WPT is not set: skipped");
        return;
    };
    let only = std::env::var("WPT_ONLY").unwrap_or_default();
    let mut list = Vec::new();
    // The tests in the other directories need a page or a module loader.
    files(&root.join("wasm/core"), &mut list);
    files(&root.join("wasm/jsapi"), &mut list);
    list.sort();
    list.retain(|file| file.to_string_lossy().contains(&only));
    let next = AtomicUsize::new(0);
    let found = Mutex::new((0, Vec::new()));
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let work = || {
                while let Some(file) = list.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let name = file.strip_prefix(&root).expect("under the root").to_string_lossy().into_owned();
                    let (count, failed) = run(&root, file);
                    let mut found = found.lock().unwrap();
                    found.0 += count;
                    found.1.extend(failed.into_iter().map(|failed| (name.clone(), failed)));
                }
            };
            std::thread::Builder::new().stack_size(lumen_common::stack::MAIN_THREAD_STACK_SIZE).spawn_scoped(scope, work).expect("a thread");
        }
    });
    let (count, mut failed) = found.into_inner().unwrap();
    failed.sort();
    let now: BTreeSet<String> =
        failed.iter().map(|(file, failed)| format!("{file}: {}", failed.lines().next().unwrap_or_default())).collect();
    let mut report = String::new();
    for (file, failed) in &failed {
        let _ = writeln!(report, "{file}: {}", failed.replace('\n', "\n    "));
    }
    if let Some(path) = std::env::var_os("WPT_REPORT") {
        std::fs::write(path, &report).expect("a report");
    }
    eprintln!("{count} tests in {} files, {} failed", list.len(), failed.len());
    if std::env::var_os("WPT_BLESS").is_some() {
        let lines: String = now.iter().map(|line| format!("{line}\n")).collect();
        std::fs::write(known_failures(), lines).expect("the list of failures");
        return;
    }
    let known = std::fs::read_to_string(known_failures()).unwrap_or_default();
    let known: BTreeSet<String> = known.lines().filter(|line| line.contains(&only)).map(str::to_owned).collect();
    let new: Vec<&String> = now.difference(&known).collect();
    let gone: Vec<&String> = known.difference(&now).collect();
    assert!(new.is_empty() && gone.is_empty(), "new failures: {new:#?}\nno longer failures: {gone:#?}");
}
