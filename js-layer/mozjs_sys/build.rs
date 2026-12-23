//! Connects the functions that `src/generated/` declares to the ones in `src/api/`.
//!
//! For each declaration this writes a function with the declared linker name and the declared
//! types. It calls the `pub unsafe fn` of the same name in `src/api/`, so the compiler checks that
//! the two agree, or `api::missing` when there is none.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::path::Path;
use std::{env, fs};

struct Declared {
    name: String,
    link: String,
    abi: String,
    /// `(name: type, ...) -> type`
    signature: String,
}

/// The functions declared in the `extern` blocks of bindgen's output.
fn declared(source: &str) -> Vec<Declared> {
    let mut found = Vec::new();
    let mut link = None;
    let mut abi = "";
    let mut lines = source.lines().map(str::trim);
    while let Some(line) = lines.next() {
        if let Some(rest) = line.strip_prefix("extern \"") {
            abi = rest.split('"').next().unwrap();
        } else if let Some(rest) = line.strip_prefix("#[link_name = \"\\u{1}") {
            link = rest.strip_suffix("\"]").map(str::to_owned);
        } else if let Some(rest) = line.strip_prefix("pub fn ") {
            // Only a declaration ends in `;`: a function with a body opens a brace first.
            let mut text = rest.to_owned();
            while !text.ends_with(';') && !text.ends_with('{') {
                let Some(next) = lines.next() else { break };
                text.push(' ');
                text.push_str(next);
            }
            if let Some(text) = text.strip_suffix(';') {
                let at = text.find('(').expect("a parameter list");
                let name = text[..at].to_owned();
                found.push(Declared {
                    abi: abi.to_owned(),
                    link: link.take().unwrap_or_else(|| name.clone()),
                    signature: text[at..].to_owned(),
                    name,
                });
            }
            link = None;
        } else if !line.starts_with("#[") {
            link = None;
        }
    }
    found
}

/// The names of the parameters of `signature`.
fn arguments(signature: &str) -> Vec<&str> {
    let (mut depth, mut start, mut names) = (0, 1, Vec::new());
    let bytes = signature.as_bytes();
    for (at, byte) in bytes.iter().enumerate() {
        match byte {
            b'(' | b'<' | b'[' => depth += 1,
            b'>' if bytes[at - 1] == b'-' => {}
            b')' | b'>' | b']' => depth -= 1,
            _ => {}
        }
        if (*byte == b',' && depth == 1) || depth == 0 {
            if let Some((name, _)) = signature[start..at].split_once(':') {
                names.push(name.trim());
            }
            start = at + 1;
        }
        if depth == 0 {
            break;
        }
    }
    names
}

/// The names of the `pub unsafe fn`s in the files of `dir`.
fn implemented(dir: &Path) -> HashSet<String> {
    let mut names = HashSet::new();
    for file in fs::read_dir(dir).expect("src/api").map(|e| e.unwrap().path()) {
        for line in fs::read_to_string(file).unwrap().lines() {
            if let Some(rest) = line.strip_prefix("pub unsafe fn ") {
                let end = rest.find(['(', '<']).expect("a parameter list");
                assert!(names.insert(rest[..end].to_owned()), "two functions named {}", &rest[..end]);
            }
        }
    }
    names
}

fn main() {
    println!("cargo:rerun-if-changed=src/generated");
    println!("cargo:rerun-if-changed=src/api");
    let mut implemented = implemented(Path::new("src/api"));
    let mut out = String::new();
    let mut links = HashSet::new();
    let mut uses: HashMap<String, usize> = HashMap::new();
    for (file, root) in [("jsapi", "crate::generated::root"), ("gluebindings", "crate::glue")] {
        let source = fs::read_to_string(format!("src/generated/{file}.rs")).unwrap();
        writeln!(out, "mod {file} {{\n    use {root} as root;").unwrap();
        for f in declared(&source) {
            if !links.insert(f.link.clone()) {
                continue;
            }
            let Declared { abi, name, link, signature } = f;
            // Rust cannot define C's variable arguments. Where they are pointers, the systems we
            // build for pass them like the named ones, and no caller has more than two.
            let signature = signature.replace("...", "a: *const std::ffi::c_char, b: *const std::ffi::c_char");
            // The other one of these has C++ types that only SpiderMonkey itself can use.
            let foreign = file == "jsapi" && name == "NewProxyObject";
            if implemented.contains(&name) && !foreign {
                *uses.entry(name.clone()).or_default() += 1;
                let args = arguments(&signature).join(", ");
                writeln!(out, "    #[export_name = \"{link}\"]\n    unsafe extern \"{abi}\" fn {name}{signature} {{ crate::api::{name}({args}) }}").unwrap();
            } else {
                writeln!(out, "    #[export_name = \"{link}\"]\n    extern \"{abi}\" fn missing_{}() -> ! {{ crate::api::missing(\"{name}\") }}", links.len()).unwrap();
            }
        }
        out.push_str("}\n");
    }
    for (name, count) in uses {
        assert!(count == 1, "{name} is declared {count} times");
        implemented.remove(&name);
    }
    assert!(implemented.is_empty(), "not declared in src/generated: {implemented:?}");
    fs::write(Path::new(&env::var_os("OUT_DIR").unwrap()).join("exports.rs"), out).unwrap();
}
