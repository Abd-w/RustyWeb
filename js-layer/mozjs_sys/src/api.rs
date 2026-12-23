//! The functions of the interface, under the names that `generated/` declares them with. `build.rs`
//! finds them by those names: each `pub unsafe fn` in `api/` is one of them.

#![allow(non_snake_case)]


mod arrays;
#[rustfmt::skip] // One line for each kind of typed array.
mod buffers;
mod builtins;
mod clone;
mod collection;
mod conversions;
mod errors;
mod modules;
mod objects;
mod principals;
mod promises;
mod properties;
mod proxies;
mod realms;
mod runtime;
mod scripts;
mod settings;
mod stacks;
mod strings;
mod webassembly;

pub(crate) use {
    arrays::*, buffers::*, builtins::*, clone::*, collection::*, conversions::*, errors::*, modules::*, objects::*, principals::*, promises::*, properties::*, proxies::*, realms::*, runtime::*, scripts::*, settings::*, stacks::*, strings::*, webassembly::*,
};

/// Called by the functions that have no implementation yet.
#[cold]
pub(crate) fn missing(name: &str) -> ! {
    panic!("RustyWeb's JavaScript engine does not have {name} yet")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::Path;

    /// A new version of Servo's code, or a change of ours to it, may need more than before.
    #[test]
    fn servo_names_no_function_that_is_missing() {
        let mut missing: BTreeSet<&str> = include_str!(concat!(env!("OUT_DIR"), "/exports.rs"))
            .split("missing(\"")
            .skip(1)
            .filter_map(|rest| rest.split('"').next())
            .collect();
        // Declared twice, and Servo uses the one that we have.
        assert!(missing.remove("NewProxyObject"));
        assert!(missing.len() > 100, "exports.rs looks different now");
        let vendor = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor");
        let mut named = BTreeSet::new();
        for part in ["servo-script", "servo-script-bindings"] {
            search(&vendor.join(part), &missing, &mut named);
        }
        assert!(named.is_empty(), "{named:?}");
    }

    fn search(folder: &Path, missing: &BTreeSet<&str>, named: &mut BTreeSet<String>) {
        for entry in folder.read_dir().unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                search(&path, missing, named);
            } else if path.extension().is_some_and(|kind| kind == "rs" || kind == "py") {
                let text = std::fs::read_to_string(&path).unwrap();
                let code = text.lines().map(|line| line.split("//").next().unwrap());
                let words = code.flat_map(|line| line.split(|c: char| !c.is_alphanumeric() && c != '_'));
                named.extend(words.filter(|word| missing.contains(word)).map(String::from));
            }
        }
    }
}
