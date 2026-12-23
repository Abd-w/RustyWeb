//! `Intl` gives the same text as Node in many languages. `fixtures/intl/samples.js` says how the
//! expected values are made.
#![cfg(feature = "intl")]

use lumen_js::{Completion, Engine};

const SAMPLES: &str = include_str!("fixtures/intl/samples.js");
const EXPECTED: &str = include_str!("fixtures/intl/expected.txt");

#[test]
fn same_text_as_node() {
    // A build with some languages only gives the others in English.
    if option_env!("LUMEN_LOCALES").is_some() {
        return;
    }
    let ours = match Engine::new().eval(SAMPLES, false).unwrap() {
        Completion::Value(text) => text,
        Completion::Throw { name, message } => panic!("{name}: {message}"),
    };
    let pairs = ours.lines().zip(EXPECTED.lines());
    let wrong: Vec<String> = pairs
        .filter(|(ours, expected)| ours != expected)
        .map(|(ours, expected)| format!("ours {ours}\nnode {expected}"))
        .collect();
    assert_eq!(ours.lines().count(), EXPECTED.lines().count());
    assert!(
        wrong.is_empty(),
        "{} differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
