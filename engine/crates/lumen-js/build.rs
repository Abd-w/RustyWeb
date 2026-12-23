use std::collections::BTreeSet;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=LUMEN_LOCALES");
    println!("cargo:rustc-check-cfg=cfg(lumen_locale, values(any()))");
    println!("cargo:rustc-check-cfg=cfg(lumen_all_locales)");
    let raw = std::env::var("LUMEN_LOCALES").ok();
    let mut languages = BTreeSet::from(["en".to_owned()]);
    if let Some(raw) = &raw {
        for locale in raw.split(',') {
            let locale = locale.trim();
            assert!(
                !locale.is_empty()
                    && locale.split('-').all(|part| !part.is_empty()
                        && part.len() <= 8
                        && part.bytes().all(|byte| byte.is_ascii_alphanumeric())),
                "LUMEN_LOCALES must be comma-separated BCP47 locale tags"
            );
            let language = locale.split('-').next().unwrap();
            assert!(
                (2..=8).contains(&language.len())
                    && language.bytes().all(|byte| byte.is_ascii_alphabetic()),
                "invalid LUMEN_LOCALES language"
            );
            languages.insert(language.to_ascii_lowercase());
        }
    } else {
        println!("cargo:rustc-cfg=lumen_all_locales");
    }
    for language in &languages {
        println!("cargo:rustc-cfg=lumen_locale=\"{language}\"");
    }
    write_language_data(raw.is_some().then_some(&languages));
    let selection = if raw.is_none() {
        "None".to_owned()
    } else {
        format!("Some(&{:?})", languages.into_iter().collect::<Vec<_>>())
    };
    std::fs::write(
        PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("lumen_locales.rs"),
        format!("const SELECTED_LANGUAGES: Option<&[&str]> = {selection};\n"),
    )
    .unwrap();
}

/// Writes the language data of `Intl` that goes into the build: all of it, or the blocks of the
/// selected languages (and of "und", which the others build on). `src/intl/cldr.rs` has the layout.
fn write_language_data(selected: Option<&BTreeSet<String>>) {
    let source = "src/intl/cldr/locales.bin";
    println!("cargo:rerun-if-changed={source}");
    let all = std::fs::read(source).unwrap();
    let number = |at: usize| u32::from_le_bytes(all[at..at + 4].try_into().unwrap()) as usize;
    let count = number(0);
    let data = 4 + 12 * count;
    let (mut kept, mut index, mut blocks) = (0u32, Vec::new(), Vec::new());
    for at in (0..count).map(|n| 4 + 12 * n) {
        let language = std::str::from_utf8(&all[at..at + 3]).unwrap();
        let language = language.trim_end_matches('\0');
        if language != "und" && selected.is_some_and(|languages| !languages.contains(language)) {
            continue;
        }
        let end = if at + 12 < data {
            data + number(at + 16)
        } else {
            all.len()
        };
        kept += 1;
        index.extend_from_slice(&all[at..at + 4]);
        index.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
        index.extend_from_slice(&all[at + 8..at + 12]);
        blocks.extend_from_slice(&all[data + number(at + 4)..end]);
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("locales.bin");
    std::fs::write(out, [&kept.to_le_bytes()[..], &index, &blocks].concat()).unwrap();
}
