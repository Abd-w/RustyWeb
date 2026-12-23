//! Which functions of the given scripts the compiler refuses, and why: run it with
//! `LUMEN_TIER_LOG=1`. A path that ends in `.mjs` is a module.
use lumen_js::precompiled::CompiledUnit;
use lumen_js::SourceKind;

fn main() {
    for path in std::env::args().skip(1) {
        let source = std::fs::read_to_string(&path).expect("a readable script");
        let kind = if path.ends_with(".mjs") { SourceKind::Module } else { SourceKind::Script };
        match CompiledUnit::compile(&source, kind) {
            Ok(unit) => {
                let stats = unit.bytecode_stats();
                println!("{path}: {} of {} functions refused", stats.refused, stats.functions);
            }
            Err(error) => println!("{path}: {error}"),
        }
    }
}
