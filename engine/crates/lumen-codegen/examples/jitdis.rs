//! Disassemble JIT dumps: `jitdis <file.bin|file.wasm>...`.
//!
//! `.bin` files are x86-64 machine code (as `LUMEN_VM_JIT_DUMP=<dir>` writes them), printed in
//! Intel syntax with offsets; `.wasm` files are printed as WebAssembly text.

fn main() {
    let files: Vec<String> = std::env::args().skip(1).collect();
    if files.is_empty() {
        eprintln!("usage: jitdis <file.bin|file.wasm>...");
        std::process::exit(2);
    }
    for path in files {
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        println!("; {path} ({} bytes)", bytes.len());
        if path.ends_with(".wasm") {
            match wasmprinter::print_bytes(&bytes) {
                Ok(text) => println!("{text}"),
                Err(e) => println!("; invalid module: {e}"),
            }
        } else {
            x64(&bytes);
        }
    }
}

fn x64(code: &[u8]) {
    use iced_x86::{Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter};
    let mut decoder = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
    let mut fmt = IntelFormatter::new();
    fmt.options_mut().set_first_operand_char_index(8);
    let mut text = String::new();
    let mut inst = Instruction::default();
    while decoder.can_decode() {
        decoder.decode_out(&mut inst);
        text.clear();
        fmt.format(&inst, &mut text);
        println!("{:6x}  {text}", inst.ip());
    }
}
