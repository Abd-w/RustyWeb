//! Turning `lumen-codegen` IR into code that runs on this host, for every language's JIT front
//! end: the target's pointer types, the per-target backend (machine code in executable memory on
//! x86-64, AArch64 and 32-bit ARM Linux; a WebAssembly module instantiated by the embedder on
//! wasm32; nothing elsewhere), loading with eviction retries when executable memory runs out, and
//! the background compile thread.
//!
//! [`generate`] is the pure half of a compile (it touches no engine state and may run on the
//! [`worker`]); [`load`] places the result and must run on the engine thread.

use lumen_codegen::{MemKind, Type};

/// The IR type of a pointer on this target: I64 on 64-bit hosts, I32 on wasm32.
#[cfg(target_pointer_width = "64")]
pub const PTR: Type = Type::I64;
#[cfg(target_pointer_width = "32")]
pub const PTR: Type = Type::I32;
/// A handle payload loaded zero-extended to I64 (on 32-bit hosts bytes 12..16 of a handle
/// value are padding; see `value`).
#[cfg(target_pointer_width = "64")]
pub const HANDLE_AS_I64: MemKind = MemKind::I64;
#[cfg(target_pointer_width = "32")]
pub const HANDLE_AS_I64: MemKind = MemKind::I64U32;
/// The memory access loading or storing a pointer.
#[cfg(target_pointer_width = "64")]
pub const PTR_MEM: MemKind = MemKind::I64;
#[cfg(target_pointer_width = "32")]
pub const PTR_MEM: MemKind = MemKind::I32;
/// A `u32` field loaded zero-extended to a pointer-sized ([`PTR`]) integer, to compare with a
/// `usize`.
#[cfg(target_pointer_width = "64")]
pub const U32_AS_PTR: MemKind = MemKind::I64U32;
#[cfg(target_pointer_width = "32")]
pub const U32_AS_PTR: MemKind = MemKind::I32;

/// Instantiates a WebAssembly module of one function over the engine's memory and table and
/// returns the function's table index (wasm32 only; see [`config`]).
pub type WasmHost = fn(&[u8]) -> Option<u32>;

/// Code loaded by [`load`]: `keep` owns the memory (dropping it frees the code), `entry` is the
/// address of the first function (on wasm32 its table index).
pub struct Loaded {
    pub keep: Box<dyn std::any::Any>,
    pub entry: usize,
    /// Bytes of machine code (0 on wasm32).
    pub len: usize,
    /// The start of the machine code (null on wasm32).
    pub start: *const u8,
}

/// The function a generated entry is called through: `extern "C-unwind" fn(frame) -> exit word`.
pub type Entry<F> = unsafe extern "C-unwind" fn(*mut F) -> u64;

pub use backend::{code_bytes, config, generate, load, Config, Payload};

/// x86-64, AArch64 and 32-bit ARM Linux: machine code in executable memory. iOS forbids runtime
/// code generation, so it keeps the interpreter.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(target_os = "ios")),
    all(target_arch = "arm", any(target_os = "linux", target_os = "android"))
))]
mod backend {
    use super::*;
    use crate::exec::tier::EVICT_ROUNDS;
    #[cfg(target_arch = "aarch64")]
    use lumen_codegen::aarch64 as native;
    #[cfg(target_arch = "arm")]
    use lumen_codegen::arm32 as native;
    #[cfg(target_arch = "x86_64")]
    use lumen_codegen::x64 as native;

    pub struct Config {
        native: native::Config,
        alignment: usize,
    }

    pub type Payload = native::Compiled;

    /// The host backend's configuration: entry `alignment` (16 or 64), CPU `features` bits of
    /// `lumen_common::target` (`None`: the backend's own host detection).
    pub fn config(alignment: usize, features: Option<u64>, _wasm_host: Option<WasmHost>) -> Config {
        let native = native::Config::host(None);
        #[cfg(target_arch = "aarch64")]
        let native = match features {
            Some(features) => native::Config { features, ..native },
            None => native,
        };
        #[cfg(target_arch = "x86_64")]
        let native = match features {
            Some(bits) => native::Config {
                features: native::Features::from_bits(bits),
                ..native
            },
            None => native,
        };
        #[cfg(target_arch = "arm")]
        let _ = features;
        Config { native, alignment }
    }

    pub fn generate(func: lumen_codegen::Function, cfg: &Config) -> Result<Payload, String> {
        #[cfg(target_arch = "aarch64")]
        let loop_alignment = if cfg.alignment == 64 { 64 } else { 4 };
        #[cfg(any(target_arch = "x86_64", target_arch = "arm"))]
        let loop_alignment = if cfg.alignment == 64 { 64 } else { 1 };
        native::compile_owned_aligned(func, &cfg.native, loop_alignment)
    }

    /// The machine code of p, before relocation.
    pub fn code_bytes(p: &Payload) -> &[u8] {
        &p.code
    }

    /// Place `compiled` in executable memory, resolving import `id` with `resolve(id, addrs)`
    /// (`addrs[0]` is the function's own address). When executable memory is exhausted,
    /// `evict(bytes)` may free some (returning whether it did) and the load is retried.
    pub fn load(
        compiled: Payload,
        cfg: &Config,
        resolve: &dyn Fn(u32, &[u64]) -> Option<u64>,
        evict: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Loaded, String> {
        let compiled = [compiled];
        let alignment = cfg.alignment;
        let mut loaded = native::load_aligned(&compiled, alignment, resolve);
        for round in 0..EVICT_ROUNDS {
            if !matches!(&loaded, Err(e) if e == lumen_os::jitmem::EXEC_EXHAUSTED) {
                break;
            }
            if !evict(lumen_os::jitmem::last_failed_len().max(1) << round) {
                break;
            }
            loaded = native::load_aligned(&compiled, alignment, resolve);
        }
        let (mem, addrs) = loaded?;
        Ok(Loaded {
            entry: addrs[0] as usize,
            len: mem.len(),
            start: mem.as_ptr(),
            keep: Box::new(mem),
        })
    }
}

/// wasm32: a WebAssembly module over the engine's own memory and function table, instantiated
/// by the embedder's [`WasmHost`]; the entry is the table index it returns (on wasm32 a function
/// pointer *is* a table index, called with a type-checked `call_indirect`).
#[cfg(target_arch = "wasm32")]
mod backend {
    use super::*;

    pub struct Config {
        host: Option<WasmHost>,
    }

    pub type Payload = lumen_codegen::Function;

    pub fn config(_alignment: usize, _features: Option<u64>, wasm_host: Option<WasmHost>) -> Config {
        Config { host: wasm_host }
    }

    pub fn generate(func: lumen_codegen::Function, _cfg: &Config) -> Result<Payload, String> {
        Ok(func)
    }

    pub fn code_bytes(_p: &Payload) -> &[u8] {
        &[]
    }

    pub fn load(
        func: Payload,
        cfg: &Config,
        resolve: &dyn Fn(u32, &[u64]) -> Option<u64>,
        _evict: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Loaded, String> {
        let wcfg = lumen_codegen::wasm::Config { ptr32: true };
        let host = cfg.host.ok_or("no wasm JIT host")?;
        // Only the built-in host knows how to bind stable helpers as
        // function imports. A custom host still receives a table-only module.
        #[cfg(feature = "wasm-host")]
        let linked = std::ptr::fn_addr_eq(host, crate::wasm_host::jit_instantiate as WasmHost)
            .then_some(crate::wasm_host::instantiate_linked as fn(&[u8], &[u32]) -> Option<u32>);
        #[cfg(not(feature = "wasm-host"))]
        let linked: Option<fn(&[u8], &[u32]) -> Option<u32>> = None;
        let (bytes, slots) = lumen_codegen::wasm::compile_jit(
            func, &wcfg, |id| resolve(id, &[]).map(|a| a as u32), linked.is_some(),
        )?;
        let index = match linked {
            Some(bind) => bind(&bytes, &slots),
            None => host(&bytes),
        }.ok_or("the wasm JIT host did not instantiate the module")?;
        Ok(Loaded {
            keep: Box::new(()),
            entry: index as usize,
            len: 0,
            start: std::ptr::null(),
        })
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "wasm32",
    all(target_arch = "aarch64", not(target_os = "ios")),
    all(target_arch = "arm", any(target_os = "linux", target_os = "android"))
)))]
mod backend {
    use super::*;

    pub struct Config;

    pub type Payload = lumen_codegen::Function;

    pub fn config(_alignment: usize, _features: Option<u64>, _wasm_host: Option<WasmHost>) -> Config {
        Config
    }

    pub fn generate(func: lumen_codegen::Function, _cfg: &Config) -> Result<Payload, String> {
        Ok(func)
    }

    pub fn code_bytes(_p: &Payload) -> &[u8] {
        &[]
    }

    pub fn load(
        _func: Payload,
        _cfg: &Config,
        _resolve: &dyn Fn(u32, &[u64]) -> Option<u64>,
        _evict: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Loaded, String> {
        Err("no JIT backend for this target".into())
    }
}

/// Whether this target has a backend that produces runnable code in process (on wasm32 only
/// once the embedder installed a [`WasmHost`]; see [`has_backend`]).
pub const HAS_BACKEND: bool = cfg!(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(target_os = "ios")),
    all(target_arch = "arm", any(target_os = "linux", target_os = "android"))
));

static WASM_HOST: std::sync::OnceLock<WasmHost> = std::sync::OnceLock::new();

/// Install the process's WebAssembly JIT host (first call wins; meaningful on wasm32 only).
/// Every JIT front end on wasm32 compiles to small modules that import the engine's own
/// `env.memory` and `env.table` (the indirect-function table, which must be growable: link with
/// `--growable-table`). `f` instantiates a module's bytes with those imports, appends its export
/// `f0` to the table and returns that index, or `None` (the code then stays interpreted).
pub fn set_wasm_host(f: WasmHost) {
    let _ = WASM_HOST.set(f);
}

/// The installed WebAssembly JIT host.
pub fn wasm_host() -> Option<WasmHost> {
    WASM_HOST.get().copied()
}

/// Whether code can be generated and run in process now: a native backend, or wasm32 with a
/// [`WasmHost`] installed.
#[inline]
pub fn has_backend() -> bool {
    HAS_BACKEND || (cfg!(target_arch = "wasm32") && WASM_HOST.get().is_some())
}

/// The background compile thread (one per process, started on first use), where the pure half
/// of compiles runs. Only on targets with native backends.
pub mod worker {
    /// A compile job.
    pub type Job = Box<dyn FnOnce() + Send>;

    /// Whether the thread exists (or can be started).
    pub fn available() -> bool {
        imp::available()
    }

    /// Queue `job`; handed back when there is no thread.
    pub fn send(job: Job) -> Result<(), Job> {
        imp::send(job)
    }

    #[cfg(all(
        any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", not(target_os = "ios")),
            all(target_arch = "arm", any(target_os = "linux", target_os = "android"))
        ),
        not(target_os = "none")
    ))]
    mod imp {
        use super::Job;
        use std::sync::{mpsc, Mutex, OnceLock, PoisonError};

        fn sender() -> Option<&'static Mutex<mpsc::Sender<Job>>> {
            static TX: OnceLock<Option<Mutex<mpsc::Sender<Job>>>> = OnceLock::new();
            TX.get_or_init(|| {
                let (tx, rx) = mpsc::channel::<Job>();
                std::thread::Builder::new()
                    .name("lumen-jit".into())
                    .stack_size(16 << 20)
                    .spawn(move || {
                        for job in rx {
                            job();
                        }
                    })
                    .ok()
                    .map(|_| Mutex::new(tx))
            })
            .as_ref()
        }

        pub(super) fn available() -> bool {
            sender().is_some()
        }

        pub(super) fn send(job: Job) -> Result<(), Job> {
            match sender() {
                Some(tx) => tx
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .send(job)
                    .map_err(|e| e.0),
                None => Err(job),
            }
        }
    }

    #[cfg(not(all(
        any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", not(target_os = "ios")),
            all(target_arch = "arm", any(target_os = "linux", target_os = "android"))
        ),
        not(target_os = "none")
    )))]
    mod imp {
        use super::Job;

        pub(super) fn available() -> bool {
            false
        }

        pub(super) fn send(job: Job) -> Result<(), Job> {
            Err(job)
        }
    }
}
