//! A process-wide fatal-fault hook: a hardware fault nobody handles (a bad pointer in a native,
//! a corrupted heap) calls the registered report function and ends the process, instead of dying
//! silently.
//!
//! The hook never steals a fault another handler resolves. On Windows it is the *last* vectored
//! handler, so a guard-page handler registered first (`lumen-codegen`'s `guard`) runs before it
//! and only unresolved faults reach it. On Unix a signal has one handler: install this hook
//! *before* the guard handler, which chains every fault it does not own to the previous handler,
//! that is to this one. A previously installed custom handler (Rust's stack-overflow reporter) is
//! called first and the hook reports when it returns.

use std::sync::atomic::{AtomicUsize, Ordering};

/// An unresolved hardware fault.
#[derive(Clone, Copy, Debug)]
pub struct Fault {
    /// The Windows exception code (`0xC0000005`) or the Unix signal number.
    pub code: u32,
    /// The faulting address (the instruction for an illegal instruction), 0 when unknown.
    pub address: usize,
}

/// What to do with a fault: print what the embedder wants to say and return the process exit code.
pub type Report = fn(&Fault) -> i32;

static REPORT: AtomicUsize = AtomicUsize::new(0);

#[cfg(any(unix, windows))]
fn report(f: &Fault) -> i32 {
    match REPORT.load(Ordering::Relaxed) {
        0 => 134,
        p => {
            // SAFETY: `REPORT` only ever holds a `Report` stored by `install_fatal_hook`.
            let r: Report = unsafe { std::mem::transmute::<usize, Report>(p) };
            r(f)
        }
    }
}

/// Register `report` for unresolved hardware faults. Returns false where the platform has no
/// hook. Calling it again replaces the report function.
pub fn install_fatal_hook(report: Report) -> bool {
    let first = REPORT.swap(report as usize, Ordering::Relaxed) == 0;
    if first {
        // SAFETY: registers a process-wide handler once; it only reports and exits.
        return unsafe { imp::install() };
    }
    true
}

#[cfg(windows)]
mod imp {
    use super::{report, Fault};

    #[repr(C)]
    pub(super) struct ExceptionRecord {
        pub(super) code: u32,
        flags: u32,
        record: *mut ExceptionRecord,
        address: *mut u8,
        number_parameters: u32,
        pub(super) information: [usize; 15],
    }

    #[repr(C)]
    pub(super) struct ExceptionPointers {
        pub(super) record: *mut ExceptionRecord,
        context: *mut u8,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub(super) fn AddVectoredExceptionHandler(first: u32, handler: unsafe extern "system" fn(*mut ExceptionPointers) -> i32) -> *mut u8;
        fn ExitProcess(code: u32) -> !;
    }

    const FATAL: [u32; 5] = [0xC000_0005, 0xC000_001D, 0xC000_0096, 0xC000_0094, 0xC000_0025];

    unsafe extern "system" fn handler(p: *mut ExceptionPointers) -> i32 {
        let rec = &*(*p).record;
        if FATAL.contains(&rec.code) {
            let address = if rec.code == 0xC000_0005 && rec.number_parameters >= 2 { rec.information[1] } else { rec.address as usize };
            let code = report(&Fault { code: rec.code, address });
            ExitProcess(code as u32);
        }
        0
    }

    pub unsafe fn install() -> bool {
        !AddVectoredExceptionHandler(0, handler).is_null()
    }
}

#[cfg(unix)]
mod imp {
    use super::{report, Fault};
    use std::sync::atomic::{AtomicBool, Ordering};

    const SIGNALS: [libc::c_int; 4] = [libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE];
    static mut PREV: [libc::sigaction; 4] = unsafe { std::mem::zeroed() };
    static REPORTING: AtomicBool = AtomicBool::new(false);
    const ALT_STACK: usize = 64 * 1024;

    unsafe fn fault_address(info: *mut libc::siginfo_t) -> usize {
        #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
        {
            (*info).si_addr() as usize
        }
        #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
        {
            let _ = info;
            0
        }
    }

    unsafe extern "C" fn handler(sig: libc::c_int, info: *mut libc::siginfo_t, uctx: *mut libc::c_void) {
        let index = SIGNALS.iter().position(|&s| s == sig).unwrap_or(0);
        let prev = &*std::ptr::addr_of!(PREV[index]);
        let custom = prev.sa_sigaction != libc::SIG_DFL && prev.sa_sigaction != libc::SIG_IGN;
        if custom && prev.sa_flags & libc::SA_SIGINFO != 0 {
            let f: unsafe extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) = std::mem::transmute(prev.sa_sigaction);
            f(sig, info, uctx);
        }
        if REPORTING.swap(true, Ordering::SeqCst) {
            libc::_exit(134);
        }
        let code = report(&Fault { code: sig as u32, address: fault_address(info) });
        libc::_exit(code);
    }

    unsafe fn ensure_alt_stack() {
        let mut old: libc::stack_t = std::mem::zeroed();
        if libc::sigaltstack(std::ptr::null(), &mut old) == 0 && old.ss_flags & libc::SS_DISABLE == 0 {
            return;
        }
        let mem = libc::mmap(std::ptr::null_mut(), ALT_STACK, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0);
        if mem != libc::MAP_FAILED {
            let st = libc::stack_t { ss_sp: mem, ss_flags: 0, ss_size: ALT_STACK };
            libc::sigaltstack(&st, std::ptr::null_mut());
        }
    }

    pub unsafe fn install() -> bool {
        ensure_alt_stack();
        let mut act: libc::sigaction = std::mem::zeroed();
        act.sa_sigaction = handler as *const () as usize;
        act.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_NODEFER;
        libc::sigemptyset(&mut act.sa_mask);
        let prev = &mut *std::ptr::addr_of_mut!(PREV);
        SIGNALS.iter().enumerate().all(|(i, &s)| libc::sigaction(s, &act, &mut prev[i]) == 0)
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    pub unsafe fn install() -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hook_installs_once_and_replaces_the_report() {
        fn first(_: &Fault) -> i32 {
            1
        }
        fn second(_: &Fault) -> i32 {
            2
        }
        assert!(install_fatal_hook(first));
        assert!(install_fatal_hook(second));
        assert_eq!(report(&Fault { code: 0, address: 0 }), 2);
    }

    #[cfg(windows)]
    #[test]
    fn a_fault_an_earlier_handler_resolves_never_reaches_the_hook() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static PAGE: AtomicUsize = AtomicUsize::new(0);
        #[link(name = "kernel32")]
        extern "system" {
            fn VirtualAlloc(addr: *mut u8, len: usize, kind: u32, protect: u32) -> *mut u8;
        }
        unsafe extern "system" fn resolve(p: *mut imp::ExceptionPointers) -> i32 {
            let r = &*(*p).record;
            if r.code == 0xC000_0005 && r.information[1] == PAGE.load(Ordering::SeqCst) {
                VirtualAlloc(r.information[1] as *mut u8, 4096, 0x1000, 0x04);
                return -1;
            }
            0
        }
        fn exits(_: &Fault) -> i32 {
            std::process::exit(99)
        }
        assert!(install_fatal_hook(exits));
        unsafe {
            let page = VirtualAlloc(std::ptr::null_mut(), 4096, 0x2000, 0x01);
            assert!(!page.is_null());
            PAGE.store(page as usize, Ordering::SeqCst);
            imp::AddVectoredExceptionHandler(1, resolve);
            std::ptr::write_volatile(page, 7);
            assert_eq!(std::ptr::read_volatile(page), 7);
        }
    }
}