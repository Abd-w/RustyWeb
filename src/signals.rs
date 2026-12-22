//! Ends the browser properly when the system asks it to, for example when the user logs out. Servo
//! writes its cookies only when it exits, so a sudden end would sign the user out of websites.

use std::mem::MaybeUninit;
use std::ptr;

/// Keeps the system from writing the memory of the browser, with all passwords in it, to a file when
/// it crashes. Not `PR_SET_DUMPABLE`, which would also keep other programs of the user out: the
/// dialogs for files come from one that must look into `/proc` to find out who asks.
pub fn write_no_memory_to_files() {
    let mut limit = MaybeUninit::uninit();
    // SAFETY: `getrlimit` fills in the limit, and `setrlimit` only reads it.
    unsafe {
        if libc::getrlimit(libc::RLIMIT_CORE, limit.as_mut_ptr()) == 0 {
            let limit = libc::rlimit {
                rlim_cur: 0,
                ..limit.assume_init()
            };
            libc::setrlimit(libc::RLIMIT_CORE, &limit);
        }
    }
}

/// Signals wait here until [`on_quit`] takes them.
pub struct Signals(libc::sigset_t);

impl Signals {
    /// Keeps these signals from ending the browser at once. New threads take this over from the one
    /// that starts them, so it must come before all of them.
    pub fn hold() -> Self {
        let mut set = MaybeUninit::uninit();
        // SAFETY: `sigemptyset` fills in the set, and nothing else uses it meanwhile.
        unsafe {
            libc::sigemptyset(set.as_mut_ptr());
            for signal in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
                libc::sigaddset(set.as_mut_ptr(), signal);
            }
            libc::pthread_sigmask(libc::SIG_BLOCK, set.as_ptr(), ptr::null_mut());
            Self(set.assume_init())
        }
    }

    /// Calls `quit` for the first signal. The second one ends the browser at once, in case it hangs.
    pub fn on_quit(self, quit: impl FnOnce() + Send + 'static) {
        std::thread::spawn(move || {
            self.wait();
            quit();
            let signal = self.wait();
            // SAFETY: this only ends the program.
            unsafe { libc::_exit(128 + signal) };
        });
    }

    fn wait(&self) -> i32 {
        let mut signal = 0;
        // SAFETY: both point to values that live long enough. This fails only for a set that is not
        // valid.
        unsafe { libc::sigwait(&self.0, &mut signal) };
        signal
    }
}
