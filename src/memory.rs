//! Gives unused memory back to the system.
//!
//! The memory allocator of Linux (glibc) keeps what a page has used after the page is gone. In a long
//! session that is most of the memory of the browser. Other systems give it back by themselves.

use std::time::{Duration, Instant};

/// Time for a page to finish its work, and for Servo to take an old one apart.
const DELAY: Duration = Duration::from_secs(4);

/// When to do it. This is empty most of the time, so that an idle browser stays asleep.
#[derive(Default)]
pub struct Tidy {
    at: Option<Instant>,
}

impl Tidy {
    /// A page has loaded or went away. While that goes on, this waits.
    pub fn soon(&mut self) {
        if cfg!(all(target_os = "linux", target_env = "gnu")) {
            self.at = Some(Instant::now() + DELAY);
        }
    }

    pub fn next_due(&self) -> Option<Instant> {
        self.at
    }

    pub fn tidy_if_due(&mut self, now: Instant) {
        if self.at.take_if(|time| *time <= now).is_some() {
            // It can take a moment, and must not hold up the window.
            let _ = std::thread::Builder::new()
                .name("tidy".to_owned())
                .spawn(give_back);
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn give_back() {
    // SAFETY: This only looks at free memory, and glibc locks what it looks at.
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn give_back() {}
