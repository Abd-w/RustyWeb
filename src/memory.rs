//! Makes the memory of pages faster to use, and gives back what is unused.
//!
//! Scripts look at small objects all over the memory, and the processor finds these faster when the
//! system hands out memory in large pages. The memory allocator of Linux (glibc) asks for such pages
//! only when told so before the program starts.
//!
//! It also keeps what a page has used after the page is gone. In a long
//! session that is most of the memory of the browser. Other systems give it back by themselves.

use std::time::{Duration, Instant};

/// Starts the browser anew with the setting for large pages, unless it has one. This must come before
/// anything else.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn use_large_pages() {
    use std::os::unix::process::CommandExt;

    const VARIABLE: &str = "GLIBC_TUNABLES";
    const SETTING: &str = "glibc.malloc.hugetlb";

    let Some(value) = with_setting(std::env::var_os(VARIABLE), SETTING) else {
        return;
    };
    let Ok(program) = std::env::current_exe() else {
        return;
    };
    let mut args = std::env::args_os();
    let mut browser = std::process::Command::new(program);
    if let Some(name) = args.next() {
        browser.arg0(name);
    }
    // This only comes back when it fails, and then the browser runs without.
    let error = browser.args(args).env(VARIABLE, value).exec();
    eprintln!("no large memory pages: {error}");
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn use_large_pages() {}

/// The value of the variable with `setting` turned on, or nothing if it says something about it.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn with_setting(value: Option<std::ffi::OsString>, setting: &str) -> Option<std::ffi::OsString> {
    let mut value = value.unwrap_or_default();
    if value.to_string_lossy().contains(setting) {
        return None;
    }
    if !value.is_empty() {
        value.push(":");
    }
    value.push(format!("{setting}=1"));
    Some(value)
}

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

#[cfg(all(test, target_os = "linux", target_env = "gnu"))]
mod tests {
    use super::with_setting;

    #[test]
    fn adds_the_setting_once() {
        assert_eq!(with_setting(None, "a.b").unwrap(), "a.b=1");
        assert_eq!(with_setting(Some("c.d=2".into()), "a.b").unwrap(), "c.d=2:a.b=1");
        assert_eq!(with_setting(Some("c.d=2:a.b=0".into()), "a.b"), None);
    }
}
