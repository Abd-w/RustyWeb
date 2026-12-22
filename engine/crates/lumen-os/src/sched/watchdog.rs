use super::Deadline;
use lumen_common::limits::InterruptHandle;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Arc;
use std::time::Duration;

/// A command line's run time limit (`--timeout=MS`, else `LUMEN_TIMEOUT_MS`): once it has passed,
/// interrupts the engine through its handle, so the script stops at its next safepoint. Dropping
/// it cancels the limit. After the run, [`Watchdog::report`] says whether the limit stopped it.
pub struct Watchdog {
    ms: u64,
    fired: Arc<AtomicBool>,
    _deadline: Deadline,
}

impl Watchdog {
    /// The exit status of a run the limit stopped (`timeout(1)`'s).
    pub const EXIT_STATUS: i32 = 124;

    /// The value of a `--timeout=MS` argument; `None` when `arg` is another argument.
    pub fn parse_option(arg: &str) -> Option<Result<u64, String>> {
        let v = arg.strip_prefix("--timeout=")?;
        Some(v.parse().map_err(|_| format!("invalid value for --timeout={v}")))
    }

    /// The limit to apply: `option`, else `LUMEN_TIMEOUT_MS`; none when unset or 0.
    pub fn limit_ms(option: Option<u64>) -> Option<u64> {
        option
            .or_else(|| std::env::var("LUMEN_TIMEOUT_MS").ok().and_then(|v| v.trim().parse().ok()))
            .filter(|&ms| ms > 0)
    }

    /// Interrupt `handle` once `ms` milliseconds have passed.
    pub fn start(handle: InterruptHandle, ms: u64) -> Watchdog {
        let fired = Arc::new(AtomicBool::new(false));
        let flag = fired.clone();
        let deadline = Deadline::start("lumen-timeout", Duration::from_millis(ms), move || {
            flag.store(true, SeqCst);
            handle.interrupt();
        });
        Watchdog { ms, fired, _deadline: deadline }
    }

    /// Whether the limit has passed (and the handle was interrupted).
    pub fn fired(&self) -> bool {
        self.fired.load(SeqCst)
    }

    /// After the run: when the limit stopped it, flush standard output, print
    /// `{prog}: script timed out after MS ms` to standard error and return
    /// [`Watchdog::EXIT_STATUS`].
    pub fn report(&self, prog: &str) -> Option<i32> {
        if !self.fired() {
            return None;
        }
        let _ = std::io::Write::flush(&mut std::io::stdout());
        eprintln!("{prog}: script timed out after {} ms", self.ms);
        Some(Self::EXIT_STATUS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_option() {
        assert_eq!(Watchdog::parse_option("--timeout=250"), Some(Ok(250)));
        assert!(matches!(Watchdog::parse_option("--timeout=x"), Some(Err(_))));
        assert_eq!(Watchdog::parse_option("--timeout"), None);
        assert_eq!(Watchdog::parse_option("script.gd"), None);
        assert_eq!(Watchdog::limit_ms(Some(5)), Some(5));
        assert_eq!(Watchdog::limit_ms(Some(0)), None);
    }

    #[test]
    fn interrupts_the_handle_after_the_limit() {
        let handle = InterruptHandle::new();
        let w = Watchdog::start(handle.clone(), 10);
        let end = std::time::Instant::now() + Duration::from_secs(30);
        while !handle.is_interrupted() && std::time::Instant::now() < end {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(handle.is_interrupted());
        assert!(w.fired());
    }

    #[test]
    fn dropping_it_cancels_the_limit() {
        let handle = InterruptHandle::new();
        drop(Watchdog::start(handle.clone(), 30));
        std::thread::sleep(Duration::from_millis(150));
        assert!(!handle.is_interrupted());
    }
}
