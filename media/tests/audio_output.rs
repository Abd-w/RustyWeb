//! The output without a sound server, which other parts of the player use to keep the time.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::sleep;
use std::time::{Duration, Instant};

use rustyweb_media::audio::{AudioOutput, open_output, open_silent};

/// An output that counts the frames it asks for.
fn silent() -> (Box<dyn AudioOutput>, Arc<AtomicUsize>) {
    let count = Arc::new(AtomicUsize::new(0));
    let frames = count.clone();
    let fill = Box::new(move |samples: &mut [f32]| {
        frames.fetch_add(samples.len() / 2, Ordering::SeqCst);
    });
    (open_silent("test", 48000, 2, fill).unwrap(), count)
}

#[test]
fn silence_keeps_the_time() {
    let begin = Instant::now();
    let (output, count) = silent();
    assert_eq!((output.sample_rate(), output.channels()), (48000, 2));
    sleep(Duration::from_millis(600));
    // A busy machine may stop this test at any point, so the limits are taken before and after.
    let latency = output.latency() as f64 / 1e6;
    let heard = count.load(Ordering::SeqCst) as f64 / 48000.0 - latency;
    let passed = begin.elapsed().as_secs_f64();
    assert!((-0.001..0.5).contains(&latency), "{latency}");
    assert!(heard <= passed + 0.03, "{heard} {passed}");
    assert!(heard >= passed - 0.3, "{heard} {passed}");
}

#[test]
fn a_pause_stops_the_time() {
    let (output, count) = silent();
    sleep(Duration::from_millis(200));
    output.set_paused(true);
    sleep(Duration::from_millis(100));
    let before = (count.load(Ordering::SeqCst), output.latency());
    sleep(Duration::from_millis(200));
    assert_eq!((count.load(Ordering::SeqCst), output.latency()), before);
    output.set_paused(false);
    sleep(Duration::from_millis(300));
    assert!(count.load(Ordering::SeqCst) > before.0);
}

#[test]
fn a_flush_throws_everything_away() {
    let (output, _) = silent();
    sleep(Duration::from_millis(100));
    output.set_paused(true);
    output.flush();
    assert_eq!(output.latency(), 0);
}

#[test]
fn nothing_is_asked_for_after_the_end() {
    let (output, count) = silent();
    sleep(Duration::from_millis(50));
    drop(output);
    let before = count.load(Ordering::SeqCst);
    sleep(Duration::from_millis(100));
    assert_eq!(count.load(Ordering::SeqCst), before);
}

#[test]
fn refuses_impossible_formats() {
    for (rate, channels) in [(0, 2), (48000, 0), (48000, 100), (10_000_000, 2)] {
        assert!(open_silent("test", rate, channels, Box::new(|_| {})).is_err());
        assert!(open_output("test", rate, channels, Box::new(|_| {})).is_err());
    }
}
