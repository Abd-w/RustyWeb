//! Keeps which page asked the user for a camera, a microphone or something else.
//!
//! Servo tells the browser only the tab, and separately when the tab shows another page, in any order. So the browser
//! could name the wrong website, or leave the question of a page over the next one.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use super::in_use::tell;
use super::lock;

/// Lasts from when a page opens until the user leaves it. The page can stay in memory for a quick way back, and is then
/// opened anew.
#[derive(Clone, Debug, Default)]
pub struct Visit(Arc<AtomicBool>);

impl Visit {
    pub fn is_over(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    pub fn end(&self) {
        self.0.store(true, Ordering::SeqCst);
        // The browser takes back the questions of the page.
        tell();
    }
}

/// The page that asked.
#[derive(Clone, Debug)]
pub struct Asker {
    pub address: String,
    pub visit: Visit,
}

/// By the tab and what they are about.
type Questions = HashMap<(String, String), VecDeque<Asker>>;

static QUESTIONS: LazyLock<Mutex<Questions>> = LazyLock::new(Mutex::default);

/// Sends a question to the browser, which can then find out with `asker` who asked it. Questions have to arrive in the
/// order in which they were sent.
pub fn ask(tab: String, wish: String, asker: Asker, send: impl FnOnce()) {
    // Until it is sent, so that no other thread gets in between.
    let mut questions = lock(&QUESTIONS);
    questions.entry((tab, wish)).or_default().push_back(asker);
    send();
}

/// Who asked the question that has just arrived.
pub fn asker(tab: String, wish: String) -> Option<Asker> {
    let mut questions = lock(&QUESTIONS);
    let key = (tab, wish);
    let waiting = questions.get_mut(&key)?;
    let asker = waiting.pop_front();
    if waiting.is_empty() {
        questions.remove(&key);
    }
    asker
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn questions_keep_their_order_and_end_with_the_visit() {
        let ask_as = |tab: &str, wish: &str, address: &str| {
            let visit = Visit::default();
            let asker = Asker {
                address: address.into(),
                visit: visit.clone(),
            };
            ask(tab.into(), wish.into(), asker, || {});
            visit
        };
        let next = |tab: &str, wish: &str| asker(tab.into(), wish.into());
        let first = ask_as("1", "Camera", "a");
        ask_as("1", "Microphone", "b");
        ask_as("1", "Camera", "c");
        ask_as("2", "Camera", "d");
        first.end();
        let asked = next("1", "Camera").unwrap();
        assert!(asked.address == "a" && asked.visit.is_over());
        let asked = next("1", "Camera").unwrap();
        assert!(asked.address == "c" && !asked.visit.is_over());
        assert!(next("1", "Camera").is_none());
        assert_eq!(next("2", "Camera").unwrap().address, "d");
        assert_eq!(next("1", "Microphone").unwrap().address, "b");
    }
}
