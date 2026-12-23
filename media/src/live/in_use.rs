//! Knows which devices work right now, so that the browser can show it to the user.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::{Kind, lock};

static CAMERAS: AtomicUsize = AtomicUsize::new(0);
static MICROPHONES: AtomicUsize = AtomicUsize::new(0);

type Listener = Arc<dyn Fn() + Send + Sync>;

static LISTENER: Mutex<Option<Listener>> = Mutex::new(None);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct InUse {
    pub camera: bool,
    pub microphone: bool,
}

/// What some page uses now.
pub fn in_use() -> InUse {
    InUse {
        camera: CAMERAS.load(Ordering::SeqCst) > 0,
        microphone: MICROPHONES.load(Ordering::SeqCst) > 0,
    }
}

/// Calls this from any thread when `in_use` may have changed, and when the user left a page that asked for something.
/// There is one listener.
pub fn on_use_change(listener: impl Fn() + Send + Sync + 'static) {
    *lock(&LISTENER) = Some(Arc::new(listener));
}

/// A device counts as used as long as this exists.
pub struct Use(Kind);

impl Use {
    pub fn new(kind: Kind) -> Self {
        count(kind).fetch_add(1, Ordering::SeqCst);
        tell();
        Self(kind)
    }
}

impl Drop for Use {
    fn drop(&mut self) {
        count(self.0).fetch_sub(1, Ordering::SeqCst);
        tell();
    }
}

fn count(kind: Kind) -> &'static AtomicUsize {
    match kind {
        Kind::Picture => &CAMERAS,
        Kind::Sound => &MICROPHONES,
    }
}

pub(super) fn tell() {
    let listener = lock(&LISTENER).clone();
    if let Some(listener) = listener {
        listener();
    }
}
