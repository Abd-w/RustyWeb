//! Results of work that runs on other threads.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};

use servo::{EmbedderControlId, EventLoopWaker};

use crate::bookmarks_file::Contents;
use crate::browser::VaultReport;
use crate::fetch;

pub enum Report {
    Files(EmbedderControlId, Option<Vec<PathBuf>>),
    ScreenshotSaved(Result<PathBuf, String>),
    Download(u64, fetch::Update),
    /// The answer to the work on the vault with this number.
    Vault(u64, VaultReport),
    /// `None` if the user chose no file.
    BookmarksRead(Option<Result<Contents, String>>),
    BookmarksWritten(Option<Result<PathBuf, String>>),
}

/// Lets another thread report as often as it needs to.
pub struct Reporter {
    sender: Sender<Report>,
    waker: Box<dyn EventLoopWaker>,
}

impl Reporter {
    pub fn send(&self, report: Report) {
        // Sending fails only when the browser has closed.
        let _ = self.sender.send(report);
        self.waker.wake();
    }
}

impl Clone for Reporter {
    fn clone(&self) -> Self {
        Self {
            sender: self.sender.clone(),
            waker: self.waker.clone_box(),
        }
    }
}

pub struct Reports {
    sender: Sender<Report>,
    receiver: Receiver<Report>,
}

impl Default for Reports {
    fn default() -> Self {
        let (sender, receiver) = channel();
        Self { sender, receiver }
    }
}

impl Reports {
    /// Does some work on a new thread and then wakes the browser to look at the result.
    pub fn run(
        &self,
        waker: Box<dyn EventLoopWaker>,
        work: impl FnOnce() -> Report + Send + 'static,
    ) {
        let reporter = self.reporter(waker);
        std::thread::spawn(move || reporter.send(work()));
    }

    pub fn reporter(&self, waker: Box<dyn EventLoopWaker>) -> Reporter {
        Reporter {
            sender: self.sender.clone(),
            waker,
        }
    }

    pub fn next(&self) -> Option<Report> {
        self.receiver.try_recv().ok()
    }
}
