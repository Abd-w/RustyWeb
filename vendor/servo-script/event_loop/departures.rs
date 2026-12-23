/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Ends scripts that never finish, once the user has left their page.
//!
//! The [`Constellation`] tells a [`ScriptThread`] in a message that a page is to go, but the thread
//! does not read its messages while a script runs. So another thread reads them first and passes
//! them on. When the thread did not get to such a message for some time, the other one interrupts
//! the script that is running, and the thread then ends it if it belongs to the page.
//!
//! [`Constellation`]: https://doc.servo.org/constellation/struct.Constellation.html
//! [`ScriptThread`]: super::script_thread::ScriptThread

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{RecvTimeoutError, unbounded};
use js::rust::ThreadSafeJSContext;
use parking_lot::Mutex;
use script_traits::{DocumentActivity, NewPipelineInfo, ScriptThreadMessage};
use servo_base::generic_channel::RoutedReceiver;
use servo_base::id::{BrowsingContextId, PipelineId, WebViewId};

use crate::dom::bindings::inheritance::Castable;
use crate::dom::globalscope::GlobalScope;
use crate::dom::window::Window;

/// How long scripts of a closed page can go on. They may still have to save something.
const TIME_AFTER_CLOSING: Duration = Duration::from_secs(2);

/// How long scripts can go on when another page is to take the place of theirs. This is longer,
/// because the user can still come back to the page, and because it stays if the other one turns
/// out to be a download.
const TIME_AFTER_LEAVING: Duration = Duration::from_secs(5);

/// How often to interrupt, as a page can have several scripts that never finish.
const INTERRUPTION_INTERVAL: Duration = Duration::from_millis(250);

/// The scripts that have to come to an end so that a message can be handled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Departure {
    /// The scripts of a page that is closed.
    Closed(PipelineId),
    /// The scripts of a page that is left or loaded again.
    Left(PipelineId),
    /// The scripts of all pages in a tab, which gets a new page.
    WebView(WebViewId),
    /// The scripts of the page in a frame, which gets a new page.
    Frame(BrowsingContextId),
    /// All scripts of the thread.
    Thread,
}

impl Departure {
    pub(crate) fn from_message(message: &ScriptThreadMessage) -> Option<Self> {
        match message {
            ScriptThreadMessage::ExitPipeline(_, pipeline_id, _) => {
                Some(Self::Closed(*pipeline_id))
            },
            ScriptThreadMessage::ExitScriptThread => Some(Self::Thread),
            ScriptThreadMessage::SetDocumentActivity(pipeline_id, DocumentActivity::Inactive) |
            ScriptThreadMessage::UnloadDocument(pipeline_id) |
            ScriptThreadMessage::Reload(pipeline_id) => Some(Self::Left(*pipeline_id)),
            ScriptThreadMessage::SpawnPipeline(info) => Some(Self::from_new_pipeline(info)),
            _ => None,
        }
    }

    pub(crate) fn from_new_pipeline(info: &NewPipelineInfo) -> Self {
        match info.parent_info {
            Some(_) => Self::Frame(info.browsing_context_id),
            None => Self::WebView(info.webview_state.id),
        }
    }

    fn time_for_scripts(&self) -> Duration {
        match self {
            Self::Closed(..) | Self::Thread => TIME_AFTER_CLOSING,
            Self::Left(..) | Self::WebView(..) | Self::Frame(..) => TIME_AFTER_LEAVING,
        }
    }

    fn affects(&self, global: &GlobalScope) -> bool {
        match self {
            Self::Closed(pipeline_id) | Self::Left(pipeline_id) => {
                global.pipeline_id() == *pipeline_id
            },
            Self::WebView(webview_id) => global.webview_id() == Some(*webview_id),
            Self::Frame(browsing_context_id) => global
                .downcast::<Window>()
                .and_then(Window::undiscarded_window_proxy)
                .is_some_and(|proxy| proxy.browsing_context_id() == *browsing_context_id),
            Self::Thread => true,
        }
    }
}

/// The [`Departure`]s that a script thread still has to handle, with the time when each arrived.
#[derive(Clone, Default)]
pub(crate) struct Departures(Arc<Mutex<Vec<(Departure, Instant)>>>);

impl Departures {
    /// Start to look out for them in the messages for the current thread. Returns the receiver
    /// that the thread has to use instead of `receiver`.
    pub(crate) fn watch(
        &self,
        receiver: RoutedReceiver<ScriptThreadMessage>,
        js_context: ThreadSafeJSContext,
    ) -> RoutedReceiver<ScriptThreadMessage> {
        let (sender, watched_receiver) = unbounded();
        let departures = self.clone();
        thread::Builder::new()
            .name("ScriptDepartures".to_owned())
            .spawn(move || {
                let mut is_exiting = false;
                loop {
                    let message = if !departures.is_empty() {
                        match receiver.recv_timeout(INTERRUPTION_INTERVAL) {
                            Ok(message) => Some(message),
                            Err(RecvTimeoutError::Timeout) => None,
                            Err(RecvTimeoutError::Disconnected) => return,
                        }
                    } else if is_exiting {
                        return;
                    } else {
                        match receiver.recv() {
                            Ok(message) => Some(message),
                            Err(_) => return,
                        }
                    };

                    if let Some(message) = message {
                        let departure = message.as_ref().ok().and_then(Departure::from_message);
                        if let Some(departure) = departure {
                            departures.0.lock().push((departure, Instant::now()));
                            is_exiting |= departure == Departure::Thread;
                        }
                        if sender.send(message).is_err() {
                            return;
                        }
                    }
                    if !departures.overdue().is_empty() {
                        js_context.request_interrupt_callback();
                    }
                }
            })
            .expect("Thread spawning failed");
        watched_receiver
    }

    /// The script thread has handled the message of this [`Departure`].
    pub(crate) fn handled(&self, departure: Departure) {
        let mut departures = self.0.lock();
        if let Some(index) = departures.iter().position(|(other, _)| *other == departure) {
            departures.remove(index);
        }
    }

    /// Whether the scripts of this global have had their time.
    pub(crate) fn must_end_scripts_of(&self, global: &GlobalScope) -> bool {
        self.overdue()
            .iter()
            .any(|departure| departure.affects(global))
    }

    fn is_empty(&self) -> bool {
        self.0.lock().is_empty()
    }

    fn overdue(&self) -> Vec<Departure> {
        self.0
            .lock()
            .iter()
            .filter(|(departure, time)| time.elapsed() >= departure.time_for_scripts())
            .map(|(departure, _)| *departure)
            .collect()
    }
}
