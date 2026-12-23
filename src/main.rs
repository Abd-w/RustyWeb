// A release build is a windowed app, so Windows should not open a console for it.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod address;
mod autofill;
mod bookmarks_bar;
mod bookmarks_file;
mod browser;
mod clipboard;
mod command;
mod cookies;
mod databases;
mod downloads;
mod downloads_panel;
mod events;
mod fetch;
mod file_names;
mod files;
mod icons;
mod input;
mod instance;
mod media;
mod memory;
mod panels;
mod popup;
mod reports;
mod screenshot;
mod settings;
#[cfg(unix)]
mod signals;
mod store;
mod tab_strip;
mod tabs;
mod theme;
mod toolbar;
mod vault;
mod vault_csv;
mod vault_panel;

use std::error::Error;
use std::sync::mpsc::Receiver;
use std::time::Duration;

use rfd::{MessageDialog, MessageLevel};
use servo::EventLoopWaker;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy};
use winit::window::WindowId;

use crate::browser::Browser;
use crate::instance::{Request, Start};

fn main() -> Result<(), Box<dyn Error>> {
    memory::use_large_pages();
    #[cfg(unix)]
    signals::write_no_memory_to_files();
    let profile = store::profile_dir();
    // The first argument, if any, is the address to open.
    let address = std::env::args_os().nth(1).unwrap_or_default();
    // The browser that opens a file may have been started in another folder.
    let address = match std::path::absolute(&address) {
        Ok(path) if path.exists() => path.to_string_lossy().into_owned(),
        _ => address.to_string_lossy().into_owned(),
    };
    let lock = match instance::start(&profile, &address) {
        Start::Alone(lock) => lock,
        Start::HandedOver => return Ok(()),
        Start::Stuck => {
            MessageDialog::new()
                .set_level(MessageLevel::Warning)
                .set_title("RustyWeb")
                .set_description(
                    "RustyWeb is already running, but it does not respond.\n\nWait a moment, or \
                     end it in the Task Manager, and then start it again.",
                )
                .show();
            return Ok(());
        }
    };

    #[cfg(unix)]
    let signals = signals::Signals::hold();
    rustls::crypto::aws_lc_rs::default_provider()
        .install_default()
        .expect("no other crypto provider is installed");

    media::install();
    let event_loop = EventLoop::<Wake>::with_user_event().build()?;
    let waker = Waker(event_loop.create_proxy());
    #[cfg(unix)]
    signals.on_quit({
        let proxy = event_loop.create_proxy();
        move || {
            let _ = proxy.send_event(Wake::Quit);
        }
    });
    // Without the lock, the contact file could belong to another browser.
    let requests = lock.as_ref().and_then(|_| {
        instance::listen(&profile, Box::new(waker.clone()))
            .inspect_err(|error| eprintln!("other browsers cannot reach this one: {error}"))
            .ok()
    });
    let mut app = App {
        waker,
        address,
        requests,
        browser: None,
    };
    event_loop.run_app(&mut app)?;
    // Servo has saved everything by now.
    drop(app);
    drop(lock);
    Ok(())
}

struct App {
    waker: Waker,
    address: String,
    /// What browsers that were started later want this one to open.
    requests: Option<Receiver<Request>>,
    browser: Option<Browser>,
}

impl App {
    fn answer_requests(&mut self, event_loop: &ActiveEventLoop) {
        if let (Some(browser), Some(requests)) = (&mut self.browser, &self.requests) {
            for request in requests.try_iter() {
                if !browser.is_closing(event_loop)
                    && let Some(address) = request.take()
                {
                    browser.open_from_outside(&address);
                }
            }
        }
    }
}

impl ApplicationHandler<Wake> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.browser.is_none() {
            let waker = Box::new(self.waker.clone());
            self.browser = Some(Browser::new(event_loop, waker, &self.address));
            self.answer_requests(event_loop);
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, wake: Wake) {
        if let Wake::Quit = wake {
            if let Some(browser) = &mut self.browser {
                browser.quit(event_loop);
            }
            event_loop.exit();
            return;
        }
        if let Some(browser) = &mut self.browser {
            browser.update(event_loop);
        }
        self.answer_requests(event_loop);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        if let Some(browser) = &mut self.browser {
            browser.window_event(event_loop, event);
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(browser) = &mut self.browser {
            browser.about_to_wait(event_loop);
        }
    }

    fn exiting(&mut self, _: &ActiveEventLoop) {
        end_at_last();
        // Shut Servo down while the window it draws to still exists.
        self.browser = None;
    }
}

/// How long Servo gets to shut down. It saves what websites store first.
const TIME_TO_END: Duration = Duration::from_secs(10);

/// Servo sometimes waits forever for one of its threads when it shuts down. The browser would go on
/// without a window then, and no other one could start.
fn end_at_last() {
    let end = || {
        std::thread::sleep(TIME_TO_END);
        eprintln!("Servo did not shut down in time");
        // Not `std::process::exit`, which first cleans up what those threads still use.
        #[cfg(unix)]
        // SAFETY: This only ends the process.
        unsafe {
            libc::_exit(0)
        }
        #[cfg(not(unix))]
        std::process::exit(0)
    };
    let thread = std::thread::Builder::new().name("End".to_owned());
    let _ = thread.spawn(end);
}

/// Sent from other threads when they have work for the main thread.
#[derive(Debug)]
enum Wake {
    Work,
    /// The system wants the browser to end.
    #[cfg_attr(not(unix), expect(dead_code))]
    Quit,
}

#[derive(Clone)]
struct Waker(EventLoopProxy<Wake>);

impl EventLoopWaker for Waker {
    fn clone_box(&self) -> Box<dyn EventLoopWaker> {
        Box::new(self.clone())
    }

    fn wake(&self) {
        // This fails only when the event loop has closed, and then there is nothing to wake.
        let _ = self.0.send_event(Wake::Work);
    }
}
