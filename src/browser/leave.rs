//! Asks a page whether leaving it would lose something, before a tab or the window closes and before
//! the user goes to another address. Servo asks by itself, but only when the page or a link leads
//! elsewhere.

use std::time::{Duration, Instant};

use servo::{JSValue, WebView, WebViewId};
use url::Url;
use winit::event_loop::ActiveEventLoop;

use super::Browser;
use crate::events::PageEvent;
use crate::panels::Dialog;
use crate::tabs::{Tab, TabId};

/// Does what Servo does before it leaves a page.
const ASK: &str = r"(() => {
    const event = document.createEvent('BeforeUnloadEvent');
    event.initEvent('beforeunload', false, true);
    dispatchEvent(event);
    return event.defaultPrevented || event.returnValue !== '';
})()";

/// A page that is busy for this long does not get to answer.
const PATIENCE: Duration = Duration::from_secs(3);

#[derive(Clone, Debug)]
pub enum Leave {
    Tab(TabId),
    Window,
    Go(Url),
}

impl Leave {
    /// Whether the user asks for the same thing again. Any other address counts as that too.
    fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Tab(tab), Self::Tab(other)) => tab == other,
            (Self::Window, Self::Window) | (Self::Go(_), Self::Go(_)) => true,
            _ => false,
        }
    }
}

/// What the user wants to do, until the pages have answered.
pub struct Leaving {
    how: Leave,
    /// The pages that have not answered yet.
    waiting: Vec<WebViewId>,
    /// `None` while the user is asked, who can take as long as they like.
    until: Option<Instant>,
}

impl Leaving {
    pub fn next_due(&self) -> Option<Instant> {
        self.until
    }
}

impl Browser {
    /// Returns whether nothing keeps the user from leaving. Otherwise the pages are asked first, and
    /// it happens later. Asking for the same thing a second time always works.
    pub(super) fn may_leave(&mut self, how: &Leave) -> bool {
        if let Some(before) = self.stop_leaving()
            && before.how.is_same(how)
        {
            return true;
        }
        let active = self.tabs.active().id;
        let pages: Vec<WebView> = self
            .tabs
            .iter()
            .filter(|tab| match how {
                Leave::Tab(id) => tab.id == *id,
                Leave::Window => true,
                Leave::Go(url) => tab.id == active && !is_same_page(tab, url),
            })
            .filter(|tab| tab.touched && !tab.crashed)
            .filter_map(|tab| tab.page.clone())
            // A page with an open box waits for its answer, and cannot do anything else.
            .filter(|page| !self.popups.iter().any(|popup| popup.page == page.id()))
            .collect();
        if pages.is_empty() {
            return true;
        }
        self.leaving = Some(Leaving {
            how: how.clone(),
            waiting: pages.iter().map(WebView::id).collect(),
            until: Some(Instant::now() + PATIENCE),
        });
        for page in pages {
            let events = self.events.clone();
            page.clone().evaluate_javascript(ASK, move |result| {
                let objects = matches!(result, Ok(JSValue::Boolean(true)));
                events.push(page, PageEvent::MayLeave(!objects));
            });
        }
        false
    }

    /// Forgets the question, and takes it off the screen.
    pub(super) fn stop_leaving(&mut self) -> Option<Leaving> {
        self.dialog
            .take_if(|dialog| matches!(dialog, Dialog::Leave { .. }));
        self.leaving.take()
    }

    pub(super) fn answered_leaving(
        &mut self,
        page: &WebView,
        may_leave: bool,
        event_loop: &ActiveEventLoop,
    ) {
        let Some(leaving) = &mut self.leaving else {
            return;
        };
        let Some(place) = leaving.waiting.iter().position(|id| *id == page.id()) else {
            return;
        };
        leaving.waiting.swap_remove(place);
        if may_leave {
            // While the user is asked, only they can decide.
            if leaving.waiting.is_empty() && leaving.until.is_some() {
                self.leave(event_loop);
            }
            return;
        }
        if leaving.until.take().is_none() {
            return;
        }
        let closes_window = matches!(leaving.how, Leave::Window);
        let Some(tab) = self.tabs.with_page(page.id()) else {
            return;
        };
        let (id, site) = (tab.id, site_name(tab.url.as_ref()));
        // The user must see what this is about.
        self.select_tab(id);
        self.leave_fullscreen();
        self.dialog = Some(Dialog::Leave {
            site,
            closes_window,
        });
        self.page_focused = false;
        self.show_window();
    }

    pub(super) fn leave_if_due(&mut self, now: Instant, event_loop: &ActiveEventLoop) {
        let due = |leaving: &Leaving| leaving.until.is_some_and(|until| until <= now);
        if self.leaving.as_ref().is_some_and(due) {
            self.leave(event_loop);
        }
    }

    /// Does what the user asked for, whatever the pages say.
    pub(super) fn leave(&mut self, event_loop: &ActiveEventLoop) {
        let Some(leaving) = self.stop_leaving() else {
            return;
        };
        match leaving.how {
            Leave::Tab(id) => self.close_tab(id, event_loop),
            Leave::Window => self.close_window(event_loop),
            Leave::Go(url) => self.go(url),
        }
        self.window.request_redraw();
    }

    /// The commands of the user that leave a page.
    pub(super) fn ask_to_leave(&mut self, how: Leave, event_loop: &ActiveEventLoop) {
        if self.may_leave(&how) {
            match how {
                Leave::Tab(id) => self.close_tab(id, event_loop),
                Leave::Window => self.close_window(event_loop),
                Leave::Go(url) => self.go(url),
            }
        }
    }

    pub(super) fn answer_leave(&mut self, leave: bool, event_loop: &ActiveEventLoop) {
        if leave {
            self.leave(event_loop);
        } else {
            self.stop_leaving();
            // The address of the page that is still open.
            self.toolbar.stop_editing();
            self.focus_page();
        }
    }
}

/// Whether an address only leads to another place on the page that is open.
fn is_same_page(tab: &Tab, url: &Url) -> bool {
    let without_place = |url: &Url| {
        let mut url = url.clone();
        url.set_fragment(None);
        url
    };
    url.fragment().is_some()
        && (tab.url.as_ref()).is_some_and(|open| without_place(open) == without_place(url))
}

/// The name of a website for questions about it, such as `example.com`. Long names lose their start,
/// since the end says whose they are.
pub fn site_name(url: Option<&Url>) -> String {
    const LONGEST: usize = 48;
    let Some(url) = url.filter(|url| matches!(url.scheme(), "http" | "https")) else {
        return "This page".to_owned();
    };
    let mut name = url.host_str().unwrap_or_default().to_owned();
    if name.len() > LONGEST {
        let cut = name.ceil_char_boundary(name.len() - LONGEST);
        name = format!("…{}", &name[cut..]);
    }
    if let Some(port) = url.port() {
        name += &format!(":{port}");
    }
    name
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(url: &str) -> String {
        site_name(Url::parse(url).ok().as_ref())
    }

    #[test]
    fn websites_go_by_their_host() {
        assert_eq!(name("https://example.com/a?b"), "example.com");
        assert_eq!(name("https://bank.com:pw@evil.com/"), "evil.com");
        assert_eq!(name("http://localhost:8222/"), "localhost:8222");
        assert_eq!(name("data:text/html,hi"), "This page");
        assert_eq!(name("file:///tmp/a.html"), "This page");
        assert_eq!(site_name(None), "This page");
        let long = format!("https://bank.com.{}.evil.com/", "a".repeat(60));
        assert!(name(&long).starts_with('…') && name(&long).ends_with(".evil.com"));
    }

    #[test]
    fn only_a_place_on_the_page_keeps_it() {
        let tab = Tab::new(Url::parse("https://a.example/x?y").ok());
        let same = |url: &str| is_same_page(&tab, &Url::parse(url).unwrap());
        assert!(same("https://a.example/x?y#part"));
        // This loads the page again.
        assert!(!same("https://a.example/x?y"));
        assert!(!same("https://a.example/x#part"));
    }
}
