//! The open tabs: their order, which one is on screen, and which were closed last.

use std::time::{Duration, Instant};

use egui::TextureHandle;
use servo::{WebView, WebViewId};
use url::Url;

use crate::events::History;

/// How long to leave a tab alone that was due to sleep but was in use, for example by a video.
const SLEEP_RETRY: Duration = Duration::from_secs(5 * 60);

/// How long to show that a page waits for a website. Servo does not report it when the answer is that
/// there is nothing to show, and drawing the sign all the time takes power.
const LONGEST_WAIT: Duration = Duration::from_secs(60);

/// How many closed tabs can be reopened.
const CLOSED_LIMIT: usize = 25;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TabId(u64);

pub struct Tab {
    pub id: TabId,
    /// `None` for a tab that sleeps, and for one from the last session that was not selected yet.
    pub page: Option<WebView>,
    /// The page that is open. `None` for the browser's own start page.
    pub url: Option<Url>,
    /// Where the tab is going, until it gets there.
    pub requested: Option<Url>,
    /// What the page has asked a website for, until that answers. Servo goes nowhere else before.
    pub awaited: Option<Url>,
    pub awaited_since: Instant,
    /// The same for a page that the user left with the back button. Servo opens it all the same.
    pub unwanted: Option<Url>,
    /// What the back button goes to after the pages that Servo knows of. It forgets them when the tab
    /// gets a new page.
    pub earlier: Vec<Url>,
    /// The same for the forward button, with the next page at the end.
    pub later: Vec<Url>,
    /// When the user last asked for an address here.
    pub went_at: Option<Instant>,
    /// An address that turned out to be a file, until the tab has left it again.
    pub leaving: Option<Url>,
    pub title: String,
    /// Whether the history does not have this title yet.
    pub title_unsaved: bool,
    pub favicon: Option<TextureHandle>,
    pub loading: bool,
    pub playing: bool,
    pub crashed: bool,
    pub zoom: f32,
    /// Whether the user clicked or typed in this page. If not, it has nothing to lose.
    pub touched: bool,
    /// Since when the tab is in the background, if it is.
    unused_since: Instant,
    /// When to try again to put this tab to sleep, if it was in use the last time.
    awake_until: Instant,
    /// The tab that opened this one. Closing this one then goes back there.
    opener: Option<TabId>,
}

impl Tab {
    /// A tab for an address that was open before, or for the start page.
    pub fn new(url: Option<Url>) -> Self {
        Self {
            // `Tabs` gives it a real one.
            id: TabId(0),
            page: None,
            url,
            requested: None,
            awaited: None,
            awaited_since: Instant::now(),
            unwanted: None,
            earlier: Vec::new(),
            later: Vec::new(),
            went_at: None,
            leaving: None,
            title: String::new(),
            title_unsaved: false,
            favicon: None,
            loading: false,
            playing: false,
            crashed: false,
            zoom: 1.0,
            touched: false,
            unused_since: Instant::now(),
            awake_until: Instant::now(),
            opener: None,
        }
    }

    /// A tab for an address that was not open before.
    pub fn going_to(url: Url) -> Self {
        Self {
            requested: Some(url),
            ..Self::new(None)
        }
    }

    pub fn address(&self) -> Option<&Url> {
        self.requested.as_ref().or(self.url.as_ref())
    }

    pub fn name(&self) -> &str {
        match self.address() {
            _ if !self.title.is_empty() => &self.title,
            None => "New tab",
            Some(url) => {
                let url = url.as_str();
                url.split_once("://").map_or(url, |(_, rest)| rest)
            }
        }
    }

    /// Whether the page is on its way to somewhere, so that Servo ignores further addresses.
    pub fn is_under_way(&self) -> bool {
        self.requested.is_some() || self.awaited.is_some() || self.unwanted.is_some()
    }

    /// Whether to show that something loads.
    pub fn is_busy(&self) -> bool {
        let is_awaited = self.awaited.is_some() && self.awaited_since.elapsed() < LONGEST_WAIT;
        self.loading || (self.page.is_some() && (self.requested.is_some() || is_awaited))
    }

    /// Keeps where the page has been before it goes away. `next` is what the tab opens instead.
    pub fn keep_history(&mut self, mut history: History, next: Option<&Url>) {
        let after = (history.current + 1).min(history.pages.len());
        self.later.extend(history.pages.drain(after..).rev());
        self.earlier.extend(real_pages(history));
        // The same page again is not a step back.
        self.earlier.pop_if(|last| Some(&*last) == next);
    }

    /// Goes from a page that is the first one for Servo to the one before. `history` is what comes
    /// from there on.
    pub fn step_back(&mut self, history: History) -> Option<Url> {
        let url = self.earlier.pop()?;
        self.later.extend(real_pages(history).rev());
        Some(url)
    }

    /// Goes from a page that is the last one for Servo to the one after. `history` is what led there.
    pub fn step_forward(&mut self, history: History) -> Option<Url> {
        let url = self.later.pop()?;
        self.earlier.extend(real_pages(history));
        Some(url)
    }

    pub fn put_off_sleep(&mut self) {
        self.awake_until = Instant::now() + SLEEP_RETRY;
    }

    fn sleep_at(&self, after: Duration) -> Instant {
        (self.unused_since + after).max(self.awake_until)
    }
}

/// Without the empty page that Servo starts with.
fn real_pages(history: History) -> impl DoubleEndedIterator<Item = Url> {
    let pages = history.pages.into_iter();
    pages.filter(|url| url.scheme() != "about")
}

struct ClosedTab {
    url: Option<Url>,
    title: String,
    place: usize,
}

#[derive(Default)]
pub struct Tabs {
    /// A tab that was in the background for this long goes to sleep: its page is dropped to free
    /// memory, and loads again when the tab is selected. `None` keeps all of them awake.
    pub sleep_after: Option<Duration>,
    list: Vec<Tab>,
    active: usize,
    closed: Vec<ClosedTab>,
    last_id: u64,
}

impl Tabs {
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Tab> {
        self.list.iter()
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut Tab> {
        self.list.iter_mut()
    }

    pub fn active_place(&self) -> usize {
        self.active
    }

    pub fn active(&self) -> &Tab {
        &self.list[self.active]
    }

    pub fn active_mut(&mut self) -> &mut Tab {
        &mut self.list[self.active]
    }

    pub fn is_active(&self, id: TabId) -> bool {
        self.active().id == id
    }

    pub fn get_mut(&mut self, id: TabId) -> Option<&mut Tab> {
        self.list.iter_mut().find(|tab| tab.id == id)
    }

    pub fn with_page(&mut self, page: WebViewId) -> Option<&mut Tab> {
        self.list
            .iter_mut()
            .find(|tab| tab.page.as_ref().is_some_and(|open| open.id() == page))
    }

    fn place(&self, id: TabId) -> Option<usize> {
        self.list.iter().position(|tab| tab.id == id)
    }

    /// Adds a tab at the end of the row, without selecting it.
    pub fn add(&mut self, tab: Tab) -> TabId {
        self.insert(self.list.len(), tab)
    }

    /// Adds a tab to the right of the one that opened it, after others that it opened before.
    pub fn add_from(&mut self, opener: TabId, mut tab: Tab) -> TabId {
        tab.opener = Some(opener);
        let place = match self.place(opener) {
            Some(place) => {
                let siblings = self.list[place + 1..]
                    .iter()
                    .take_while(|tab| tab.opener == Some(opener))
                    .count();
                place + 1 + siblings
            }
            None => self.list.len(),
        };
        self.insert(place, tab)
    }

    fn insert(&mut self, place: usize, mut tab: Tab) -> TabId {
        self.last_id += 1;
        let id = TabId(self.last_id);
        tab.id = id;
        self.list.insert(place, tab);
        if place <= self.active && self.list.len() > 1 {
            self.active += 1;
        }
        id
    }

    pub fn select(&mut self, id: TabId) {
        let Some(place) = self.place(id) else {
            return;
        };
        if place == self.active {
            return;
        }
        self.active_mut().unused_since = Instant::now();
        // Once the user goes elsewhere, going back to an opener would be a surprise.
        if self.list[place].opener != Some(self.active().id) {
            for tab in &mut self.list {
                tab.opener = None;
            }
        }
        self.active = place;
    }

    /// The tab at a place, or the last one if there are fewer.
    pub fn at(&self, place: usize) -> TabId {
        self.list[place.min(self.list.len() - 1)].id
    }

    /// The tab after the active one, or before it. Goes round at the ends.
    pub fn neighbor(&self, forward: bool) -> TabId {
        let step = if forward { 1 } else { self.list.len() - 1 };
        self.list[(self.active + step) % self.list.len()].id
    }

    pub fn move_to(&mut self, id: TabId, place: usize) {
        let Some(from) = self.place(id) else {
            return;
        };
        let active = self.active().id;
        let tab = self.list.remove(from);
        self.list.insert(place.min(self.list.len()), tab);
        self.active = self.place(active).expect("moving keeps every tab");
    }

    /// Closes a tab and returns it. If it was the active one, another tab becomes active.
    pub fn close(&mut self, id: TabId) -> Option<Tab> {
        let place = self.place(id)?;
        let tab = self.list.remove(place);
        self.closed.push(ClosedTab {
            url: tab.address().cloned(),
            title: tab.title.clone(),
            place,
        });
        if self.closed.len() > CLOSED_LIMIT {
            self.closed.remove(0);
        }

        if place < self.active {
            self.active -= 1;
        } else if place == self.active {
            // The tab to the right has moved into this place.
            self.active = tab
                .opener
                .and_then(|opener| self.place(opener))
                .unwrap_or_else(|| place.min(self.list.len().saturating_sub(1)));
        }
        Some(tab)
    }

    /// Brings back the tab that was closed last, in its old place, without selecting it.
    pub fn reopen(&mut self) -> Option<TabId> {
        let closed = self.closed.pop()?;
        let mut tab = Tab::new(closed.url);
        tab.title = closed.title;
        Some(self.insert(closed.place.min(self.list.len()), tab))
    }

    pub fn can_reopen(&self) -> bool {
        !self.closed.is_empty()
    }

    /// Forgets closed tabs, when the user clears the history.
    pub fn forget_closed(&mut self) {
        self.closed.clear();
    }

    /// Keeps the tab that was closed last from coming back.
    pub fn forget_last_closed(&mut self) {
        self.closed.pop();
    }

    /// The background tabs that have been unused for long enough to sleep.
    pub fn due_to_sleep(&self, now: Instant) -> Vec<TabId> {
        let Some(after) = self.sleep_after else {
            return Vec::new();
        };
        self.awake_in_background()
            .filter(|tab| tab.sleep_at(after) <= now)
            .map(|tab| tab.id)
            .collect()
    }

    pub fn next_sleep(&self) -> Option<Instant> {
        let after = self.sleep_after?;
        self.awake_in_background()
            .map(|tab| tab.sleep_at(after))
            .min()
    }

    fn awake_in_background(&self) -> impl Iterator<Item = &Tab> {
        self.list
            .iter()
            .enumerate()
            .filter(|(place, tab)| *place != self.active && tab.page.is_some())
            .map(|(_, tab)| tab)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tab(name: &str) -> Tab {
        let mut tab = Tab::new(Url::parse(&format!("https://{name}.example/")).ok());
        tab.title = name.to_owned();
        tab
    }

    fn row(names: &[&str]) -> (Tabs, Vec<TabId>) {
        let mut tabs = Tabs::default();
        let ids = names.iter().map(|name| tabs.add(tab(name))).collect();
        (tabs, ids)
    }

    fn names(tabs: &Tabs) -> String {
        tabs.iter().map(Tab::name).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn a_new_page_keeps_the_way_back() {
        let url = |name: &str| Url::parse(&format!("https://{name}.example/")).unwrap();
        let blank = Url::parse("about:blank").unwrap();
        let mut tab = tab("b");
        let history = |pages, current| History { pages, current };
        tab.keep_history(history(vec![blank, url("a"), url("b")], 2), Some(&url("c")));
        assert_eq!(tab.earlier, [url("a"), url("b")]);
        // This one never got there.
        tab.keep_history(History::default(), Some(&url("c")));
        assert_eq!(tab.earlier, [url("a"), url("b")]);
        tab.keep_history(history(vec![url("c")], 0), Some(&url("c")));
        assert_eq!(tab.earlier, [url("a"), url("b")]);

        // It falls asleep on the second of three pages, and then goes through all of them.
        let mut tab = super::tests::tab("b");
        let pages = vec![url("a"), url("b"), url("c")];
        tab.keep_history(history(pages, 1), Some(&url("b")));
        assert_eq!(
            (&tab.earlier, &tab.later),
            (&vec![url("a")], &vec![url("c")])
        );
        let at = |name| history(vec![url(name)], 0);
        assert_eq!(tab.step_back(at("b")), Some(url("a")));
        assert_eq!(tab.step_back(at("a")), None);
        assert_eq!(tab.step_forward(at("a")), Some(url("b")));
        assert_eq!(tab.step_forward(at("b")), Some(url("c")));
        assert_eq!(tab.step_forward(at("c")), None);
        assert_eq!(tab.earlier, [url("a"), url("b")]);
    }

    #[test]
    fn opened_tabs_go_next_to_their_opener_in_order() {
        let (mut tabs, ids) = row(&["a", "b"]);
        tabs.add_from(ids[0], tab("a1"));
        tabs.add_from(ids[0], tab("a2"));
        assert_eq!(names(&tabs), "a a1 a2 b");
        assert_eq!(tabs.active().name(), "a");
    }

    #[test]
    fn closing_an_opened_tab_returns_to_its_opener() {
        let (mut tabs, ids) = row(&["a", "b", "c"]);
        tabs.select(ids[1]);
        let first = tabs.add_from(ids[1], tab("b1"));
        tabs.add_from(ids[1], tab("b2"));
        tabs.select(first);
        tabs.close(first);
        assert_eq!(tabs.active().name(), "b");
    }

    #[test]
    fn closing_selects_the_right_neighbor_and_then_the_left() {
        let (mut tabs, ids) = row(&["a", "b", "c"]);
        tabs.select(ids[1]);
        tabs.close(ids[1]);
        assert_eq!(tabs.active().name(), "c");
        tabs.close(ids[2]);
        assert_eq!(tabs.active().name(), "a");
        tabs.close(ids[0]);
        assert!(tabs.is_empty());
    }

    #[test]
    fn closing_another_tab_keeps_the_active_one() {
        let (mut tabs, ids) = row(&["a", "b", "c"]);
        tabs.select(ids[2]);
        tabs.close(ids[0]);
        assert_eq!(tabs.active().name(), "c");
    }

    #[test]
    fn an_opener_is_forgotten_after_going_elsewhere() {
        let (mut tabs, ids) = row(&["a", "b", "c"]);
        let opened = tabs.add_from(ids[0], tab("a1"));
        tabs.select(opened);
        tabs.select(ids[2]);
        tabs.select(opened);
        tabs.close(opened);
        assert_eq!(tabs.active().name(), "b");
    }

    #[test]
    fn closed_tabs_reopen_in_their_old_place() {
        let (mut tabs, ids) = row(&["a", "b", "c"]);
        tabs.close(ids[0]);
        tabs.close(ids[1]);
        tabs.reopen();
        assert_eq!(names(&tabs), "b c");
        tabs.reopen();
        assert_eq!(names(&tabs), "a b c");
        assert_eq!(tabs.active().name(), "c");
        assert!(tabs.reopen().is_none());
    }

    #[test]
    fn moving_keeps_the_selection() {
        let (mut tabs, ids) = row(&["a", "b", "c"]);
        tabs.move_to(ids[0], 2);
        assert_eq!(names(&tabs), "b c a");
        assert_eq!(tabs.active().name(), "a");
        tabs.move_to(ids[2], 0);
        assert_eq!(names(&tabs), "c b a");
        assert_eq!(tabs.active().name(), "a");
    }

    #[test]
    fn neighbors_go_round_and_places_stop_at_the_last() {
        let (mut tabs, ids) = row(&["a", "b", "c"]);
        assert_eq!(tabs.neighbor(false), ids[2]);
        tabs.select(ids[2]);
        assert_eq!(tabs.neighbor(true), ids[0]);
        assert_eq!(tabs.at(usize::MAX), ids[2]);
    }

    #[test]
    fn tabs_without_a_page_never_sleep() {
        let (mut tabs, _) = row(&["a", "b"]);
        tabs.sleep_after = Some(Duration::ZERO);
        let later = Instant::now() + Duration::from_secs(1);
        assert!(tabs.due_to_sleep(later).is_empty());
        assert!(tabs.next_sleep().is_none());
    }
}
