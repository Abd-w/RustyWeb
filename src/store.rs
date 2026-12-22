//! Keeps bookmarks, history and the open tabs in one SQLite file.
//!
//! Everything here runs on the UI thread. SQLite needs tens of milliseconds to search the text of
//! a large history, so the first search copies that text to memory, where later ones are fast.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use memchr::memmem;
use rusqlite::{
    Connection, ErrorCode, OpenFlags, OptionalExtension, Row, TransactionBehavior, params,
};
use url::Url;

const FILE_NAME: &str = "browser.db";

/// Goes up when the tables change. A file with a higher number is from a newer browser.
const SCHEMA_VERSION: i32 = 1;

/// Another browser on the same profile holds the lock for a moment only. After this long, losing
/// one write is better than a frozen window.
const BUSY_TIMEOUT: Duration = Duration::from_millis(500);

const HOUR: i64 = 60 * 60 * 1_000_000;
const DAY: i64 = 24 * HOUR;
const KEEP_VISITS: i64 = 365 * DAY;

/// The most visits to drop at one start, so that a start after a long break is still quick.
const DROP_AT_OPEN: i64 = 2000;

/// Longer addresses are not recorded: they are generated, and slow down every search.
const MAX_URL_LEN: usize = 2048;
const MAX_TITLE_CHARS: usize = 300;

// Times are microseconds since 1970. The time of a visit is also its id. `page.visits` and
// `page.latest` sum up the rows in `visit`.
const SCHEMA: &str = "
    CREATE TABLE bookmark (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        url TEXT NOT NULL UNIQUE,
        title TEXT NOT NULL
    );
    CREATE TABLE page (
        id INTEGER PRIMARY KEY,
        url TEXT NOT NULL UNIQUE,
        title TEXT NOT NULL,
        visits INTEGER NOT NULL,
        latest INTEGER NOT NULL UNIQUE
    );
    CREATE TABLE visit (
        time INTEGER PRIMARY KEY,
        page INTEGER NOT NULL
    );
    CREATE INDEX visit_page ON visit (page);
    CREATE TABLE session (
        position INTEGER PRIMARY KEY,
        url TEXT NOT NULL,
        active INTEGER NOT NULL
    );
    PRAGMA user_version = 1;
";

pub struct Store {
    db: Connection,
    /// Empty until the first search, and after a change that affects many pages.
    index: RefCell<Option<Index>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bookmark {
    pub id: i64,
    pub title: String,
    pub url: String,
}

/// A page in the history, with the time of its latest visit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Visit {
    pub id: i64,
    pub title: String,
    pub url: String,
    pub time: SystemTime,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Suggestion {
    pub title: String,
    pub url: String,
    pub bookmarked: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClearRange {
    LastHour,
    LastDay,
    Everything,
}

#[derive(Debug)]
pub enum OpenError {
    Io(io::Error),
    Sqlite(rusqlite::Error),
    /// A newer version of the browser wrote the file.
    NewerSchema(i32),
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "cannot use the profile folder: {error}"),
            Self::Sqlite(error) => write!(f, "cannot open the profile: {error}"),
            Self::NewerSchema(version) => {
                write!(f, "a newer browser wrote the profile (version {version})")
            }
        }
    }
}

impl Error for OpenError {}

impl From<io::Error> for OpenError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<rusqlite::Error> for OpenError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Sqlite(error)
    }
}

/// The folder for everything the browser keeps for this user.
pub fn profile_dir() -> PathBuf {
    let var = |name| std::env::var_os(name).filter(|value| !value.is_empty());
    if let Some(dir) = var("RUSTYWEB_PROFILE") {
        return dir.into();
    }
    if cfg!(windows) {
        let base = var("LOCALAPPDATA").map_or_else(std::env::temp_dir, PathBuf::from);
        return base.join("RustyWeb");
    }
    let base = var("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| var("HOME").map(|home| Path::new(&home).join(".local/share")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("rustyweb")
}

impl Store {
    /// Opens or creates the file in `profile_dir`. A corrupt file is kept under another name, and
    /// the store starts empty.
    pub fn open(profile_dir: &Path) -> Result<Self, OpenError> {
        fs::create_dir_all(profile_dir)?;
        let path = profile_dir.join(FILE_NAME);
        match Self::open_file(&path) {
            Err(OpenError::Sqlite(error)) if is_corrupt(&error) => {
                eprintln!("{} is corrupt, starting a new one: {error}", path.display());
                move_aside(&path)?;
                Self::open_file(&path)
            }
            result => result,
        }
    }

    /// A store that is lost on exit, for when `open` fails.
    pub fn in_memory() -> Self {
        let db = Connection::open_in_memory().expect("SQLite can allocate a database");
        Self::prepare(db).expect("the schema is valid")
    }

    fn open_file(path: &Path) -> Result<Self, OpenError> {
        // The default flags would also read a path that starts with `file:` as a URI.
        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let mut store = Self::prepare(Connection::open_with_flags(path, flags)?)?;
        // Bookmarks matter most, so find out now if they cannot be read.
        let count = "SELECT count(title) FROM bookmark";
        store.db.query_row(count, [], |row| row.get::<_, i64>(0))?;
        match store.drop_old_visits() {
            Err(error) if is_corrupt(&error) => return Err(error.into()),
            result => logged("dropping old history", result),
        }
        Ok(store)
    }

    fn prepare(mut db: Connection) -> Result<Self, OpenError> {
        db.busy_timeout(BUSY_TIMEOUT)?;
        db.set_prepared_statement_cache_capacity(32);
        // Temporary data stays in memory, because a temporary file would leak history.
        db.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA secure_delete = ON;
             PRAGMA temp_store = MEMORY;
             PRAGMA cache_size = -1024;
             PRAGMA journal_size_limit = 1048576;",
        )?;

        // The version is read under the write lock, so two browsers cannot both create the tables.
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let version = tx.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        match version {
            0 => tx.execute_batch(SCHEMA)?,
            SCHEMA_VERSION => {}
            newer => return Err(OpenError::NewerSchema(newer)),
        }
        tx.commit()?;
        Ok(Self {
            db,
            index: RefCell::new(None),
        })
    }

    /// In the order they were added.
    pub fn bookmarks(&self) -> Vec<Bookmark> {
        let read = || {
            self.db
                .prepare_cached("SELECT id, title, url FROM bookmark ORDER BY id")?
                .query_map([], |row| {
                    Ok(Bookmark {
                        id: row.get(0)?,
                        title: row.get(1)?,
                        url: row.get(2)?,
                    })
                })?
                .collect()
        };
        logged("reading bookmarks", read())
    }

    pub fn is_bookmarked(&self, url: &str) -> bool {
        let read = || {
            self.db
                .prepare_cached("SELECT 1 FROM bookmark WHERE url = ?1")?
                .exists([url])
        };
        logged("looking up a bookmark", read())
    }

    /// Bookmarking a page again only updates its title.
    pub fn add_bookmark(&mut self, title: &str, url: &str) {
        self.write("adding a bookmark", |tx| {
            tx.prepare_cached(
                "INSERT INTO bookmark (title, url) VALUES (?1, ?2)
                 ON CONFLICT (url) DO UPDATE SET title = excluded.title",
            )?
            .execute([&clean_title(title), url])?;
            Ok(())
        });
    }

    /// Adds many bookmarks, and returns how many of them are new. Those that are there already keep
    /// their title.
    pub fn import_bookmarks(&mut self, bookmarks: &[(String, String)]) -> rusqlite::Result<usize> {
        self.try_write(|tx| {
            let mut insert = tx.prepare_cached(
                "INSERT INTO bookmark (title, url) VALUES (?1, ?2) ON CONFLICT (url) DO NOTHING",
            )?;
            let mut added = 0;
            for (title, url) in bookmarks {
                added += insert.execute([&clean_title(title), url])?;
            }
            Ok(added)
        })
    }

    pub fn rename_bookmark(&mut self, id: i64, title: &str) {
        self.write("renaming a bookmark", |tx| {
            tx.prepare_cached("UPDATE bookmark SET title = ?2 WHERE id = ?1")?
                .execute(params![id, clean_title(title)])?;
            Ok(())
        });
    }

    pub fn remove_bookmark(&mut self, id: i64) {
        self.write("removing a bookmark", |tx| {
            tx.prepare_cached("DELETE FROM bookmark WHERE id = ?1")?
                .execute([id])?;
            Ok(())
        });
    }

    pub fn remove_bookmark_url(&mut self, url: &str) {
        self.write("removing a bookmark", |tx| {
            tx.prepare_cached("DELETE FROM bookmark WHERE url = ?1")?
                .execute([url])?;
            Ok(())
        });
    }

    /// Ignores addresses that are not worth going back to, such as `about:` and `data:`. The title
    /// may be empty when it is not known yet.
    pub fn record_visit(&mut self, url: &str, title: &str) {
        let now = micros(SystemTime::now());
        let result = self.try_write(|tx| add_visit(tx, url, title, now));
        if let Some(page) = logged("recording a visit", result) {
            self.update_index(|index| index.set(&page));
        }
    }

    /// Gives a visited page its title, which arrives after the visit. An empty title does not
    /// replace a known one.
    pub fn set_title(&mut self, url: &str, title: &str) {
        let title = clean_title(title);
        // Pages may set the same title over and over, so check before taking the write lock.
        let page = logged("reading a title", Page::find(&self.db, url));
        let Some(page) = page.filter(|page| !title.is_empty() && page.title != title) else {
            return;
        };
        let result = self.try_write(|tx| {
            tx.prepare_cached("UPDATE page SET title = ?2 WHERE id = ?1")?
                .execute(params![page.id, title])
        });
        if logged("saving a title", result) > 0 {
            self.update_index(|index| index.set(&Page { title, ..page }));
        }
    }

    /// Visited pages, newest first. Every word of `search` must be in the title or the address.
    pub fn history(&self, search: &str, limit: usize) -> Vec<Visit> {
        logged("reading the history", self.find_history(search, limit))
            .into_iter()
            .map(|page| Visit {
                id: page.id,
                title: page.title,
                url: page.url,
                time: UNIX_EPOCH + Duration::from_micros(page.latest.max(0) as u64),
            })
            .collect()
    }

    pub fn remove_history_url(&mut self, url: &str) {
        let result = self.try_write(|tx| {
            let page = Page::find(tx, url)?;
            if let Some(page) = &page {
                tx.prepare_cached("DELETE FROM visit WHERE page = ?1")?
                    .execute([page.id])?;
                update_page(tx, page.id)?;
            }
            Ok(page)
        });
        if let Some(page) = logged("removing a page from the history", result) {
            self.update_index(|index| index.remove(page.id));
        }
    }

    /// Forgets the visits in `range`. A page that was also visited before then goes back to its
    /// earlier visit.
    pub fn clear_history(&mut self, range: ClearRange) {
        let now = micros(SystemTime::now());
        let result = match range {
            ClearRange::LastHour => self.clear_since(now - HOUR),
            ClearRange::LastDay => self.clear_since(now - DAY),
            ClearRange::Everything => self.clear_everything(),
        };
        logged("clearing the history", result);
        if range == ClearRange::Everything {
            self.delete_corrupt_files();
        }
        self.index.replace(None);
    }

    /// What to offer while the user types in the address bar, best first: sites whose name starts
    /// with the text, then the pages visited most and most recently, with a bonus for bookmarks.
    /// Every typed word must be in the title or the address.
    pub fn suggestions(&self, typed: &str, limit: usize) -> Vec<Suggestion> {
        logged("reading suggestions", self.find_suggestions(typed, limit))
    }

    /// Replaces the saved list of open tabs.
    pub fn save_session(&mut self, tabs: &[String], active: usize) {
        // Most calls change nothing, and reading is cheaper than writing.
        if self.session() == (tabs.to_vec(), active) {
            return;
        }
        self.write("saving the open tabs", |tx| {
            tx.prepare_cached("DELETE FROM session")?.execute([])?;
            let mut insert = tx.prepare_cached("INSERT INTO session VALUES (?1, ?2, ?3)")?;
            for (position, url) in tabs.iter().enumerate() {
                insert.execute(params![position as i64, url, position == active])?;
            }
            Ok(())
        });
    }

    /// The saved tabs, and the position of the one that was in front.
    pub fn session(&self) -> (Vec<String>, usize) {
        let read = || {
            let mut query = self
                .db
                .prepare_cached("SELECT url, active FROM session ORDER BY position")?;
            let mut rows = query.query([])?;
            let mut tabs = Vec::new();
            let mut front = 0;
            while let Some(row) = rows.next()? {
                if row.get(1)? {
                    front = tabs.len();
                }
                tabs.push(row.get(0)?);
            }
            Ok((tabs, front))
        };
        logged("reading the open tabs", read())
    }

    /// Runs `change` in one transaction. A failure is logged, and leaves the file as it was.
    fn write(&mut self, what: &str, change: impl FnOnce(&Connection) -> rusqlite::Result<()>) {
        logged(what, self.try_write(change));
    }

    fn try_write<T>(
        &mut self,
        change: impl FnOnce(&Connection) -> rusqlite::Result<T>,
    ) -> rusqlite::Result<T> {
        // Take the write lock at the start. A transaction that starts as a reader fails at once,
        // without the timeout, when another browser writes before it does.
        let tx = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let result = change(&tx)?;
        tx.commit()?;
        Ok(result)
    }

    fn drop_old_visits(&mut self) -> rusqlite::Result<()> {
        let oldest_kept = micros(SystemTime::now()) - KEEP_VISITS;
        // Usually there is nothing to drop, and then there is no reason to wait for the lock.
        let find = "SELECT max(time) FROM
                    (SELECT time FROM visit WHERE time < ?1 ORDER BY time LIMIT ?2)";
        let last: Option<i64> = self
            .db
            .query_row(find, [oldest_kept, DROP_AT_OPEN], |row| row.get(0))?;
        match last {
            Some(last) => self.try_write(|tx| remove_visits(tx, i64::MIN, last)),
            None => Ok(()),
        }
    }

    fn clear_since(&mut self, start: i64) -> rusqlite::Result<()> {
        self.try_write(|tx| remove_visits(tx, start, i64::MAX))?;
        self.empty_log()
    }

    fn clear_everything(&mut self) -> rusqlite::Result<()> {
        self.try_write(|tx| {
            tx.execute_batch(
                "DELETE FROM visit;
                 DELETE FROM page;",
            )
        })?;
        // The file is all but empty now, so this is quick, and gives the space back.
        self.db.execute_batch("VACUUM")?;
        self.empty_log()
    }

    /// A file that was moved aside still holds the history from before.
    fn delete_corrupt_files(&self) {
        // There is no path for a store in memory.
        let Some(path) = self.db.path().map(Path::new).filter(|path| path.is_file()) else {
            return;
        };
        let start = format!("{FILE_NAME}.corrupt-");
        let files = path.parent().and_then(|dir| fs::read_dir(dir).ok());
        for file in files.into_iter().flatten().flatten() {
            if file.file_name().to_string_lossy().starts_with(&start)
                && let Err(error) = fs::remove_file(file.path())
            {
                eprintln!("deleting {} failed: {error}", file.path().display());
            }
        }
    }

    /// The write-ahead log still holds what was deleted from the main file.
    fn empty_log(&self) -> rusqlite::Result<()> {
        let busy: bool = self
            .db
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0))?;
        if busy {
            eprintln!("cleared history stays in the log until the other browser closes");
        }
        Ok(())
    }

    fn update_index(&mut self, change: impl FnOnce(&mut Index)) {
        if let Some(index) = self.index.get_mut() {
            change(index);
        }
    }

    /// Calls `search` with an index that is up to date, also after another browser's changes.
    fn with_index<T>(
        &self,
        search: impl FnOnce(&Index) -> rusqlite::Result<T>,
    ) -> rusqlite::Result<T> {
        // SQLite changes this number when another connection writes to the file.
        let version = self
            .db
            .prepare_cached("PRAGMA data_version")?
            .query_row([], |row| row.get(0))?;
        let mut index = self.index.borrow_mut();
        match &*index {
            Some(index) if index.version == version => search(index),
            _ => {
                // Free the old one first, so that there are never two.
                *index = None;
                search(index.insert(Index::load(&self.db, version)?))
            }
        }
    }

    fn find_history(&self, search: &str, limit: usize) -> rusqlite::Result<Vec<Page>> {
        let words = words(search);
        if words.is_empty() {
            let limit = i64::try_from(limit).unwrap_or(i64::MAX);
            return self
                .db
                .prepare_cached(
                    "SELECT id, url, title, visits, latest FROM page
                     ORDER BY latest DESC LIMIT ?1",
                )?
                .query_map([limit], Page::read)?
                .collect();
        }
        self.with_index(|index| {
            let mut found = index.search(&words);
            keep_first(&mut found, limit, |a, b| b.latest.cmp(&a.latest));
            self.read_pages(found.iter().map(|page| page.id))
        })
    }

    fn read_pages(&self, ids: impl Iterator<Item = i64>) -> rusqlite::Result<Vec<Page>> {
        let mut query = self
            .db
            .prepare_cached("SELECT id, url, title, visits, latest FROM page WHERE id = ?1")?;
        ids.map(|id| query.query_row([id], Page::read)).collect()
    }

    fn find_suggestions(&self, typed: &str, limit: usize) -> rusqlite::Result<Vec<Suggestion>> {
        // People type addresses with and without these, whatever the page's real address has.
        let words: Vec<String> = words(typed)
            .iter()
            .map(|word| without_prefix(word).to_owned())
            .filter(|word| !word.is_empty())
            .collect();
        let now = micros(SystemTime::now());
        let rank = |url: &str, visits, latest, id| Rank {
            is_host: (words.first())
                .is_some_and(|word| without_prefix(url).starts_with(word.as_str())),
            score: score(visits, now - latest),
            id,
        };

        self.with_index(|index| {
            let pages = index.search(&words);
            let mut best = Vec::new();
            let mut bookmarked = HashSet::new();

            let mut query = self.db.prepare_cached(
                "SELECT bookmark.id, bookmark.url, bookmark.title,
                     page.id, coalesce(visits, 0), coalesce(latest, 0)
                 FROM bookmark LEFT JOIN page ON page.url = bookmark.url",
            )?;
            let mut rows = query.query([])?;
            while let Some(row) = rows.next()? {
                let url = row.get_ref(1)?.as_str()?;
                let title = row.get_ref(2)?.as_str()?;
                let page: Option<i64> = row.get(3)?;
                bookmarked.extend(page);
                // The page's own title may match when the bookmark's title does not.
                let page_matches =
                    page.is_some_and(|id| pages.binary_search_by_key(&id, |page| page.id).is_ok());
                if page_matches || contains_all(&searchable(url, title), &words) {
                    let mut rank = rank(url, row.get(4)?, row.get(5)?, row.get(0)?);
                    rank.score += BOOKMARK_BONUS;
                    let suggestion = Suggestion {
                        title: title.to_owned(),
                        url: url.to_owned(),
                        bookmarked: true,
                    };
                    best.push((rank, suggestion));
                }
            }

            let mut ranks: Vec<Rank> = pages
                .iter()
                .filter(|page| !bookmarked.contains(&page.id))
                .map(|page| rank(index.text_of(page), page.visits, page.latest, page.id))
                .collect();
            keep_first(&mut ranks, limit, Rank::best_first);
            let pages = self.read_pages(ranks.iter().map(|rank| rank.id))?;
            best.extend(
                ranks
                    .into_iter()
                    .zip(pages.into_iter().map(|page| Suggestion {
                        title: page.title,
                        url: page.url,
                        bookmarked: false,
                    })),
            );

            keep_first(&mut best, limit, |a, b| a.0.best_first(&b.0));
            Ok(best.into_iter().map(|(_, suggestion)| suggestion).collect())
        })
    }
}

struct Rank {
    /// The site's name starts with the typed text.
    is_host: bool,
    score: f64,
    /// Decides between equals, so that the list does not jump around.
    id: i64,
}

impl Rank {
    fn best_first(&self, other: &Self) -> Ordering {
        (other.is_host.cmp(&self.is_host))
            .then(other.score.total_cmp(&self.score))
            .then(self.id.cmp(&other.id))
    }
}

/// Worth about as much as four visits today.
const BOOKMARK_BONUS: f64 = 1.5;

/// Many visits count for less and less, and a month halves the score.
fn score(visits: i64, age: i64) -> f64 {
    let months = age.max(0) as f64 / (30 * DAY) as f64;
    (visits as f64).ln_1p() / (1.0 + months)
}

struct Page {
    id: i64,
    url: String,
    title: String,
    visits: i64,
    latest: i64,
}

impl Page {
    fn find(db: &Connection, url: &str) -> rusqlite::Result<Option<Self>> {
        db.prepare_cached("SELECT id, url, title, visits, latest FROM page WHERE url = ?1")?
            .query_row([url], Self::read)
            .optional()
    }

    fn read(row: &Row) -> rusqlite::Result<Self> {
        Ok(Self {
            id: row.get(0)?,
            url: row.get(1)?,
            title: row.get(2)?,
            visits: row.get(3)?,
            latest: row.get(4)?,
        })
    }
}

/// The text of every page in the history, in one string. It takes about 130 bytes per page.
struct Index {
    /// The `data_version` of the file at the time of loading.
    version: i64,
    /// `searchable` of every page, one after the other.
    text: String,
    /// In the order of `text`, which is also the order of the ids.
    pages: Vec<IndexedPage>,
}

struct IndexedPage {
    id: i64,
    /// Where the page's text starts. It ends where the next one starts.
    start: usize,
    visits: i64,
    latest: i64,
}

impl Index {
    fn load(db: &Connection, version: i64) -> rusqlite::Result<Self> {
        let mut index = Self {
            version,
            text: String::new(),
            pages: Vec::new(),
        };
        let mut query =
            db.prepare_cached("SELECT id, url, title, visits, latest FROM page ORDER BY id")?;
        let mut rows = query.query([])?;
        while let Some(row) = rows.next()? {
            index.pages.push(IndexedPage {
                id: row.get(0)?,
                start: index.text.len(),
                visits: row.get(3)?,
                latest: row.get(4)?,
            });
            push_searchable(
                &mut index.text,
                row.get_ref(1)?.as_str()?,
                row.get_ref(2)?.as_str()?,
            );
        }
        index.text.shrink_to_fit();
        index.pages.shrink_to_fit();
        Ok(index)
    }

    /// Adds the page or brings it up to date. New pages have the highest id, and a title mostly
    /// arrives for a new page, so there is little text to move.
    fn set(&mut self, page: &Page) {
        let text = searchable(&page.url, &page.title);
        let at = self.pages.partition_point(|other| other.id < page.id);
        let is_known = self.pages.get(at).is_some_and(|other| other.id == page.id);
        let start = self.start_of(at);
        let end = if is_known {
            self.start_of(at + 1)
        } else {
            start
        };
        let indexed = IndexedPage {
            id: page.id,
            start,
            visits: page.visits,
            latest: page.latest,
        };
        if is_known {
            self.pages[at] = indexed;
        } else {
            self.pages.insert(at, indexed);
        }
        if self.text[start..end] != text {
            // Growing on its own, the string would double its size.
            if self.text.capacity() < self.text.len() + text.len() {
                self.text.reserve_exact(text.len() + 64 * 1024);
            }
            self.text.replace_range(start..end, &text);
            for other in &mut self.pages[at + 1..] {
                other.start = other.start - (end - start) + text.len();
            }
        }
    }

    fn remove(&mut self, id: i64) {
        if let Ok(at) = self.pages.binary_search_by_key(&id, |page| page.id) {
            let (start, end) = (self.start_of(at), self.start_of(at + 1));
            self.text.replace_range(start..end, "");
            self.pages.remove(at);
            for other in &mut self.pages[at..] {
                other.start -= end - start;
            }
        }
    }

    fn start_of(&self, at: usize) -> usize {
        self.pages
            .get(at)
            .map_or(self.text.len(), |page| page.start)
    }

    /// The text from the start of the page's address, for looking at its first few letters.
    fn text_of(&self, page: &IndexedPage) -> &str {
        &self.text[page.start..]
    }

    /// The pages that contain every word, in the order of their ids.
    fn search(&self, words: &[String]) -> Vec<&IndexedPage> {
        // Look for the longest word, which is likely the rarest, in the text of all pages at once.
        // That skips most pages without a look at where they start and end.
        let Some(longest) = words.iter().max_by_key(|word| word.len()) else {
            return self.pages.iter().collect();
        };
        let finder = memmem::Finder::new(longest);
        let mut found = Vec::new();
        let mut from = 0;
        let mut at = 0;
        while let Some(hit) = finder.find(&self.text.as_bytes()[from..]) {
            let hit = from + hit;
            while self.start_of(at + 1) <= hit {
                at += 1;
            }
            let end = self.start_of(at + 1);
            if words.len() == 1 || contains_all(&self.text[self.pages[at].start..end], words) {
                found.push(&self.pages[at]);
            }
            from = end;
        }
        found
    }
}

/// The text to search for a page. No word can match across the line break, because words are split
/// at line breaks.
fn searchable(url: &str, title: &str) -> String {
    let mut text = String::new();
    push_searchable(&mut text, url, title);
    text
}

fn push_searchable(text: &mut String, url: &str, title: &str) {
    for part in [url, title] {
        // Nearly all text is ASCII, which needs no string of its own.
        if part.is_ascii() {
            let start = text.len();
            text.push_str(part);
            text[start..].make_ascii_lowercase();
        } else {
            text.push_str(&part.to_lowercase());
        }
        text.push('\n');
    }
}

fn contains_all(text: &str, words: &[String]) -> bool {
    words.iter().all(|word| text.contains(word.as_str()))
}

/// Sorts only as much of `items` as `limit` lets through.
fn keep_first<T>(items: &mut Vec<T>, limit: usize, compare: impl Fn(&T, &T) -> Ordering) {
    if limit < items.len() {
        items.select_nth_unstable_by(limit, &compare);
        items.truncate(limit);
    }
    items.sort_unstable_by(compare);
}

/// Returns the page as it is after the visit, or `None` if its address is not worth recording.
fn add_visit(
    db: &Connection,
    url: &str,
    title: &str,
    mut time: i64,
) -> rusqlite::Result<Option<Page>> {
    let is_page =
        Url::parse(url).is_ok_and(|url| matches!(url.scheme(), "http" | "https" | "file"));
    if !is_page || url.len() > MAX_URL_LEN {
        return Ok(None);
    }

    // The time is the visit's key, so two visits cannot share one.
    let mut taken = db.prepare_cached("SELECT 1 FROM visit WHERE time = ?1")?;
    while taken.exists([time])? {
        time += 1;
    }

    // Until a new title arrives, the old one is the best guess. And the clock may have been set
    // back, so this visit is not always the latest.
    let page = db
        .prepare_cached(
            "INSERT INTO page (url, title, visits, latest) VALUES (?1, ?2, 1, ?3)
             ON CONFLICT (url) DO UPDATE SET
                 title = CASE excluded.title WHEN '' THEN title ELSE excluded.title END,
                 visits = visits + 1,
                 latest = max(latest, excluded.latest)
             RETURNING id, url, title, visits, latest",
        )?
        .query_row(params![url, clean_title(title), time], Page::read)?;
    db.prepare_cached("INSERT INTO visit (time, page) VALUES (?1, ?2)")?
        .execute([time, page.id])?;
    Ok(Some(page))
}

/// Removes the visits from `first` to `last`, both included.
fn remove_visits(db: &Connection, first: i64, last: i64) -> rusqlite::Result<()> {
    let pages: Vec<i64> = db
        .prepare_cached("SELECT DISTINCT page FROM visit WHERE time BETWEEN ?1 AND ?2")?
        .query_map([first, last], |row| row.get(0))?
        .collect::<Result<_, _>>()?;
    db.prepare_cached("DELETE FROM visit WHERE time BETWEEN ?1 AND ?2")?
        .execute([first, last])?;
    for page in pages {
        update_page(db, page)?;
    }
    Ok(())
}

/// Brings a page in line with the visits that are left, and removes it after the last one.
fn update_page(db: &Connection, id: i64) -> rusqlite::Result<()> {
    let (visits, latest): (i64, Option<i64>) = db
        .prepare_cached("SELECT count(*), max(time) FROM visit WHERE page = ?1")?
        .query_row([id], |row| Ok((row.get(0)?, row.get(1)?)))?;
    match latest {
        Some(latest) => db
            .prepare_cached("UPDATE page SET visits = ?2, latest = ?3 WHERE id = ?1")?
            .execute([id, visits, latest])?,
        None => db
            .prepare_cached("DELETE FROM page WHERE id = ?1")?
            .execute([id])?,
    };
    Ok(())
}

/// Splits at control characters too, so that none can end up in a query or a title.
fn split_words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| c.is_whitespace() || c.is_control())
        .filter(|word| !word.is_empty())
}

fn words(text: &str) -> Vec<String> {
    split_words(text).map(str::to_lowercase).collect()
}

/// Drops the parts at the start of an address that people do not type.
fn without_prefix(url: &str) -> &str {
    let url = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    url.strip_prefix("www.").unwrap_or(url)
}

/// Makes a title from a page fit on one line.
fn clean_title(title: &str) -> String {
    let mut clean = String::new();
    for word in split_words(title) {
        if !clean.is_empty() {
            clean.push(' ');
        }
        clean.push_str(word);
        if clean.len() > 4 * MAX_TITLE_CHARS {
            break;
        }
    }
    if let Some((end, _)) = clean.char_indices().nth(MAX_TITLE_CHARS) {
        clean.truncate(end);
    }
    clean
}

fn micros(time: SystemTime) -> i64 {
    // A clock before 1970 is wrong anyway.
    let since_1970 = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    since_1970.as_micros() as i64
}

/// The browser works without its history, so a failure is reported and otherwise ignored.
fn logged<T: Default>(what: &str, result: rusqlite::Result<T>) -> T {
    result.unwrap_or_else(|error| {
        eprintln!("{what} failed: {error}");
        T::default()
    })
}

fn is_corrupt(error: &rusqlite::Error) -> bool {
    matches!(
        error.sqlite_error_code(),
        Some(ErrorCode::DatabaseCorrupt | ErrorCode::NotADatabase)
    )
}

/// Renames the file and its write-ahead log, which SQLite would otherwise apply to the new file.
fn move_aside(path: &Path) -> io::Result<()> {
    let aside = format!("{FILE_NAME}.corrupt-{}", micros(SystemTime::now()));
    for suffix in ["", "-wal", "-shm"] {
        let from = path.with_file_name(format!("{FILE_NAME}{suffix}"));
        match fs::rename(from, path.with_file_name(format!("{aside}{suffix}"))) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    /// A profile folder that is deleted after the test.
    struct Profile(PathBuf);

    impl Profile {
        fn new(name: &str) -> Self {
            let name = format!("rustyweb-store-{}-{name}", std::process::id());
            let dir = std::env::temp_dir().join(name);
            let _ = fs::remove_dir_all(&dir);
            Self(dir)
        }

        fn open(&self) -> Store {
            Store::open(&self.0).unwrap()
        }

        fn files(&self) -> Vec<(String, Vec<u8>)> {
            fs::read_dir(&self.0)
                .unwrap()
                .map(|entry| {
                    let entry = entry.unwrap();
                    let name = entry.file_name().into_string().unwrap();
                    // Windows does not let anyone read the locked part of the `-shm` file, which
                    // holds no text.
                    (name, fs::read(entry.path()).unwrap_or_default())
                })
                .collect()
        }

        fn contains(&self, text: &str) -> bool {
            self.files().iter().any(|(_, bytes)| {
                bytes
                    .windows(text.len())
                    .any(|part| part == text.as_bytes())
            })
        }
    }

    impl Drop for Profile {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    impl Store {
        fn visit_ago(&mut self, url: &str, title: &str, ago: i64) {
            let time = micros(SystemTime::now()) - ago;
            self.try_write(|tx| add_visit(tx, url, title, time))
                .unwrap()
                .unwrap();
        }

        /// The index must be the same as one that is loaded now.
        fn check_index(&self) {
            let index = self.index.borrow();
            let index = index.as_ref().expect("a search has loaded the index");
            let fresh = Index::load(&self.db, 0).unwrap();
            assert_eq!(index.text, fresh.text);
            let pages = |index: &Index| -> Vec<_> {
                let pages = index.pages.iter();
                pages
                    .map(|page| (page.id, page.start, page.visits, page.latest))
                    .collect()
            };
            assert_eq!(pages(index), pages(&fresh));
        }
    }

    fn urls(visits: &[Visit]) -> Vec<&str> {
        visits.iter().map(|visit| visit.url.as_str()).collect()
    }

    fn suggested(store: &Store, typed: &str) -> Vec<String> {
        let suggestions = store.suggestions(typed, 10);
        suggestions.into_iter().map(|page| page.url).collect()
    }

    #[test]
    fn bookmarks_keep_their_order_and_are_unique() {
        let mut store = Store::in_memory();
        store.add_bookmark("B", "https://b.example/");
        store.add_bookmark("A", "https://a.example/");
        store.add_bookmark("B again", "https://b.example/");

        let bookmarks = store.bookmarks();
        let titles: Vec<_> = bookmarks.iter().map(|b| b.title.as_str()).collect();
        assert_eq!(titles, ["B again", "A"]);
        assert!(store.is_bookmarked("https://a.example/"));
        assert!(!store.is_bookmarked("https://c.example/"));

        store.rename_bookmark(bookmarks[1].id, "Renamed");
        assert_eq!(store.bookmarks()[1].title, "Renamed");

        store.remove_bookmark(bookmarks[0].id);
        assert!(!store.is_bookmarked("https://b.example/"));
        store.remove_bookmark_url("https://a.example/");
        assert_eq!(store.bookmarks(), []);
    }

    #[test]
    fn history_has_one_row_per_page_newest_first() {
        let mut store = Store::in_memory();
        store.record_visit("https://a.example/", "A");
        store.record_visit("https://b.example/", "B");
        store.record_visit("https://a.example/", "");

        let history = store.history("", 10);
        assert_eq!(urls(&history), ["https://a.example/", "https://b.example/"]);
        assert_eq!(history[0].title, "A", "an empty title keeps the old one");
        assert!(history[0].time > history[1].time);
        assert!(history[0].time.elapsed().unwrap() < Duration::from_secs(60));
        assert_eq!(store.history("", 1).len(), 1);
        assert_eq!(store.history("", 0), []);
        assert_eq!(store.history("", usize::MAX).len(), 2);
    }

    #[test]
    fn only_real_pages_are_recorded() {
        let mut store = Store::in_memory();
        for url in [
            "about:blank",
            "data:text/html,x",
            "blob:https://a/b",
            "",
            "x",
        ] {
            store.record_visit(url, "Title");
        }
        store.record_visit(&format!("https://a.example/{}", "x".repeat(5000)), "Long");
        assert_eq!(store.history("", 10), []);
        store.record_visit("file:///C:/pages/a.html", "File");
        store.record_visit("http://a.example/", "Web");
        assert_eq!(store.history("", 10).len(), 2);
    }

    #[test]
    fn titles_can_arrive_later() {
        let mut store = Store::in_memory();
        store.record_visit("https://a.example/", "");
        store.set_title("https://a.example/", "  First\n\0 title ");
        store.set_title("https://never-visited.example/", "Other");
        let history = store.history("first title", 10);
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].title, "First title");

        store.set_title("https://a.example/", &"é".repeat(5000));
        assert_eq!(store.history("first", 10), []);
        assert_eq!(store.history("", 10)[0].title, "é".repeat(MAX_TITLE_CHARS));
    }

    #[test]
    fn search_needs_every_word_in_any_case() {
        let mut store = Store::in_memory();
        store.record_visit("https://servo.org/Blog/", "News about the Engine");
        store.record_visit("https://a.example/", "Été 日本語 İ");

        let found = |search: &str| store.history(search, 10).len();
        assert_eq!(found("ENGINE blog"), 1);
        assert_eq!(found("engine missing"), 0);
        assert_eq!(found("ENG gine servo.org/b"), 1);
        assert_eq!(found("gi"), 1, "short words are found too");
        assert_eq!(found("zq"), 0);
        assert_eq!(found("engine zq"), 0);
        for search in ["éTÉ", "日", "本語", "日本語", "İ"] {
            assert_eq!(found(search), 1, "{search}");
        }

        // No match may run from the address into the title, or from one page into the next.
        for search in ["/news", "enginehttps", "/blog/news"] {
            assert_eq!(found(search), 0, "{search}");
        }
    }

    #[test]
    fn the_index_follows_every_change() {
        let mut store = Store::in_memory();
        store.record_visit("https://a.example/", "A");
        store.record_visit("https://b.example/", "B");
        assert_eq!(store.history("example", 10).len(), 2);

        store.record_visit("https://c.example/", "");
        store.check_index();
        store.record_visit("https://a.example/", "Longer title");
        store.check_index();
        let expected = [
            "https://a.example/",
            "https://c.example/",
            "https://b.example/",
        ];
        assert_eq!(urls(&store.history("example", 10)), expected);
        assert_eq!(urls(&store.history("example", 1)), expected[..1]);
        store.set_title("https://b.example/", "İ");
        store.check_index();
        store.set_title("https://b.example/", "");
        assert_eq!(store.history("b.example", 10)[0].title, "İ");
        store.remove_history_url("https://b.example/");
        store.check_index();
        store.remove_history_url("https://c.example/");
        store.record_visit("https://d.example/", "D");
        store.check_index();
        assert_eq!(
            urls(&store.history("d.example", 10)),
            ["https://d.example/"]
        );
    }

    #[test]
    fn wildcards_and_query_syntax_are_plain_text() {
        let mut store = Store::in_memory();
        store.record_visit("https://a.example/", r#"100% "sure" snake_case * (x)"#);
        store.record_visit("https://b.example/", "1000 sure snakeXcase");

        for search in [
            "100%",
            "%",
            r#""sure""#,
            r#"""#,
            "snake_case",
            "_",
            "*",
            "(x)",
        ] {
            assert_eq!(store.history(search, 10).len(), 1, "{search}");
            assert_eq!(store.suggestions(search, 10).len(), 1, "{search}");
        }
        for search in [
            "sure OR nothing",
            "NOT sure",
            "text:sure",
            "sure*",
            r#"""""#,
            "s%e",
            "'",
        ] {
            assert_eq!(store.history(search, 10), [], "{search}");
            assert_eq!(store.suggestions(search, 10), [], "{search}");
        }
        assert_eq!(store.history("sure\0snake", 10).len(), 2);
    }

    #[test]
    fn suggestions_rank_hosts_then_frequency_then_recency() {
        let mut store = Store::in_memory();
        for _ in 0..20 {
            store.visit_ago("https://news.example/about-git", "Often", 4 * DAY);
        }
        store.visit_ago("https://www.github.com/once", "Host, old", 200 * DAY);
        store.visit_ago("https://github.com/", "Host, new", DAY);
        store.visit_ago("https://a.example/git", "New", HOUR);
        store.visit_ago("https://b.example/git", "Old", 90 * DAY);

        let expected = [
            "https://github.com/",
            "https://www.github.com/once",
            "https://news.example/about-git",
            "https://a.example/git",
            "https://b.example/git",
        ];
        assert_eq!(suggested(&store, "git"), expected);
        assert_eq!(suggested(&store, "g")[..2], expected[..2]);
        assert_eq!(store.suggestions("git", 2).len(), 2);
        for typed in ["https://www.github.com/", "http://github", "GitHub.com/"] {
            assert_eq!(suggested(&store, typed), expected[..2], "{typed}");
        }
        assert_eq!(suggested(&store, "git old"), [expected[1], expected[4]]);
        assert_eq!(suggested(&store, "").len(), 5, "all pages match no words");
    }

    #[test]
    fn suggestions_include_and_boost_bookmarks() {
        let mut store = Store::in_memory();
        store.record_visit("https://a.example/rust", "A");
        store.record_visit("https://b.example/rust", "B");
        store.record_visit("https://b.example/rust", "B");
        store.add_bookmark("My page", "https://a.example/rust");
        store.add_bookmark("Rust, never visited", "https://c.example/");

        let suggestions = store.suggestions("rust", 10);
        let summary: Vec<_> = suggestions
            .iter()
            .map(|page| (page.title.as_str(), page.bookmarked))
            .collect();
        let expected = [
            ("My page", true),
            ("Rust, never visited", true),
            ("B", false),
        ];
        assert_eq!(summary, expected);

        // Here the word is only in the title from the history.
        store.record_visit("https://d.example/", "Ferris");
        store.add_bookmark("Crab", "https://d.example/");
        assert!(store.suggestions("ferris", 10)[0].bookmarked);
    }

    #[test]
    fn a_page_can_be_removed_from_the_history() {
        let mut store = Store::in_memory();
        store.record_visit("https://a.example/", "A");
        store.record_visit("https://a.example/", "A");
        store.record_visit("https://b.example/", "B");
        store.remove_history_url("https://a.example/");
        store.remove_history_url("https://never-visited.example/");
        assert_eq!(urls(&store.history("", 10)), ["https://b.example/"]);
        assert_eq!(store.history("a.example", 10), []);
    }

    #[test]
    fn clearing_a_range_brings_back_earlier_visits() {
        let mut store = Store::in_memory();
        store.visit_ago("https://both.example/", "Both", 3 * DAY);
        store.visit_ago("https://earlier.example/", "Earlier", 5 * HOUR);
        store.record_visit("https://both.example/", "Both");
        store.record_visit("https://now.example/", "Now");

        store.clear_history(ClearRange::LastHour);
        let history = store.history("", 10);
        let expected = ["https://earlier.example/", "https://both.example/"];
        assert_eq!(urls(&history), expected);
        assert!(history[1].time.elapsed().unwrap() > Duration::from_secs(2 * 24 * 60 * 60));
        assert_eq!(urls(&store.history("example", 10)), expected);

        store.clear_history(ClearRange::LastDay);
        assert_eq!(urls(&store.history("", 10)), ["https://both.example/"]);

        store.add_bookmark("Kept", "https://kept.example/");
        store.clear_history(ClearRange::Everything);
        assert_eq!(store.history("", 10), []);
        assert_eq!(store.history("both", 10), []);
        assert_eq!(store.bookmarks().len(), 1);
        store.record_visit("https://both.example/", "Both");
        assert_eq!(store.history("both", 10).len(), 1);
    }

    #[test]
    fn cleared_history_is_gone_from_the_disk() {
        for range in [ClearRange::LastHour, ClearRange::Everything] {
            let profile = Profile::new(&format!("clear-{range:?}"));
            let mut store = profile.open();
            for i in 0..50 {
                store.visit_ago(&format!("https://old.example/{i}"), "Old", 2 * DAY);
                store.record_visit(&format!("https://secret.example/{i}"), "");
                store.record_visit(&format!("https://secret.example/{i}"), "Zebra crossing");
            }
            for text in ["secret.example", "Zebra"] {
                assert!(profile.contains(text), "{text}");
            }
            store.clear_history(range);
            for text in ["secret.example", "Zebra"] {
                assert!(!profile.contains(text), "{text} after {range:?}");
            }
            let left = if range == ClearRange::Everything {
                0
            } else {
                50
            };
            assert_eq!(store.history("", 100).len(), left);
        }
    }

    #[test]
    fn everything_survives_a_restart() {
        let profile = Profile::new("restart");
        let mut store = profile.open();
        store.add_bookmark("A", "https://a.example/");
        store.record_visit("https://b.example/", "B");
        let tabs = ["https://a.example/".to_owned(), "about:blank".to_owned()];
        store.save_session(&tabs, 1);
        let before = (store.bookmarks(), store.history("", 10));
        drop(store);

        let mut store = profile.open();
        assert_eq!((store.bookmarks(), store.history("", 10)), before);
        assert_eq!(store.history("b.example", 10).len(), 1);
        assert_eq!(store.session(), (tabs.to_vec(), 1));

        store.save_session(&tabs[..1], 0);
        assert_eq!(store.session(), (tabs[..1].to_vec(), 0));
        store.save_session(&[], 0);
        assert_eq!(store.session(), (vec![], 0));
    }

    #[test]
    fn imported_bookmarks_do_not_replace_others() {
        let mut store = Store::in_memory();
        store.add_bookmark("My name", "https://a.example/");
        let pair = |title: &str, url: &str| (title.to_owned(), url.to_owned());
        let file = [
            pair("Other name", "https://a.example/"),
            pair("  B\n b ", "https://b.example/"),
            pair("Twice", "https://b.example/"),
            pair("", "https://c.example/"),
        ];
        assert_eq!(store.import_bookmarks(&file).unwrap(), 2);
        assert_eq!(store.import_bookmarks(&file).unwrap(), 0);
        let titles: Vec<String> = store.bookmarks().into_iter().map(|b| b.title).collect();
        assert_eq!(titles, ["My name", "B b", ""]);
    }

    #[test]
    fn a_corrupt_file_is_moved_aside() {
        let profile = Profile::new("corrupt");
        profile.open().add_bookmark("A", "https://a.example/");
        let garbage = "not a database ".repeat(1000);
        fs::write(profile.0.join("browser.db"), &garbage).unwrap();
        fs::write(profile.0.join("browser.db-wal"), "old log").unwrap();

        let mut store = profile.open();
        assert_eq!(store.bookmarks(), []);
        store.add_bookmark("B", "https://b.example/");
        drop(store);
        assert_eq!(profile.open().bookmarks().len(), 1);
        let is_kept = profile.files().iter().any(|(name, bytes)| {
            name.starts_with("browser.db.corrupt-") && bytes == garbage.as_bytes()
        });
        assert!(is_kept);
    }

    #[test]
    fn clearing_everything_deletes_files_that_were_moved_aside() {
        let profile = Profile::new("corrupt-clear");
        fs::create_dir_all(&profile.0).unwrap();
        fs::write(profile.0.join("browser.db"), "secret ".repeat(1000)).unwrap();
        fs::write(profile.0.join("browser.db-wal"), "secret").unwrap();
        fs::write(profile.0.join("other"), "").unwrap();

        let mut store = profile.open();
        store.add_bookmark("A", "https://a.example/");
        store.clear_history(ClearRange::LastDay);
        assert!(profile.contains("secret"));
        store.clear_history(ClearRange::Everything);
        assert!(!profile.contains("secret"));
        assert!(profile.0.join("other").exists());
        assert_eq!(store.bookmarks().len(), 1);
        Store::in_memory().clear_history(ClearRange::Everything);
    }

    #[test]
    fn a_cut_off_or_damaged_file_is_moved_aside() {
        for name in ["cut-off", "damaged"] {
            let profile = Profile::new(name);
            let mut store = profile.open();
            for i in 0..500 {
                store.add_bookmark("Some title", &format!("https://a.example/{i}"));
            }
            drop(store);
            let path = profile.0.join("browser.db");
            let mut bytes = fs::read(&path).unwrap();
            if name == "cut-off" {
                bytes.truncate(bytes.len() / 2);
            } else {
                bytes[4096..].fill(0xAA);
            }
            fs::write(&path, bytes).unwrap();
            assert_eq!(profile.open().bookmarks(), [], "{name}");
            assert_eq!(profile.files().len(), 2, "{name}");
        }
    }

    #[test]
    fn a_file_from_a_newer_browser_is_left_alone() {
        let profile = Profile::new("newer");
        let store = profile.open();
        store.db.execute_batch("PRAGMA user_version = 99").unwrap();
        drop(store);
        let result = Store::open(&profile.0);
        assert!(matches!(result, Err(OpenError::NewerSchema(99))));
        assert_eq!(profile.files().len(), 1);
    }

    #[test]
    fn a_folder_that_cannot_be_made_is_an_error() {
        let profile = Profile::new("blocked");
        fs::write(&profile.0, "a file, not a folder").unwrap();
        assert!(matches!(Store::open(&profile.0), Err(OpenError::Io(_))));
        fs::remove_file(&profile.0).unwrap();
    }

    #[test]
    fn two_browsers_can_share_a_profile() {
        let profile = Profile::new("shared");
        let mut first = profile.open();
        let mut second = profile.open();
        std::thread::scope(|scope| {
            for (store, name) in [(&mut first, "first"), (&mut second, "second")] {
                scope.spawn(move || {
                    for i in 0..50 {
                        store.record_visit(&format!("https://{name}.example/{i}"), name);
                    }
                });
            }
        });
        assert_eq!(first.history("", 1000).len(), 100);
        assert_eq!(second.history("example", 1000).len(), 100);
        first.record_visit("https://later.example/", "Later");
        assert_eq!(second.history("later", 1000).len(), 1);

        // A lock that is not released in time costs one write, not a crash.
        first.db.execute_batch("BEGIN IMMEDIATE").unwrap();
        second.add_bookmark("Lost", "https://lost.example/");
        first.db.execute_batch("COMMIT").unwrap();
        second.add_bookmark("Saved", "https://saved.example/");
        assert_eq!(first.bookmarks().len(), 1);
        first.clear_history(ClearRange::Everything);
        assert_eq!(second.history("", 1000), []);
    }

    #[test]
    fn visits_older_than_a_year_are_dropped_at_start() {
        let profile = Profile::new("old");
        let mut store = profile.open();
        store.visit_ago("https://old.example/", "Old", 400 * DAY);
        store.visit_ago("https://both.example/", "Both", 380 * DAY);
        store.visit_ago("https://both.example/", "Both", 10 * DAY);
        assert_eq!(store.history("", 10).len(), 2);
        drop(store);

        let store = profile.open();
        assert_eq!(urls(&store.history("", 10)), ["https://both.example/"]);
        let page = Page::find(&store.db, "https://both.example/").unwrap();
        assert_eq!(page.unwrap().visits, 1);
    }

    #[test]
    fn the_profile_folder_has_the_name_of_the_browser() {
        // Changing the variable here could break another test that runs at the same time.
        if std::env::var_os("RUSTYWEB_PROFILE").is_none() {
            let names = ["RustyWeb", "rustyweb"];
            assert!(names.iter().any(|name| profile_dir().ends_with(name)));
        }
    }

    /// Run with `--nocapture` to see the times.
    #[test]
    fn a_large_history_stays_fast() {
        fn time<T>(name: &str, call: impl FnOnce() -> T) -> T {
            let start = Instant::now();
            let result = call();
            let took = start.elapsed();
            println!("{name:<34} {:>8.2} ms", took.as_secs_f64() * 1000.0);
            assert!(took < Duration::from_secs(5), "{name} took {took:?}");
            result
        }

        const VISITS: i64 = 100_000;
        let profile = Profile::new("large");
        let mut store = profile.open();
        let words = [
            "news", "rust", "video", "mail", "weather", "engine", "paper", "train", "music",
            "recipe",
        ];
        let start = Instant::now();
        let now = micros(SystemTime::now());
        // The worst case: every visit is to a page of its own.
        store
            .try_write(|tx| {
                for i in 0..VISITS {
                    let word = |step: i64| words[(i / step % 10) as usize];
                    let url = format!(
                        "https://www.{}{}.example.com/{}/{}/{}.html?id={i}",
                        word(1),
                        i % 700,
                        word(10),
                        word(100),
                        i * 7919 % 1_000_003
                    );
                    let title = format!("{} {} {} - page {i}", word(1000), word(7), word(3));
                    // One visit every five minutes, up to an hour and a half ago.
                    add_visit(tx, &url, &title, now - (VISITS - i + 18) * 5 * 60_000_000)?;
                }
                Ok(())
            })
            .unwrap();
        println!("filled in {:?}", start.elapsed());
        for i in 0..200 {
            store.add_bookmark(&format!("Bookmark {i}"), &format!("https://b{i}.example/"));
        }
        drop(store);

        let mut store = time("open", || profile.open());
        let size = fs::metadata(profile.0.join(FILE_NAME)).unwrap().len();
        println!("size on disk: {} MB", size / 1_000_000);

        for search in [
            "",
            "first",
            "example",
            "rust",
            "recipe weather 77",
            "e",
            "zq",
            "nowhere",
        ] {
            let name = format!("history, `{search}`");
            time(&name, || store.history(search, 200));
        }
        let index = store.index.get_mut().as_ref().unwrap();
        let bytes = index.text.capacity() + index.pages.capacity() * size_of::<IndexedPage>();
        println!("size in memory: {} MB", bytes / 1_000_000);
        for typed in [
            "",
            "r",
            "zq",
            "rus",
            "rust12",
            "rust paper 77",
            "example.com",
            "nowhere",
        ] {
            let name = format!("suggestions, `{typed}`");
            time(&name, || store.suggestions(typed, 8));
        }

        let new = "https://new.example/page";
        time("record_visit, new page", || store.record_visit(new, ""));
        time("set_title", || {
            store.set_title(new, "A new page about rust")
        });
        let known = store.history("", 5000).pop().unwrap().url;
        time("record_visit, known page", || {
            store.record_visit(&known, "")
        });
        let mut slowest = Duration::ZERO;
        let start = Instant::now();
        for i in 0..1000 {
            let start = Instant::now();
            store.record_visit(&format!("https://more{i}.example/{i}"), "More rust pages");
            slowest = slowest.max(start.elapsed());
        }
        let each = start.elapsed() / 1000;
        println!("1000 visits: {each:?} each, {slowest:?} at most");
        time("remove_history_url", || store.remove_history_url(&known));
        time("add_bookmark", || store.add_bookmark("New", &known));
        let tabs: Vec<_> = (0..30).map(|i| format!("https://{i}.example/")).collect();
        time("save_session, 30 tabs", || store.save_session(&tabs, 3));
        time("save_session, no change", || store.save_session(&tabs, 3));
        time("clear_history, 1000 pages", || {
            store.clear_history(ClearRange::LastHour)
        });
        time("clear_history, everything", || {
            store.clear_history(ClearRange::Everything)
        });
        assert_eq!(store.history("", 10), []);
    }
}
