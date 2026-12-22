//! The password vault: one file with encrypted logins, and the crypto around it.
//!
//! A random data key encrypts each record. The master password encrypts only that key, by way of
//! Argon2id. A new master password comes with a new data key, or an old copy of the file and the
//! old password would open everything that was saved later. Without the password, the file tells how
//! many records there are and roughly how large, but not for which websites.
//!
//! Nothing here can notice that somebody put back an older copy of the file or of one record.

use std::fmt;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::Duration;

use argon2::{Algorithm, Argon2, Block, Params, Version};
use chacha20poly1305::aead::{AeadInOut, KeyInit};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use icu_normalizer::ComposingNormalizerBorrowed;
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, Transaction, TransactionBehavior, params,
};
use zeroize::{Zeroize, Zeroizing};

pub const FILE_NAME: &str = "vault.db";
pub const SHORTEST_MASTER: usize = 10;

/// Goes up when the tables or the contents of records change. It is part of what each record is
/// sealed with, so a record cannot be passed off as one of another version.
const FORMAT: i32 = 1;
const BUSY_TIMEOUT: Duration = Duration::from_millis(500);
const KEY: usize = 32;
const NONCE: usize = 24;
const TAG: usize = 16;
const SALT: usize = 16;
/// Records are filled up to a multiple of this, so that their size does not give away how long a
/// password is.
const PADDING: usize = 256;
pub const LONGEST_FIELD: usize = 64 * 1024;
const LARGEST_RECORD: usize = 4 * LONGEST_FIELD + 2 * PADDING;

const SCHEMA: &str = "
    CREATE TABLE header (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        memory INTEGER NOT NULL,
        passes INTEGER NOT NULL,
        lanes INTEGER NOT NULL,
        salt BLOB NOT NULL,
        nonce BLOB NOT NULL,
        key BLOB NOT NULL,
        sum INTEGER NOT NULL
    );
    CREATE TABLE record (
        id INTEGER PRIMARY KEY,
        nonce BLOB NOT NULL,
        data BLOB NOT NULL
    );
    PRAGMA user_version = 1;
";

/// Text that is wiped from memory when it is dropped, and never printed.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret(Zeroizing<String>);

impl Secret {
    /// Leaves room to type, since a string that grows leaves its old copy behind in memory.
    pub fn new() -> Self {
        Self(Zeroizing::new(String::with_capacity(256)))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn as_mut(&mut self) -> &mut String {
        &mut self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Default for Secret {
    fn default() -> Self {
        Self::new()
    }
}

impl From<String> for Secret {
    fn from(text: String) -> Self {
        Self(Zeroizing::new(text))
    }
}

impl From<&str> for Secret {
    fn from(text: &str) -> Self {
        Self::from(text.to_owned())
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret")
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    WrongPassword,
    /// The file is not as the browser wrote it.
    Damaged,
    /// A newer version of the browser wrote the file.
    Newer(i32),
    /// Another browser has given the file a new key since it was opened here.
    OtherKey,
    NoMemory,
    NoRandom,
    TooLong,
    Storage(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongPassword => f.write_str("Wrong master password"),
            Self::Damaged => f.write_str("The password file is damaged or was changed"),
            Self::Newer(version) => {
                write!(
                    f,
                    "A newer RustyWeb wrote the password file (version {version})"
                )
            }
            Self::OtherKey => f.write_str(
                "The master password was changed elsewhere. Lock the passwords and unlock them again.",
            ),
            Self::NoMemory => f.write_str("Not enough memory to unlock the passwords"),
            Self::NoRandom => f.write_str("The system gives no random numbers"),
            Self::TooLong => f.write_str("One of the fields is too long"),
            Self::Storage(error) => write!(f, "Cannot use the password file: {error}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<rusqlite::Error> for Error {
    fn from(error: rusqlite::Error) -> Self {
        use rusqlite::ErrorCode::{DatabaseCorrupt, NotADatabase};
        match error.sqlite_error_code() {
            Some(DatabaseCorrupt | NotADatabase) => Self::Damaged,
            _ => Self::Storage(error.to_string()),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Storage(error.to_string())
    }
}

/// How much work it is to try one master password.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cost {
    /// In KiB.
    memory: u32,
    passes: u32,
    lanes: u32,
}

const REAL_COST: Cost = Cost {
    memory: 64 * 1024,
    passes: 3,
    lanes: 4,
};
/// Unoptimized Argon2 takes seconds, and tests derive many keys.
const COST: Cost = if cfg!(test) {
    Cost {
        memory: 64,
        ..REAL_COST
    }
} else {
    REAL_COST
};
/// A later version may ask for more, but a file that asks for this much is a trap.
const HIGHEST_COST: Cost = Cost {
    memory: 8 * COST.memory,
    passes: 20,
    lanes: 16,
};

impl Cost {
    fn is_sane(self) -> bool {
        (COST.memory..=HIGHEST_COST.memory).contains(&self.memory)
            && (COST.passes..=HIGHEST_COST.passes).contains(&self.passes)
            && (1..=HIGHEST_COST.lanes).contains(&self.lanes)
    }
}

type Key = Zeroizing<[u8; KEY]>;

/// The key of all records. Boxed, since moving it around would leave copies on the stack.
pub struct DataKey(Box<Key>);

/// What the file says before it is unlocked. None of it is secret.
#[derive(Clone, PartialEq, Eq)]
pub struct Header {
    cost: Cost,
    salt: [u8; SALT],
    nonce: [u8; NONCE],
    /// The data key, sealed with the master password.
    key: Vec<u8>,
}

impl Header {
    /// Makes the header of a new vault. This takes a moment, so it belongs on another thread.
    pub fn create(password: &Secret) -> Result<(Self, DataKey), Error> {
        let mut key = DataKey(Box::default());
        random(&mut **key.0)?;
        Ok((Self::seal(&key, password)?, key))
    }

    fn seal(key: &DataKey, password: &Secret) -> Result<Self, Error> {
        let mut header = Self {
            cost: COST,
            salt: [0; SALT],
            nonce: [0; NONCE],
            key: Vec::new(),
        };
        random(&mut header.salt)?;
        let outer = derive(password, header.cost, &header.salt)?;
        (header.nonce, header.key) = seal(&outer, &header.context(), &key.0[..])?;
        Ok(header)
    }

    /// Slow on purpose, so this belongs on another thread too.
    pub fn unlock(&self, password: &Secret) -> Result<DataKey, Error> {
        let outer = derive(password, self.cost, &self.salt)?;
        // The cost and the salt are part of the seal, so changing them looks like a wrong password.
        let opened =
            open(&outer, &self.nonce, &self.context(), &self.key).ok_or(Error::WrongPassword)?;
        let mut key = DataKey(Box::default());
        if opened.len() != KEY {
            return Err(Error::Damaged);
        }
        key.0.copy_from_slice(&opened);
        Ok(key)
    }

    /// Makes the header and the key for [`Vault::change_key`], if `old` is right.
    pub fn change_password(&self, old: &Secret, new: &Secret) -> Result<(Self, DataKey), Error> {
        self.unlock(old)?;
        Self::create(new)
    }

    fn context(&self) -> Vec<u8> {
        let mut context = b"RustyWeb vault key".to_vec();
        for number in [
            FORMAT as u32,
            self.cost.memory,
            self.cost.passes,
            self.cost.lanes,
        ] {
            context.extend(number.to_le_bytes());
        }
        context.extend(self.salt);
        context
    }

    /// Tells a file that broke by accident from a wrong password. It protects from nothing else.
    fn sum(&self) -> u32 {
        let mut sum = flate2::Crc::new();
        for part in [&self.context()[..], &self.nonce, &self.key] {
            sum.update(part);
        }
        sum.sum()
    }

    fn read(db: &Connection) -> Result<Option<Self>, Error> {
        let query = "SELECT memory, passes, lanes, salt, nonce, key, sum FROM header
                     WHERE length(salt) = ?1 AND length(nonce) = ?2 AND length(key) = ?3";
        let row = db
            .query_row(
                query,
                [SALT, NONCE, KEY + TAG].map(|length| length as i64),
                |row| {
                    let cost = Cost {
                        memory: row.get(0)?,
                        passes: row.get(1)?,
                        lanes: row.get(2)?,
                    };
                    let header = Self {
                        cost,
                        salt: row.get(3)?,
                        nonce: row.get(4)?,
                        key: row.get(5)?,
                    };
                    Ok((header, row.get::<_, u32>(6)?))
                },
            )
            .optional();
        match row {
            Ok(Some((header, sum))) if header.sum() == sum && header.cost.is_sane() => {
                Ok(Some(header))
            }
            Ok(None)
                if db.query_row("SELECT count(*) FROM header", [], |row| row.get(0)) == Ok(0) =>
            {
                Ok(None)
            }
            Ok(_) => Err(Error::Damaged),
            Err(error) => Err(match Error::from(error) {
                // Numbers out of range, or something else than numbers.
                Error::Storage(_) => Error::Damaged,
                error => error,
            }),
        }
    }

    fn write(&self, tx: &Transaction) -> Result<(), Error> {
        tx.execute(
            "INSERT OR REPLACE INTO header VALUES (1, ?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                self.cost.memory,
                self.cost.passes,
                self.cost.lanes,
                self.salt,
                self.nonce,
                self.key,
                self.sum(),
            ],
        )?;
        Ok(())
    }
}

fn random(bytes: &mut [u8]) -> Result<(), Error> {
    getrandom::fill(bytes).map_err(|_| Error::NoRandom)
}

/// Keyboards and systems write the same accent in different ways, and all of them must open the
/// vault.
fn normalize(password: &Secret) -> Secret {
    // One character can become eighteen, and a string that grows leaves its old copy behind.
    let mut normal = Secret::from(String::with_capacity(18 * password.as_str().len()));
    let normalizer = ComposingNormalizerBorrowed::new_nfkc();
    let _ = normalizer.normalize_to(password.as_str(), normal.as_mut());
    normal
}

fn derive(password: &Secret, cost: Cost, salt: &[u8]) -> Result<Key, Error> {
    if !cost.is_sane() {
        return Err(Error::Damaged);
    }
    let password = normalize(password);
    let params =
        Params::new(cost.memory, cost.passes, cost.lanes, Some(KEY)).map_err(|_| Error::Damaged)?;
    let mut blocks: Vec<Block> = Vec::new();
    let count = params.block_count();
    blocks
        .try_reserve_exact(count)
        .map_err(|_| Error::NoMemory)?;
    blocks.resize_with(count, Block::default);
    let mut key = Key::default();
    let result = Argon2::new(Algorithm::Argon2id, Version::V0x13, params)
        .hash_password_into_with_memory(
            password.as_str().as_bytes(),
            salt,
            &mut key[..],
            &mut blocks,
        );
    for block in &mut blocks {
        block.as_mut().zeroize();
    }
    // This fails only for a password of over 4 GB.
    result.map_err(|_| Error::TooLong)?;
    Ok(key)
}

fn seal(key: &Key, context: &[u8], plain: &[u8]) -> Result<([u8; NONCE], Vec<u8>), Error> {
    let mut nonce = [0; NONCE];
    random(&mut nonce)?;
    // With room for the tag, so that this is encrypted in place and leaves no copy.
    let mut data = Zeroizing::new(Vec::with_capacity(plain.len() + TAG));
    data.extend_from_slice(plain);
    XChaCha20Poly1305::new((&**key).into())
        .encrypt_in_place(&XNonce::from(nonce), context, &mut *data)
        .map_err(|_| Error::TooLong)?;
    Ok((nonce, std::mem::take(&mut data)))
}

/// Returns `None` if anything about it is not as it was sealed.
fn open(key: &Key, nonce: &[u8], context: &[u8], data: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
    let nonce: [u8; NONCE] = nonce.try_into().ok()?;
    let mut data = Zeroizing::new(data.to_vec());
    XChaCha20Poly1305::new((&**key).into())
        .decrypt_in_place(&XNonce::from(nonce), context, &mut *data)
        .ok()?;
    Some(data)
}

/// Everything about one login. All of it is encrypted together.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Login {
    /// The origin of the website, such as `https://example.com`, or any other name.
    pub site: Secret,
    pub username: Secret,
    pub password: Secret,
    pub notes: Secret,
}

/// What stays in memory about a login while the vault is open.
pub struct Entry {
    pub id: i64,
    pub site: Secret,
    pub username: Secret,
}

const LOGIN: u8 = 1;
/// A website for which the browser does not offer to save logins. Only its `site` is used.
const NEVER: u8 = 2;

fn encode(kind: u8, login: &Login) -> Result<Zeroizing<Vec<u8>>, Error> {
    let fields = [&login.site, &login.username, &login.password, &login.notes];
    if fields.iter().any(|field| field.0.len() > LONGEST_FIELD) {
        return Err(Error::TooLong);
    }
    let length: usize = 1 + fields.iter().map(|field| 4 + field.0.len()).sum::<usize>();
    let length = length.next_multiple_of(PADDING);
    let mut data = Zeroizing::new(Vec::with_capacity(length));
    data.push(kind);
    for field in fields {
        data.extend((field.0.len() as u32).to_le_bytes());
        data.extend_from_slice(field.0.as_bytes());
    }
    data.resize(length, 0);
    Ok(data)
}

fn decode(data: &[u8]) -> Option<(u8, Login)> {
    let (&kind, mut rest) = data.split_first()?;
    let mut field = || {
        let (length, after) = rest.split_first_chunk::<4>()?;
        let (text, after) = after.split_at_checked(u32::from_le_bytes(*length) as usize)?;
        rest = after;
        Some(Secret::from(std::str::from_utf8(text).ok()?))
    };
    let login = Login {
        site: field()?,
        username: field()?,
        password: field()?,
        notes: field()?,
    };
    Some((kind, login))
}

/// A login that the user was still editing when the vault was locked. It never leaves the memory.
pub struct Draft {
    nonce: [u8; NONCE],
    data: Vec<u8>,
}

const DRAFT: &[u8] = b"RustyWeb vault draft";

fn record_context(id: i64) -> Vec<u8> {
    let mut context = b"RustyWeb vault record".to_vec();
    context.extend((FORMAT as u32).to_le_bytes());
    context.extend(id.to_le_bytes());
    context
}

/// What is known only while the vault is unlocked.
struct Contents {
    key: DataKey,
    /// Sorted by website and username.
    entries: Vec<Entry>,
    never: Vec<(i64, Secret)>,
    /// How many records could not be read.
    damaged: usize,
}

pub struct Vault {
    db: Connection,
    header: Header,
    contents: Option<Contents>,
    /// Goes up with every change, so that others know when to look again.
    revision: u64,
}

impl Vault {
    pub fn path(profile: &Path) -> PathBuf {
        profile.join(FILE_NAME)
    }

    /// Opens the vault without unlocking it. Returns `None` if there is none yet.
    pub fn open(path: &Path) -> Result<Option<Self>, Error> {
        if !path.exists() {
            return Ok(None);
        }
        let db = connect(path)?;
        match db.query_row("PRAGMA user_version", [], |row| row.get(0))? {
            // The browser ended while it made the file.
            0 => return Ok(None),
            FORMAT => {}
            version if version > FORMAT => return Err(Error::Newer(version)),
            _ => return Err(Error::Damaged),
        }
        let header = Header::read(&db)?.ok_or(Error::Damaged)?;
        Ok(Some(Self {
            db,
            header,
            contents: None,
            revision: 0,
        }))
    }

    /// Makes a new, empty vault, which is open. Fails if there is one already.
    pub fn create(path: &Path, header: Header, key: DataKey) -> Result<Self, Error> {
        let mut db = connect(path)?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(SCHEMA)?;
        header.write(&tx)?;
        tx.commit()?;
        let mut vault = Self {
            db,
            header,
            contents: None,
            revision: 0,
        };
        vault.unlock(key)?;
        Ok(vault)
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Reads the header again, since another browser can have changed the password in the meantime.
    pub fn reload(&mut self) -> Result<(), Error> {
        if self.contents.is_none() {
            self.header = Header::read(&self.db)?.ok_or(Error::Damaged)?;
        }
        Ok(())
    }

    /// Gives the vault another master password and encrypts everything with another key. If this
    /// fails or the computer stops, all of it is as before.
    pub fn change_key(&mut self, header: Header, key: DataKey) -> Result<(), Error> {
        let contents = self.contents.as_mut().ok_or(Error::Damaged)?;
        let tx = begin(&mut self.db, &self.header)?;
        {
            let mut ids = tx.prepare("SELECT id FROM record")?;
            let ids: Vec<i64> = ids
                .query_map([], |row| row.get(0))?
                .collect::<Result<_, _>>()?;
            let mut select = tx.prepare("SELECT nonce, data FROM record WHERE id = ?1")?;
            let mut update = tx.prepare("UPDATE record SET nonce = ?2, data = ?3 WHERE id = ?1")?;
            for id in ids {
                let context = record_context(id);
                let plain = select.query_row([id], |row| {
                    let (nonce, data) = (row.get_ref(0)?.as_blob(), row.get_ref(1)?.as_blob());
                    Ok(match (nonce, data) {
                        (Ok(nonce), Ok(data)) => open(&contents.key.0, nonce, &context, data),
                        _ => None,
                    })
                })?;
                // One that is damaged stays as it is, and still counts as damaged.
                if let Some(plain) = plain {
                    let (nonce, data) = seal(&key.0, &context, &plain)?;
                    update.execute(params![id, nonce, data])?;
                }
            }
        }
        header.write(&tx)?;
        tx.commit()?;
        self.header = header;
        contents.key = key;
        Ok(())
    }

    pub fn is_unlocked(&self) -> bool {
        self.contents.is_some()
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Reads the names of all logins. Records that are damaged are left out and counted.
    pub fn unlock(&mut self, key: DataKey) -> Result<(), Error> {
        // With the key from before, all records would look damaged.
        if Header::read(&self.db)?.as_ref() != Some(&self.header) {
            return Err(Error::OtherKey);
        }
        let mut contents = Contents {
            key,
            entries: Vec::new(),
            never: Vec::new(),
            damaged: 0,
        };
        let mut query = self
            .db
            .prepare("SELECT id, nonce, CASE WHEN length(data) <= ?1 THEN data END FROM record")?;
        let mut rows = query.query([(LARGEST_RECORD + TAG) as i64])?;
        while let Some(row) = rows.next()? {
            let id = row.get(0)?;
            let login = match (row.get_ref(1)?.as_blob(), row.get_ref(2)?.as_blob()) {
                (Ok(nonce), Ok(data)) => open(&contents.key.0, nonce, &record_context(id), data),
                _ => None,
            };
            match login.as_deref().and_then(|data| decode(data)) {
                Some((LOGIN, login)) => contents.entries.push(Entry {
                    id,
                    site: login.site,
                    username: login.username,
                }),
                Some((NEVER, login)) => contents.never.push((id, login.site)),
                _ => contents.damaged += 1,
            }
        }
        drop(rows);
        drop(query);
        sort(&mut contents.entries);
        self.contents = Some(contents);
        self.revision += 1;
        Ok(())
    }

    /// Forgets the key and everything that was read with it.
    pub fn lock(&mut self) {
        self.contents = None;
        self.revision += 1;
    }

    pub fn entries(&self) -> &[Entry] {
        self.contents
            .as_ref()
            .map_or(&[], |contents| &contents.entries)
    }

    pub fn never(&self) -> &[(i64, Secret)] {
        self.contents
            .as_ref()
            .map_or(&[], |contents| &contents.never)
    }

    pub fn damaged(&self) -> usize {
        self.contents
            .as_ref()
            .map_or(0, |contents| contents.damaged)
    }

    /// Reads one login with its password. Fails with [`Error::Damaged`] while the vault is locked.
    pub fn login(&self, id: i64) -> Result<Login, Error> {
        let contents = self.contents.as_ref().ok_or(Error::Damaged)?;
        let (nonce, data): (Vec<u8>, Vec<u8>) = self
            .db
            .prepare_cached("SELECT nonce, data FROM record WHERE id = ?1")?
            .query_row([id], |row| Ok((row.get(0)?, row.get(1)?)))?;
        let data = open(&contents.key.0, &nonce, &record_context(id), &data);
        match data.as_deref().and_then(|data| decode(data)) {
            Some((LOGIN, login)) => Ok(login),
            _ => Err(Error::Damaged),
        }
    }

    /// Adds logins, or none of them if that fails.
    pub fn add(&mut self, logins: &[Login]) -> Result<(), Error> {
        let ids = self.insert(LOGIN, logins)?;
        if let Some(contents) = &mut self.contents {
            for (id, login) in ids.into_iter().zip(logins) {
                contents.entries.push(Entry {
                    id,
                    site: login.site.clone(),
                    username: login.username.clone(),
                });
            }
            sort(&mut contents.entries);
        }
        Ok(())
    }

    pub fn update(&mut self, id: i64, login: &Login) -> Result<(), Error> {
        let contents = self.contents.as_mut().ok_or(Error::Damaged)?;
        let (nonce, data) = seal(&contents.key.0, &record_context(id), &encode(LOGIN, login)?)?;
        let tx = begin(&mut self.db, &self.header)?;
        // Not `UPDATE`, which does nothing and says nothing if another browser has removed it.
        tx.execute(
            "INSERT OR REPLACE INTO record VALUES (?1, ?2, ?3)",
            params![id, nonce, data],
        )?;
        tx.commit()?;
        contents.entries.retain(|entry| entry.id != id);
        contents.entries.push(Entry {
            id,
            site: login.site.clone(),
            username: login.username.clone(),
        });
        sort(&mut contents.entries);
        self.revision += 1;
        Ok(())
    }

    /// Removes a login, or a website from the list of those never to save.
    pub fn remove(&mut self, id: i64) -> Result<(), Error> {
        let contents = self.contents.as_mut().ok_or(Error::Damaged)?;
        let tx = begin(&mut self.db, &self.header)?;
        tx.execute("DELETE FROM record WHERE id = ?1", [id])?;
        tx.commit()?;
        contents.entries.retain(|entry| entry.id != id);
        contents.never.retain(|(never, _)| *never != id);
        self.revision += 1;
        Ok(())
    }

    pub fn is_never(&self, site: &str) -> bool {
        self.never().iter().any(|(_, never)| never.as_str() == site)
    }

    pub fn add_never(&mut self, site: &str) -> Result<(), Error> {
        if self.is_never(site) {
            return Ok(());
        }
        let login = Login {
            site: site.into(),
            ..Login::default()
        };
        let ids = self.insert(NEVER, &[login])?;
        if let Some(contents) = &mut self.contents {
            contents
                .never
                .extend(ids.into_iter().map(|id| (id, site.into())));
        }
        Ok(())
    }

    fn insert(&mut self, kind: u8, logins: &[Login]) -> Result<Vec<i64>, Error> {
        let contents = self.contents.as_ref().ok_or(Error::Damaged)?;
        let tx = begin(&mut self.db, &self.header)?;
        let mut ids = Vec::with_capacity(logins.len());
        {
            let mut insert = tx.prepare_cached("INSERT INTO record VALUES (?1, ?2, ?3)")?;
            for login in logins {
                // A random id, since the seal needs it before the file could choose one. It also
                // does not tell in which order logins were added.
                let mut id = [0; 8];
                random(&mut id)?;
                let id = i64::from_le_bytes(id) & i64::MAX;
                let data = encode(kind, login)?;
                let (nonce, data) = seal(&contents.key.0, &record_context(id), &data)?;
                insert.execute(params![id, nonce, data])?;
                ids.push(id);
            }
        }
        tx.commit()?;
        self.revision += 1;
        Ok(ids)
    }

    pub fn seal_draft(&self, login: &Login) -> Result<Draft, Error> {
        let contents = self.contents.as_ref().ok_or(Error::Damaged)?;
        let (nonce, data) = seal(&contents.key.0, DRAFT, &encode(LOGIN, login)?)?;
        Ok(Draft { nonce, data })
    }

    pub fn open_draft(&self, draft: &Draft) -> Option<Login> {
        let contents = self.contents.as_ref()?;
        let data = open(&contents.key.0, &draft.nonce, DRAFT, &draft.data)?;
        decode(&data).map(|(_, login)| login)
    }
}

/// Starts a change, unless the file has another key by now: nobody could ever read what is sealed
/// with the old one.
fn begin<'a>(db: &'a mut Connection, header: &Header) -> Result<Transaction<'a>, Error> {
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if Header::read(&tx)?.as_ref() != Some(header) {
        return Err(Error::OtherKey);
    }
    Ok(tx)
}

fn sort(entries: &mut [Entry]) {
    let site = |entry: &Entry| host(entry.site.as_str()).to_lowercase();
    let name = |entry: &Entry| entry.username.as_str().to_lowercase();
    entries.sort_by(|a, b| {
        site(a)
            .cmp(&site(b))
            .then_with(|| name(a).cmp(&name(b)))
            .then(a.id.cmp(&b.id))
    });
}

/// The name of a website as the user knows it.
pub fn host(site: &str) -> &str {
    let host = site.split_once("://").map_or(site, |(_, host)| host);
    host.strip_prefix("www.").unwrap_or(host)
}

fn connect(path: &Path) -> Result<Connection, Error> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        options.mode(0o600);
        options.open(path)?;
        // It may have come from a backup.
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }
    // On Windows, the folder of the profile already keeps other users out.
    #[cfg(not(unix))]
    options.open(path)?;

    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let db = Connection::open_with_flags(path, flags)?;
    db.busy_timeout(BUSY_TIMEOUT)?;
    // Unlike the history, this must survive a power cut, and it is written rarely.
    db.execute_batch(
        "PRAGMA journal_mode = DELETE;
         PRAGMA synchronous = FULL;
         PRAGMA secure_delete = ON;
         PRAGMA temp_store = MEMORY;
         PRAGMA trusted_schema = OFF;
         PRAGMA cache_size = -512;",
    )?;
    Ok(db)
}

const LETTERS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
const SYMBOLS: &[u8] = b"!@#$%^&*-_=+?.";
pub const PASSWORD_LENGTHS: std::ops::RangeInclusive<usize> = 8..=64;

/// Makes a random password. Many websites want one of each kind of character, so it has that: all
/// passwords that do are equally likely.
pub fn generate(length: usize, symbols: bool) -> Result<Secret, Error> {
    let mut characters = LETTERS.to_vec();
    if symbols {
        characters.extend(SYMBOLS);
    }
    // Higher bytes would make the first characters more likely than the others.
    let limit = 256 - 256 % characters.len();
    let length = length.clamp(*PASSWORD_LENGTHS.start(), *PASSWORD_LENGTHS.end());
    loop {
        let mut password = Secret::new();
        while password.as_str().len() < length {
            let mut bytes = Zeroizing::new([0; 64]);
            random(&mut *bytes)?;
            for byte in bytes.iter().map(|byte| usize::from(*byte)) {
                if byte < limit && password.as_str().len() < length {
                    password
                        .as_mut()
                        .push(characters[byte % characters.len()].into());
                }
            }
        }
        let has = |test: fn(&u8) -> bool| password.as_str().as_bytes().iter().any(test);
        if has(u8::is_ascii_lowercase)
            && has(u8::is_ascii_uppercase)
            && has(u8::is_ascii_digit)
            && (!symbols || has(u8::is_ascii_punctuation))
        {
            return Ok(password);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let folder = std::env::temp_dir().join(format!("vault-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&folder);
            fs::create_dir_all(&folder).unwrap();
            Self(folder)
        }

        fn path(&self) -> PathBuf {
            Vault::path(&self.0)
        }

        /// Changes the file behind the back of the vault.
        fn tamper(&self, sql: &str) {
            let db = Connection::open(self.path()).unwrap();
            db.execute_batch(sql).unwrap();
            assert!(db.changes() > 0);
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const MASTER: &str = "correct horse battery";

    fn login(site: &str, username: &str, password: &str) -> Login {
        Login {
            site: site.into(),
            username: username.into(),
            password: password.into(),
            notes: "a note\nwith lines ✓".into(),
        }
    }

    fn new_vault(folder: &Folder) -> Vault {
        let (header, key) = Header::create(&MASTER.into()).unwrap();
        let mut vault = Vault::create(&folder.path(), header, key).unwrap();
        vault
            .add(&[
                login("https://example.com", "ann", "ann's password"),
                login("https://example.com", "bob", "bob's password"),
            ])
            .unwrap();
        vault
    }

    fn reopen(folder: &Folder) -> Vault {
        Vault::open(&folder.path()).unwrap().unwrap()
    }

    fn unlocked(folder: &Folder, master: &str) -> Vault {
        let mut vault = reopen(folder);
        let key = vault.header().unlock(&master.into()).unwrap();
        vault.unlock(key).unwrap();
        vault
    }

    fn unlock_error(folder: &Folder, master: &str) -> Error {
        match Vault::open(&folder.path()) {
            Ok(vault) => vault
                .unwrap()
                .header()
                .unlock(&master.into())
                .err()
                .unwrap(),
            Err(error) => error,
        }
    }

    #[test]
    fn logins_survive_closing_the_file() {
        let folder = Folder::new("reopen");
        let mut vault = new_vault(&folder);
        vault.add_never("https://never.example").unwrap();
        drop(vault);

        let mut vault = reopen(&folder);
        assert!(vault.entries().is_empty());
        let key = vault.header().unlock(&MASTER.into()).unwrap();
        vault.unlock(key).unwrap();
        assert_eq!(vault.damaged(), 0);
        assert!(vault.is_never("https://never.example"));
        let names: Vec<&str> = vault
            .entries()
            .iter()
            .map(|e| e.username.as_str())
            .collect();
        assert_eq!(names, ["ann", "bob"]);
        let bob = vault.entries()[1].id;
        assert_eq!(
            vault.login(bob).unwrap(),
            login("https://example.com", "bob", "bob's password")
        );

        vault
            .update(bob, &login("https://a.example", "bob", "new"))
            .unwrap();
        assert_eq!(vault.entries()[0].id, bob);
        let ann = vault.entries()[1].id;
        vault.remove(ann).unwrap();
        vault.lock();
        assert!(vault.login(bob).is_err());
        assert!(vault.add(&[Login::default()]).is_err());

        let vault = unlocked(&folder, MASTER);
        assert_eq!(vault.entries().len(), 1);
        assert_eq!(vault.login(bob).unwrap().password.as_str(), "new");
    }

    #[test]
    fn the_file_tells_nothing_about_the_logins() {
        let folder = Folder::new("secret");
        let mut vault = new_vault(&folder);
        vault
            .add(&[login("https://a.example", "x", &"long".repeat(20))])
            .unwrap();
        drop(vault);
        let bytes = fs::read(folder.path()).unwrap();
        for text in ["example", "ann", "bob", "password", "note", MASTER] {
            assert_eq!(
                memchr::memmem::find(&bytes, text.as_bytes()),
                None,
                "{text}"
            );
        }
        let db = Connection::open(folder.path()).unwrap();
        let sizes: i64 = db
            .query_row(
                "SELECT count(DISTINCT length(data)) FROM record",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(sizes, 1);
    }

    #[cfg(unix)]
    #[test]
    fn only_the_user_can_read_the_file() {
        use std::os::unix::fs::PermissionsExt;
        let folder = Folder::new("mode");
        drop(new_vault(&folder));
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&folder.path()), 0o600);
        fs::set_permissions(folder.path(), fs::Permissions::from_mode(0o644)).unwrap();
        drop(reopen(&folder));
        assert_eq!(mode(&folder.path()), 0o600);
    }

    #[test]
    fn a_wrong_password_opens_nothing() {
        let folder = Folder::new("wrong");
        drop(new_vault(&folder));
        for wrong in ["", "correct horse batter", "Correct horse battery"] {
            assert_eq!(unlock_error(&folder, wrong), Error::WrongPassword);
        }
    }

    #[test]
    fn a_damaged_header_is_not_a_wrong_password() {
        for change in [
            "UPDATE header SET salt = randomblob(16)",
            "UPDATE header SET nonce = randomblob(24)",
            "UPDATE header SET key = randomblob(48)",
            "UPDATE header SET key = x'00'",
            "UPDATE header SET salt = 'text'",
            "UPDATE header SET memory = memory + 1",
            "UPDATE header SET passes = 1",
            "UPDATE header SET lanes = -1",
            "UPDATE header SET memory = 'x'",
            "UPDATE header SET memory = 99999999999",
            "DELETE FROM header",
        ] {
            let folder = Folder::new("header");
            drop(new_vault(&folder));
            folder.tamper(change);
            assert_eq!(unlock_error(&folder, MASTER), Error::Damaged, "{change}");
        }
    }

    /// An attacker can make the sum right again.
    fn forge(folder: &Folder, change: impl FnOnce(&mut Header)) {
        let mut vault = reopen(folder);
        let mut header = vault.header().clone();
        change(&mut header);
        let tx = vault.db.transaction().unwrap();
        header.write(&tx).unwrap();
        tx.commit().unwrap();
    }

    #[test]
    fn a_forged_header_does_not_open_the_vault() {
        let changes: [fn(&mut Header); 4] = [
            |header| header.salt[0] ^= 1,
            |header| header.nonce[0] ^= 1,
            |header| header.key[0] ^= 1,
            |header| header.cost.passes += 1,
        ];
        for change in changes {
            let folder = Folder::new("forged");
            drop(new_vault(&folder));
            forge(&folder, change);
            assert_eq!(unlock_error(&folder, MASTER), Error::WrongPassword);
        }
    }

    #[test]
    fn costs_out_of_bounds_are_refused_before_any_work() {
        let changes: [fn(&mut Cost); 7] = [
            |cost| cost.memory = COST.memory - 1,
            |cost| cost.memory = HIGHEST_COST.memory + 1,
            |cost| cost.memory = u32::MAX,
            |cost| cost.passes = COST.passes - 1,
            |cost| cost.passes = u32::MAX,
            |cost| cost.lanes = 0,
            |cost| cost.lanes = HIGHEST_COST.lanes + 1,
        ];
        for change in changes {
            let folder = Folder::new("bounds");
            drop(new_vault(&folder));
            forge(&folder, |header| change(&mut header.cost));
            assert_eq!(unlock_error(&folder, MASTER), Error::Damaged);
        }
        assert_eq!(
            (REAL_COST.memory, REAL_COST.passes, REAL_COST.lanes),
            (65536, 3, 4)
        );
    }

    #[test]
    fn damaged_and_swapped_records_are_left_out() {
        for (change, damaged) in [
            (
                "UPDATE record SET data = randomblob(272) WHERE id = (SELECT min(id) FROM record)",
                1,
            ),
            (
                "UPDATE record SET nonce = x'00' WHERE id = (SELECT min(id) FROM record)",
                1,
            ),
            (
                "UPDATE record SET data = 5 WHERE id = (SELECT min(id) FROM record)",
                1,
            ),
            ("UPDATE record SET data = zeroblob(1000000)", 2),
            // Both seals stay valid, but each is now at the place of the other.
            (
                "CREATE TEMP TABLE old AS SELECT * FROM record;
                 UPDATE record SET (nonce, data) =
                     (SELECT nonce, data FROM old WHERE old.id != record.id)",
                2,
            ),
            (
                "UPDATE record SET id = 7 WHERE id = (SELECT min(id) FROM record)",
                1,
            ),
        ] {
            let folder = Folder::new("records");
            drop(new_vault(&folder));
            folder.tamper(change);
            let vault = unlocked(&folder, MASTER);
            assert_eq!(vault.damaged(), damaged, "{change}");
            assert_eq!(vault.entries().len(), 2 - damaged, "{change}");
        }
    }

    #[test]
    fn a_record_of_another_kind_is_not_a_login() {
        let folder = Folder::new("kind");
        let mut vault = new_vault(&folder);
        vault.add_never("https://never.example").unwrap();
        let id = vault.never()[0].0;
        assert_eq!(vault.login(id), Err(Error::Damaged));
    }

    #[test]
    fn a_record_that_changes_after_unlocking_is_an_error() {
        let folder = Folder::new("later");
        let vault = new_vault(&folder);
        folder.tamper("UPDATE record SET data = randomblob(272)");
        assert_eq!(vault.login(vault.entries()[0].id), Err(Error::Damaged));
    }

    fn change_master(vault: &mut Vault, old: &str, new: &str) {
        let (header, key) = vault
            .header()
            .change_password(&old.into(), &new.into())
            .unwrap();
        vault.change_key(header, key).unwrap();
    }

    const NEW: &str = "another master password";

    #[test]
    fn changing_the_password_keeps_the_logins() {
        let folder = Folder::new("change");
        let mut vault = new_vault(&folder);
        vault.add_never("https://never.example").unwrap();
        let old = vault.header().clone();
        assert_eq!(
            old.change_password(&"wrong".into(), &NEW.into()).err(),
            Some(Error::WrongPassword)
        );
        change_master(&mut vault, MASTER, NEW);
        assert!(vault.header().salt != old.salt && vault.header().nonce != old.nonce);
        // It stays open, and what comes now has the new key.
        vault.add(&[login("https://c.example", "c", "c")]).unwrap();
        drop(vault);
        assert_eq!(unlock_error(&folder, MASTER), Error::WrongPassword);
        let vault = unlocked(&folder, NEW);
        assert_eq!((vault.entries().len(), vault.damaged()), (3, 0));
        assert!(vault.is_never("https://never.example"));
        assert_eq!(
            vault.login(vault.entries()[0].id).unwrap(),
            login("https://c.example", "c", "c")
        );
    }

    #[test]
    fn an_old_copy_does_not_open_what_came_later() {
        let folder = Folder::new("copy");
        let mut vault = new_vault(&folder);
        let old_key = vault.header().unlock(&MASTER.into()).unwrap();
        change_master(&mut vault, MASTER, NEW);
        drop(vault);
        let mut vault = reopen(&folder);
        vault.unlock(old_key).unwrap();
        assert_eq!((vault.entries().len(), vault.damaged()), (0, 2));
    }

    #[test]
    fn a_change_of_the_password_that_fails_changes_nothing() {
        let folder = Folder::new("fails");
        let mut vault = new_vault(&folder);
        // The first record is written with the new key, and then the second one fails.
        let db = Connection::open(folder.path()).unwrap();
        db.execute_batch(
            "CREATE TRIGGER fail UPDATE ON record WHEN old.id = (SELECT max(id) FROM record)
             BEGIN SELECT RAISE(ABORT, 'disk full'); END",
        )
        .unwrap();
        let (header, key) = vault
            .header()
            .change_password(&MASTER.into(), &NEW.into())
            .unwrap();
        assert!(vault.change_key(header, key).is_err());
        // Neither in the file nor in the vault that is still open.
        vault.add(&[login("https://c.example", "c", "c")]).unwrap();
        drop(vault);
        assert_eq!(unlock_error(&folder, NEW), Error::WrongPassword);
        let vault = unlocked(&folder, MASTER);
        assert_eq!((vault.entries().len(), vault.damaged()), (3, 0));
    }

    #[test]
    fn a_damaged_record_does_not_stop_a_change_of_the_password() {
        let folder = Folder::new("damaged");
        let mut vault = new_vault(&folder);
        folder.tamper(
            "UPDATE record SET data = randomblob(272) WHERE id = (SELECT min(id) FROM record)",
        );
        change_master(&mut vault, MASTER, NEW);
        let vault = unlocked(&folder, NEW);
        assert_eq!((vault.entries().len(), vault.damaged()), (1, 1));
    }

    const KILLED: &str = "RUSTYWEB_TEST_KILLED_VAULT";

    /// Not a test of its own: another one runs this in a process that it then kills.
    #[test]
    fn helper_that_is_killed() {
        let Some(path) = std::env::var_os(KILLED) else {
            return;
        };
        let mut vault = Vault::open(Path::new(&path)).unwrap().unwrap();
        let mut masters = [MASTER, NEW];
        if vault.header().unlock(&MASTER.into()).is_err() {
            masters.reverse();
        }
        let key = vault.header().unlock(&masters[0].into()).unwrap();
        vault.unlock(key).unwrap();
        loop {
            change_master(&mut vault, masters[0], masters[1]);
            masters.reverse();
        }
    }

    #[test]
    fn a_sudden_end_during_a_change_of_the_password_loses_nothing() {
        const LOGINS: usize = 500;
        let folder = Folder::new("killed");
        let mut vault = new_vault(&folder);
        let many: Vec<Login> = (2..LOGINS)
            .map(|i| login("https://example.com", &i.to_string(), &i.to_string()))
            .collect();
        vault.add(&many).unwrap();
        drop(vault);
        for round in 0..12 {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "vault::tests::helper_that_is_killed"])
                .env(KILLED, folder.path())
                .stdout(std::process::Stdio::null())
                .spawn()
                .unwrap();
            std::thread::sleep(Duration::from_millis(150 + 37 * round));
            assert!(child.try_wait().unwrap().is_none(), "it ended by itself");
            child.kill().unwrap();
            child.wait().unwrap();
            let mut vault = reopen(&folder);
            let key = [MASTER, NEW]
                .iter()
                .find_map(|master| vault.header().unlock(&(*master).into()).ok());
            vault.unlock(key.unwrap()).unwrap();
            assert_eq!((vault.entries().len(), vault.damaged()), (LOGINS, 0));
        }
    }

    #[test]
    fn two_browsers_do_not_lose_logins_to_each_other() {
        let folder = Folder::new("two");
        let mut one = new_vault(&folder);
        let mut two = unlocked(&folder, MASTER);
        // One removes what the other is just editing.
        let bob = one.entries()[1].id;
        one.remove(bob).unwrap();
        two.update(bob, &login("https://example.com", "bob", "new"))
            .unwrap();
        assert_eq!(unlocked(&folder, MASTER).entries().len(), 2);

        change_master(&mut one, MASTER, NEW);
        let ann = two.entries()[0].id;
        let new = login("https://d.example", "d", "d");
        assert_eq!(two.add(std::slice::from_ref(&new)), Err(Error::OtherKey));
        assert_eq!(two.update(ann, &new), Err(Error::OtherKey));
        assert_eq!(two.remove(ann), Err(Error::OtherKey));
        two.lock();
        // The key for the header from before does not open the new one.
        let key = two.header().unlock(&MASTER.into()).unwrap();
        assert_eq!(two.unlock(key), Err(Error::OtherKey));
        two.reload().unwrap();
        let key = two.header().unlock(&NEW.into()).unwrap();
        two.unlock(key).unwrap();
        two.add(&[new]).unwrap();
        let vault = unlocked(&folder, NEW);
        assert_eq!((vault.entries().len(), vault.damaged()), (3, 0));
    }

    #[test]
    fn a_master_password_opens_the_vault_however_it_is_typed() {
        // An accent as one character or as two, and the wide letters of a Japanese keyboard.
        let (header, _) = Header::create(&"cr\u{e8}me br\u{fb}l\u{e9}e 12".into()).unwrap();
        for same in [
            "cre\u{300}me bru\u{302}le\u{301}e 12",
            "cr\u{e8}me br\u{fb}l\u{e9}e \u{ff11}\u{ff12}",
        ] {
            assert!(header.unlock(&same.into()).is_ok(), "{same}");
        }
        assert!(header.unlock(&"creme brulee 12".into()).is_err());
        // The longest that one character can become.
        let long: Secret = "\u{fdfa}".repeat(50).as_str().into();
        let room = 18 * long.as_str().len();
        assert!(normalize(&long).as_str().len() <= room);
    }

    #[test]
    fn a_draft_opens_only_with_the_vault() {
        let folder = Folder::new("draft");
        let mut vault = new_vault(&folder);
        let new = login("https://d.example", "d", "generated");
        let draft = vault.seal_draft(&new).unwrap();
        vault.lock();
        assert_eq!(vault.open_draft(&draft), None);
        assert_eq!(unlocked(&folder, MASTER).open_draft(&draft), Some(new));
    }

    #[test]
    fn a_vault_is_not_made_over_another() {
        let folder = Folder::new("over");
        assert!(Vault::open(&folder.path()).unwrap().is_none());
        drop(new_vault(&folder));
        let (header, key) = Header::create(&"something else".into()).unwrap();
        assert!(Vault::create(&folder.path(), header, key).is_err());
        assert_eq!(unlocked(&folder, MASTER).entries().len(), 2);
    }

    #[test]
    fn other_files_are_not_a_vault() {
        let folder = Folder::new("other");
        fs::write(
            folder.path(),
            "this is not a database, but it is long enough".repeat(30),
        )
        .unwrap();
        assert_eq!(Vault::open(&folder.path()).err(), Some(Error::Damaged));
        fs::write(folder.path(), "").unwrap();
        assert!(Vault::open(&folder.path()).unwrap().is_none());

        let folder = Folder::new("newer");
        drop(new_vault(&folder));
        Connection::open(folder.path())
            .unwrap()
            .execute_batch("PRAGMA user_version = 9")
            .unwrap();
        assert_eq!(Vault::open(&folder.path()).err(), Some(Error::Newer(9)));
    }

    #[test]
    fn records_decode_only_whole() {
        let data = encode(LOGIN, &login("s", "u", "p")).unwrap();
        assert_eq!(data.len(), PADDING);
        assert_eq!(decode(&data), Some((LOGIN, login("s", "u", "p"))));
        for length in 0..30 {
            assert_eq!(decode(&data[..length]), None);
        }
        assert_eq!(decode(&[1, 255, 255, 255, 255, 0]), None);
        assert_eq!(decode(&[1, 1, 0, 0, 0, 0xff, 0, 0, 0, 0]), None);
        let long = login("s", "u", &"x".repeat(LONGEST_FIELD + 1));
        assert_eq!(encode(LOGIN, &long).err(), Some(Error::TooLong));
    }

    #[test]
    fn secrets_are_not_printed() {
        let text = format!("{:?}", login("https://example.com", "ann", "hunter2"));
        assert!(!text.contains("hunter2") && !text.contains("ann") && !text.contains("example"));
    }

    #[test]
    fn generated_passwords_are_even_and_have_each_kind() {
        let mut counts = std::collections::HashMap::new();
        for _ in 0..2000 {
            let password = generate(20, true).unwrap();
            assert_eq!(password.as_str().len(), 20);
            assert!(password.as_str().chars().any(|c| c.is_ascii_digit()));
            assert!(password.as_str().chars().any(|c| c.is_ascii_punctuation()));
            for character in password.as_str().chars() {
                *counts.entry(character).or_insert(0) += 1;
            }
        }
        assert_eq!(counts.len(), LETTERS.len() + SYMBOLS.len());
        // About 526 of each. Digits and symbols are a little ahead, since each password has one.
        assert!(
            counts.values().all(|count| (380..700).contains(count)),
            "{counts:?}"
        );

        let plain = generate(12, false).unwrap();
        assert!(plain.as_str().chars().all(|c| c.is_ascii_alphanumeric()));
        assert_eq!(generate(0, true).unwrap().as_str().len(), 8);
        assert_eq!(generate(1000, true).unwrap().as_str().len(), 64);
    }
}
