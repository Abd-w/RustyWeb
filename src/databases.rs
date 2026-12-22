//! Clears the databases that pages keep in IndexedDB. Servo offers a way to clear everything else
//! that websites store, but none for these.

use std::fs;
use std::io;
use std::path::Path;
use std::time::Duration;

use rusqlite::Connection;

const FILE: &str = "indexeddb.sqlite";
/// How long to wait for a page that writes at this moment.
const PATIENCE: Duration = Duration::from_millis(500);

/// Empties all databases below `folder`, which is where Servo keeps them. The files stay, since the
/// pages that are open go on to use them. Returns whether everything is gone.
pub fn clear(folder: &Path) -> bool {
    let entries = match fs::read_dir(folder) {
        Ok(entries) => entries,
        Err(error) => return error.kind() == io::ErrorKind::NotFound,
    };
    let mut is_clear = true;
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            is_clear &= clear(&path);
        } else if entry.file_name() == FILE
            && let Err(error) = empty(&path)
        {
            eprintln!("could not clear {}: {error}", path.display());
            is_clear = false;
        }
    }
    is_clear
}

fn empty(file: &Path) -> rusqlite::Result<()> {
    let database = Connection::open(file)?;
    database.busy_timeout(PATIENCE)?;
    // Also overwrites the old contents, and those that wait in the log next to the file.
    database.execute_batch(
        "PRAGMA secure_delete = ON;
         BEGIN IMMEDIATE;
         DELETE FROM index_data;
         DELETE FROM unique_index_data;
         DELETE FROM object_data;
         COMMIT;",
    )?;
    database.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_databases_lose_their_contents() {
        let folder =
            std::env::temp_dir().join(format!("rustyweb-databases-{}", std::process::id()));
        let inner = folder.join("bottles/4/some-id");
        assert!(clear(&folder));
        fs::create_dir_all(&inner).unwrap();
        let open = Connection::open(inner.join(FILE)).unwrap();
        open.execute_batch(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE index_data (value);
             CREATE TABLE unique_index_data (value);
             CREATE TABLE object_data (value);
             INSERT INTO object_data VALUES ('secret');",
        )
        .unwrap();
        assert!(clear(&folder));
        let left: i64 = open
            .query_row("SELECT count(*) FROM object_data", [], |row| row.get(0))
            .unwrap();
        assert_eq!(left, 0);

        // Not a database of the kind that Servo makes.
        fs::write(inner.join(FILE), "something else").unwrap();
        assert!(!clear(&folder));
        fs::remove_dir_all(&folder).unwrap();
    }
}
