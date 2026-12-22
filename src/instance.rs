//! Keeps two browsers from using one profile. They would overwrite each other's cookies and tabs.
//!
//! The first browser holds a lock on a file in the profile for as long as it runs. A second one
//! hands over the address that it should open, and exits.
//!
//! The way between them is a local TCP port, since that works the same on all systems without
//! more libraries. Nobody can reach it from another computer, but every program and every user on
//! this one can, and pages can send requests to it. So a message counts only if it starts with a
//! random key from a file in the profile, which only the user can read. And all that a message can
//! do is what the command line can: open an address in a new tab.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use servo::EventLoopWaker;

const LOCK_FILE: &str = "lock";
/// Has the port and the key of the browser that holds the lock.
const CONTACT_FILE: &str = "instance";

/// How long to try to reach the other browser. It may be starting, closing or busy.
const PATIENCE: Duration = Duration::from_secs(10);
/// How long the listener waits for a message, so that a silent program cannot block it.
const MESSAGE_TIME: Duration = Duration::from_secs(3);
const LONGEST_MESSAGE: u64 = 64 * 1024;
const DONE: &str = "done\n";

pub enum Start {
    /// This is the only browser on the profile, as long as it keeps the lock.
    Alone(Option<File>),
    /// The other browser has opened the address.
    HandedOver,
    /// The other browser does not answer.
    Stuck,
}

/// Finds out if this browser may use the profile, and gives `address` to the one that does.
pub fn start(profile: &Path, address: &str) -> Start {
    let deadline = Instant::now() + PATIENCE;
    let lock = create_private(profile).and_then(|()| {
        OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(profile.join(LOCK_FILE))
    });
    let lock = match lock {
        Ok(file) => file,
        Err(error) => {
            // The browser says later that it cannot save anything.
            eprintln!("cannot use the profile folder: {error}");
            return Start::Alone(None);
        }
    };
    loop {
        match lock.try_lock() {
            Ok(()) => return Start::Alone(Some(lock)),
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(error)) => {
                // Some network drives have no locks. That is no reason not to start.
                eprintln!("cannot lock the profile: {error}");
                return Start::Alone(None);
            }
        }
        match hand_over(profile, address, deadline) {
            Ok(()) => return Start::HandedOver,
            Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(100)),
            Err(error) => {
                eprintln!("the other browser does not answer: {error}");
                return Start::Stuck;
            }
        }
    }
}

fn hand_over(profile: &Path, address: &str, deadline: Instant) -> io::Result<()> {
    let contact = fs::read_to_string(profile.join(CONTACT_FILE))?;
    let mut lines = contact.lines();
    let port = lines.next().and_then(|port| port.parse().ok());
    let (Some(port), Some(key)) = (port, lines.next()) else {
        return Err(io::ErrorKind::InvalidData.into());
    };
    let to = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    // Zero is not allowed as a timeout.
    let left = || (deadline - Instant::now()).max(Duration::from_millis(1));
    let mut stream = TcpStream::connect_timeout(&to, left())?;
    // One long wait instead of several tries, which a busy browser would all answer in the end.
    stream.set_read_timeout(Some(left()))?;
    let address = address.replace(['\r', '\n'], " ");
    stream.write_all(format!("{key}\n{address}\n").as_bytes())?;
    let mut answer = String::new();
    stream.take(DONE.len() as u64).read_to_string(&mut answer)?;
    if answer == DONE {
        Ok(())
    } else {
        Err(io::ErrorKind::ConnectionRefused.into())
    }
}

/// An address from another browser. It is empty if the user only started the program again.
pub struct Request {
    address: String,
    taken: Sender<()>,
}

impl Request {
    /// Returns the address, and tells the other browser that it can exit. Returns `None` if that one
    /// no longer waits. It has tried again then, or given up.
    pub fn take(self) -> Option<String> {
        self.taken.send(()).ok().map(|()| self.address)
    }
}

/// Lets later browsers on this profile hand over their addresses.
pub fn listen(profile: &Path, waker: Box<dyn EventLoopWaker>) -> io::Result<Receiver<Request>> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let key = new_key()?;
    let contact = format!("{}\n{key}\n", listener.local_addr()?.port());
    write_private(&profile.join(CONTACT_FILE), &contact)?;

    let (sender, requests) = channel();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            // One at a time is enough, since none of them can take long.
            let _ = receive(&stream, &key, |request| {
                let _ = sender.send(request);
                waker.wake();
            });
        }
    });
    Ok(requests)
}

fn receive(mut stream: &TcpStream, key: &str, open: impl FnOnce(Request)) -> io::Result<()> {
    stream.set_read_timeout(Some(MESSAGE_TIME))?;
    let mut lines = BufReader::new(stream.take(LONGEST_MESSAGE)).lines();
    if lines.next().transpose()?.as_deref() != Some(key) {
        return Ok(());
    }
    let Some(address) = lines.next().transpose()? else {
        return Ok(());
    };
    // This one may have been busy for so long that the other browser has given up.
    stream.set_nonblocking(true)?;
    let still_waits = matches!(
        stream.read(&mut [0]),
        Err(error) if error.kind() == io::ErrorKind::WouldBlock
    );
    stream.set_nonblocking(false)?;
    if !still_waits {
        return Ok(());
    }

    let (taken, wait) = channel();
    open(Request { address, taken });
    if wait.recv_timeout(PATIENCE).is_ok() {
        stream.write_all(DONE.as_bytes())?;
    }
    Ok(())
}

fn new_key() -> io::Result<String> {
    let mut bytes = [0; 32];
    getrandom::fill(&mut bytes).map_err(io::Error::other)?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

/// Servo's file with the cookies is readable for everyone, so the folder must not be.
fn create_private(folder: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(folder)?;
    // The first version made it readable for everyone.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(folder)?.permissions().mode();
        if mode & 0o077 != 0 {
            let result = fs::set_permissions(folder, fs::Permissions::from_mode(mode & 0o700));
            if let Err(error) = result {
                eprintln!("other users may be able to read the profile: {error}");
            }
        }
    }
    Ok(())
}

/// On Windows, the profile is in a folder that only the user can read.
fn write_private(path: &Path, text: &str) -> io::Result<()> {
    // Not over an old file, which could have other permissions.
    let _ = fs::remove_file(path);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)?.write_all(text.as_bytes())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[derive(Clone)]
    struct NoWaker;

    impl EventLoopWaker for NoWaker {
        fn clone_box(&self) -> Box<dyn EventLoopWaker> {
            Box::new(self.clone())
        }

        fn wake(&self) {}
    }

    fn profile(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("instance-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn a_second_browser_hands_over_its_address() {
        let profile = profile("second");
        let Start::Alone(Some(lock)) = start(&profile, "") else {
            panic!("the profile is free");
        };
        let requests = listen(&profile, Box::new(NoWaker)).unwrap();
        let answer = std::thread::spawn(move || {
            // One that nobody takes makes the second browser try again.
            drop(requests.recv().unwrap());
            requests.recv().unwrap().take().unwrap()
        });
        let second = start(&profile, "https://a.com/\nx");
        assert!(matches!(second, Start::HandedOver));
        assert_eq!(answer.join().unwrap(), "https://a.com/ x");

        // Once the first one is gone, the next one is on its own.
        drop(lock);
        assert!(matches!(start(&profile, ""), Start::Alone(Some(_))));
        fs::remove_dir_all(&profile).unwrap();
    }

    #[test]
    fn nothing_opens_for_a_browser_that_gave_up() {
        let (taken, wait) = channel();
        let address = "https://a.com/".to_owned();
        drop(wait);
        assert_eq!(Request { address, taken }.take(), None);

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let mut other = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        other.write_all(b"key\nhttps://a.com/\n").unwrap();
        drop(other);
        let (stream, _) = listener.accept().unwrap();
        receive(&stream, "key", |_| panic!("the other browser is gone")).unwrap();
    }

    #[test]
    fn a_wrong_key_gets_nothing() {
        let profile = profile("key");
        let requests = listen(&profile, Box::new(NoWaker)).unwrap();
        let path = profile.join(CONTACT_FILE);
        let contact = fs::read_to_string(&path).unwrap();
        let port = contact.lines().next().unwrap();
        fs::write(&path, format!("{port}\n{}\n", "0".repeat(64))).unwrap();
        assert!(hand_over(&profile, "https://a.com/", Instant::now() + PATIENCE).is_err());
        assert!(requests.try_recv().is_err());
        fs::remove_dir_all(&profile).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn only_the_user_can_read_the_profile() {
        use std::os::unix::fs::PermissionsExt;

        let profile = profile("private");
        fs::remove_dir(&profile).unwrap();
        create_private(&profile).unwrap();
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&profile), 0o700);
        fs::set_permissions(&profile, fs::Permissions::from_mode(0o755)).unwrap();
        create_private(&profile).unwrap();
        assert_eq!(mode(&profile), 0o700);
        let _requests = listen(&profile, Box::new(NoWaker)).unwrap();
        assert_eq!(mode(&profile.join(CONTACT_FILE)), 0o600);
        fs::remove_dir_all(&profile).unwrap();
    }
}
