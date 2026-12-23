# RustyWeb

A desktop web browser written in Rust, built on the [Servo](https://servo.org) engine. It aims to be fast, light on
memory and comfortable for daily use. Linux comes first, and Windows follows.

## What it does

- Tabs that can be reordered and reopened, and that sleep after 30 minutes in the background
- Address bar with search and suggestions
- Bookmarks with a bookmarks bar, and a searchable history. Import and export work with Chrome, Edge and
  Firefox.
- Password vault that is encrypted with a master password
- Find in page
- Screenshots of the visible or the whole page, saved or copied
- Downloads and file uploads
- Full screen, zoom, and a light and a dark theme
- Restores tabs and logins after a restart, also after a crash
- Asks before a page that has unsaved changes closes, and before a page shows notifications
- Asks for a name and a password when a website wants the browser to do that
- Plays video and sound, with its own player and only Rust decoders

## Passwords

Open the vault with Ctrl+Shift+L and choose a master password. Nobody can recover it if you forget it. After that:

- RustyWeb offers to save a login when you sign in to a website.
- A key appears in the toolbar when there is a login for the page, or when the vault is locked and you click a password
  field. Click the key to fill in the login. Nothing is filled in without that click.
- The vault locks itself after 10 minutes without use. A copied password leaves the clipboard after 30 seconds.
- After some wrong master passwords you have to wait before the next one. This only slows down somebody at your keyboard.
  Somebody who can copy your files can guess elsewhere, so a long master password is what protects you.
- It can make up strong passwords, and read and write the CSV files of other browsers and password managers. Such a file
  is not encrypted, so delete it afterwards.

The logins are in `vault.db` in the profile, encrypted with XChaCha20-Poly1305 and a key that Argon2id protects. They
stay on this computer.

## Settings

Ctrl+comma opens them: the search engine, what to open at the start and in new tabs, when tabs go to sleep, the theme,
and import and export of bookmarks.

## What does not work yet

- Browser extensions, passkeys, printing
- Websites that need the newest features of Chrome. Some things look different, such as text in columns, and some
  animations do not play.
- Bookmarks have no folders. Imported ones go into one list.
- Find in page does not look into frames and form fields.
- A page that hangs does not stop other websites, but it keeps one processor core busy until you close its tab or leave
  it. RustyWeb does not ask whether to stop it.
- Masks that a page draws itself with `<mask>` are ignored.
- Links for other programs, such as email addresses, only show where they lead.

## Video and sound

Videos and sound play inside pages, and also when you open the address of a file.

| | |
|---|---|
| Files | MP4, MOV, WebM, Matroska, Ogg, MP3, AAC, FLAC, WAV |
| Video | H.264, VP8, VP9, AV1 |
| Sound | AAC, HE-AAC, Opus, Vorbis, MP3, FLAC, PCM |
| Streaming sites | Media Source Extensions with MP4 and WebM |

Websites can use the camera and the microphone after you allowed it, and the toolbar shows a red sign meanwhile. In
calls, RustyWeb removes the echo of your speakers and background noise from the microphone, and evens out its loudness.

Calls (WebRTC) work with pictures, sound and messages. They were tested with Chromium on one computer, also with a
connection that loses packets, but not yet over the internet. This side always sends VP8 and plays VP8, VP9, H.264 and
AV1. When a network allows no direct way, calls go through the relays (TURN) that the website offers, with packets, a
stream or TLS.

Not there yet: H.265 and protected (DRM) video. HDR video is shown in the colours of a normal
screen. Decoding uses the processor only: 4K needs four fast cores and a graphics card, and in H.264 it is too slow. Sound
needs PulseAudio, or PipeWire with its PulseAudio service, which every common desktop has.

## Keyboard shortcuts

| Keys | Action |
|---|---|
| Ctrl+T, Ctrl+W, Ctrl+Shift+T | New tab, close tab, reopen closed tab |
| Ctrl+Tab, Ctrl+Shift+Tab | Next tab, previous tab |
| Ctrl+1 to Ctrl+8, Ctrl+9 | Go to a tab, go to the last one |
| Ctrl+L | Go to the address bar |
| Alt+Left, Alt+Right, F5 | Back, forward, reload |
| Alt+Home | Home page |
| Ctrl+F | Find in page |
| F3 or Ctrl+G, Shift+F3 or Ctrl+Shift+G | Next match, previous match |
| Ctrl+D, Ctrl+Shift+B | Bookmark this page, show or hide the bookmarks bar |
| Ctrl+H, Ctrl+J | History, downloads |
| Ctrl+Shift+L | Passwords |
| Ctrl+comma | Settings |
| Ctrl+Shift+Del | Clear browsing data |
| Ctrl+Shift+S | Save a screenshot |
| Ctrl+Plus, Ctrl+Minus, Ctrl+0 | Zoom in, zoom out, normal size |
| F11 | Full screen |
| Esc | Close a panel, or leave the full screen of a page |

## Build on Linux

Install [Rust](https://rustup.rs) and, on Ubuntu or Debian:

```sh
sudo apt install build-essential clang lld cmake gperf pkg-config \
  libfontconfig-dev libdbus-1-dev libudev-dev libx11-dev libxkbcommon-dev libxkbcommon-x11-0
```

Then run `cargo run --release`, or `./package-linux.sh` to make a package that others can install. The first build
compiles all of Servo, which takes 10 to 30 minutes and needs about 8 GB of free disk space.

## Test

`cargo test --release --workspace` runs everything. `tests/media.rs` opens the pages in `media/tests/pages` in Servo,
without a window. `PAGES="files.html?only=seek"` picks one of them. `tests/login_form.rs`, `tests/masks.rs` and
`tests/slow_pages.rs` do the same with login pages, CSS masks and slow pages.

## Build on Windows

Not tested yet. `.\build.ps1` lists the tools it needs, then builds `dist\RustyWeb\rustyweb.exe`. The "Windows build"
workflow does the same on GitHub.

## Where things are

| | |
|---|---|
| `src/browser.rs` | The window: connects tabs, toolbar, panels and Servo |
| `src/browser/` | Parts of the window: find in page, settings, passwords, sign-in and permissions, leaving a page |
| `src/tabs.rs`, `src/toolbar.rs`, `src/panels.rs`, `src/popup.rs` | The tabs, and what is drawn around and over the page |
| `src/command.rs` | The commands and their keyboard shortcuts |
| `src/events.rs` | What pages report to the browser |
| `src/store.rs` | Bookmarks, history and open tabs, in one SQLite file |
| `src/bookmarks_file.rs` | Import and export of bookmarks |
| `src/settings.rs` | The settings, their file and their panel |
| `src/vault.rs`, `src/vault_csv.rs`, `src/vault_panel.rs` | The password vault, its import and export, and its panel |
| `src/autofill.rs`, `src/login_form.js` | Finds login forms and fills them in |
| `src/clipboard.rs`, `src/databases.rs`, `src/cookies.rs` | Guards the clipboard, clears databases of websites, keeps cookies after a crash |
| `src/downloads.rs`, `src/fetch.rs` | Downloads |
| `src/instance.rs` | Passes an address to the browser that is already running |
| `src/media/` | Connects Servo to the media player |
| `media/` | The media player: files, decoders, sound output, streaming, camera, microphone and calls. It does not need Servo, so it builds in a minute |
| `vendor/` | Crates with our changes. Six are from Servo: they add Media Source Extensions, camera, microphone and calls, and CSS masks, show slow pages sooner, end pages that hang, and keep logins from sandboxed pages. The others are a VP9 decoder that uses several processor cores for 4K, the encryption of calls without a part in C, and Wasmtime, which runs WebAssembly in our engine, also without its C code |

The profile is in `~/.local/share/rustyweb` on Linux and `%LOCALAPPDATA%\RustyWeb` on Windows. Set `RUSTYWEB_PROFILE`
to use another folder, for example for a test.
