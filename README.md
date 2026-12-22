# RustyWeb

A desktop web browser written in Rust, built on the [Servo](https://servo.org) engine. It aims to be fast, light on
memory and comfortable for daily use. Linux comes first, and Windows follows.

## What it does

- Tabs that can be reordered and reopened, and that sleep after 30 minutes in the background
- Address bar with search and suggestions
- Bookmarks with a bookmarks bar, and a searchable history
- Screenshots of the visible or the whole page, saved or copied
- Downloads and file uploads
- Restores tabs and logins after a restart
- Plays video and sound, with its own player and only Rust decoders

Browser extensions, passkeys and video calls do not work.

## Video and sound

| | |
|---|---|
| Files | MP4, MOV, WebM, Matroska, Ogg, MP3, AAC, FLAC, WAV |
| Video | H.264, VP8, VP9, and AV1 up to about 720p |
| Sound | AAC, HE-AAC, Opus, Vorbis, MP3, FLAC, PCM |
| Streaming sites | Media Source Extensions with MP4 and WebM |

Not there yet: H.265, protected (DRM) video, camera and microphone, HDR colours (they look washed out), and turning
videos that a phone recorded upright. Decoding uses the processor only, so 4K is too slow. Sound needs PulseAudio, or
PipeWire with its PulseAudio service, which every common desktop has.

## Keyboard shortcuts

| Keys | Action |
|---|---|
| Ctrl+T, Ctrl+W, Ctrl+Shift+T | New tab, close tab, reopen closed tab |
| Ctrl+Tab, Ctrl+1 to Ctrl+9 | Next tab, go to a tab |
| Ctrl+L | Go to the address bar |
| Alt+Left, Alt+Right, F5 | Back, forward, reload |
| Ctrl+D, Ctrl+Shift+B | Bookmark this page, show or hide the bookmarks bar |
| Ctrl+H, Ctrl+J | History, downloads |
| Ctrl+Shift+S | Save a screenshot |
| Ctrl+Plus, Ctrl+Minus, Ctrl+0 | Zoom |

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
without a window. `PAGES="files.html?only=seek"` picks one of them. `tests/login_form.rs` does the same with login pages.

## Build on Windows

Not tested yet. `.\build.ps1` lists the tools it needs, then builds `dist\RustyWeb\rustyweb.exe`. The "Windows build"
workflow does the same on GitHub.

## Where things are

| | |
|---|---|
| `src/browser.rs` | The window: connects tabs, toolbar, panels and Servo |
| `src/store.rs` | Bookmarks, history and open tabs, in one SQLite file |
| `src/downloads.rs`, `src/fetch.rs` | Downloads |
| `src/instance.rs` | Passes an address to the browser that is already running |
| `src/media/` | Connects Servo to the media player |
| `media/` | The media player: files, decoders, sound output, streaming. It does not need Servo, so it builds in a minute |
| `vendor/` | Three Servo crates with our changes, which add Media Source Extensions |

The profile is in `~/.local/share/rustyweb` on Linux and `%LOCALAPPDATA%\RustyWeb` on Windows. Set `RUSTYWEB_PROFILE`
to use another folder, for example for a test.
