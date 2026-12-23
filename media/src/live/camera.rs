//! Reads cameras through the video interface of Linux (V4L2).
//!
//! The kernel describes its messages as C structures. Here they are plain bytes with the places of the fields, which are
//! the same on all processors with 64 bits.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use super::{CameraWish, Device, Feed, Piece, now};
use crate::Look;
use crate::video::{MAX_PIXELS, Matrix, Picture, Plane, Subsampling};

/// Reads and writes numbers inside of a message.
struct Message<const N: usize>([u8; N]);

impl<const N: usize> Message<N> {
    fn new() -> Self {
        Self([0; N])
    }

    fn get(&self, at: usize) -> u32 {
        let mut bytes = [0; 4];
        bytes.copy_from_slice(&self.0[at..at + 4]);
        u32::from_ne_bytes(bytes)
    }

    fn set(&mut self, at: usize, value: u32) -> &mut Self {
        self.0[at..at + 4].copy_from_slice(&value.to_ne_bytes());
        self
    }

    fn text(&self, at: usize, length: usize) -> String {
        let bytes = &self.0[at..at + length];
        let end = bytes.iter().position(|&byte| byte == 0).unwrap_or(length);
        String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
    }
}

const READ: u32 = 2;
const WRITE: u32 = 1;

/// The number of a question, which contains the size of its message.
const fn number(direction: u32, index: u32, size: usize) -> u32 {
    direction << 30 | (size as u32) << 16 | (b'V' as u32) << 8 | index
}

const CAPABILITIES: u32 = 0;
const LIST_FORMATS: u32 = 2;
const SET_FORMAT: u32 = 5;
const REQUEST_BUFFERS: u32 = 8;
const QUERY_BUFFER: u32 = 9;
const QUEUE_BUFFER: u32 = 15;
const TAKE_BUFFER: u32 = 17;
const START: u32 = 18;
const STOP: u32 = 19;
const SET_PARAMETERS: u32 = 22;
const LIST_SIZES: u32 = 74;
const LIST_INTERVALS: u32 = 75;

const CAPTURE: u32 = 1;
const MEMORY_MAPPED: u32 = 1;
const CAN_CAPTURE: u32 = 1;
const CAN_STREAM: u32 = 0x0400_0000;
const DAMAGED: u32 = 0x40;
const DISCRETE: u32 = 1;
const PROGRESSIVE: u32 = 1;
const FULL_RANGE: u32 = 1;

const BUFFERS: u32 = 4;

fn ask<const N: usize>(
    file: &File,
    direction: u32,
    index: u32,
    message: &mut Message<N>,
) -> io::Result<()> {
    let number = number(direction, index, N);
    loop {
        // SAFETY: the number tells the kernel how long the message is, and it reads and writes no more than that.
        // Messages with pointers to more memory are not used.
        let result = unsafe {
            libc::ioctl(
                file.as_raw_fd(),
                number as libc::Ioctl,
                message.0.as_mut_ptr(),
            )
        };
        if result >= 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

/// How the bytes of a picture are arranged. The first is preferred when others are as good.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Format {
    /// Y, and then U and V in turns, with half the rows.
    Nv12,
    /// Three planes.
    I420,
    /// Y, U, Y, V.
    Yuyv,
    /// Small enough for high resolutions over USB 2.
    Jpeg,
}

impl Format {
    fn from_code(code: u32) -> Option<Self> {
        match &code.to_le_bytes() {
            b"NV12" => Some(Self::Nv12),
            b"YU12" => Some(Self::I420),
            b"YUYV" => Some(Self::Yuyv),
            b"MJPG" | b"JPEG" => Some(Self::Jpeg),
            _ => None,
        }
    }
}

/// One way that the camera can work.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Mode {
    code: u32,
    format: Format,
    width: u32,
    height: u32,
    /// Pictures per second.
    rate: f64,
}

pub fn list() -> Vec<Device> {
    let Ok(entries) = std::fs::read_dir("/dev") else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| {
            let name = path.file_name().and_then(|name| name.to_str());
            name.and_then(|name| name.strip_prefix("video"))
                .is_some_and(|number| number.parse::<u16>().is_ok())
        })
        .collect();
    paths.sort_by_key(|path| (path.as_os_str().len(), path.clone()));
    paths
        .into_iter()
        .filter_map(|path| {
            let file = open_file(&path).ok()?;
            let name = describe(&file).ok()??;
            // The infrared cameras of some laptops have no format for people.
            if modes(&file).is_empty() {
                return None;
            }
            Some(Device {
                id: path.to_string_lossy().into_owned(),
                name,
            })
        })
        .collect()
}

fn open_file(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
}

/// The name of the camera. `None` for another device, such as a TV card or the place where a camera puts its notes.
fn describe(file: &File) -> io::Result<Option<String>> {
    let mut message = Message::<104>::new();
    ask(file, READ, CAPABILITIES, &mut message)?;
    const HAS_OWN: u32 = 0x8000_0000;
    let all = message.get(84);
    let own = if all & HAS_OWN != 0 {
        message.get(88)
    } else {
        all
    };
    let is_camera = own & CAN_CAPTURE != 0 && own & CAN_STREAM != 0;
    Ok(is_camera.then(|| message.text(16, 32)))
}

fn modes(file: &File) -> Vec<Mode> {
    let mut modes = Vec::new();
    // No device has nearly as many, but a broken one could go on forever.
    for index in 0..64 {
        let mut message = Message::<64>::new();
        message.set(0, index).set(4, CAPTURE);
        if ask(file, READ | WRITE, LIST_FORMATS, &mut message).is_err() {
            break;
        }
        let code = message.get(44);
        let Some(format) = Format::from_code(code) else {
            continue;
        };
        for (width, height) in sizes(file, code) {
            modes.push(Mode {
                code,
                format,
                width,
                height,
                rate: best_rate(file, code, width, height),
            });
        }
    }
    modes
}

fn sizes(file: &File, code: u32) -> Vec<(u32, u32)> {
    const COMMON: [(u32, u32); 6] = [
        (320, 240),
        (640, 360),
        (640, 480),
        (1280, 720),
        (1920, 1080),
        (3840, 2160),
    ];
    let mut found = Vec::new();
    for index in 0..256 {
        let mut message = Message::<44>::new();
        message.set(0, index).set(4, code);
        if ask(file, READ | WRITE, LIST_SIZES, &mut message).is_err() {
            break;
        }
        if message.get(8) == DISCRETE {
            found.push((message.get(12), message.get(16)));
            continue;
        }
        // Everything between two sizes, in steps. The common ones are enough.
        let widths = message.get(12)..=message.get(16);
        let heights = message.get(24)..=message.get(28);
        found.extend(
            COMMON
                .into_iter()
                .filter(|(width, height)| widths.contains(width) && heights.contains(height)),
        );
        break;
    }
    if found.is_empty() {
        // The device does not say, and corrects this if it has to.
        found.push((640, 480));
    }
    found.retain(|&(width, height)| {
        width > 0 && height > 0 && u64::from(width) * u64::from(height) <= MAX_PIXELS
    });
    found
}

fn best_rate(file: &File, code: u32, width: u32, height: u32) -> f64 {
    let mut best = 0.0f64;
    for index in 0..64 {
        let mut message = Message::<52>::new();
        message.set(0, index).set(4, code);
        message.set(8, width).set(12, height);
        if ask(file, READ | WRITE, LIST_INTERVALS, &mut message).is_err() {
            break;
        }
        // For a range, this is its shortest interval.
        let (seconds, parts) = (message.get(20), message.get(24));
        if seconds > 0 {
            best = best.max(f64::from(parts) / f64::from(seconds));
        }
        if message.get(16) != DISCRETE {
            break;
        }
    }
    if best > 0.0 { best } else { 30.0 }
}

/// The mode that comes closest to what the page wants. The size counts most, then the speed.
fn choose(modes: &[Mode], wish: &CameraWish) -> Option<Mode> {
    let (width, height) = match (wish.width, wish.height) {
        (None, None) => (640.0, 480.0),
        (Some(width), None) => (f64::from(width), f64::from(width) * 0.75),
        (None, Some(height)) => (f64::from(height) / 0.75, f64::from(height)),
        (Some(width), Some(height)) => (f64::from(width), f64::from(height)),
    };
    let rate = wish.rate.unwrap_or(30.0);
    let cost = |mode: &Mode| {
        let far = |has: u32, wants: f64| (f64::from(has) - wants).abs() / wants.max(1.0);
        // A side that the page did not name counts little.
        let weight = |wish: Option<u32>| if wish.is_some() { 1.0 } else { 0.1 };
        let size = match (wish.width, wish.height) {
            (None, None) => far(mode.width, width) + far(mode.height, height),
            _ => {
                far(mode.width, width) * weight(wish.width)
                    + far(mode.height, height) * weight(wish.height)
            }
        };
        let slow = ((rate - mode.rate) / rate.max(1.0)).max(0.0);
        size * 100.0 + slow * 10.0 + mode.format as u32 as f64 * 0.01
    };
    modes
        .iter()
        .min_by(|a, b| cost(a).total_cmp(&cost(b)))
        .copied()
}

/// A part of the kernel's memory where it puts pictures.
struct Buffer {
    data: *mut libc::c_void,
    length: usize,
}

// SAFETY: nothing about the memory belongs to one thread.
unsafe impl Send for Buffer {}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: `mmap` gave exactly this, and nobody has a reference to it any more.
        unsafe { libc::munmap(self.data, self.length) };
    }
}

pub struct Camera {
    // The order matters: the memory goes before the file.
    buffers: Vec<Buffer>,
    file: File,
    format: Format,
    width: usize,
    height: usize,
    stride: usize,
    full_range: bool,
    /// Pictures per second.
    pub rate: f64,
}

impl Camera {
    pub fn open(path: &Path, wish: &CameraWish) -> io::Result<Self> {
        let file = open_file(path)?;
        if describe(&file)?.is_none() {
            return Err(io::Error::new(io::ErrorKind::NotFound, "it is no camera"));
        }
        let wrong = |what: &str| io::Error::new(io::ErrorKind::Unsupported, what.to_owned());
        let mode = choose(&modes(&file), wish)
            .ok_or_else(|| wrong("its pictures have no format that is known here"))?;

        let mut message = Message::<208>::new();
        message.set(0, CAPTURE);
        message.set(8, mode.width).set(12, mode.height);
        message.set(16, mode.code).set(20, PROGRESSIVE);
        ask(&file, READ | WRITE, SET_FORMAT, &mut message)?;
        // The device may have taken something else.
        let (width, height) = (message.get(8) as usize, message.get(12) as usize);
        let format = Format::from_code(message.get(16))
            .ok_or_else(|| wrong("it changed to an unknown format"))?;
        if width < 2 || height < 2 || (width * height) as u64 > MAX_PIXELS {
            return Err(wrong("the size of its pictures is impossible"));
        }
        let stride = message.get(24) as usize;
        let full_range = message.get(48) == FULL_RANGE || format == Format::Jpeg;

        let rate = wish.rate.unwrap_or(30.0).clamp(1.0, mode.rate.max(1.0));
        let mut message = Message::<204>::new();
        message.set(0, CAPTURE);
        message
            .set(12, 1000)
            .set(16, (rate * 1000.0).round() as u32);
        // Many devices have only one speed, and refuse this.
        let rate = match ask(&file, READ | WRITE, SET_PARAMETERS, &mut message) {
            // The time of one picture, as a fraction.
            Ok(_) if message.get(12) > 0 && message.get(16) > 0 => {
                f64::from(message.get(16)) / f64::from(message.get(12))
            }
            _ => mode.rate,
        };

        let mut camera = Self {
            buffers: Vec::new(),
            file,
            format,
            width,
            height,
            stride,
            full_range,
            rate,
        };
        camera.start()?;
        Ok(camera)
    }

    fn start(&mut self) -> io::Result<()> {
        let mut message = Message::<20>::new();
        message
            .set(0, BUFFERS)
            .set(4, CAPTURE)
            .set(8, MEMORY_MAPPED);
        ask(&self.file, READ | WRITE, REQUEST_BUFFERS, &mut message)?;
        let count = message.get(0).min(32);
        for index in 0..count {
            let mut message = Self::buffer(index);
            ask(&self.file, READ | WRITE, QUERY_BUFFER, &mut message)?;
            let (offset, length) = (message.get(64), message.get(72) as usize);
            // SAFETY: the kernel chooses a free place, so nothing that exists is touched.
            let data = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    length,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    self.file.as_raw_fd(),
                    offset.into(),
                )
            };
            if data == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            self.buffers.push(Buffer { data, length });
            ask(
                &self.file,
                READ | WRITE,
                QUEUE_BUFFER,
                &mut Self::buffer(index),
            )?;
        }
        if self.buffers.is_empty() {
            return Err(io::ErrorKind::OutOfMemory.into());
        }
        let mut message = Message::<4>::new();
        message.set(0, CAPTURE);
        ask(&self.file, WRITE, START, &mut message)
    }

    fn buffer(index: u32) -> Message<88> {
        let mut message = Message::new();
        message.set(0, index).set(4, CAPTURE);
        message.set(60, MEMORY_MAPPED);
        message
    }

    /// Hands over pictures until nobody wants them any more or the camera is gone.
    pub fn run(mut self, feed: &Feed) {
        while feed.is_wanted() {
            match self.next() {
                Ok(Some(picture)) => {
                    if !feed.send(Piece::Picture(Arc::new(picture))) {
                        break;
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    log::warn!("the camera stopped: {error}");
                    break;
                }
            }
        }
        feed.end();
    }

    /// `None` when there was no picture for a while, or a damaged one.
    fn next(&mut self) -> io::Result<Option<Picture>> {
        const WAIT_MILLIS: i32 = 200;
        let mut waiting = libc::pollfd {
            fd: self.file.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: there is one entry, as it says.
        let ready = unsafe { libc::poll(&raw mut waiting, 1, WAIT_MILLIS) };
        if ready < 0 {
            let error = io::Error::last_os_error();
            return if error.kind() == io::ErrorKind::Interrupted {
                Ok(None)
            } else {
                Err(error)
            };
        }
        if ready == 0 {
            return Ok(None);
        }
        let mut message = Self::buffer(0);
        match ask(&self.file, READ | WRITE, TAKE_BUFFER, &mut message) {
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(None),
            result => result?,
        }
        let (index, used) = (message.get(0), message.get(8) as usize);
        let is_damaged = message.get(12) & DAMAGED != 0;
        let buffer = self
            .buffers
            .get(index as usize)
            .ok_or_else(|| io::Error::other("it named a place for pictures that does not exist"))?;
        let picture = if is_damaged {
            None
        } else {
            // SAFETY: the memory is there as long as the buffer, and until the buffer is queued again below, the kernel
            // leaves it alone.
            let data =
                unsafe { std::slice::from_raw_parts(buffer.data.cast::<u8>(), buffer.length) };
            // Some drivers do not say how much they used.
            let used = if used == 0 {
                data.len()
            } else {
                used.min(data.len())
            };
            self.picture(&data[..used])
        };
        ask(
            &self.file,
            READ | WRITE,
            QUEUE_BUFFER,
            &mut Self::buffer(index),
        )?;
        Ok(picture)
    }

    fn picture(&self, data: &[u8]) -> Option<Picture> {
        let size = (self.width, self.height);
        let (size, planes) = match self.format {
            Format::Jpeg => from_jpeg(data)?,
            Format::Yuyv => (size, from_yuyv(data, size, self.stride)?),
            Format::Nv12 => (size, from_nv12(data, size, self.stride)?),
            Format::I420 => (size, from_i420(data, size, self.stride)?),
        };
        Some(Picture {
            pts: now(),
            width: size.0 as u32,
            height: size.1 as u32,
            planes,
            subsampling: Subsampling::Yuv420,
            // What nearly all cameras use, and JPEG has no other.
            matrix: Matrix::Bt601,
            full_range: self.full_range,
            look: Look::default(),
        })
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        let mut message = Message::<4>::new();
        message.set(0, CAPTURE);
        // Closing the file would do it too, but the light should not wait for that.
        let _ = ask(&self.file, WRITE, STOP, &mut message);
    }
}

type Planes = [Plane; 3];

fn plane(data: Vec<u8>, stride: usize) -> Plane {
    Plane { data, stride }
}

fn mean(a: u8, b: u8) -> u8 {
    (u16::from(a) + u16::from(b)).div_ceil(2) as u8
}

fn from_yuyv(data: &[u8], (width, height): (usize, usize), stride: usize) -> Option<Planes> {
    let across = width / 2;
    let row_bytes = 4 * across;
    let stride = stride.max(row_bytes);
    if data.len() < stride * (height - 1) + row_bytes {
        return None;
    }
    let row = |y: usize| &data[stride * y..][..row_bytes];
    let mut luma = Vec::with_capacity(width * height);
    let (mut u, mut v) = (Vec::new(), Vec::new());
    for y in 0..height {
        luma.extend(row(y).iter().step_by(2));
        // An odd width does not exist in this format, but the size could still say so.
        luma.resize((y + 1) * width, 0);
        if y % 2 == 0 {
            let below = row((y + 1).min(height - 1)).as_chunks::<4>().0;
            let pairs = row(y).as_chunks::<4>().0.iter().zip(below);
            u.extend(pairs.clone().map(|(a, b)| mean(a[1], b[1])));
            v.extend(pairs.map(|(a, b)| mean(a[3], b[3])));
            let rows = y / 2 + 1;
            u.resize(rows * width.div_ceil(2), 128);
            v.resize(rows * width.div_ceil(2), 128);
        }
    }
    let half = width.div_ceil(2);
    Some([plane(luma, width), plane(u, half), plane(v, half)])
}

fn copy_rows(data: &[u8], stride: usize, width: usize, height: usize) -> Option<Vec<u8>> {
    if data.len() < stride * (height - 1) + width {
        return None;
    }
    let rows = data.chunks(stride).take(height);
    Some(rows.flat_map(|row| &row[..width]).copied().collect())
}

fn from_nv12(data: &[u8], (width, height): (usize, usize), stride: usize) -> Option<Planes> {
    let stride = stride.max(width.next_multiple_of(2));
    let (across, down) = (width.div_ceil(2), height.div_ceil(2));
    let luma = copy_rows(data, stride, width, height)?;
    let pairs = copy_rows(data.get(stride * height..)?, stride, 2 * across, down)?;
    let pairs = pairs.as_chunks::<2>().0;
    Some([
        plane(luma, width),
        plane(pairs.iter().map(|pair| pair[0]).collect(), across),
        plane(pairs.iter().map(|pair| pair[1]).collect(), across),
    ])
}

fn from_i420(data: &[u8], (width, height): (usize, usize), stride: usize) -> Option<Planes> {
    let stride = stride.max(width);
    let (across, down) = (width.div_ceil(2), height.div_ceil(2));
    let half = stride.div_ceil(2);
    let luma = copy_rows(data, stride, width, height)?;
    let rest = data.get(stride * height..)?;
    let u = copy_rows(rest, half, across, down)?;
    let v = copy_rows(rest.get(half * down..)?, half, across, down)?;
    Some([plane(luma, width), plane(u, across), plane(v, across)])
}

/// JPEG pictures bring their own size, which must not be trusted.
fn from_jpeg(data: &[u8]) -> Option<((usize, usize), Planes)> {
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::YCbCr)
        .set_max_width(8192)
        .set_max_height(8192);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    let pixels = decoder
        .decode()
        .inspect_err(|error| log::debug!("a damaged picture from the camera: {error:?}"))
        .ok()?;
    let (width, height) = decoder.dimensions()?;
    if width < 2 || height < 2 || pixels.len() < 3 * width * height {
        return None;
    }
    let pixels = pixels.as_chunks::<3>().0;
    let (across, down) = (width.div_ceil(2), height.div_ceil(2));
    // Nearly all cameras send half the colour across. Where the colour is whole, this leaves out every other column.
    let colour = |index: usize| -> Vec<u8> {
        let rows = (0..down).flat_map(|y| {
            let above = &pixels[2 * y * width..][..width];
            let below = &pixels[(2 * y + 1).min(height - 1) * width..][..width];
            (0..across).map(move |x| mean(above[2 * x][index], below[2 * x][index]))
        });
        rows.collect()
    };
    let luma = pixels[..width * height].iter().map(|pixel| pixel[0]);
    let planes = [
        plane(luma.collect(), width),
        plane(colour(1), across),
        plane(colour(2), across),
    ];
    Some(((width, height), planes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mode(format: Format, width: u32, height: u32, rate: f64) -> Mode {
        Mode {
            code: 0,
            format,
            width,
            height,
            rate,
        }
    }

    fn chosen(wish: CameraWish) -> (Format, u32, u32) {
        // A usual webcam: large pictures come fast only as JPEG.
        let modes = [
            mode(Format::Yuyv, 640, 480, 30.0),
            mode(Format::Yuyv, 1280, 720, 10.0),
            mode(Format::Jpeg, 640, 480, 30.0),
            mode(Format::Jpeg, 1280, 720, 30.0),
            mode(Format::Jpeg, 1920, 1080, 30.0),
        ];
        let mode = choose(&modes, &wish).unwrap();
        (mode.format, mode.width, mode.height)
    }

    #[test]
    fn takes_the_mode_that_fits_best() {
        assert_eq!(chosen(CameraWish::default()), (Format::Yuyv, 640, 480));
        let wish = |width, height, rate| CameraWish {
            width,
            height,
            rate,
            id: None,
        };
        assert_eq!(
            chosen(wish(Some(1280), Some(720), None)),
            (Format::Jpeg, 1280, 720)
        );
        assert_eq!(
            chosen(wish(Some(1280), Some(720), Some(10.0))),
            (Format::Yuyv, 1280, 720)
        );
        assert_eq!(
            chosen(wish(None, Some(1080), None)),
            (Format::Jpeg, 1920, 1080)
        );
        assert_eq!(
            chosen(wish(Some(9999), Some(9999), None)),
            (Format::Jpeg, 1920, 1080)
        );
        assert_eq!(choose(&[], &CameraWish::default()), None);
    }

    /// Two rows of four pixels, with two unused bytes after each row.
    #[test]
    fn all_formats_give_the_same_picture() {
        let size = (4, 2);
        let luma = [1, 2, 3, 4, 5, 6, 7, 8];
        let yuyv = [
            1, 50, 2, 60, 3, 70, 4, 80, 0, 0, 5, 50, 6, 60, 7, 70, 8, 80, 0, 0,
        ];
        let nv12 = [1, 2, 3, 4, 0, 0, 5, 6, 7, 8, 0, 0, 50, 60, 70, 80, 0, 0];
        let i420 = [1, 2, 3, 4, 0, 0, 5, 6, 7, 8, 0, 0, 50, 70, 0, 60, 80, 0];
        for planes in [
            from_yuyv(&yuyv, size, 10).unwrap(),
            from_nv12(&nv12, size, 6).unwrap(),
            from_i420(&i420, size, 6).unwrap(),
        ] {
            assert_eq!(planes[0].data, luma);
            assert_eq!(planes[1].data, [50, 70]);
            assert_eq!(planes[2].data, [60, 80]);
        }
    }

    #[test]
    fn a_picture_that_is_too_short_is_left_out() {
        let size = (64, 48);
        for length in [0, 1, 63, 64 * 48, 64 * 48 + 100] {
            let data = vec![0; length];
            assert!(from_yuyv(&data, size, 128).is_none());
            assert!(from_nv12(&data, size, 64).is_none());
            assert!(from_i420(&data, size, 64).is_none());
            assert!(from_jpeg(&data).is_none());
        }
        assert!(from_jpeg(&[0xff, 0xd8, 0xff, 0xc0, 0, 17, 8, 0xff, 0xff, 0xff, 0xff]).is_none());
    }

    #[test]
    fn odd_sizes_work() {
        let size = (5, 3);
        assert_eq!(from_nv12(&[9; 200], size, 8).unwrap()[1].data.len(), 6);
        assert_eq!(from_i420(&[9; 200], size, 8).unwrap()[2].data.len(), 6);
        assert_eq!(from_yuyv(&[9; 200], size, 12).unwrap()[0].data.len(), 15);
    }
}
