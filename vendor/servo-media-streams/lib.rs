/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

pub mod capture;
pub mod device_monitor;
pub mod live;
pub mod registry;

use std::any::Any;
use std::sync::{Arc, Mutex};

use malloc_size_of::MallocSizeOf;
use malloc_size_of_derive::MallocSizeOf;
pub use registry::*;

pub trait MediaStream: Any + Send {
    fn as_any(&self) -> &dyn Any;
    fn as_mut_any(&mut self) -> &mut dyn Any;
    fn set_id(&mut self, id: registry::MediaStreamId);
    fn ty(&self) -> MediaStreamType;

    // The rest is RustyWeb's addition. It is what scripts can ask of a `MediaStreamTrack`.

    /// The name of the device, for people.
    fn label(&self) -> String {
        String::new()
    }
    /// What the system knows the device by. Two can have the same name.
    fn device_id(&self) -> String {
        String::new()
    }
    fn is_enabled(&self) -> bool {
        true
    }
    /// A disabled stream goes on as black or silent.
    fn set_enabled(&mut self, _enabled: bool) {}
    /// Ends this stream for good. The device stops when all streams of it are stopped or gone.
    fn stop(&mut self) {}
    fn has_ended(&self) -> bool {
        false
    }
    /// Calls this once, from any thread, when the stream ends without `stop`.
    fn on_ended(&self, _callback: Box<dyn FnOnce() + Send>) {}
    /// Another stream of the same source, which can be disabled and stopped for itself.
    fn split(&self) -> Option<Arc<Mutex<dyn MediaStream>>> {
        None
    }
    /// What is known about the pictures or the sound.
    fn settings(&self) -> StreamSettings {
        StreamSettings::default()
    }
}

/// RustyWeb's addition.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StreamSettings {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub frame_rate: Option<f64>,
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
    pub echo_cancellation: Option<bool>,
    pub noise_suppression: Option<bool>,
    pub auto_gain_control: Option<bool>,
}

/// A MediaSocket is a way for a backend to represent a
/// yet-to-be-connected source side of a MediaStream
pub trait MediaSocket: Any + Send + MallocSizeOf {
    fn as_any(&self) -> &dyn Any;
}

/// This isn't part of the webrtc spec; it's a leaky abstaction while media streams
/// are under development and example consumers need to be able to inspect them.
pub trait MediaOutput: Send {
    fn add_stream(&mut self, stream: &registry::MediaStreamId);
}

#[derive(Clone, Copy, Debug, MallocSizeOf, PartialEq)]
pub enum MediaStreamType {
    Video,
    Audio,
}
