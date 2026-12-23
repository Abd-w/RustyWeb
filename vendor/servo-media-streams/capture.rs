/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use crate::StreamSettings;

#[derive(Clone, Debug, PartialEq)]
pub struct ConstrainRange<T> {
    pub min: Option<T>,
    pub max: Option<T>,
    pub ideal: Option<T>,
}

pub enum ConstrainBool {
    Ideal(bool),
    Exact(bool),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MediaTrackConstraintSet {
    /// The only device that will do. RustyWeb's addition.
    pub device_id: Option<String>,
    pub width: Option<Constrain<u32>>,
    pub height: Option<Constrain<u32>>,
    pub aspect: Option<Constrain<f64>>,
    pub frame_rate: Option<Constrain<f64>>,
    pub sample_rate: Option<Constrain<u32>>,
    pub echo_cancellation: Option<Constrain<bool>>,
    pub noise_suppression: Option<Constrain<bool>>,
    pub auto_gain_control: Option<Constrain<bool>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Constrain<T> {
    Value(T),
    Range(ConstrainRange<T>),
}

// The rest is RustyWeb's addition.

impl<T: Copy + PartialOrd> Constrain<T> {
    /// What comes closest to the wish of the page, before the device is asked.
    pub fn target(&self) -> Option<T> {
        match *self {
            Self::Value(value) => Some(value),
            Self::Range(ConstrainRange { min, max, ideal }) => match ideal {
                Some(ideal) if min.is_some_and(|min| ideal < min) => min,
                Some(ideal) if max.is_some_and(|max| ideal > max) => max,
                Some(ideal) => Some(ideal),
                None => min.or(max),
            },
        }
    }

    /// Whether this is within the limits. A single value is only a wish.
    pub fn allows(&self, value: T) -> bool {
        match *self {
            Self::Value(_) => true,
            Self::Range(ConstrainRange { min, max, .. }) => {
                min.is_none_or(|min| value >= min) && max.is_none_or(|max| value <= max)
            },
        }
    }
}

impl MediaTrackConstraintSet {
    /// The name of the first limit that the stream does not keep.
    pub fn broken_by(&self, settings: &StreamSettings) -> Option<&'static str> {
        fn breaks<T: Copy + PartialOrd>(limit: &Option<Constrain<T>>, value: Option<T>) -> bool {
            limit
                .as_ref()
                .zip(value)
                .is_some_and(|(limit, value)| !limit.allows(value))
        }
        let aspect = settings
            .width
            .zip(settings.height)
            .map(|(width, height)| f64::from(width) / f64::from(height.max(1)));
        if breaks(&self.width, settings.width) {
            Some("width")
        } else if breaks(&self.height, settings.height) {
            Some("height")
        } else if breaks(&self.frame_rate, settings.frame_rate) {
            Some("frameRate")
        } else if breaks(&self.aspect, aspect) {
            Some("aspectRatio")
        } else if breaks(&self.sample_rate, settings.sample_rate) {
            Some("sampleRate")
        } else if breaks(&self.echo_cancellation, settings.echo_cancellation) {
            Some("echoCancellation")
        } else if breaks(&self.noise_suppression, settings.noise_suppression) {
            Some("noiseSuppression")
        } else if breaks(&self.auto_gain_control, settings.auto_gain_control) {
            Some("autoGainControl")
        } else {
            None
        }
    }
}
