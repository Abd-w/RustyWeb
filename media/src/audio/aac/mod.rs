//! Our own AAC decoder: LC, and HE-AAC with spectral band replication (v1) and parametric stereo (v2).
//!
//! Written from ISO/IEC 14496-3. Frames of 960 samples, coupling channels, and the profiles that the web does not use
//! (Main, SSR, LTP, scalable, low delay, xHE-AAC) are refused.

mod bits;
mod config;
mod filter_bank;
mod ps;
mod qmf;
mod sbr;
mod spectrum;
mod tables;

use bits::Bits;
use config::{Config, Layout, Program, Speaker};
use filter_bank::{FilterBank, Overlap};
use sbr::Replicator;
use spectrum::{Channel, Division, FRAME, Joint, Noise};

/// What is wrong with the data.
#[derive(Debug)]
pub struct Broken(pub &'static str);

pub struct Frame {
    pub rate: u32,
    pub channels: u32,
    /// Interleaved, in the order of `audio::mod`.
    pub samples: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind {
    Single,
    Pair,
    Lfe,
}

/// What one element of the stream keeps from frame to frame.
struct Element {
    kind: Kind,
    /// The how manieth element of its kind it is.
    number: usize,
    overlaps: Vec<Overlap>,
    replicator: Option<Replicator>,
}

/// An element as it was read from a frame.
struct Decoded {
    kind: Kind,
    /// The index in `Decoder::elements`.
    element: usize,
    speakers: [Speaker; 2],
    channels: Vec<Channel>,
}

pub struct Decoder {
    config: Config,
    layout: Layout,
    /// Whether the output has twice the rate of the core, or would have if the config did not forbid it.
    replicate: bool,
    bank: FilterBank,
    noise: Noise,
    elements: Vec<Element>,
}

impl Decoder {
    /// `setup` is the AudioSpecificConfig.
    pub fn new(setup: &[u8]) -> Result<Self, Broken> {
        let config = Config::parse(setup)?;
        Ok(Self {
            layout: config.layout.clone().unwrap_or_default(),
            replicate: config.sbr == Some(true),
            config,
            bank: FilterBank::new(),
            noise: Noise::default(),
            elements: Vec::new(),
        })
    }

    pub fn reset(&mut self) {
        self.elements.clear();
        self.noise = Noise::default();
    }

    pub fn decode(&mut self, data: &[u8]) -> Result<Frame, Broken> {
        let decoded = self.read(data)?;
        // Without doubling SBR only adds the high band, for players that cannot go above the rate of the core.
        let half = self.config.sbr_rate == Some(self.config.rate);
        let doubled = self.replicate && !half;
        let rate = self.config.rate * if doubled { 2 } else { 1 };
        let length = FRAME * if doubled { 2 } else { 1 };

        let mut sounds: Vec<(Speaker, Vec<f32>)> = Vec::new();
        for Decoded {
            kind,
            element,
            speakers,
            channels,
        } in decoded
        {
            let element = &mut self.elements[element];
            let mut cores = Vec::with_capacity(2);
            for (mut channel, overlap) in channels.into_iter().zip(&mut element.overlaps) {
                channel.shape_noise();
                let Division {
                    sequence, kaiser, ..
                } = channel.division;
                self.bank
                    .run(&mut channel.spectrum, sequence, kaiser, overlap);
                // Broken data can ask for any level. What follows remembers its input, so nothing endless may get in.
                for sample in channel.spectrum.iter_mut() {
                    *sample = if sample.is_finite() {
                        sample.clamp(-1e6, 1e6)
                    } else {
                        0.0
                    };
                }
                cores.push(channel.spectrum);
            }
            let outputs = if self.replicate {
                let cores: Vec<&[f32]> = cores.iter().map(|core| &core[..]).collect();
                element
                    .replicator
                    .get_or_insert_with(|| Replicator::new(cores.len(), self.config.rate, half))
                    .process(&cores)
            } else {
                cores.iter().map(|core| core.to_vec()).collect()
            };
            // One channel with parametric stereo comes back as two.
            let speakers = match (kind, outputs.len(), speakers[0]) {
                (Kind::Single, 2, Speaker::Centre) => [Speaker::FrontLeft, Speaker::FrontRight],
                _ => speakers,
            };
            sounds.extend(speakers.into_iter().zip(outputs));
        }
        let (channels, samples) = self.arrange(&sounds, length);
        Ok(Frame {
            rate,
            channels,
            samples,
        })
    }

    /// Reads all elements of a frame, up to the spectra.
    fn read(&mut self, data: &[u8]) -> Result<Vec<Decoded>, Broken> {
        let mut bits = Bits::new(data);
        let mut decoded: Vec<Decoded> = Vec::new();
        while bits.left() >= 3 {
            let kind = match bits.read(3) {
                0 => Kind::Single,
                1 => Kind::Pair,
                3 => Kind::Lfe,
                2 => return Err(Broken("coupling channels are not supported")),
                4 => {
                    // Data of somebody else.
                    bits.skip(4);
                    let aligned = bits.flag();
                    let mut size = bits.read(8) as usize;
                    if size == 255 {
                        size += bits.read(8) as usize;
                    }
                    if aligned {
                        bits.align();
                    }
                    bits.skip(8 * size);
                    bits.check()?;
                    continue;
                }
                5 => {
                    let program = Program::read(&mut bits)?;
                    if self.config.layout.is_none() {
                        self.layout = program.layout;
                    }
                    continue;
                }
                6 => {
                    self.read_fill(&mut bits, decoded.last())?;
                    continue;
                }
                _ => break,
            };
            let tag = bits.read(4);
            let number = decoded.iter().filter(|other| other.kind == kind).count();
            if number >= 16 {
                return Err(Broken("the frame has too many elements"));
            }
            let channels = if kind == Kind::Pair {
                self.read_pair(&mut bits)?
            } else {
                vec![Channel::read(
                    &mut bits,
                    None,
                    self.config.rate_index,
                    &mut self.noise,
                )?]
            };
            let element = self.element(kind, number);
            decoded.push(Decoded {
                kind,
                element,
                speakers: self.speakers(kind, number, tag),
                channels,
            });
        }
        if decoded.is_empty() {
            return Err(Broken("the frame has no sound"));
        }
        Ok(decoded)
    }

    fn read_pair(&mut self, bits: &mut Bits) -> Result<Vec<Channel>, Broken> {
        let rate_index = self.config.rate_index;
        let mut shared = None;
        let mut joint = Joint::None;
        if bits.flag() {
            let division = Division::read(bits, rate_index)?;
            joint = Joint::read(bits, &division)?;
            shared = Some(division);
        }
        let mut left = Channel::read(bits, shared.as_ref(), rate_index, &mut self.noise)?;
        let mut right = Channel::read(bits, shared.as_ref(), rate_index, &mut self.noise)?;
        if shared.is_some() {
            joint.apply(&mut left, &mut right);
        }
        Ok(vec![left, right])
    }

    /// A fill element may hold the SBR data of the element before it.
    fn read_fill(&mut self, bits: &mut Bits, before: Option<&Decoded>) -> Result<(), Broken> {
        let mut size = bits.read(4) as usize;
        if size == 15 {
            size = 14 + bits.read(8) as usize;
        }
        let mut content = bits.split(8 * size)?;
        let kind = content.read(4);
        if size == 0 || !matches!(kind, 13 | 14) || self.config.sbr == Some(false) {
            return Ok(());
        }
        let Some(before) = before.filter(|before| before.kind != Kind::Lfe) else {
            return Ok(());
        };
        self.replicate = true;
        let half = self.config.sbr_rate == Some(self.config.rate);
        self.elements[before.element]
            .replicator
            .get_or_insert_with(|| Replicator::new(before.channels.len(), self.config.rate, half))
            .read(&mut content, kind == 14);
        Ok(())
    }

    /// The index of the element, which is made when it comes for the first time.
    fn element(&mut self, kind: Kind, number: usize) -> usize {
        let found = self
            .elements
            .iter()
            .position(|element| element.kind == kind && element.number == number);
        found.unwrap_or_else(|| {
            let channels = if kind == Kind::Pair { 2 } else { 1 };
            self.elements.push(Element {
                kind,
                number,
                overlaps: vec![Overlap::default(); channels],
                replicator: None,
            });
            self.elements.len() - 1
        })
    }

    fn speakers(&self, kind: Kind, number: usize, tag: u32) -> [Speaker; 2] {
        fn find<const N: usize>(
            places: &[config::Placed<N>],
            number: usize,
            tag: u32,
        ) -> Option<[Speaker; N]> {
            let by_tag = places.iter().find(|placed| placed.tag == Some(tag));
            let by_number = places.get(number).filter(|placed| placed.tag.is_none());
            by_tag.or(by_number).map(|placed| placed.speakers)
        }
        // Some files say that they have one channel and then have two, or the other way round.
        match kind {
            Kind::Single => {
                let missing = number == 0 && self.layout.singles.is_empty();
                let speaker = find(&self.layout.singles, number, tag).map(|speakers| speakers[0]);
                let other = if missing {
                    Speaker::Centre
                } else {
                    Speaker::Nowhere
                };
                [speaker.unwrap_or(other), Speaker::Nowhere]
            }
            Kind::Pair => {
                let missing = number == 0 && self.layout.pairs.is_empty();
                find(&self.layout.pairs, number, tag).unwrap_or(if missing {
                    [Speaker::FrontLeft, Speaker::FrontRight]
                } else {
                    [Speaker::Nowhere; 2]
                })
            }
            Kind::Lfe => [
                find(&self.layout.lfes, number, tag).map_or(Speaker::Nowhere, |found| found[0]),
                Speaker::Nowhere,
            ],
        }
    }

    /// Puts the channels in order. Layouts that have no number of their own become the next larger one.
    fn arrange(&self, sounds: &[(Speaker, Vec<f32>)], length: usize) -> (u32, Vec<f32>) {
        use Speaker::*;
        let speakers: Vec<Speaker> = self
            .layout
            .speakers()
            .chain(sounds.iter().map(|sound| sound.0))
            .collect();
        let has = |speaker| speakers.contains(&speaker);
        let sides = has(SideLeft);
        let backs = has(BackLeft) || has(BackCentre);
        let order: &[Speaker] = if sides {
            &[
                FrontLeft, FrontRight, Centre, Lfe, BackLeft, BackRight, SideLeft, SideRight,
            ]
        } else if has(Lfe) || backs && has(Centre) || has(Centre) && self.layout.pairs.len() == 1 {
            &[FrontLeft, FrontRight, Centre, Lfe, BackLeft, BackRight]
        } else if backs {
            &[FrontLeft, FrontRight, BackLeft, BackRight]
        } else if has(FrontLeft) || self.config.parametric_stereo {
            &[FrontLeft, FrontRight]
        } else {
            &[Centre]
        };

        let count = order.len();
        let mut samples = vec![0.0; count * length];
        let mut add = |speaker: Speaker, sound: &[f32], gain: f32| {
            let Some(channel) = order.iter().position(|&other| other == speaker) else {
                return;
            };
            // The core works with the levels of 16 bit samples.
            let gain = gain / 32768.0;
            let frames = samples.chunks_exact_mut(count);
            for (frame, sample) in frames.zip(sound) {
                let value = sample * gain;
                frame[channel] += if value.is_finite() { value } else { 0.0 };
            }
        };
        for (speaker, sound) in sounds {
            match speaker {
                BackCentre => {
                    add(BackLeft, sound, std::f32::consts::FRAC_1_SQRT_2);
                    add(BackRight, sound, std::f32::consts::FRAC_1_SQRT_2);
                }
                Centre if count == 2 => {
                    add(FrontLeft, sound, 1.0);
                    add(FrontRight, sound, 1.0);
                }
                _ => add(*speaker, sound, 1.0),
            }
        }
        (count as u32, samples)
    }
}
