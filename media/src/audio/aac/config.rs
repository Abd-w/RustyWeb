//! The AudioSpecificConfig, which describes a stream, and the program config element, which lists its channels.

use super::Broken;
use super::bits::Bits;

const RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Speaker {
    FrontLeft,
    FrontRight,
    Centre,
    Lfe,
    BackLeft,
    BackRight,
    SideLeft,
    SideRight,
    BackCentre,
    /// Decoded, but there is no place for it in the output.
    Nowhere,
}

/// The elements that hold sound, and where their one or two channels go.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layout {
    pub singles: Vec<Placed<1>>,
    pub pairs: Vec<Placed<2>>,
    pub lfes: Vec<Placed<1>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed<const N: usize> {
    /// The tag that the element has in the stream. Only a program config element gives it.
    pub tag: Option<u32>,
    pub speakers: [Speaker; N],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The index of the sampling frequency of the core, which selects the band tables.
    pub rate_index: usize,
    /// The sampling frequency of the core, without SBR.
    pub rate: u32,
    /// `None` when the stream itself has to bring a program config element.
    pub layout: Option<Layout>,
    /// Whether there is SBR, if the config says so.
    pub sbr: Option<bool>,
    /// The sampling frequency with SBR, when it is given.
    pub sbr_rate: Option<u32>,
    pub parametric_stereo: bool,
}

impl Config {
    pub fn parse(data: &[u8]) -> Result<Self, Broken> {
        let mut bits = Bits::new(data);
        let mut object_type = read_object_type(&mut bits);
        let (mut rate_index, mut rate) = read_rate(&mut bits)?;
        let channel_config = bits.read(4);
        let mut sbr = None;
        let mut sbr_rate = None;
        let mut parametric_stereo = false;
        if object_type == 5 || object_type == 29 {
            sbr = Some(true);
            parametric_stereo = object_type == 29;
            sbr_rate = Some(read_rate(&mut bits)?.1);
            object_type = read_object_type(&mut bits);
        }
        if object_type != 2 {
            return Err(Broken("only the LC and HE profiles of AAC are supported"));
        }

        if bits.flag() {
            return Err(Broken("AAC with 960 samples in a frame is not supported"));
        }
        if bits.flag() {
            // The delay of a core coder, for scalable streams.
            bits.skip(14);
        }
        bits.skip(1);
        let layout = if channel_config == 0 {
            if bits.left() == 0 {
                None
            } else {
                let program = Program::read(&mut bits)?;
                if let (Some(found), None) = (program.rate_index, sbr) {
                    (rate_index, rate) = (found, RATES[found]);
                }
                Some(program.layout)
            }
        } else {
            Some(Layout::standard(channel_config)?)
        };
        bits.check()?;

        // Players from before SBR stop here. Newer ones look for the extension.
        if sbr.is_none() && bits.left() >= 16 && bits.read(11) == 0x2b7 {
            let extension = read_object_type(&mut bits);
            if extension == 5 {
                let present = bits.flag();
                sbr = Some(present);
                if present {
                    sbr_rate = read_rate(&mut bits).ok().map(|(_, rate)| rate);
                    if bits.left() >= 12 && bits.read(11) == 0x548 {
                        parametric_stereo = bits.flag();
                    }
                }
            }
        }
        Ok(Self {
            rate_index,
            rate,
            layout,
            sbr,
            sbr_rate,
            parametric_stereo,
        })
    }
}

fn read_object_type(bits: &mut Bits) -> u32 {
    match bits.read(5) {
        31 => 32 + bits.read(6),
        object_type => object_type,
    }
}

/// Reads a sampling frequency, and finds the index whose tables are made for it.
fn read_rate(bits: &mut Bits) -> Result<(usize, u32), Broken> {
    let index = bits.read(4) as usize;
    if index == 15 {
        let rate = bits.read(24);
        // Halfway between two frequencies on a logarithmic scale, as the standard has it.
        const LIMITS: [u32; 12] = [
            92017, 75132, 55426, 46009, 37566, 27713, 23004, 18783, 13856, 11502, 9391, 0,
        ];
        let index = LIMITS.iter().position(|&limit| rate >= limit).unwrap_or(11);
        return if (1000..=192_000).contains(&rate) {
            Ok((index, rate))
        } else {
            Err(Broken("the sampling frequency is not possible"))
        };
    }
    let rate = *RATES
        .get(index)
        .ok_or(Broken("the sampling frequency is not defined"))?;
    Ok((index, rate))
}

impl Layout {
    /// The numbered channel configurations. Elements of one kind come in this order.
    fn standard(config: u32) -> Result<Self, Broken> {
        use Speaker::*;
        let (singles, pairs, lfe): (&[Speaker], &[[Speaker; 2]], bool) = match config {
            1 => (&[Centre], &[], false),
            2 => (&[], &[[FrontLeft, FrontRight]], false),
            3 => (&[Centre], &[[FrontLeft, FrontRight]], false),
            4 => (&[Centre, BackCentre], &[[FrontLeft, FrontRight]], false),
            5 | 6 => (
                &[Centre],
                &[[FrontLeft, FrontRight], [BackLeft, BackRight]],
                config == 6,
            ),
            // The standard has two more front speakers in configuration 7. Encoders always used it for the usual 7.1
            // instead, and players follow them.
            7 | 12 => (
                &[Centre],
                &[
                    [FrontLeft, FrontRight],
                    [SideLeft, SideRight],
                    [BackLeft, BackRight],
                ],
                true,
            ),
            11 => (
                &[Centre, BackCentre],
                &[[FrontLeft, FrontRight], [SideLeft, SideRight]],
                true,
            ),
            // The last pair hangs from the ceiling.
            14 => (
                &[Centre],
                &[
                    [FrontLeft, FrontRight],
                    [BackLeft, BackRight],
                    [Nowhere, Nowhere],
                ],
                true,
            ),
            _ => return Err(Broken("the channel configuration is not defined")),
        };
        let single = |&speaker| Placed {
            tag: None,
            speakers: [speaker],
        };
        Ok(Self {
            singles: singles.iter().map(single).collect(),
            pairs: pairs
                .iter()
                .map(|&speakers| Placed {
                    tag: None,
                    speakers,
                })
                .collect(),
            lfes: lfe.then(|| single(&Lfe)).into_iter().collect(),
        })
    }

    pub fn speakers(&self) -> impl Iterator<Item = Speaker> + '_ {
        let singles = self.singles.iter().chain(&self.lfes);
        let pairs = self.pairs.iter().flat_map(|placed| placed.speakers);
        singles.map(|placed| placed.speakers[0]).chain(pairs)
    }
}

pub struct Program {
    pub rate_index: Option<usize>,
    pub layout: Layout,
}

impl Program {
    pub fn read(bits: &mut Bits) -> Result<Self, Broken> {
        use Speaker::*;
        bits.skip(4 + 2);
        let rate_index = Some(bits.read(4) as usize).filter(|&index| index < RATES.len());
        let [front, side, back] = [bits.read(4), bits.read(4), bits.read(4)];
        let lfe = bits.read(2);
        let associated = bits.read(3) as usize;
        let coupling = bits.read(4) as usize;
        // Premixed versions, of which nothing is needed.
        for size in [4, 4, 3] {
            if bits.flag() {
                bits.skip(size);
            }
        }

        let mut layout = Layout::default();
        let mut read_group = |count: u32, single: Speaker, pairs: &[[Speaker; 2]]| {
            // The elements go from the centre to the outside, so the usual left and right are the last pair.
            let elements: Vec<(bool, u32)> =
                (0..count).map(|_| (bits.flag(), bits.read(4))).collect();
            let pair_count = elements.iter().filter(|element| element.0).count();
            let mut pair_index = 0;
            let mut single_used = false;
            for (is_pair, tag) in elements {
                let tag = Some(tag);
                if is_pair {
                    let from_outside = pair_count - 1 - pair_index;
                    let speakers = *pairs.get(from_outside).unwrap_or(&[Nowhere, Nowhere]);
                    layout.pairs.push(Placed { tag, speakers });
                    pair_index += 1;
                } else {
                    let speakers = [if single_used { Nowhere } else { single }];
                    layout.singles.push(Placed { tag, speakers });
                    single_used = true;
                }
            }
        };
        read_group(front, Centre, &[[FrontLeft, FrontRight]]);
        read_group(side, Nowhere, &[[SideLeft, SideRight]]);
        // Some encoders call the side speakers of 7.1 back speakers too.
        let back_pairs = [[BackLeft, BackRight], [SideLeft, SideRight]];
        read_group(
            back,
            BackCentre,
            &back_pairs[..if side == 0 { 2 } else { 1 }],
        );
        for index in 0..lfe {
            layout.lfes.push(Placed {
                tag: Some(bits.read(4)),
                speakers: [if index == 0 { Lfe } else { Nowhere }],
            });
        }
        bits.skip(4 * associated + 5 * coupling);
        bits.align();
        let comment = bits.read(8) as usize;
        bits.skip(8 * comment);
        bits.check()?;
        if layout.speakers().all(|speaker| speaker == Nowhere) {
            return Err(Broken("the program has no channels"));
        }
        // Surround speakers may be called side or back speakers when there is one pair of them.
        if !layout
            .speakers()
            .any(|speaker| matches!(speaker, BackLeft | BackCentre))
        {
            for placed in &mut layout.pairs {
                if placed.speakers == [SideLeft, SideRight] {
                    placed.speakers = [BackLeft, BackRight];
                }
            }
        }
        Ok(Self { rate_index, layout })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_and_extended_configs() {
        let plain = Config::parse(&[0x12, 0x10]).unwrap();
        assert_eq!((plain.rate, plain.rate_index, plain.sbr), (44100, 4, None));
        assert_eq!(plain.layout.unwrap().pairs.len(), 1);

        // Object type 5 in front: 24 kHz doubled to 48 kHz, stereo.
        let front = Config::parse(&[0x2b, 0x11, 0x88, 0x00]).unwrap();
        assert_eq!(
            (front.rate, front.sbr, front.sbr_rate),
            (24000, Some(true), Some(48000))
        );

        // The same behind a config that older players understand.
        let behind = Config::parse(&[0x13, 0x10, 0x56, 0xe5, 0x98]).unwrap();
        assert_eq!(
            (behind.rate, behind.sbr, behind.sbr_rate),
            (24000, Some(true), Some(48000))
        );
        assert!(!behind.parametric_stereo);
    }

    #[test]
    fn hostile_configs_are_errors() {
        assert!(Config::parse(&[]).is_err());
        assert!(Config::parse(&[0x12]).is_err());
        assert!(Config::parse(&[0x17, 0x90]).is_err());
        assert!(Config::parse(&[0xff; 40]).is_err());
        for first in 0..=255 {
            for second in 0..=255 {
                let _ = Config::parse(&[first, second, 0x80, 0xff, 0x13, 0x7f]);
            }
        }
    }
}
