//! Keeps a decoder that panics from taking the browser down. Damaged files can do that to any decoder.

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::{DecodeError, Picture, VideoDecoder};
use crate::{Look, Micros, Transfer};

/// A file that causes this many panics is made to cause them.
const MAX_PANICS: u32 = 4;

/// The decoder for one codec. The packet is never empty.
pub(super) trait Engine: Send {
    fn decode(
        &mut self,
        data: &[u8],
        pts: Micros,
        pictures: &mut Vec<Picture>,
    ) -> Result<(), DecodeError>;

    fn finish(&mut self, pictures: &mut Vec<Picture>);
}

type Make = dyn Fn() -> Result<Box<dyn Engine>, DecodeError> + Send;
type Starts = dyn Fn(&[u8]) -> bool + Send;

pub(super) struct Contained {
    /// What the file says. The video itself can say more.
    look: Look,
    make: Box<Make>,
    /// Whether decoding can start at a packet.
    starts: Box<Starts>,
    engine: Option<Box<dyn Engine>>,
    /// Set after a panic. The next packets are of no use to a new decoder until there is one that it can start at.
    waits: bool,
    panics: u32,
}

impl Contained {
    /// Makes the first decoder at once, to find out whether it can decode this video.
    pub(super) fn new(
        look: Look,
        make: impl Fn() -> Result<Box<dyn Engine>, DecodeError> + Send + 'static,
        starts: impl Fn(&[u8]) -> bool + Send + 'static,
    ) -> Result<Self, DecodeError> {
        Ok(Self {
            look,
            engine: Some(make()?),
            make: Box::new(make),
            starts: Box::new(starts),
            waits: false,
            panics: 0,
        })
    }

    fn run<T>(
        &mut self,
        mut engine: Box<dyn Engine>,
        action: impl FnOnce(&mut dyn Engine) -> T,
    ) -> Result<T, DecodeError> {
        match catch_unwind(AssertUnwindSafe(|| action(engine.as_mut()))) {
            Ok(result) => {
                self.engine = Some(engine);
                Ok(result)
            }
            Err(_) => {
                // Its threads may wait for each other forever, so stopping them is not safe either.
                std::mem::forget(engine);
                self.waits = true;
                self.panics += 1;
                Err(DecodeError("the decoder failed on damaged video".into()))
            }
        }
    }

    fn add_look(&self, pictures: &mut [Picture]) {
        for picture in pictures {
            picture.look.turn = self.look.turn;
            if picture.look.transfer == Transfer::Sdr {
                picture.look.transfer = self.look.transfer;
            }
        }
    }

    fn discard(&mut self) {
        if let Some(engine) = self.engine.take() {
            // The engine is gone either way, so there is nothing to do about a panic.
            let _ = catch_unwind(AssertUnwindSafe(|| drop(engine)));
        }
    }
}

impl VideoDecoder for Contained {
    fn decode(
        &mut self,
        data: &[u8],
        pts: Micros,
        pictures: &mut Vec<Picture>,
    ) -> Result<(), DecodeError> {
        // An empty packet repeats the last picture.
        if data.is_empty() {
            return Ok(());
        }
        if self.panics >= MAX_PANICS {
            return Err(DecodeError(
                "the video is damaged in too many places".into(),
            ));
        }
        if self.waits && !(self.starts)(data) {
            return Ok(());
        }
        self.waits = false;
        let engine = match self.engine.take() {
            Some(engine) => engine,
            None => (self.make)()?,
        };
        let before = pictures.len();
        let result = self.run(engine, |engine| engine.decode(data, pts, pictures));
        self.add_look(&mut pictures[before..]);
        result?
    }

    fn finish(&mut self, pictures: &mut Vec<Picture>) {
        if let Some(engine) = self.engine.take() {
            // Decoders cannot go on after the end, so the next packet gets a new one.
            let before = pictures.len();
            if self.run(engine, |engine| engine.finish(pictures)).is_ok() {
                self.discard();
            }
            self.add_look(&mut pictures[before..]);
        }
    }

    fn reset(&mut self) {
        self.discard();
        self.waits = false;
    }
}

impl Drop for Contained {
    fn drop(&mut self) {
        self.discard();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Panics at packets that begin with 9, and gives a picture for each other packet and one at the end.
    struct Fragile;

    impl Engine for Fragile {
        fn decode(
            &mut self,
            data: &[u8],
            pts: Micros,
            pictures: &mut Vec<Picture>,
        ) -> Result<(), DecodeError> {
            assert_ne!(data[0], 9);
            pictures.push(picture(pts));
            Ok(())
        }

        fn finish(&mut self, pictures: &mut Vec<Picture>) {
            pictures.push(picture(-1));
        }
    }

    impl Drop for Fragile {
        fn drop(&mut self) {
            panic!("dropped");
        }
    }

    fn picture(pts: Micros) -> Picture {
        Picture {
            pts,
            width: 0,
            height: 0,
            planes: Default::default(),
            subsampling: crate::video::Subsampling::Yuv420,
            matrix: crate::video::Matrix::Bt601,
            full_range: false,
            look: Look::default(),
        }
    }

    /// Decodes one-byte packets, where 1 stands for a keyframe. Gives the times of the pictures and of the errors.
    fn decode(decoder: &mut Contained, packets: &[u8]) -> (Vec<Micros>, Vec<Micros>) {
        let (mut pictures, mut errors) = (Vec::new(), Vec::new());
        for (pts, &packet) in (0..).zip(packets) {
            if decoder.decode(&[packet], pts, &mut pictures).is_err() {
                errors.push(pts);
            }
        }
        (pictures.iter().map(|picture| picture.pts).collect(), errors)
    }

    fn fragile() -> Contained {
        Contained::new(
            Look::default(),
            || Ok(Box::new(Fragile)),
            |packet| packet[0] == 1,
        )
        .unwrap()
    }

    #[test]
    fn goes_on_at_the_next_keyframe_after_a_panic() {
        let mut decoder = fragile();
        let (pictures, errors) = decode(&mut decoder, &[1, 2, 9, 2, 2, 1, 2]);
        assert_eq!(pictures, [0, 1, 5, 6]);
        assert_eq!(errors, [2]);
        // Not every packet that decoding can start at is a keyframe, so after a seek it is up to the decoder.
        assert_eq!(decode(&mut decoder, &[9]).1, [0]);
        decoder.reset();
        assert_eq!(decode(&mut decoder, &[2]).0, [0]);
    }

    #[test]
    fn gives_up_after_many_panics() {
        let packets = [1, 9, 1, 9, 1, 9, 1, 9, 1, 1];
        let (pictures, errors) = decode(&mut fragile(), &packets);
        assert_eq!(pictures, [0, 2, 4, 6]);
        assert_eq!(errors, [1, 3, 5, 7, 8, 9]);
    }

    #[test]
    fn takes_packets_after_the_end() {
        let mut decoder = fragile();
        let mut pictures = Vec::new();
        assert!(decoder.decode(&[1], 0, &mut pictures).is_ok());
        decoder.finish(&mut pictures);
        decoder.finish(&mut pictures);
        assert_eq!(pictures.len(), 2);
        assert!(decoder.decode(&[1], 1, &mut pictures).is_ok());
        assert_eq!(pictures.len(), 3);
    }
}
