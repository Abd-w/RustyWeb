//! The descriptions that both sides of a call exchange, as lines of text (RFC 8866).
//!
//! The library reads and writes the parts about the connection. What is here is about the parts that pages care about:
//! which lines there are, which way they go, and the names of the streams.

use super::Direction;

const DIRECTIONS: [&str; 4] = ["a=sendrecv", "a=sendonly", "a=recvonly", "a=inactive"];

/// One description, cut at the lines that start with `m=`.
#[derive(Clone, Debug)]
pub struct Text {
    session: Vec<String>,
    pub sections: Vec<Section>,
}

#[derive(Clone, Debug)]
pub struct Section {
    lines: Vec<String>,
}

impl Text {
    pub fn parse(text: &str) -> Self {
        let mut session = Vec::new();
        let mut sections: Vec<Section> = Vec::new();
        for line in text.lines().filter(|line| !line.is_empty()) {
            if line.starts_with("m=") {
                sections.push(Section { lines: Vec::new() });
            }
            let lines = match sections.last_mut() {
                Some(section) => &mut section.lines,
                None => &mut session,
            };
            lines.push(line.to_owned());
        }
        Self { session, sections }
    }

    pub fn write(&self) -> String {
        let sections = self.sections.iter().flat_map(|section| &section.lines);
        self.session
            .iter()
            .chain(sections)
            .flat_map(|line| [line, "\r\n"])
            .collect()
    }

    /// Sections with the port 0 are refused, except when they share the connection of another one.
    pub fn is_refused(&self, section: &Section) -> bool {
        let port = section.lines[0].split(' ').nth(1);
        let is_shared = self
            .session
            .iter()
            .filter_map(|line| line.strip_prefix("a=group:BUNDLE"))
            .any(|names| names.split(' ').any(|name| Some(name) == section.mid()));
        port == Some("0") && !is_shared
    }

    /// Whether everything is there that a connection needs. The library finds that out too late.
    pub fn check(&self) -> Result<(), &'static str> {
        if self.sections.is_empty() {
            return Err("the description has no lines for media or messages");
        }
        for section in &self.sections {
            let count = |start| {
                let lines = section.lines.iter();
                lines.filter(|line| line.starts_with(start)).count()
            };
            if count("a=mid:") != 1 || count("a=setup:") > 1 {
                return Err("each line needs one a=mid, and at most one a=setup");
            }
            let is_direction = |line: &&String| DIRECTIONS.contains(&line.as_str());
            let directions = section.lines.iter().filter(is_direction).count();
            if section.kind() != "application" && directions != 1 {
                return Err("each line for media needs one direction");
            }
        }
        // All lines share the connection of the first one in the group.
        let mut session = self.session.iter();
        let group = session.find_map(|line| line.strip_prefix("a=group:BUNDLE "));
        let first = group.and_then(|names| names.split(' ').next());
        let has = |start: &str| {
            let sections = self.sections.iter();
            let sections = sections.filter(|section| first.is_none() || section.mid() == first);
            let lines = sections.flat_map(|section| &section.lines);
            let mut lines = lines.chain(&self.session);
            lines.any(|line| line.starts_with(start))
        };
        if !has("a=ice-ufrag:") || !has("a=ice-pwd:") {
            return Err("the description has no a=ice-ufrag or no a=ice-pwd");
        }
        if !has("a=fingerprint:") {
            return Err("the description has no a=fingerprint");
        }
        Ok(())
    }

    /// Whether this can be the answer to the offer.
    pub fn check_lines(&self, offer: &Self) -> Result<(), &'static str> {
        let own = self.sections.iter().map(|own| (own.kind(), own.mid()));
        let theirs = offer.sections.iter();
        if own.eq(theirs.map(|section| (section.kind(), section.mid()))) {
            Ok(())
        } else {
            Err("the answer has other lines than the offer")
        }
    }

    /// Takes out all addresses. Pages can write names there that the library does not know.
    pub fn take_candidates(&mut self) -> Vec<String> {
        let mut candidates = Vec::new();
        for lines in std::iter::once(&mut self.session)
            .chain(self.sections.iter_mut().map(|section| &mut section.lines))
        {
            lines.retain(|line| {
                if let Some(candidate) = line.strip_prefix("a=candidate:") {
                    candidates.push(format!("candidate:{candidate}"));
                    return false;
                }
                line != "a=end-of-candidates"
            });
        }
        candidates
    }

    /// Adds our addresses to the first section, whose connection all sections share.
    pub fn add_candidates(&mut self, candidates: &[String], is_complete: bool) {
        if let Some(section) = self.sections.first_mut() {
            let lines = candidates.iter().map(|candidate| format!("a={candidate}"));
            section.lines.extend(lines);
            if is_complete {
                section.lines.push("a=end-of-candidates".into());
            }
        }
    }

    /// Says that more addresses can follow later.
    pub fn allow_trickle(&mut self) {
        for section in &mut self.sections {
            if section.value("ice-ufrag").is_some() && section.value("ice-options").is_none() {
                section.lines.push("a=ice-options:trickle".into());
            }
        }
    }

    pub fn ufrag(&self) -> Option<&str> {
        let own = self
            .sections
            .iter()
            .find_map(|section| section.value("ice-ufrag"));
        let session = &self.session;
        own.or_else(|| {
            session
                .iter()
                .find_map(|line| line.strip_prefix("a=ice-ufrag:"))
        })
    }
}

impl Section {
    fn value(&self, name: &str) -> Option<&str> {
        self.lines.iter().find_map(|line| {
            let line = line.strip_prefix("a=")?.strip_prefix(name)?;
            line.strip_prefix(':')
        })
    }

    pub fn mid(&self) -> Option<&str> {
        self.value("mid")
    }

    /// `audio`, `video` or `application`.
    pub fn kind(&self) -> &str {
        self.lines[0][2..].split(' ').next().unwrap_or_default()
    }

    pub fn direction(&self) -> Direction {
        let index = self
            .lines
            .iter()
            .find_map(|line| DIRECTIONS.iter().position(|direction| line == direction));
        match index {
            // It is the default when nothing is said.
            None | Some(0) => Direction::BOTH,
            Some(1) => Direction::SEND,
            Some(2) => Direction::RECEIVE,
            Some(_) => Direction::NONE,
        }
    }

    pub fn set_direction(&mut self, direction: Direction) {
        let line = match (direction.sends, direction.receives) {
            (true, true) => DIRECTIONS[0],
            (true, false) => DIRECTIONS[1],
            (false, true) => DIRECTIONS[2],
            (false, false) => DIRECTIONS[3],
        };
        for old in &mut self.lines {
            if DIRECTIONS.contains(&old.as_str()) {
                *old = line.into();
            }
        }
    }

    /// The names of the streams that the track of this section is in, and the name of the track.
    pub fn streams(&self) -> (Vec<String>, Option<String>) {
        let mut streams = Vec::new();
        let mut track = None;
        for line in &self.lines {
            let Some(names) = line.strip_prefix("a=msid:") else {
                continue;
            };
            let mut names = names.split(' ');
            streams.extend(names.next().filter(|&name| name != "-").map(str::to_owned));
            track = track.or(names.next().map(str::to_owned));
        }
        (streams, track)
    }

    /// Writes other names there. Only sections that send have any.
    pub fn set_streams(&mut self, streams: &[String], track: &str) {
        self.lines.retain(|line| !line.starts_with("a=msid:"));
        // Older browsers read them here.
        self.lines
            .retain(|line| !(line.starts_with("a=ssrc:") && line.contains(" msid:")));
        if !self.direction().sends {
            return;
        }
        let none = ["-".to_owned()];
        let streams = if streams.is_empty() { &none } else { streams };
        for stream in streams {
            self.lines.push(format!("a=msid:{stream} {track}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFFER: &str = "v=0\r\n\
        o=- 1 2 IN IP4 0.0.0.0\r\n\
        s=-\r\n\
        a=group:BUNDLE 0 one\r\n\
        m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n\
        a=candidate:1 1 udp 2 name.local 5000 typ host\r\n\
        a=end-of-candidates\r\n\
        a=ice-ufrag:abcd\r\n\
        a=mid:0\r\n\
        a=sendonly\r\n\
        a=msid:stream track\r\n\
        m=video 0 UDP/TLS/RTP/SAVPF 96\r\n\
        a=mid:one\r\n\
        m=video 0 UDP/TLS/RTP/SAVPF 96\r\n\
        a=mid:two\r\n";

    #[test]
    fn it_reads_what_pages_care_about() {
        let mut text = Text::parse(OFFER);
        assert_eq!(text.write(), OFFER);
        assert_eq!(text.ufrag(), Some("abcd"));
        let [audio, shared, refused] = &text.sections[..] else {
            panic!("there are three sections");
        };
        assert_eq!((audio.kind(), audio.mid()), ("audio", Some("0")));
        assert_eq!(audio.direction(), Direction::SEND);
        assert_eq!(shared.direction(), Direction::BOTH);
        assert_eq!(
            audio.streams(),
            (vec!["stream".into()], Some("track".into()))
        );
        assert!(!text.is_refused(audio) && !text.is_refused(shared) && text.is_refused(refused));
        assert_eq!(
            text.take_candidates(),
            ["candidate:1 1 udp 2 name.local 5000 typ host"]
        );
        assert!(!text.write().contains("candidate"));
    }

    #[test]
    fn it_changes_the_direction_and_the_names() {
        let mut text = Text::parse(OFFER);
        let section = &mut text.sections[0];
        section.set_streams(&["a".into(), "b".into()], "c");
        assert_eq!(
            section.streams(),
            (vec!["a".into(), "b".into()], Some("c".into()))
        );
        section.set_streams(&[], "c");
        assert_eq!(section.streams(), (vec![], Some("c".into())));
        section.set_direction(Direction::NONE);
        section.set_streams(&["a".into()], "c");
        assert_eq!(section.streams(), (vec![], None));
        assert_eq!(section.direction(), Direction::NONE);
    }
}
