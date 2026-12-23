//! Calls between two ends in this process, through the network of this computer.

mod relay;

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use relay::{TestRelay, Way};
use rustyweb_media::Look;
use rustyweb_media::audio::Sound;
use rustyweb_media::call::{
    Call, CallError, Change, ChannelSettings, Connected, Description, DescriptionKind, Direction,
    Event, Gathering, LineId, Server, Settings, Signaling, Value, Wish,
};
use rustyweb_media::live::{self, Kind, Piece, Track};
use rustyweb_media::video::{Matrix, Picture, Plane, Subsampling};

const PATIENCE: Duration = Duration::from_secs(15);

struct End {
    call: Call,
    events: Receiver<Event>,
    /// They came while something else was waited for.
    kept: RefCell<VecDeque<Event>>,
    /// The addresses that the other side got.
    told: RefCell<Vec<String>>,
}

/// Runs until the answer is there.
fn wait<T: Send + 'static>(ask: impl FnOnce(Box<dyn FnOnce(T) + Send>)) -> T {
    let (sender, receiver) = channel();
    ask(Box::new(move |value| {
        let _ = sender.send(value);
    }));
    receiver.recv_timeout(PATIENCE).expect("the call answers")
}

impl End {
    fn new(shows_addresses: bool) -> Self {
        Self::with(Settings {
            shows_addresses,
            ..Settings::default()
        })
    }

    /// The other side learns nothing but the address of the relay.
    fn behind(relay: &TestRelay, password: &str) -> Self {
        Self::with(Settings {
            servers: vec![Server {
                url: relay.url.clone(),
                user: relay::USER.into(),
                password: password.into(),
            }],
            shows_addresses: true,
            only_relays: true,
        })
    }

    fn with(settings: Settings) -> Self {
        let (sender, events) = channel();
        // A listener is called from one thread only, but the sender does not know it.
        let sender = Mutex::new(sender);
        let listener = move |event| {
            let _ = sender.lock().unwrap().send(event);
        };
        Self {
            call: Call::new(settings, Box::new(listener)).unwrap(),
            events,
            kept: RefCell::default(),
            told: RefCell::default(),
        }
    }

    fn offer(&self) -> Description {
        let text = wait(|done| self.call.create_offer(false, done)).unwrap();
        Description {
            kind: DescriptionKind::Offer,
            text,
        }
    }

    fn answer(&self) -> Description {
        Description {
            kind: DescriptionKind::Answer,
            text: wait(|done| self.call.create_answer(done)).unwrap(),
        }
    }

    fn set_local(&self, kind: DescriptionKind) -> Change {
        wait(|done| self.call.set_local(Some(kind), done)).unwrap()
    }

    fn try_remote(&self, description: Description) -> Result<Change, CallError> {
        wait(|done| self.call.set_remote(description, done))
    }

    fn set_remote(&self, description: Description) -> Change {
        self.try_remote(description).unwrap()
    }

    /// Hands the addresses over that came until now, and returns whether this side is connected.
    fn hand_over(&self, other: &End) -> bool {
        let mut is_connected = false;
        while let Ok(event) = self.events.recv_timeout(Duration::from_millis(20)) {
            match event {
                Event::Candidate { candidate, .. } => {
                    self.told.borrow_mut().push(candidate.clone());
                    wait(|done| other.call.add_candidate(candidate, done)).unwrap();
                }
                Event::Connection(Connected::Connected) => is_connected = true,
                event => self.kept.borrow_mut().push_back(event),
            }
        }
        is_connected
    }

    fn wait_for<T>(&self, mut find: impl FnMut(Event) -> Option<T>) -> T {
        let end = Instant::now() + PATIENCE;
        loop {
            let left = end.saturating_duration_since(Instant::now());
            let kept = self.kept.borrow_mut().pop_front();
            let event =
                kept.unwrap_or_else(|| self.events.recv_timeout(left).expect("the event comes"));
            if let Some(found) = find(event) {
                return found;
            }
        }
    }
}

/// Lets both agree on what the first one wants.
fn agree(first: &End, second: &End) -> (Change, Change) {
    let offer = first.offer();
    assert_eq!(
        first.set_local(DescriptionKind::Offer).signaling,
        Signaling::HaveLocalOffer
    );
    let there = second.set_remote(offer);
    assert_eq!(there.signaling, Signaling::HaveRemoteOffer);
    let answer = second.answer();
    assert_eq!(
        second.set_local(DescriptionKind::Answer).signaling,
        Signaling::Stable
    );
    let here = first.set_remote(answer);
    assert_eq!(here.signaling, Signaling::Stable);
    (here, there)
}

fn connect(first: &End, second: &End) {
    let end = Instant::now() + PATIENCE;
    let mut connected = [false; 2];
    while connected != [true; 2] {
        assert!(Instant::now() < end, "it did not connect");
        connected[0] |= first.hand_over(second);
        connected[1] |= second.hand_over(first);
    }
}

fn wish(kind: Kind, direction: Direction, track: Option<Track>, stream: &str) -> Wish {
    Wish {
        kind,
        direction,
        track: track.map(Arc::new),
        track_name: format!("{stream}-track"),
        streams: vec![stream.into()],
        is_shared: true,
    }
}

/// A camera that shows a bright bar which moves over a plain colour.
fn camera(colour: [u8; 3]) -> Track {
    let (feed, track) = live::feed(Kind::Picture, "camera");
    std::thread::spawn(move || {
        let (width, height) = (320_usize, 240_usize);
        for number in 0.. {
            let plane = |value: u8, width: usize, height: usize| Plane {
                data: vec![value; width * height],
                stride: width,
            };
            let mut y = plane(colour[0], width, height);
            let start = number * 4 % (width - 16);
            for row in y.data.chunks_exact_mut(width).take(60) {
                row[start..start + 16].fill(220);
            }
            let picture = Picture {
                pts: live::now(),
                width: width as u32,
                height: height as u32,
                planes: [
                    y,
                    plane(colour[1], width / 2, height / 2),
                    plane(colour[2], width / 2, height / 2),
                ],
                subsampling: Subsampling::Yuv420,
                matrix: Matrix::Bt601,
                full_range: false,
                look: Look::default(),
            };
            if !feed.send(Piece::Picture(Arc::new(picture))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(33));
        }
    });
    track
}

/// A microphone that hears a tone.
fn microphone(pitch: f32) -> Track {
    let (feed, track) = live::feed(Kind::Sound, "microphone");
    std::thread::spawn(move || {
        let start = Instant::now();
        for block in 0_u32.. {
            let sample = |index: u32| {
                let time = (block * 480 + index) as f32 / 48e3;
                (time * pitch * std::f32::consts::TAU).sin() * 0.4
            };
            let sound = Sound {
                pts: live::now(),
                sample_rate: 48_000,
                channels: 1,
                samples: (0..480).map(sample).collect(),
            };
            if !feed.send(Piece::Sound(Arc::new(sound))) {
                return;
            }
            let next = start + Duration::from_millis(10) * (block + 1);
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
        }
    });
    track
}

fn collect(track: &Track, count: usize) -> Vec<Piece> {
    let (sender, receiver) = channel();
    let _listening = track.listen(Box::new(move |piece| {
        let _ = sender.send(piece.clone());
    }));
    let next = || receiver.recv_timeout(PATIENCE).expect("something comes");
    std::iter::repeat_with(next).take(count).collect()
}

fn assert_picture(track: &Track, colour: [u8; 3]) {
    // The first ones can be from before the rate was known.
    let Some(Piece::Picture(picture)) = collect(track, 10).pop() else {
        panic!("a camera makes pictures");
    };
    let [y, u, v] = &picture.planes;
    let (width, height) = (picture.width as usize, picture.height as usize);
    let seen = [
        y.data[y.stride * (height - 20) + width / 2],
        u.data[u.stride * (height / 2 - 10) + width / 4],
        v.data[v.stride * (height / 2 - 10) + width / 4],
    ];
    for (seen, sent) in seen.into_iter().zip(colour) {
        assert!(seen.abs_diff(sent) <= 4, "{seen} is not {sent}");
    }
    let brightest = y.data[..y.stride * 20].iter().max();
    assert!(
        brightest.is_some_and(|&value| value > 190),
        "the bar is missing"
    );
}

fn assert_tone(track: &Track, pitch: f32) {
    let samples: Vec<f32> = collect(track, 60)
        .into_iter()
        .skip(10)
        .flat_map(|piece| match piece {
            Piece::Sound(sound) => {
                assert_eq!((sound.sample_rate, sound.channels), (48_000, 2));
                sound.samples.iter().copied().step_by(2).collect::<Vec<_>>()
            }
            Piece::Picture(_) => panic!("a microphone makes sound"),
        })
        .collect();
    let rises = samples
        .windows(2)
        .filter(|pair| pair[0] < 0.0 && pair[1] >= 0.0)
        .count();
    let heard = rises as f32 / (samples.len() as f32 / 48e3);
    assert!(
        (heard - pitch).abs() < pitch / 50.0,
        "{heard} Hz is not {pitch} Hz"
    );
    let loudest = samples
        .iter()
        .fold(0_f32, |most, sample| most.max(sample.abs()));
    assert!((0.3..0.55).contains(&loudest), "it is {loudest} loud");
}

fn stream_of(change: &Change, line: LineId) -> Option<&str> {
    let mut started = change.started.iter();
    let (_, streams) = started.find(|(id, _)| *id == line)?;
    streams.first().map(String::as_str)
}

#[test]
fn both_sides_see_and_hear_each_other() {
    let (first, second) = (End::new(true), End::new(true));
    let blue = [100, 180, 90];
    let red = [110, 90, 190];
    let (face, seen_here) = first.call.add_line(wish(
        Kind::Picture,
        Direction::BOTH,
        Some(camera(blue)),
        "first",
    ));
    let (voice, heard_here) = first.call.add_line(wish(
        Kind::Sound,
        Direction::BOTH,
        Some(microphone(440.0)),
        "first",
    ));
    first.wait_for(|event| matches!(event, Event::NegotiationNeeded).then_some(()));
    // The second side has its camera ready before the offer comes.
    let (there_face, seen_there) = second.call.add_line(wish(
        Kind::Picture,
        Direction::BOTH,
        Some(camera(red)),
        "second",
    ));
    let (there_voice, heard_there) = second.call.add_line(wish(
        Kind::Sound,
        Direction::BOTH,
        Some(microphone(660.0)),
        "second",
    ));
    let (here, there) = agree(&first, &second);
    assert!(there.new_lines.is_empty(), "the lines of the page are used");
    assert_eq!(stream_of(&there, there_face), Some("first"));
    assert_eq!(stream_of(&there, there_voice), Some("first"));
    assert_eq!(stream_of(&here, face), Some("second"));
    assert_eq!(stream_of(&here, voice), Some("second"));
    assert_eq!(here.lines[0].mid, there.lines[0].mid);
    assert_eq!(here.lines[0].current, Some(Direction::BOTH));
    connect(&first, &second);
    assert_picture(&seen_there, blue);
    assert_picture(&seen_here, red);
    assert_tone(&heard_there, 440.0);
    assert_tone(&heard_here, 660.0);

    let stats = wait(|done| first.call.measure(done));
    let find = |kind: &str, name: &str| {
        let mut all = stats.iter().filter(|stat| stat.kind == kind);
        all.find_map(|stat| stat.values.iter().find(|(own, _)| *own == name))
            .map(|(_, value)| value.clone())
    };
    assert_eq!(
        find("inbound-rtp", "frameHeight"),
        Some(Value::Number(240.0))
    );
    assert_eq!(
        find("codec", "mimeType"),
        Some(Value::Text("video/VP8".into()))
    );

    // The other side is told when this one hangs up.
    first.call.close();
    second.wait_for(|event| {
        matches!(event, Event::Connection(Connected::Disconnected)).then_some(())
    });
    let start = Instant::now();
    while !(seen_here.has_ended() && heard_here.has_ended()) {
        assert!(start.elapsed() < Duration::from_secs(5), "the tracks go on");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn lines_can_come_and_go() {
    let (first, second) = (End::new(true), End::new(true));
    let grey = [90, 128, 128];
    let (line, _) = first.call.add_line(wish(
        Kind::Picture,
        Direction::SEND,
        Some(camera(grey)),
        "a",
    ));
    let (here, mut there) = agree(&first, &second);
    let (there_line, seen) = there.new_lines.pop().expect("there is a new line");
    assert_eq!(stream_of(&there, there_line), Some("a"));
    assert!(here.started.is_empty());
    assert_eq!(here.lines[0].current, Some(Direction::SEND));
    connect(&first, &second);
    assert_picture(&seen, grey);

    // Another picture without asking the other side.
    let green = [120, 80, 80];
    first.call.set_track(line, Some(Arc::new(camera(green))));
    std::thread::sleep(Duration::from_millis(500));
    assert_picture(&seen, green);

    // Now the second side sends too, through the same line and a new one.
    second
        .call
        .set_track(there_line, Some(Arc::new(camera(grey))));
    second.call.set_direction(there_line, Direction::BOTH);
    let (_, _) = second.call.add_line(wish(
        Kind::Sound,
        Direction::SEND,
        Some(microphone(500.0)),
        "b",
    ));
    first.call.set_direction(line, Direction::BOTH);
    second.wait_for(|event| matches!(event, Event::NegotiationNeeded).then_some(()));
    let (_, mut change) = agree(&second, &first);
    let (_, heard) = change.new_lines.pop().expect("there is a new line");
    assert_eq!(change.started.len(), 2);
    assert_tone(&heard, 500.0);
    assert_picture(&seen, green);

    // And the first one stops.
    first.call.set_direction(line, Direction::RECEIVE);
    let (_, change) = agree(&first, &second);
    assert_eq!(change.ended, [there_line]);
    // Without any change, there is still something to offer.
    agree(&first, &second);
}

#[test]
fn messages_go_both_ways() {
    // These only know each other by name.
    let (first, second) = (End::new(false), End::new(false));
    let settings = ChannelSettings {
        label: "chat".into(),
        protocol: "text".into(),
        is_ordered: true,
        ..ChannelSettings::default()
    };
    let chat = first.call.open_channel(settings.clone());
    // It has to wait until the channel is open.
    first.call.send_message(chat, true, b"hello".to_vec());
    let (change, _) = agree(&first, &second);
    let text = change.local[0]
        .as_ref()
        .map(|description| description.text.clone());
    assert!(text.is_some_and(|text| text.contains(".local ")));
    connect(&first, &second);
    let there = second.wait_for(|event| match event {
        Event::NewChannel(id, found, _) => {
            assert_eq!(found, settings);
            Some(id)
        }
        _ => None,
    });
    let message = |event| match event {
        Event::Message { is_text, data, .. } => Some((is_text, data)),
        _ => None,
    };
    assert_eq!(second.wait_for(message), (true, b"hello".to_vec()));
    // More than fits at once.
    let block: Vec<u8> = (0..60_000).map(|index| (index % 251) as u8).collect();
    for _ in 0..50 {
        second.call.send_message(there, false, block.clone());
    }
    for _ in 0..50 {
        assert_eq!(first.wait_for(message), (false, block.clone()));
    }
    // A second channel needs no new agreement.
    let more = first.call.open_channel(ChannelSettings::default());
    let is_open = |event| matches!(event, Event::ChannelOpen(id, _) if id == more).then_some(());
    first.wait_for(is_open);
    first.call.close_channel(chat);
    second.wait_for(|event| matches!(event, Event::ChannelClosed(id) if id == there).then_some(()));
}

#[test]
fn both_sides_may_offer_at_once() {
    let (polite, other) = (End::new(true), End::new(true));
    let (line, _) = polite.call.add_line(wish(
        Kind::Sound,
        Direction::BOTH,
        Some(microphone(400.0)),
        "p",
    ));
    other.call.add_line(wish(
        Kind::Sound,
        Direction::BOTH,
        Some(microphone(600.0)),
        "o",
    ));
    polite.offer();
    polite.set_local(DescriptionKind::Offer);
    let offer = other.offer();
    other.set_local(DescriptionKind::Offer);
    // The polite side gives its own offer up.
    let change = polite.set_remote(offer);
    assert_eq!(change.signaling, Signaling::HaveRemoteOffer);
    assert_eq!(stream_of(&change, line), Some("o"));
    let answer = polite.answer();
    let change = polite.set_local(DescriptionKind::Answer);
    assert_eq!(change.lines.len(), 1);
    other.set_remote(answer);
    connect(&polite, &other);
}

#[test]
fn nonsense_is_refused() {
    let (first, second) = (End::new(true), End::new(true));
    let is_state = |result: Result<Change, CallError>| matches!(result, Err(CallError::State(_)));
    let description = |kind, text: &str| Description {
        kind,
        text: text.into(),
    };
    assert!(is_state(
        first.try_remote(description(DescriptionKind::Answer, ""))
    ));
    assert!(is_state(
        first.try_remote(description(DescriptionKind::Rollback, ""))
    ));
    let result = first.try_remote(description(DescriptionKind::Offer, "hello"));
    assert!(
        matches!(result, Err(CallError::Text(_))),
        "{:?}",
        result.err()
    );
    assert!(wait(|done| first.call.create_answer(done)).is_err());
    assert!(wait(|done| first.call.add_candidate("candidate:1".into(), done)).is_err());
    // It still works after all that.
    first.call.open_channel(ChannelSettings::default());
    agree(&first, &second);
    connect(&first, &second);
    let bad = wait(|done| first.call.add_candidate("candidate:1 2".into(), done));
    assert!(matches!(bad, Err(CallError::Text(_))));
}

fn talk_through(ways: [Way; 2]) {
    let relays = ways.map(TestRelay::start);
    let [first, second] = relays.each_ref().map(|r| End::behind(r, relay::PASSWORD));
    let red = [110, 90, 190];
    first.call.add_line(wish(
        Kind::Picture,
        Direction::SEND,
        Some(camera(red)),
        "first",
    ));
    first.call.add_line(wish(
        Kind::Sound,
        Direction::SEND,
        Some(microphone(440.0)),
        "first",
    ));
    let (_, change) = agree(&first, &second);
    connect(&first, &second);
    for (_, track) in &change.new_lines {
        match track.kind() {
            Kind::Picture => assert_picture(track, red),
            Kind::Sound => assert_tone(track, 440.0),
        }
    }
    assert_eq!(change.new_lines.len(), 2);
    for (relay, end) in relays.iter().zip([&first, &second]) {
        let passed = relay.passed.load(std::sync::atomic::Ordering::Relaxed);
        assert!(passed > 50, "only {passed} packets went through a relay");
        let told = end.told.borrow();
        assert_eq!(told.len(), 1, "{told:?}");
        assert!(told[0].contains("typ relay"), "{told:?}");
    }
}

#[test]
fn a_call_goes_through_relays_with_packets_and_streams() {
    talk_through([Way::Udp, Way::Tcp]);
}

fn addresses_behind(relay: &TestRelay, password: &str) -> usize {
    let end = End::behind(relay, password);
    end.call.open_channel(ChannelSettings::default());
    end.offer();
    end.set_local(DescriptionKind::Offer);
    let mut count = 0;
    end.wait_for(|event| match event {
        Event::Candidate { .. } => {
            count += 1;
            None
        }
        Event::Gathering(Gathering::Complete, _) => Some(()),
        _ => None,
    });
    count
}

#[test]
fn a_relay_needs_the_right_password() {
    for way in [Way::Udp, Way::Tcp] {
        let relay = TestRelay::start(way);
        assert_eq!(addresses_behind(&relay, relay::PASSWORD), 1);
        assert_eq!(addresses_behind(&relay, "wrong"), 0);
    }
}

/// A page without a camera only gets names for the addresses of this computer.
#[test]
fn a_page_does_not_learn_the_address_behind_a_name() {
    let relay = TestRelay::start(Way::Udp);
    let first = End::new(false);
    let second = End::with(Settings {
        servers: vec![Server {
            url: relay.url.clone(),
            user: relay::USER.into(),
            password: relay::PASSWORD.into(),
        }],
        ..Settings::default()
    });
    first.call.open_channel(ChannelSettings::default());
    agree(&first, &second);
    let named = first.wait_for(|event| match event {
        Event::Candidate { candidate, .. } => Some(candidate),
        _ => None,
    });
    let add = |candidate: String| wait(|done| second.call.add_candidate(candidate, done));
    let words: Vec<_> = named.split(' ').collect();
    assert!(words[4].ends_with(".local"), "{named}");
    // What is wrong comes at each place.
    for place in [0, 1, 3, 5, 6, 7] {
        let mut words = words.clone();
        words[place] = "bad";
        let error = add(words.join(" ")).unwrap_err();
        assert_eq!(error, CallError::Text("bad address".into()));
    }
    let extended = add(format!("{named} raddr bad")).unwrap_err();
    assert_eq!(extended, CallError::Text("bad address".into()));

    // The page can also have made the relay, so that must not hear the address either.
    second.wait_for(|event| match event {
        Event::Candidate { candidate, .. } => candidate.contains("typ relay").then_some(()),
        _ => None,
    });
    add(named).unwrap();
    add("candidate:1 1 udp 1 192.0.2.77 5000 typ host".into()).unwrap();
    let end = Instant::now() + PATIENCE;
    while relay.peers.lock().unwrap().is_empty() {
        assert!(Instant::now() < end, "the relay is not used");
        std::thread::sleep(Duration::from_millis(20));
    }
    std::thread::sleep(Duration::from_secs(1));
    let told = relay.peers.lock().unwrap().clone();
    assert_eq!(told, ["192.0.2.77:5000".parse().unwrap()]);
}

#[test]
fn a_call_does_not_reach_other_services() {
    // Low ports need rights that tests do not have everywhere, so this is one from the list of known ones.
    let service = std::net::UdpSocket::bind("127.0.0.1:6697").unwrap();
    let other = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let (first, second) = (End::new(true), End::new(true));
    first.call.open_channel(ChannelSettings::default());
    let mut offer = first.offer();
    // Addresses can come in the description or later.
    offer.text += "a=candidate:1 1 udp 9 127.0.0.1 6697 typ host\r\n";
    second.set_remote(offer);
    second.answer();
    second.set_local(DescriptionKind::Answer);
    for socket in [&service, &other] {
        let port = socket.local_addr().unwrap().port();
        let candidate = format!("candidate:1 1 udp 1 127.0.0.1 {port} typ host");
        wait(|done| second.call.add_candidate(candidate, done)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(1)))
            .unwrap();
    }
    let mut buffer = [0; 2000];
    other.recv(&mut buffer).expect("a usual port is tried");
    assert!(service.recv(&mut buffer).is_err());
}

#[test]
fn a_wrong_description_leaves_room_for_the_right_one() {
    let without = |text: &str, starts: &[&str]| {
        let lines = text.split_inclusive("\r\n");
        let is_kept = |line: &&str| !starts.iter().any(|start| line.starts_with(start));
        lines.filter(is_kept).collect::<String>()
    };
    let spoil = |text: &str| {
        [
            without(text, &["a=ice-ufrag", "a=ice-pwd"]),
            without(text, &["a=fingerprint"]),
            without(text, &["a=mid"]),
            without(text, &["a=sendrecv", "a=recvonly", "a=sendonly"]),
            text[..text.find("m=").unwrap()].to_owned(),
            String::new(),
        ]
    };
    let (first, second) = (End::new(true), End::new(true));
    let red = [110, 90, 190];
    let track = Some(camera(red));
    first
        .call
        .add_line(wish(Kind::Picture, Direction::SEND, track, "first"));
    first.call.open_channel(ChannelSettings::default());
    let offer = first.offer();
    first.set_local(DescriptionKind::Offer);
    for text in spoil(&offer.text) {
        let kind = DescriptionKind::Offer;
        let error = second.try_remote(Description { kind, text }).err();
        assert!(matches!(error, Some(CallError::Text(_))), "{error:?}");
    }
    let change = second.set_remote(offer);
    let answer = second.answer();
    second.set_local(DescriptionKind::Answer);
    let mut wrong = spoil(&answer.text).to_vec();
    let start = answer.text.rfind("m=").unwrap();
    wrong.push(answer.text[..start].to_owned());
    wrong.push(answer.text.replace("a=mid:", "a=mid:x"));
    for text in wrong {
        let kind = DescriptionKind::Answer;
        let error = first.try_remote(Description { kind, text }).err();
        assert!(matches!(error, Some(CallError::Text(_))), "{error:?}");
    }
    assert_eq!(first.set_remote(answer).signaling, Signaling::Stable);
    connect(&first, &second);
    assert_picture(&change.new_lines[0].1, red);
}

#[test]
fn a_long_user_name_does_not_end_the_call() {
    let relay = TestRelay::start(Way::Udp);
    let end = End::with(Settings {
        servers: vec![Server {
            url: relay.url,
            user: "a".repeat(70_000),
            password: relay::PASSWORD.into(),
        }],
        only_relays: true,
        ..Settings::default()
    });
    end.call.open_channel(ChannelSettings::default());
    end.offer();
    end.set_local(DescriptionKind::Offer);
    end.wait_for(|event| matches!(event, Event::Gathering(Gathering::Complete, _)).then_some(()));
    end.offer();
}

/// The system says which certificates count, so this test starts itself again with another list of them.
#[test]
fn a_call_goes_through_a_relay_with_tls() {
    const LIST: &str = "SSL_CERT_FILE";
    let own = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/relay/ca.pem");
    if std::env::var_os(LIST).is_some_and(|list| list == own) {
        return talk_through([Way::Tls, Way::Tls]);
    }
    let relay = TestRelay::start(Way::Tls);
    assert_eq!(
        addresses_behind(&relay, relay::PASSWORD),
        0,
        "nobody knows it"
    );
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "a_call_goes_through_a_relay_with_tls"])
        .env(LIST, own)
        .env_remove("SSL_CERT_DIR")
        .status();
    assert!(status.unwrap().success());
}
