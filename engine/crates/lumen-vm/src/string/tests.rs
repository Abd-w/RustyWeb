use super::index::{self, CodePoints, PosIndex, Utf16};
use super::*;
use lumen_common::smuggle;

fn read_chunks(data: &[u8], chunk: usize) -> impl FnMut(&mut [u8]) -> Result<usize, ()> + '_ {
    let mut at = 0;
    move |buf| {
        let n = chunk.min(buf.len()).min(data.len() - at);
        buf[..n].copy_from_slice(&data[at..at + n]);
        at += n;
        Ok(n)
    }
}

fn from_reader(hint: usize, data: &[u8], chunk: usize) -> Utf8Str {
    Utf8Str::from_utf8_reader(hint, read_chunks(data, chunk)).unwrap()
}

#[test]
fn reader_builds_the_same_string_as_decoding() {
    let ascii = "plain ascii text\nline two";
    let s = from_reader(ascii.len(), ascii.as_bytes(), 7);
    assert_eq!((&*s, s.ascii_hint()), (ascii, true));

    let multi = "h\u{e9}llo \u{4e16}\u{754c} \u{1f600}";
    let s = from_reader(multi.len(), multi.as_bytes(), 3);
    assert_eq!((&*s, s.ascii_hint()), (multi, false));

    let s = from_reader(0, b"", 8);
    assert_eq!((&*s, s.len()), ("", 0));

    let bad = [b'a', 0xF0, 0x9F, b'b', 0xC0, 0x80, 0xFF];
    let s = from_reader(bad.len(), &bad, 2);
    assert_eq!(&*s, String::from_utf8_lossy(&bad));
}

#[test]
fn reader_survives_a_source_that_changes_size() {
    let text = "x\u{e9}".repeat(5000);
    let grown = from_reader(10, text.as_bytes(), 1000);
    assert_eq!(&*grown, text.as_str());
    let shrunk = from_reader(text.len() * 3, text.as_bytes(), 4096);
    assert_eq!(&*shrunk, text.as_str());
    let mut s = Utf8Str::from_utf8_reader(0, read_chunks(text.as_bytes(), 777)).unwrap();
    assert!(s.append_in_place("tail") || {
        s = s.concat_grown("tail");
        true
    });
    assert!(s.ends_with("tail") && s.len() == text.len() + 4);
}

#[test]
fn reader_respells_characters_above_the_smuggle_base() {
    let high = "a\u{10FFFF}b";
    let s = from_reader(high.len(), high.as_bytes(), 16);
    assert_eq!(&*s, smuggle::utf16_text_owned(high.to_string()));
    assert_ne!(&*s, high);
}

#[test]
fn reader_error_frees_the_partial_string() {
    let r = Utf8Str::from_utf8_reader(8, |_: &mut [u8]| Err::<usize, _>("eio"));
    assert_eq!(r.err(), Some("eio"));
}

#[test]
fn byte_strings_hold_any_bytes() {
    let raw: Vec<u8> = vec![0, b'a', 0xFF, 0xC0, 0x80, 0, 0xF4, 0x90, b'z', 0];
    let s = ByteStr::from(raw.clone());
    assert_eq!(s.as_bytes(), &raw[..]);
    assert_eq!((s.len(), s.ascii_hint(), s.to_str()), (raw.len(), false, None));
    assert_eq!(s, ByteStr::from_bytes(&raw));
    assert!(s != b"\0a"[..]);
    let (lo, hi) = (ByteStr::from(&b"a\0"[..]), ByteStr::from(&b"a\0\x01"[..]));
    assert!(lo < hi);
    assert_eq!(format!("{s:?}"), "b\"\\x00a\\xff\\xc0\\x80\\x00\\xf4\\x90z\\x00\"");

    let mut set = std::collections::HashSet::new();
    set.insert(s.clone());
    assert!(set.contains(&ByteStr::from(raw.clone())));
    assert!(!set.contains(&ByteStr::from(&raw[1..])));

    // Appends and concatenations keep NULs and invalid bytes.
    let mut acc = ByteStr::from(&b"\0"[..]).concat_grown(&[0xFF]);
    assert!(acc.append_in_place(&[0, 0x80]));
    assert_eq!(acc.as_bytes(), &[0, 0xFF, 0, 0x80]);
    let ascii = ByteStr::from_reader(4, read_chunks(b"ab\0c", 3)).unwrap();
    assert!(ascii.ascii_hint() && ascii.as_bytes() == b"ab\0c");
    let bin = ByteStr::from_reader(2, read_chunks(&[0xFE, 0, 0xFF], 1)).unwrap();
    assert!(!bin.ascii_hint() && bin.as_bytes() == [0xFE, 0, 0xFF]);
}

#[test]
fn byte_strings_concatenate_through_cons_and_views() {
    let long: Vec<u8> = (0..300u32).map(|i| (i * 7) as u8).collect();
    let a = ByteStr::from(long.clone());
    let b = ByteStr::from(&[0u8, 0xFF, 0][..]);
    let c = ByteStr::join(&a, &b);
    assert!(c.is_cons() && c.len() == 303);
    assert_eq!(&c[298..], &[long[298], long[299], 0, 0xFF, 0]);
    let all = ByteStr::concat_all(&[&a, &b, &b]);
    assert!(all.is_cons() && all.len() == 306 && all.ends_with(&[0, 0xFF, 0, 0, 0xFF, 0]));
    let short = ByteStr::concat_all(&[&b, &b]);
    assert!(!short.is_cons() && short.as_bytes() == [0, 0xFF, 0, 0, 0xFF, 0]);
    let piece = c.sub(&c[100..200]);
    assert!(piece.is_view() && piece.as_bytes() == &long[100..200]);
    drop((a, c));
    assert_eq!(piece.as_bytes(), &long[100..200]);
}

#[test]
fn append_in_place_only_when_unique() {
    let mut s = Utf8Str::from("ab").concat_grown("c");
    let p = s.as_str().as_ptr();
    assert!(s.append_in_place("d") && s.as_str().as_ptr() == p && &*s == "abcd");
    let other = s.clone();
    assert_eq!(s.strong_count(), 2);
    assert!(!s.append_in_place("e"), "a shared string is never written");
    assert_eq!(&*other, "abcd");
    drop(other);
    assert!(s.append_in_place("e") && &*s == "abcde");
    // Exactly sized strings have no room.
    let mut exact = Utf8Str::from("xyz");
    assert!(!exact.append_in_place("w"));
    // The ASCII hint follows the appended bytes.
    assert!(s.ascii_hint());
    assert!(s.append_in_place("\u{e9}") && !s.ascii_hint());
}

#[test]
fn views_share_and_compact() {
    let text: String = (0..200)
        .map(|i| format!("line number {i:04} of the long list é\n"))
        .collect();
    let root = Utf8Str::from(text.as_str());
    let lines: Vec<Utf8Str> = root.split('\n').map(|l| root.sub(l)).collect();
    assert!(lines[3].is_view() && &*lines[3] == "line number 0003 of the long list é");
    // A view of a view is a view of the root.
    let mid = lines[3].sub(&lines[3][2..]);
    assert!(mid.is_view() && &*mid == "ne number 0003 of the long list é");
    // Short pieces are copies; the whole string is the string itself.
    assert!(!lines[3].sub(&lines[3][..4]).is_view());
    assert!(Utf8Str::ptr_eq(&root.sub(&root), &root));
    // An append never writes into the root.
    let mut s = lines[5].clone();
    drop(lines[5].clone());
    assert!(!s.append_in_place("x"));
    s = s.concat_grown("x");
    assert!(s.ends_with("éx") && &*lines[6] == "line number 0006 of the long list é");
    // Only views left, covering little: compaction copies them out and frees the root.
    let keep = [lines[7].clone(), mid.clone(), lines[4].clone()];
    drop(lines);
    drop(root);
    let (_, views, bytes) = view_stats();
    assert_eq!((views, bytes), (3, text.len()));
    let used: usize = keep.iter().map(|k| k.len()).sum();
    assert_eq!(compact_views(), text.len() - used);
    assert_eq!(&*keep[0], "line number 0007 of the long list é");
    assert_eq!(&*keep[1], "ne number 0003 of the long list é");
    assert_eq!(&*keep[2], "line number 0004 of the long list é");
    assert_eq!(view_stats().1, 3);
    drop(keep);
    drop(mid);
    drop(s);
    assert_eq!(view_stats(), (0, 0, 0));
}

#[test]
fn views_extend_to_the_front() {
    let text = format!("x bound bound {}", "f".repeat(300));
    let root = Utf8Str::from(text.as_str());
    let tail = root.sub(&root[8..]);
    let ext = tail.view_extend_front("bound ").unwrap();
    assert!(ext.is_view() && *ext == text[2..]);
    assert!(tail.view_extend_front("other ").is_none());
    assert!(root.view_extend_front("x").is_none(), "only views extend");
}

fn long(c: char, n: usize) -> Utf8Str {
    Utf8Str::from(c.to_string().repeat(n))
}

#[test]
fn long_concatenations_stay_lazy_and_flatten_once() {
    let (a, b) = (long('a', 200), long('b', 100));
    let c = Utf8Str::join(&a, &b);
    assert!(c.is_cons() && c.len() == 300 && c.ascii_hint());
    assert!(c.core().cap_word() & ASCII_HINT == 0, "the optimizing tier must not see the hint");
    assert_eq!(a.strong_count(), 2, "operands stay shared with the node");
    let first = c.as_str().as_ptr();
    assert_eq!(&c[198..202], "aabb");
    assert_eq!(c.as_str().as_ptr(), first, "flattened in place, once");
    assert_eq!(a.strong_count(), 1, "flattening releases the operands");
    let short = Utf8Str::join(&long('x', 10), &long('y', 10));
    assert!(!short.is_cons());
}

#[test]
fn a_million_deep_chain_flattens_and_drops_without_recursion() {
    let mut s = long('x', 300);
    let piece = Utf8Str::from("ab");
    for _ in 0..1_000_000 {
        s = Utf8Str::join(&s, &piece);
    }
    assert_eq!(s.len(), 300 + 2_000_000);
    assert!(s.starts_with("xxx") && &s[298..304] == "xxabab" && s.ends_with("abab"));
    let mut t = long('y', 300);
    for _ in 0..1_000_000 {
        t = Utf8Str::join(&piece, &t);
    }
    drop(t);
    // A byte chain that is never read is dropped iteratively too.
    let mut b = ByteStr::from(vec![0u8; 300]);
    let tail = ByteStr::from(&[0xFFu8][..]);
    for _ in 0..1_000_000 {
        b = ByteStr::join(&b, &tail);
    }
    assert!(b.is_cons());
    drop(b);
}

#[test]
fn views_of_a_concatenation_read_its_flat_bytes() {
    let c = Utf8Str::join(&long('a', 200), &long('b', 200));
    let piece = c.sub(&c[190..260]);
    assert!(piece.is_view() && piece.len() == 70);
    drop(c);
    assert_eq!(&piece[8..14], "aabbbb");
}

#[test]
fn smuggled_surrogates_join_across_a_lazy_seam() {
    let high = Utf8Str::from(smuggle::utf16_from_units(&[0xD83D]));
    let low = Utf8Str::from(smuggle::utf16_from_units(&[0xDE00]));
    let pad = long('p', 300);
    let left = Utf8Str::join(&pad, &high);
    let right = Utf8Str::join(&low, &pad);
    assert!(left.last_high() && right.first_low());
    assert!(Utf8Str::cons(&left, &right).is_none());
    let joined = Utf8Str::join(&left, &right);
    assert_eq!(smuggle::utf16_unit_len(&joined), 602);
    assert_eq!(joined.chars().filter(|&c| c == '\u{1F600}').count(), 1);
    let apart = Utf8Str::join(&left, &long('q', 5));
    assert!(apart.is_cons() && !apart.last_high());
    let parts = [&pad, &high, &low, &pad];
    assert!(Utf8Str::concat_all(&parts).is_none());
    let ok = Utf8Str::concat_all(&[&pad, &high, &pad]).unwrap();
    assert_eq!(ok.len(), 604);
}

#[test]
fn utf8_layer_round_trips_smuggled_surrogates() {
    // Lone surrogates, a real pair, and a character of the smuggle range (spelled as a pair).
    let units = [0x61, 0xD800, 0x62, 0xDFFF, 0xD83D, 0xDE00, 0xDBFF, 0xDFFF, 0xDC00];
    let text = smuggle::utf16_from_units(&units);
    let s = Utf8Str::from(text.as_str());
    assert_eq!(smuggle::utf16_units(&s), units);
    assert!(!s.ascii_hint());
    // The reader takes external UTF-8: a real character of the smuggle range is respelled.
    let r = from_reader(text.len(), text.as_bytes(), 3);
    assert_eq!(&*r, smuggle::utf16_text_owned(text.clone()));
    // Through append, views and concatenation.
    let mut acc = Utf8Str::from("").concat_grown(&text);
    assert!(acc.append_in_place(&text));
    assert_eq!(smuggle::utf16_units(&acc), [&units[..], &units[..]].concat());
    let big = Utf8Str::from(text.repeat(40));
    let piece = big.sub(&big[text.len()..text.len() * 3]);
    assert!(piece.is_view());
    assert_eq!(smuggle::utf16_units(&piece), [&units[..], &units[..]].concat());
    // Halves of a pair joined in either form give the canonical character.
    let (hi, lo) = (smuggle::utf16_from_units(&[0xD834]), smuggle::utf16_from_units(&[0xDF06]));
    assert!(needs_join_fixup(&hi, &lo));
    assert_eq!(concat(&hi, &lo), "\u{1D306}");
    let joined = Utf8Str::join(&Utf8Str::from(hi.as_str()), &Utf8Str::from(lo.as_str()));
    assert_eq!(&*joined, "\u{1D306}");
    assert_eq!(plain_utf8("\u{1D306}".as_bytes()), Some("\u{1D306}"));
    assert_eq!(plain_utf8(hi.as_bytes()), None);
    assert_eq!(plain_utf8(&[0xFF]), None);
}

fn check_utf16(s: &str) {
    let units = smuggle::utf16_units(s);
    let ix = PosIndex::<Utf16>::new(s);
    assert_eq!(ix.len, units.len());
    assert_eq!(index::unit_len::<Utf16>(s), units.len());
    // Forward, backward and strided lookups all agree with the UTF-16 copy.
    let order: Vec<usize> = (0..units.len())
        .chain((0..units.len()).rev())
        .chain((0..units.len()).step_by(37))
        .collect();
    for t in order {
        let (b, mid) = ix.locate(s, t);
        assert_eq!(index::utf16_unit_at_pos(s, b, mid), units[t], "unit {t}");
        assert_eq!((b, mid), index::locate_scan::<Utf16>(s, t));
        assert_eq!(ix.unit_at(s, t), Some(units[t]));
        assert_eq!(ix.unit_at(s, t + 1), units.get(t + 1).copied());
        if !mid {
            assert_eq!(ix.unit_of_byte(s, b), t);
            assert_eq!(index::unit_of_byte_scan::<Utf16>(s, b), t);
        }
    }
    assert_eq!(ix.locate(s, units.len()), (s.len(), false));
    assert_eq!(ix.unit_of_byte(s, s.len()), units.len());
}

#[test]
fn utf16_index_matches_utf16_copy() {
    check_utf16("");
    check_utf16("abc");
    check_utf16(&"a".repeat(300));
    let mixed: String = (0..2000)
        .map(|i| match i % 97 {
            3 => "é".to_string(),
            10 => "中".to_string(),
            20 => "😀".to_string(),
            30 => smuggle::utf16_from_units(&[0xD800]),
            40 => smuggle::utf16_from_units(&[0xDFFF]),
            _ => ((b'a' + (i % 26) as u8) as char).to_string(),
        })
        .collect();
    check_utf16(&mixed);
    check_utf16(&"😀".repeat(200));
    check_utf16(&format!("{}😀{}", "x".repeat(63), "y".repeat(100)));
    check_utf16(&format!("{}😀", "x".repeat(127)));
}

fn check_code_points(s: &str) {
    let cps: Vec<u32> = smuggle::code_points(s).collect();
    let ix = PosIndex::<CodePoints>::new(s);
    assert_eq!(ix.len, cps.len());
    assert_eq!(index::unit_len::<CodePoints>(s), smuggle::count_code_points(s));
    for t in (0..cps.len()).chain((0..cps.len()).rev()) {
        let (b, mid) = ix.locate(s, t);
        assert!(!mid);
        assert_eq!(b, smuggle::code_point_offset(s, t));
        assert_eq!(ix.code_point_at(s, t), Some(cps[t]), "code point {t}");
        assert_eq!(ix.unit_of_byte(s, b), t);
    }
    assert_eq!(ix.code_point_at(s, cps.len()), None);
    assert_eq!(ix.locate(s, cps.len()), (s.len(), false));
}

#[test]
fn code_point_index_matches_code_points() {
    check_code_points("");
    check_code_points(&"a".repeat(130));
    let mut mixed = String::new();
    for i in 0..1500u32 {
        match i % 89 {
            3 => mixed.push('é'),
            10 => mixed.push('中'),
            20 => mixed.push('😀'),
            30 => {
                smuggle::push_code_point(&mut mixed, 0xD800);
            }
            40 => {
                smuggle::push_code_point(&mut mixed, 0x10FFFF);
            }
            50 => {
                smuggle::push_code_point(&mut mixed, 0x10F000);
            }
            _ => mixed.push((b'a' + (i % 26) as u8) as char),
        }
    }
    check_code_points(&mixed);
}

#[test]
fn cached_hash_and_equality_ignore_the_representation() {
    let body: Vec<u8> = (0..400u32).map(|i| (i % 251) as u8).collect();
    let flat = ByteStr::from(body.clone());
    let rope = ByteStr::join(&ByteStr::from(&body[..300]), &ByteStr::from(&body[300..]));
    let deep = ByteStr::concat_all(&[
        &ByteStr::from(&body[..260]),
        &ByteStr::from(&body[260..330]),
        &ByteStr::from(&body[330..]),
    ]);
    let holder = ByteStr::from([&b"xx"[..], &body].concat());
    let view = holder.sub(&holder[2..]);
    assert!(rope.is_cons() && deep.is_cons() && view.is_view());
    // Equality of unflattened ropes, before any hash is known.
    assert!(rope == deep && rope == flat && view == rope);
    let h = flat.cached_hash();
    assert_ne!(h, 0);
    assert_eq!((rope.cached_hash(), deep.cached_hash(), view.cached_hash()), (h, h, h));
    // Cached, and a known different hash short-cuts inequality.
    assert_eq!(flat.cached_hash(), h);
    let mut other = body.clone();
    other[399] ^= 1;
    let other = ByteStr::from(other);
    assert!(other.cached_hash() != h && other != flat);
    // An append in place invalidates the cached hash.
    let mut acc = ByteStr::from(&b"abc"[..]).concat_grown(b"d");
    let before = acc.cached_hash();
    assert!(acc.append_in_place(b"e"));
    assert_eq!(acc.cached_hash(), ByteStr::from(&b"abcde"[..]).cached_hash());
    assert_ne!(acc.cached_hash(), before);
    // The UTF-8 layer shares it.
    let u = Utf8Str::join(&long('a', 200), &long('b', 200));
    assert_eq!(u.cached_hash(), Utf8Str::from(u.as_str().to_string()).cached_hash());
    assert_eq!(u.cached_hash(), ByteStr::from(u.as_bytes()).cached_hash());
    // `std::hash::Hash` of a ByteStr is its cached hash; a HashMap finds rope keys by content.
    let mut map = std::collections::HashMap::new();
    map.insert(rope.clone(), 1);
    assert_eq!(map.get(&flat), Some(&1));
    assert_eq!(map.get(&view), Some(&1));
}
