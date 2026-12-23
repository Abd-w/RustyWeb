//! Words in languages that are written without spaces: Chinese, Japanese, Thai, Lao, Khmer and
//! Burmese.
//!
//! ICU4X takes the longest word of its dictionary at each place, which is often wrong. This finds
//! the words as ICU does, and with it other browsers, in the dictionaries of ICU4X.

use icu_collections::char16trie::{Char16TrieIterator, TrieResult};
use icu_provider::prelude::*;
use icu_segmenter::provider::{
    Baked, SegmenterDictionaryAutoV1, SegmenterDictionaryExtendedV1, UCharDictionaryBreakData,
};

#[derive(Clone, Copy, PartialEq)]
enum Script {
    ChineseOrJapanese,
    Thai,
    Lao,
    Khmer,
    Burmese,
}

impl Script {
    fn of(c: char) -> Option<Script> {
        match c {
            ..='\u{e00}' => None,
            '\u{e01}'..='\u{e3a}' | '\u{e40}'..='\u{e4e}' => Some(Script::Thai),
            '\u{e81}'..='\u{ebd}' | '\u{ec0}'..='\u{ece}' | '\u{edc}'..='\u{edf}' => {
                Some(Script::Lao)
            }
            '\u{1780}'..='\u{17d3}' | '\u{17d7}' | '\u{17dc}' | '\u{17dd}' => Some(Script::Khmer),
            '\u{1000}'..='\u{103f}'
            | '\u{1050}'..='\u{108f}'
            | '\u{109a}'..='\u{109f}'
            | '\u{a9e0}'..='\u{a9ef}'
            | '\u{a9fa}'..='\u{a9fe}'
            | '\u{aa60}'..='\u{aa7f}' => Some(Script::Burmese),
            '\u{2e80}'..='\u{2fd5}'
            | '\u{3005}'
            | '\u{3007}'
            | '\u{3021}'..='\u{3029}'
            | '\u{3038}'..='\u{303b}'
            | '\u{3041}'..='\u{3096}'
            | '\u{309d}'..='\u{309f}'
            | '\u{30a1}'..='\u{30fa}'
            | '\u{30fc}'..='\u{30ff}'
            | '\u{31f0}'..='\u{31ff}'
            | '\u{3400}'..='\u{4dbf}'
            | '\u{4e00}'..='\u{9fff}'
            | '\u{f900}'..='\u{fad9}'
            | '\u{ff66}'..='\u{ff9d}'
            | '\u{1b000}'..='\u{1b167}'
            | '\u{20000}'..='\u{323af}' => Some(Script::ChineseOrJapanese),
            _ => None,
        }
    }

    /// Whether a word can start with `c`.
    fn can_start(self, c: char) -> bool {
        match self {
            Script::ChineseOrJapanese => true,
            Script::Thai => matches!(c, '\u{e01}'..='\u{e2e}' | '\u{e40}'..='\u{e44}'),
            Script::Lao => {
                matches!(c, '\u{e81}'..='\u{eae}' | '\u{edc}' | '\u{edd}' | '\u{ec0}'..='\u{ec4}')
            }
            Script::Khmer => matches!(c, '\u{1780}'..='\u{17b3}'),
            Script::Burmese => matches!(c, '\u{1000}'..='\u{102a}'),
        }
    }

    /// Whether a word can end with `c`: not with a vowel that is written before its consonant.
    fn can_end(self, c: char) -> bool {
        match self {
            Script::Thai => !matches!(c, '\u{e31}' | '\u{e40}'..='\u{e44}'),
            Script::Lao => !matches!(c, '\u{ec0}'..='\u{ec4}'),
            Script::Khmer => c != '\u{17d2}',
            Script::ChineseOrJapanese | Script::Burmese => true,
        }
    }

    /// Whether `c` belongs to the letter before it.
    fn is_mark(self, c: char) -> bool {
        match self {
            Script::ChineseOrJapanese => false,
            Script::Thai => matches!(c, '\u{e31}' | '\u{e34}'..='\u{e3a}' | '\u{e47}'..='\u{e4e}'),
            Script::Lao => matches!(c, '\u{eb1}' | '\u{eb4}'..='\u{ebc}' | '\u{ec8}'..='\u{ece}'),
            Script::Khmer => matches!(c, '\u{17b4}'..='\u{17d3}' | '\u{17dd}'),
            Script::Burmese => matches!(c,
                '\u{102b}'..='\u{103e}' | '\u{1056}'..='\u{1059}' | '\u{105e}'..='\u{1060}' | '\u{1062}'..='\u{1064}'
                | '\u{1067}'..='\u{106d}' | '\u{1071}'..='\u{1074}' | '\u{1082}'..='\u{108d}' | '\u{108f}'
                | '\u{109a}'..='\u{109d}' | '\u{a9e5}' | '\u{aa7b}'..='\u{aa7d}'),
        }
    }

    fn dictionary(self) -> Dictionary {
        fn load<M: DataMarker<DataStruct = UCharDictionaryBreakData<'static>>>(
            name: &'static str,
        ) -> Dictionary
        where
            Baked: DataProvider<M>,
        {
            let id = DataIdentifierBorrowed::for_marker_attributes(
                DataMarkerAttributes::from_str_or_panic(name),
            );
            let loaded = Baked.load(DataRequest {
                id,
                ..Default::default()
            });
            let words = loaded.ok().and_then(|loaded| loaded.payload.get_static());
            Dictionary(Char16TrieIterator::new(
                &words.expect("the data of the program").trie_data,
            ))
        }
        match self {
            Script::ChineseOrJapanese => load::<SegmenterDictionaryAutoV1>("cjdict"),
            Script::Thai => load::<SegmenterDictionaryExtendedV1>("thaidict"),
            Script::Lao => load::<SegmenterDictionaryExtendedV1>("laodict"),
            Script::Khmer => load::<SegmenterDictionaryExtendedV1>("khmerdict"),
            Script::Burmese => load::<SegmenterDictionaryExtendedV1>("burmesedict"),
        }
    }
}

struct Dictionary(Char16TrieIterator<'static>);

impl Dictionary {
    /// Calls `found` with the length and the rarity of each word that `text` starts with, the
    /// shortest first. Gives how many characters it looked at.
    fn words(&self, text: &[char], mut found: impl FnMut(usize, u32)) -> usize {
        let mut state = self.0.clone();
        for (n, c) in text.iter().enumerate() {
            let result = state.next(*c);
            if let TrieResult::FinalValue(rarity) | TrieResult::Intermediate(rarity) = result {
                found(n + 1, rarity as u32);
            }
            if matches!(result, TrieResult::NoMatch | TrieResult::FinalValue(_)) {
                return n + 1;
            }
        }
        text.len()
    }
}

/// Puts the boundaries inside of the parts of `text` in these languages where the words end.
/// `ends` are all boundaries of the text, each with whether a word is before it.
pub(super) fn split(text: &[u16], ends: Vec<(usize, bool)>) -> Vec<(usize, bool)> {
    if text.iter().all(|&unit| unit < 0xe00) {
        return ends;
    }
    let mut result = Vec::with_capacity(ends.len());
    let mut ends = ends.into_iter().peekable();
    let mut chars = char::decode_utf16(text.iter().copied())
        .map(|c| c.unwrap_or('\0'))
        .peekable();
    let mut at = 0;
    // One part in one language, and where each of its characters ends.
    let mut part = Vec::new();
    let mut places = Vec::new();
    while let Some(c) = chars.next() {
        let start = at;
        at += c.len_utf16();
        let Some(script) = Script::of(c) else {
            continue;
        };
        part.clear();
        places.clear();
        part.push(c);
        places.push(at);
        while let Some(c) = chars.next_if(|c| Script::of(*c) == Some(script) || is_voice_mark(*c)) {
            at += c.len_utf16();
            if is_voice_mark(c) {
                // The dictionary has the letter with its mark as one character.
                if let [composed] = lumen_common::unicode_norm_impl::compose(&[
                    part[part.len() - 1] as u32,
                    c as u32,
                ])[..]
                {
                    *part.last_mut().unwrap() = char::from_u32(composed).unwrap_or(c);
                }
                *places.last_mut().unwrap() = at;
            } else {
                part.push(c);
                places.push(at);
            }
        }
        while let Some(end) = ends.next_if(|(end, _)| *end <= start) {
            result.push(end);
        }
        while ends.next_if(|(end, _)| *end < at).is_some() {}
        let words = match script {
            Script::ChineseOrJapanese => likely_words(&part),
            _ => following_words(&part, script),
        };
        result.extend(
            words
                .into_iter()
                .map(|to| (places[to - 1], true))
                .filter(|(end, _)| *end < at),
        );
        if let Some((_, is_word)) = ends.peek_mut().filter(|(end, _)| *end == at) {
            *is_word = true;
        }
    }
    result.extend(ends);
    result
}

fn is_voice_mark(c: char) -> bool {
    matches!(c, '\u{3099}' | '\u{309a}')
}

/// Where the words of a Chinese or Japanese text end: the way through it with the least rare words.
fn likely_words(text: &[char]) -> Vec<usize> {
    /// The longest word that is looked for.
    const LONGEST: usize = 20;
    /// How rare a character is that is no word in the dictionary.
    const UNKNOWN: u32 = 255;
    /// How rare a word in Katakana is that is not in the dictionary, by its length.
    const KATAKANA: [u32; 9] = [8192, 984, 408, 240, 204, 252, 300, 372, 480];
    let is_katakana = |c: char| matches!(c, '\u{30a1}'..='\u{30fa}' | '\u{30fc}'..='\u{30fe}' | '\u{ff66}'..='\u{ff9f}');

    let dictionary = Script::ChineseOrJapanese.dictionary();
    // For each place, how rare the words up to it are together, and where the last one starts.
    let mut best = vec![(u32::MAX, 0); text.len() + 1];
    best[0].0 = 0;
    let mut in_katakana = false;
    for from in 0..text.len() {
        let before = best[from].0;
        let rest = &text[from..text.len().min(from + LONGEST)];
        let mut word = |length: usize, rarity: u32| {
            let sum = before.saturating_add(rarity);
            if sum < best[from + length].0 {
                best[from + length] = (sum, from);
            }
        };
        let mut single = false;
        dictionary.words(rest, |length, rarity| {
            word(length, rarity);
            single |= length == 1;
        });
        if !single {
            word(1, UNKNOWN);
        }
        // Words from other languages, which are seldom in the dictionary.
        let katakana = is_katakana(text[from]);
        if katakana && !in_katakana {
            let length = rest.iter().take_while(|c| is_katakana(**c)).count();
            if length < LONGEST {
                word(length, KATAKANA.get(length).copied().unwrap_or(KATAKANA[0]));
            }
        }
        in_katakana = katakana;
    }
    let mut ends = Vec::new();
    let mut at = text.len();
    while at > 0 {
        ends.push(at);
        at = best[at].1;
    }
    ends.reverse();
    ends
}

/// Where the words of a Thai, Lao, Khmer or Burmese text end: at each place the longest word that
/// other words of the dictionary can follow.
fn following_words(text: &[char], script: Script) -> Vec<usize> {
    /// A word shorter than this takes what follows with it, if that is not in the dictionary.
    const SHORT: usize = 3;
    // Too short for two words.
    if text.len() < 4 || (script == Script::Thai && text.len() == 4) {
        return Vec::new();
    }
    let dictionary = script.dictionary();
    // The ends of the words from a place, the longest first, and how many characters fit.
    let words = |from: usize| {
        let mut ends = Vec::new();
        let looked_at = dictionary.words(&text[from..], |length, _| ends.push(from + length));
        ends.reverse();
        (ends, looked_at)
    };
    let mut result = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let (candidates, _) = words(start);
        let mut end = candidates.first().copied().unwrap_or(start);
        if candidates.len() > 1 && end < text.len() {
            // The longest with two words after it, or else the shortest with one after it.
            for &first in &candidates {
                let (second, _) = words(first);
                if second.is_empty() {
                    continue;
                }
                end = first;
                if second[0] == text.len()
                    || second.iter().any(|&second| !words(second).0.is_empty())
                {
                    break;
                }
            }
        }
        if end < text.len() && end - start < SHORT {
            let (next, looked_at) = words(end);
            if next.is_empty() && (end == start || looked_at < SHORT) {
                // Go on to where a word of the dictionary can start.
                end += 1;
                while end < text.len()
                    && !(script.can_end(text[end - 1])
                        && script.can_start(text[end])
                        && !words(end).0.is_empty())
                {
                    end += 1;
                }
            }
        }
        while end < text.len() && script.is_mark(text[end]) {
            end += 1;
        }
        // Thai signs for an abbreviation and for a repetition.
        if script == Script::Thai && end < text.len() && words(end).0.is_empty() {
            let is_sign = |c: char| matches!(c, '\u{e2f}' | '\u{e46}');
            if text[end] == '\u{e2f}' && !is_sign(text[end - 1]) {
                end += 1;
            }
            if text.get(end) == Some(&'\u{e46}') && text[end - 1] != '\u{e46}' {
                end += 1;
            }
        }
        result.push(end);
        start = end;
    }
    result
}
