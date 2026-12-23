//! `Intl.Segmenter`. The boundaries come from ICU4X.

use std::cell::{Cell, OnceCell};
use std::rc::Rc;

use icu_locale_core::{LanguageIdentifier, Locale};
use icu_segmenter::options::{SentenceBreakOptions, WordBreakOptions};
use icu_segmenter::{GraphemeClusterSegmenter, SentenceSegmenter, WordSegmenter};

use super::service::{
    brand_slot, get_option, install_supported_locales, instance_proto, read_locale_matcher,
    resolve_locale,
};
use super::{
    ab, arg, canonicalize_locale_list, get_options_object as coerce_options, make_service,
};
use crate::interpreter::Interp;
use crate::lstr::LStr;
use crate::value::{set_builtin, set_data, Callable, Gc, Object, Property, Value};

/// The prototypes of what `segment` gives, and of its iterators.
const SEGMENTS: &str = "%IntlSegmentsPrototype%";
const SEGMENT_ITERATOR: &str = "%IntlSegmentIteratorPrototype%";

pub fn install(it: &mut Interp, ns: &Gc) {
    let (ctor, proto) = make_service(it, ns, "Segmenter", 0, construct);
    install_supported_locales(it, &ctor);
    it.def_method(&proto, "segment", 1, |i, this, a| {
        segment(i, &this, &arg(a, 0))
    });
    it.def_method(&proto, "resolvedOptions", 0, resolved_options);
    install_segments(it);
}

fn construct(i: &mut Interp, _t: Value, a: &[Value]) -> Result<Value, Value> {
    if !i.flags.constructing {
        return Err(i.make_error("TypeError", "Intl.Segmenter requires 'new'"));
    }
    let requested = canonicalize_locale_list(i, &arg(a, 0))?;
    let options = coerce_options(i, &arg(a, 1))?;
    read_locale_matcher(i, &options)?;
    let granularity = get_option(
        i,
        &options,
        "granularity",
        &["grapheme", "word", "sentence"],
        Some("grapheme"),
    )?
    .unwrap();
    let resolved = resolve_locale(i, &requested, &[]);
    let obj = i.new_object();
    if let Some(proto) = instance_proto(i, "Intl.Segmenter")? {
        obj.borrow_mut().proto = Some(proto);
    }
    set_builtin(&obj, "__sg", Value::Bool(true));
    set_builtin(&obj, "__sg_locale", Value::from_string(resolved.locale));
    set_builtin(&obj, "__sg_granularity", Value::from_string(granularity));
    Ok(Value::Obj(obj))
}

/// The text of a Segments object and of its iterators.
pub(crate) struct Segments {
    text: LStr,
    granularity: Granularity,
    /// The language whose rules apply.
    language: LanguageIdentifier,
    /// Where the segments end, found when a script first asks for one.
    ends: OnceCell<Vec<End>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Granularity {
    Grapheme,
    Word,
    Sentence,
}

struct End {
    /// The position in UTF-16 units, as scripts see it.
    unit: u32,
    /// The position in the text as the engine stores it.
    byte: u32,
    /// Whether the segment before it is a word or a number.
    word_like: bool,
}

impl Segments {
    fn ends(&self) -> &[End] {
        self.ends.get_or_init(|| {
            let units = crate::jstr::units(&self.text);
            let mut from = 0;
            let mut byte = 0;
            let ends = boundaries(&units, self.granularity, &self.language);
            let ends = ends.into_iter().filter(|(unit, _)| *unit != 0);
            ends.map(|(unit, word_like)| {
                byte += stored_len(&units[from..unit]);
                from = unit;
                End {
                    unit: unit as u32,
                    byte: byte as u32,
                    word_like,
                }
            })
            .collect()
        })
    }

    /// The Segment Data object of the segment at `index` in [`Self::ends`].
    fn data(&self, i: &mut Interp, index: usize) -> Option<Value> {
        let ends = self.ends();
        let end = ends.get(index)?;
        let (unit, byte) = index
            .checked_sub(1)
            .map_or((0, 0), |before| (ends[before].unit, ends[before].byte));
        let data = i.new_object();
        let segment = self
            .text
            .sub(&self.text.as_str()[byte as usize..end.byte as usize]);
        set_data(&data, "segment", Value::Str(segment));
        set_data(&data, "index", Value::Num(unit as f64));
        set_data(&data, "input", Value::Str(self.text.clone()));
        if self.granularity == Granularity::Word {
            set_data(&data, "isWordLike", Value::Bool(end.word_like));
        }
        Some(Value::Obj(data))
    }
}

/// How many bytes the engine stores `units` in. A lone surrogate takes the four of its stand-in.
fn stored_len(units: &[u16]) -> usize {
    char::decode_utf16(units.iter().copied())
        .map(|c| c.map_or(4, char::len_utf8))
        .sum()
}

/// Where the segments of `text` end, and whether each is a word. The first can be 0.
fn boundaries(
    text: &[u16],
    granularity: Granularity,
    language: &LanguageIdentifier,
) -> Vec<(usize, bool)> {
    const DATA: &str = "the data of the program";
    match granularity {
        Granularity::Grapheme => GraphemeClusterSegmenter::new()
            .segment_utf16(text)
            .map(|at| (at, false))
            .collect(),
        Granularity::Word => {
            let mut options = WordBreakOptions::default();
            options.content_locale = Some(language);
            let words = WordSegmenter::try_new_for_non_complex_scripts(options).expect(DATA);
            let mut from = 0;
            let ends = words
                .as_borrowed()
                .segment_utf16(text)
                .iter_with_word_type()
                .map(|(at, kind)| {
                    // ICU4X goes by the last character, which is not the letter in "e\u{301}".
                    let mut letters = char::decode_utf16(text[from..at].iter().copied()).flatten();
                    from = at;
                    (at, kind.is_word_like() || letters.any(char::is_alphabetic))
                });
            super::dictionary_words::split(text, ends.collect())
        }
        Granularity::Sentence => {
            let mut options = SentenceBreakOptions::default();
            options.content_locale = Some(language);
            let sentences = SentenceSegmenter::try_new(options).expect(DATA);
            let ends = sentences.as_borrowed().segment_utf16(text);
            ends.map(|at| (at, false)).collect()
        }
    }
}

fn segment(i: &mut Interp, this: &Value, input: &Value) -> Result<Value, Value> {
    let o = brand_slot(i, this, "__sg")?;
    let slot = |name: &str| match o.borrow().props.get(name).map(|p| p.value()) {
        Some(Value::Str(text)) => text,
        _ => LStr::from(""),
    };
    let granularity = match slot("__sg_granularity").as_str() {
        "word" => Granularity::Word,
        "sentence" => Granularity::Sentence,
        _ => Granularity::Grapheme,
    };
    let locale = slot("__sg_locale").as_str().parse::<Locale>();
    let language = locale.map_or(LanguageIdentifier::UNKNOWN, |locale| locale.id);
    let text = ab(i.to_string(input))?;
    let segments = Segments {
        text,
        granularity,
        language,
        ends: OnceCell::new(),
    };
    let object = Object::new(i.extra_protos.get(SEGMENTS).cloned());
    object.borrow_mut().call = Callable::Segments(Rc::new(segments));
    Ok(Value::Obj(object))
}

fn install_segments(it: &mut Interp) {
    let segments = Object::new(Some(it.object_proto.clone()));
    it.def_method(&segments, "containing", 1, containing);
    if let Some(symbol) = it.iterator_sym.clone() {
        let iterate = it.make_native("[Symbol.iterator]", 0, iterate);
        let key = Interp::sym_key(&symbol);
        segments
            .borrow_mut()
            .props
            .insert(key, Property::builtin(Value::Obj(iterate)));
    }
    it.extra_protos.insert(SEGMENTS, segments);
    let iterator = Object::new(it.extra_protos.get("%IteratorPrototype%").cloned());
    it.def_method(&iterator, "next", 0, next);
    crate::builtins::set_to_string_tag(it, &iterator, "Segmenter String Iterator");
    it.extra_protos.insert(SEGMENT_ITERATOR, iterator);
}

fn segments_of(i: &mut Interp, this: &Value) -> Result<Rc<Segments>, Value> {
    if let Some(object) = this.as_obj() {
        if let Callable::Segments(segments) = &object.borrow().call {
            return Ok(segments.clone());
        }
    }
    Err(i.make_error(
        "TypeError",
        "method called on an object that is not a Segments object",
    ))
}

fn containing(i: &mut Interp, this: Value, a: &[Value]) -> Result<Value, Value> {
    let segments = segments_of(i, &this)?;
    let at = ab(i.to_number(&arg(a, 0)))?;
    let at = if at.is_nan() { 0.0 } else { at.trunc() };
    if at < 0.0 {
        return Ok(Value::Undefined);
    }
    let index = segments.ends().partition_point(|end| end.unit as f64 <= at);
    Ok(segments.data(i, index).unwrap_or(Value::Undefined))
}

fn iterate(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let segments = segments_of(i, &this)?;
    let iterator = Object::new(i.extra_protos.get(SEGMENT_ITERATOR).cloned());
    iterator.borrow_mut().call = Callable::SegmentIterator(segments, Cell::new(0));
    Ok(Value::Obj(iterator))
}

fn next(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let step = this
        .as_obj()
        .and_then(|object| match &object.borrow().call {
            Callable::SegmentIterator(segments, at) => {
                Some((segments.clone(), at.replace(at.get().saturating_add(1))))
            }
            _ => None,
        });
    let Some((segments, at)) = step else {
        return Err(i.make_error(
            "TypeError",
            "next called on an object that is not a Segment Iterator",
        ));
    };
    let data = segments.data(i, at as usize);
    let done = data.is_none();
    Ok(i.iter_result_obj(data.unwrap_or(Value::Undefined), done))
}

fn resolved_options(i: &mut Interp, this: Value, _a: &[Value]) -> Result<Value, Value> {
    let o = brand_slot(i, &this, "__sg")?;
    let get = |k: &str| {
        o.borrow()
            .props
            .get(k)
            .map(|p| p.value())
            .unwrap_or(Value::Undefined)
    };
    let res = i.new_object();
    set_data(&res, "locale", get("__sg_locale"));
    set_data(&res, "granularity", get("__sg_granularity"));
    Ok(Value::Obj(res))
}
