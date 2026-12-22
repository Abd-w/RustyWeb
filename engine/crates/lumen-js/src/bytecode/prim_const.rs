//! The primitive constants a chunk carries (undefined, empty, null, booleans, numbers, strings,
//! BigInts), encoded once for both bytecode images: the unit bytecode codec (`serialize`) and the
//! shared-loop image codec (`shared::image`). Each format keeps its own tag numbers and payload
//! layout through [`Tags`] and the [`Sink`] / [`Source`] it supplies; this module owns which values
//! are primitive literals, the tag dispatch and the BigInt split into sign and hex magnitude.

use crate::bigint::JsBigInt;
use crate::value::Value;

/// One format's tag byte for each primitive constant. `empty` is `None` where the format does not
/// carry the hole marker.
pub(crate) struct Tags {
    pub undefined: u8,
    pub empty: Option<u8>,
    pub null: u8,
    pub false_: u8,
    pub true_: u8,
    pub num: u8,
    pub str: u8,
    pub bigint: u8,
}

/// Where a format writes the pieces of a constant. A BigInt is its tag, `sign`, then `str` of the
/// hexadecimal magnitude.
pub(crate) trait Sink {
    fn tag(&mut self, tag: u8);
    fn num(&mut self, n: f64);
    fn str(&mut self, s: &str);
    fn sign(&mut self, negative: bool);
}

/// Where a format reads the pieces of a constant from; the mirror of [`Sink`].
pub(crate) trait Source {
    fn tag(&mut self) -> Result<u8, String>;
    fn num(&mut self) -> Result<f64, String>;
    fn str(&mut self) -> Result<&str, String>;
    fn sign(&mut self) -> Result<bool, String>;
}

pub(crate) fn encode(sink: &mut impl Sink, tags: &Tags, v: &Value) -> Result<(), String> {
    match v {
        Value::Undefined => sink.tag(tags.undefined),
        Value::Empty => sink.tag(tags.empty.ok_or("constant is not a primitive literal")?),
        Value::Null => sink.tag(tags.null),
        Value::Bool(false) => sink.tag(tags.false_),
        Value::Bool(true) => sink.tag(tags.true_),
        Value::Num(n) => {
            sink.tag(tags.num);
            sink.num(*n);
        }
        Value::Str(s) => {
            sink.tag(tags.str);
            sink.str(s.as_str());
        }
        Value::BigInt(b) => {
            sink.tag(tags.bigint);
            sink.sign(b.is_negative());
            let magnitude = if b.is_negative() { b.neg() } else { b.clone() };
            sink.str(&magnitude.to_string_radix(16));
        }
        Value::Sym(_) | Value::Obj(_) => return Err("constant is not a primitive literal".into()),
    }
    Ok(())
}

pub(crate) fn decode(src: &mut impl Source, tags: &Tags) -> Result<Value, String> {
    let tag = src.tag()?;
    Ok(if tag == tags.undefined {
        Value::Undefined
    } else if Some(tag) == tags.empty {
        Value::Empty
    } else if tag == tags.null {
        Value::Null
    } else if tag == tags.false_ {
        Value::Bool(false)
    } else if tag == tags.true_ {
        Value::Bool(true)
    } else if tag == tags.num {
        Value::Num(src.num()?)
    } else if tag == tags.str {
        Value::Str(src.str()?.into())
    } else if tag == tags.bigint {
        let negative = src.sign()?;
        let magnitude = JsBigInt::parse_radix(src.str()?, 16).ok_or("bad bigint constant")?;
        Value::BigInt(if negative { magnitude.neg() } else { magnitude })
    } else {
        return Err(format!("unknown constant tag {tag}"));
    })
}

