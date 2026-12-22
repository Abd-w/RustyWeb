//! Natives computed straight from the caller's registers.
//!
//! The usual call of a small builtin (`s.charCodeAt(i)`, `a.push(x)`, `m.get(k)`) neither throws
//! nor runs other code, so the native frame around it (depth, caller tags, `new.target`) is pure
//! overhead. Each function here handles exactly such calls of one native: it gives the native's
//! result, or `None` with nothing touched, and then the native itself runs.

use std::sync::OnceLock;

use lumen_vm::bytecode::FnTable;

use super::collection_data::{CollectionData, CollectionKind};
use super::*;
use crate::value::{JsPacked, PackedValue};

/// `[this, callee, args..]` to the call's result.
pub(crate) type Leaf = fn(&mut Interp, &mut [Value]) -> Option<Value>;

/// The direct path of the native at address `f`, if it has one.
#[inline]
pub(crate) fn leaf_fn(f: usize) -> Option<Leaf> {
    static TABLE: OnceLock<FnTable<Leaf>> = OnceLock::new();
    TABLE.get_or_init(leaf_table).get(f).copied()
}

fn leaf_table() -> FnTable<Leaf> {
    use super::collections::{insert, lookup};
    let fns: &[(NativeFn, Leaf)] = &[
        (nf_char_code_at, char_code_at),
        (nf_char_at, |_, w| str_leaf(StrFast::CharAt, w)),
        (nf_str_index_of, |_, w| str_leaf(StrFast::IndexOf, w)),
        (nf_str_includes, |_, w| str_leaf(StrFast::Includes, w)),
        (nf_str_starts_with, |_, w| str_leaf(StrFast::StartsWith, w)),
        (nf_str_ends_with, |_, w| str_leaf(StrFast::EndsWith, w)),
        (nf_str_to_lower_case, |_, w| str_leaf(StrFast::ToLowerCase, w)),
        (nf_str_to_upper_case, |_, w| str_leaf(StrFast::ToUpperCase, w)),
        (nf_str_trim, |_, w| str_leaf(StrFast::Trim, w)),
        (nf_str_trim_start, |_, w| str_leaf(StrFast::TrimStart, w)),
        (nf_str_trim_end, |_, w| str_leaf(StrFast::TrimEnd, w)),
        (nf_string_slice, |_, w| str_leaf(StrFast::Slice, w)),
        (string_substring::substring, substring),
        (nf_string_from_char_code, from_char_code),
        (nf_string, string),
        (nf_string_split, split),
        (globals::nf_is_nan, |_, w| number(w).map(|n| Value::Bool(n.is_nan()))),
        (globals::nf_is_finite, |_, w| number(w).map(|n| Value::Bool(n.is_finite()))),
        (primitives::nf_number_is_nan, |_, w| Some(Value::Bool(number(w).is_some_and(f64::is_nan)))),
        (primitives::nf_number_is_finite, |_, w| Some(Value::Bool(number(w).is_some_and(f64::is_finite)))),
        (primitives::nf_number_is_integer, |_, w| {
            Some(Value::Bool(number(w).is_some_and(|n| n.is_finite() && n.fract() == 0.0)))
        }),
        (nf_has_own_property, |_, w| {
            let (this, args) = w.split_at(2);
            has_own(&this[0], args.first()?)
        }),
        (nf_object_has_own, |_, w| has_own(w.get(2)?, w.get(3)?)),
        (nf_object_is, |_, w| Some(Value::Bool(same_value(w.get(2)?, w.get(3)?)))),
        (nf_object_is_extensible, is_extensible),
        (nf_object_get_prototype_of, get_prototype_of),
        (nf_object_keys, object_keys),
        (nf_object_assign, object_assign),
        (nf_array_is_array, is_array),
        (nf_array_push, push),
        (nf_array_pop, pop),
        (array_fast::array_index_of, |i, w| array_find(i, w).map(|at| Value::Num(at.map_or(-1.0, |k| k as f64)))),
        (array_fast::array_includes, |i, w| match w.get(2)? {
            // The two differ in NaN alone.
            Value::Num(n) if n.is_nan() => None,
            _ => array_find(i, w).map(|at| Value::Bool(at.is_some())),
        }),
        (array_fast::array_slice, slice),
        (array_fast::array_concat, concat),
        (array_fast::array_join, join),
        (lookup::map_get, |i, w| {
            let d = collection(i, w, CollectionKind::Map)?;
            Some(d.lookup(w.get(2)?).unwrap_or(Value::Undefined))
        }),
        (lookup::map_has, |i, w| Some(Value::Bool(collection(i, w, CollectionKind::Map)?.contains(w.get(2)?)))),
        (lookup::set_has, |i, w| Some(Value::Bool(collection(i, w, CollectionKind::Set)?.contains(w.get(2)?)))),
        (insert::map_set, |i, w| {
            if w.len() < 4 {
                return None;
            }
            collection(i, w, CollectionKind::Map)?;
            let (key, value) = (std::mem::take(&mut w[2]), std::mem::take(&mut w[3]));
            insert::map_set_owned(i, &w[0], key, value).ok()?;
            Some(std::mem::take(&mut w[0]))
        }),
        (insert::set_add, |i, w| {
            if w.len() < 3 {
                return None;
            }
            collection(i, w, CollectionKind::Set)?;
            let key = std::mem::take(&mut w[2]);
            insert::set_add_owned(i, &w[0], key).ok()?;
            Some(std::mem::take(&mut w[0]))
        }),
    ];
    let fns: Vec<(usize, Leaf)> = fns.iter().map(|&(f, leaf)| (f as usize, leaf)).collect();
    FnTable::new(&fns)
}

/// The first argument, when it is a Number.
#[inline]
fn number(w: &[Value]) -> Option<f64> {
    match w.get(2) {
        Some(Value::Num(n)) => Some(*n),
        _ => None,
    }
}

#[inline]
fn str_leaf(k: StrFast, w: &[Value]) -> Option<Value> {
    match &w[0] {
        Value::Str(s) => str_fast(k, s, &w[2..]),
        _ => None,
    }
}

fn char_code_at(_: &mut Interp, w: &mut [Value]) -> Option<Value> {
    let (Value::Str(s), n) = (&w[0], number(w)?) else { return None };
    if !s.ascii_hint() || !(n >= 0.0 && n < s.len() as f64) {
        return None;
    }
    Some(Value::Num(s.as_bytes()[n as usize] as f64))
}

fn substring(_: &mut Interp, w: &mut [Value]) -> Option<Value> {
    let Value::Str(s) = &w[0] else { return None };
    let len = s.len();
    let pos = |k: usize, default: usize| match w.get(k) {
        None | Some(Value::Undefined) => Some(default),
        // A saturating cast: NaN and negatives are 0.
        Some(Value::Num(n)) => Some((*n as usize).min(len)),
        Some(_) => None,
    };
    if !s.ascii_hint() {
        return None;
    }
    let (a, b) = (pos(2, 0)?, pos(3, len)?);
    let (a, b) = (a.min(b), a.max(b));
    #[cfg(test)]
    string_substring::note_ascii();
    Some(Value::Str(if a == b { crate::lstr::LStr::from("") } else { s.sub(&s[a..b]) }))
}

fn from_char_code(i: &mut Interp, w: &mut [Value]) -> Option<Value> {
    let n = number(w)?;
    (w.len() == 3 && (0.0..256.0).contains(&n)).then(|| Value::Str(i.unit_lstr(n as u16)))
}

/// `String(v)` of a value that converts without running code.
fn string(i: &mut Interp, w: &mut [Value]) -> Option<Value> {
    match w.get(2)? {
        Value::Obj(_) | Value::Sym(_) | Value::BigInt(_) => None,
        v => i.to_string(v).ok().map(Value::Str),
    }
}

/// A split of a short ASCII string on a string separator, without a limit.
fn split(i: &mut Interp, w: &mut [Value]) -> Option<Value> {
    const SHORT: usize = 256;
    let [Value::Str(s), _, Value::Str(sep)] = &*w else { return None };
    if s.len() > SHORT || sep.is_empty() || !s.ascii_hint() || !sep.is_ascii() {
        return None;
    }
    let piece = |a: usize, b: usize| {
        Value::Str(match b - a {
            1 => crate::jstr::unit_lstr(s.as_bytes()[a] as u16),
            _ => s.sub(&s[a..b]),
        })
    };
    let mut parts = Vec::new();
    let mut from = 0;
    while let Some(k) = find_str(&s[from..], sep) {
        parts.push(piece(from, from + k));
        from += k + sep.len();
    }
    parts.push(piece(from, s.len()));
    if parts.len() >= crate::split_view::min_pieces() {
        return None; // a lazy view
    }
    Some(i.make_array(parts))
}

/// HasOwnProperty of a string key on an ordinary object or array (host objects, proxies,
/// namespaces and typed arrays are never `ic_plain`).
fn has_own(o: &Value, key: &Value) -> Option<Value> {
    let (Value::Obj(o), Value::Str(k)) = (o, key) else { return None };
    let b = o.try_borrow().ok()?;
    if !b.ic_plain.get() || !matches!(b.exotic, Exotic::None | Exotic::Array) || Interp::is_private_key(k) {
        return None;
    }
    Some(Value::Bool(b.props.contains(k)))
}

fn is_extensible(_: &mut Interp, w: &mut [Value]) -> Option<Value> {
    let Value::Obj(o) = w.get(2)? else { return Some(Value::Bool(false)) };
    let b = o.try_borrow().ok()?;
    b.ic_plain.get().then(|| Value::Bool(b.extensible))
}

fn get_prototype_of(_: &mut Interp, w: &mut [Value]) -> Option<Value> {
    let Value::Obj(o) = w.get(2)? else { return None };
    let b = o.try_borrow().ok()?;
    b.ic_plain.get().then(|| b.proto.clone().map_or(Value::Null, Value::Obj))
}

fn object_keys(i: &mut Interp, w: &mut [Value]) -> Option<Value> {
    let Value::Obj(o) = w.get(2)? else { return None };
    i.object_keys_fast(o)
}

fn object_assign(i: &mut Interp, w: &mut [Value]) -> Option<Value> {
    let [_, _, Value::Obj(to), Value::Obj(from)] = &*w else { return None };
    // A target only this call holds (`Object.assign({}, o)`).
    if let Some(copy) = i.assign_into_fresh(to, from) {
        return Some(Value::Obj(copy));
    }
    i.assign_props_fast(to, from).then(|| std::mem::take(&mut w[2]))
}

fn is_array(_: &mut Interp, w: &mut [Value]) -> Option<Value> {
    let Some(Value::Obj(o)) = w.get(2) else { return Some(Value::Bool(false)) };
    let b = o.try_borrow().ok()?;
    (b.ic_plain.get() || b.exotic.is_array()).then(|| Value::Bool(b.exotic.is_array()))
}

/// The receiver as an ordinary Array of this realm.
#[inline]
fn plain_array<'a>(i: &Interp, v: &'a Value) -> Option<&'a Gc> {
    let Value::Obj(o) = v else { return None };
    let b = o.try_borrow().ok()?;
    (matches!(b.exotic, Exotic::Array)
        && b.ic_plain.get()
        && b.proto.as_ref().is_some_and(|p| Gc::ptr_eq(p, &i.array_proto)))
    .then_some(o)
}

fn push(i: &mut Interp, w: &mut [Value]) -> Option<Value> {
    let [this, _, v] = w else { return None };
    let o = plain_array(i, this)?;
    if !i.array_prototypes_unshadowed() {
        return None;
    }
    let mut b = o.try_borrow_mut().ok()?;
    if !b.extensible {
        return None;
    }
    match b.props.push_array_element(std::mem::take(v)) {
        Ok(n) => Some(Value::Num(n)),
        Err(back) => {
            *v = back;
            None
        }
    }
}

fn pop(i: &mut Interp, w: &mut [Value]) -> Option<Value> {
    let o = plain_array(i, &w[0])?;
    o.try_borrow_mut().ok()?.props.pop_array_element()
}

/// The elements of an ordinary Array without holes, all in packed storage, and whether it has no
/// own property but `length`.
fn dense<'a>(b: &'a Object) -> Option<(&'a [PackedValue], bool)> {
    let len = b.props.length_property()?.num_value()?;
    let elems = b.props.packed_elements().unwrap_or(&[]);
    if elems.len() as f64 != len || !b.props.packed_without_holes() {
        return None;
    }
    Some((elems, b.props.only_length()))
}

/// The first index of the argument in the receiver, searched from its start.
fn array_find(i: &Interp, w: &[Value]) -> Option<Option<usize>> {
    let [this, _, target] = w else { return None };
    let b = plain_array(i, this)?.try_borrow().ok()?;
    let (elems, _) = dense(&b)?;
    Some(match target {
        Value::Num(n) => elems.iter().position(|e| e.as_num() == Some(*n)),
        Value::Obj(o) => elems.iter().position(|e| e.is_obj(o)),
        Value::Sym(_) | Value::BigInt(_) => return None,
        Value::Str(s) => elems.iter().position(|e| e.as_lstr().is_some_and(|e| *e == *s)),
        v => elems.iter().position(|e| array_fast::strict_eq(&e.unpack(), v)),
    })
}

fn slice(i: &mut Interp, w: &mut [Value]) -> Option<Value> {
    const SHORT: usize = 16;
    let o = plain_array(i, &w[0])?;
    let b = o.try_borrow().ok()?;
    let (elems, bare) = dense(&b)?;
    if !bare || !array_fast::default_species(i) {
        return None;
    }
    let len = elems.len() as i64;
    let pos = |k: usize, default: i64| match w.get(k) {
        None | Some(Value::Undefined) => Some(default),
        Some(Value::Num(n)) => Some(norm_index(*n, len)),
        Some(_) => None,
    };
    let (from, to) = (pos(2, 0)? as usize, pos(3, len)? as usize);
    let run = elems.get(from..to.max(from))?;
    if run.len() > SHORT {
        return Object::slice_packed(&b, from, to, i.array_proto.clone()).map(Value::Obj);
    }
    Some(i.make_array_iter(run.iter().map(PackedValue::unpack)))
}

/// Concatenation of ordinary arrays and primitives when nothing can redirect it.
fn concat(i: &mut Interp, w: &mut [Value]) -> Option<Value> {
    if !array_fast::default_species(i) || !i.concat_spreads_arrays() {
        return None;
    }
    w.swap(0, 1);
    let out = concat_values(i, &w[1..]);
    w.swap(0, 1);
    out
}

fn concat_values(i: &Interp, parts: &[Value]) -> Option<Value> {
    const MAX: usize = 1 << 16;
    plain_array(i, &parts[0])?;
    let mut total = 0;
    for v in parts {
        total += match v {
            Value::Obj(_) => {
                let b = plain_array(i, v)?.try_borrow().ok()?;
                let (elems, bare) = dense(&b)?;
                if !bare {
                    return None;
                }
                elems.len()
            }
            _ => 1,
        };
    }
    if total > MAX {
        return None;
    }
    let mut out = Vec::with_capacity(total);
    for v in parts {
        match v {
            Value::Obj(o) => out.extend(o.borrow().props.packed_elements().unwrap_or(&[]).iter().map(PackedValue::unpack)),
            v => out.push(v.clone()),
        }
    }
    Some(i.make_array(out))
}

/// `a.join(sep)` of ASCII strings and integers with a short result.
fn join(i: &mut Interp, w: &mut [Value]) -> Option<Value> {
    let b = plain_array(i, &w[0])?.try_borrow().ok()?;
    let (elems, _) = dense(&b)?;
    let comma;
    let sep = match w.get(2) {
        None | Some(Value::Undefined) => {
            comma = crate::jstr::unit_lstr(b',' as u16);
            &comma
        }
        Some(Value::Str(s)) => s,
        Some(_) => return None,
    };
    let mut out = ShortAscii::new();
    for (k, e) in elems.iter().enumerate() {
        if k > 0 {
            out.push_str(sep)?;
        }
        match e.as_lstr() {
            Some(s) => out.push_str(&s)?,
            None => out.push_int(e.as_num()?)?,
        }
    }
    Some(out.finish())
}

/// A short ASCII string built on the stack, so that it is copied once into its allocation.
/// `None` from a push: it is not one.
pub(crate) struct ShortAscii {
    buf: [u8; ShortAscii::MAX],
    len: usize,
}

impl ShortAscii {
    const MAX: usize = 128;

    #[inline]
    pub(crate) fn new() -> ShortAscii {
        ShortAscii { buf: [0; ShortAscii::MAX], len: 0 }
    }

    #[inline]
    pub(crate) fn push_ascii(&mut self, s: &[u8]) -> Option<()> {
        self.buf.get_mut(self.len..self.len + s.len())?.copy_from_slice(s);
        self.len += s.len();
        Some(())
    }

    #[inline]
    pub(crate) fn push_str(&mut self, s: &crate::lstr::LStr) -> Option<()> {
        // The length first: reading a long lazy concatenation would flatten it.
        if s.len() > ShortAscii::MAX || !s.ascii_hint() && !s.is_ascii() {
            return None;
        }
        self.push_ascii(s.as_bytes())
    }

    /// The decimal digits of `n`, when it is an integer.
    #[inline]
    pub(crate) fn push_int(&mut self, n: f64) -> Option<()> {
        let (digits, from) = crate::eval::int_str(n)?;
        self.push_ascii(&digits[from..])
    }

    #[inline]
    pub(crate) fn finish(&self) -> Value {
        // SAFETY: only ASCII was pushed.
        Value::Str(crate::lstr::LStr::from(unsafe { std::str::from_utf8_unchecked(&self.buf[..self.len]) }))
    }
}

/// The entries of the receiver, a collection of kind `kind`.
#[inline]
fn collection<'a>(i: &'a Interp, w: &[Value], kind: CollectionKind) -> Option<&'a CollectionData> {
    let Value::Obj(o) = &w[0] else { return None };
    i.map_data.get(&(Gc::as_ptr(o) as usize)).filter(|d| d.kind() == kind)
}
