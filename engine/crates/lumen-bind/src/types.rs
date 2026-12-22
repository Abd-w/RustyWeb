//! Static types of declarations, for hosts whose values are statically typed: what a parameter,
//! a result, a constant or a record field *is*, as data ([`Ty`]), plus the declarations that
//! only such hosts name (enumerations, sets of them, records) and the `var` / `out` parameter
//! wrappers. Dynamically typed hosts ignore all of it; only [`Host::to_enum`] and the like have
//! defaults that read an enumeration as an integer.

use std::borrow::Cow;
use std::marker::PhantomData;

use crate::convert::{Either, Elem, Flag, FromArg, Index, IntoRet, Lenient, Passed};
use crate::desc::{fixed, ClassDesc, Slot};
use crate::host::{Host, IntKind};
use crate::record::Field;
use lumen_common::bigint::BigInt;
use lumen_common::native::{Data, NativeError};

/// The static type of a value crossing the binding boundary.
#[derive(Clone, Copy, Debug)]
pub enum Ty {
    /// Not statically known (a host's own value, `Data`, an overload).
    Any,
    Void,
    Bool,
    Int(IntKind),
    /// `32` or `64`.
    Float(u8),
    BigInt,
    Char,
    Str,
    Bytes,
    Index,
    Option(&'static Ty),
    List(&'static Ty),
    Tuple(&'static [Ty]),
    Class(&'static ClassDesc),
    Enum(&'static EnumDesc),
    Set(&'static EnumDesc),
    Record(&'static RecordDesc),
}

/// A type as a function, so a descriptor can hold it in a `static`.
pub type TyOf = fn() -> Ty;

/// Rust types with a static [`Ty`]. The macros fall back to [`Ty::Any`] for any other type.
pub trait Typed {
    const TY: Ty;
}

/// How a parameter is passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Value,
    /// Read, and the fn's new value is returned to the caller (`&mut Var<T>`).
    Var,
    /// Only written: the fn's value is returned to the caller (`&mut Out<T>`).
    Out,
}

/// A parameter whose new value goes back to the caller; it converts from the argument first.
#[derive(Clone, Copy, Debug, Default)]
pub struct Var<T>(pub T);

/// A parameter that starts as `T::default()` and whose new value goes back to the caller.
#[derive(Clone, Copy, Debug, Default)]
pub struct Out<T>(pub T);

macro_rules! cell_deref {
    ($($w:ident),*) => {$(
        impl<T> std::ops::Deref for $w<T> {
            type Target = T;
            fn deref(&self) -> &T {
                &self.0
            }
        }
        impl<T> std::ops::DerefMut for $w<T> {
            fn deref_mut(&mut self) -> &mut T {
                &mut self.0
            }
        }
    )*};
}
cell_deref!(Var, Out);

// ---- enumerations ---------------------------------------------------------------------------------

/// An `#[enumeration]`.
#[derive(Debug)]
pub struct EnumDesc {
    pub name: &'static str,
    pub explicit: Option<&'static str>,
    pub renames: &'static [(&'static str, &'static str)],
    pub doc: Option<&'static str>,
    /// The shown name and ordinal of each value.
    pub values: &'static [(&'static str, u8)],
}

impl EnumDesc {
    pub fn name_for(&self, host: &str) -> &'static str {
        fixed(self.renames, self.explicit, host).unwrap_or(self.name)
    }

    /// Whether `n` is the ordinal of a value.
    pub fn has(&self, n: i128) -> bool {
        self.values.iter().any(|(_, v)| i128::from(*v) == n)
    }
}

/// A fieldless enum declared with `#[enumeration]`; ordinals fit a byte.
pub trait Enum: Copy + 'static {
    const DESC: &'static EnumDesc;
    fn ordinal(self) -> u8;
    fn from_ordinal(n: u8) -> Option<Self>;
}

/// A set of values of an [`Enum`], as a bit per ordinal.
pub struct EnumSet<T: Enum> {
    bits: [u64; 4],
    marker: PhantomData<T>,
}

impl<T: Enum> EnumSet<T> {
    pub fn from_bits(bits: [u64; 4]) -> Self {
        EnumSet { bits, marker: PhantomData }
    }

    pub fn bits(self) -> [u64; 4] {
        self.bits
    }

    pub fn contains(self, v: T) -> bool {
        let n = usize::from(v.ordinal());
        (self.bits[n / 64] >> (n % 64)) & 1 == 1
    }

    pub fn insert(&mut self, v: T) {
        let n = usize::from(v.ordinal());
        self.bits[n / 64] |= 1 << (n % 64);
    }

    pub fn remove(&mut self, v: T) {
        let n = usize::from(v.ordinal());
        self.bits[n / 64] &= !(1 << (n % 64));
    }

    pub fn is_empty(self) -> bool {
        self.bits == [0; 4]
    }

    /// The members in ordinal order.
    pub fn iter(self) -> impl Iterator<Item = T> {
        (0..=255u8).filter_map(move |n| {
            let at = usize::from(n);
            ((self.bits[at / 64] >> (at % 64)) & 1 == 1).then(|| T::from_ordinal(n)).flatten()
        })
    }
}

impl<T: Enum> Clone for EnumSet<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: Enum> Copy for EnumSet<T> {}
impl<T: Enum> PartialEq for EnumSet<T> {
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
    }
}
impl<T: Enum> Eq for EnumSet<T> {}
impl<T: Enum> Default for EnumSet<T> {
    fn default() -> Self {
        EnumSet::from_bits([0; 4])
    }
}
impl<T: Enum> std::fmt::Debug for EnumSet<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnumSet").field("bits", &self.bits).finish()
    }
}
impl<T: Enum> FromIterator<T> for EnumSet<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut set = EnumSet::default();
        for v in iter {
            set.insert(v);
        }
        set
    }
}

pub(crate) fn not_a_value<H: Host>(cx: &H::Cx<'_>, n: i128, desc: &EnumDesc) -> H::Error {
    H::with_ctx(cx, |ctx| {
        H::error(
            ctx,
            NativeError::value_error(format!("{n} is not a value of {}", desc.name_for(H::NAME))),
        )
    })
}

impl<'a, H: Host, T: Enum> FromArg<'a, H> for EnumSet<T> {
    fn from_arg(cx: &'a H::Cx<'_>, v: &'a H::Value, at: Slot) -> Result<Self, H::Error> {
        let bits = H::to_set(cx, v, at, T::DESC)?;
        for n in 0..=255u8 {
            let k = usize::from(n);
            if (bits[k / 64] >> (k % 64)) & 1 == 1 && T::from_ordinal(n).is_none() {
                return Err(not_a_value::<H>(cx, i128::from(n), T::DESC));
            }
        }
        Ok(EnumSet::from_bits(bits))
    }
}

impl<H: Host, T: Enum> IntoRet<H> for EnumSet<T> {
    const MAY_RUN: bool = false;
    fn into_ret(self, ctx: &mut H::Ctx) -> Result<H::Value, H::Error> {
        H::from_set(ctx, self.bits, T::DESC)
    }
}

impl<T: Enum> Elem for EnumSet<T> {}

// ---- records --------------------------------------------------------------------------------------

/// A `#[record]`.
#[derive(Debug)]
pub struct RecordDesc {
    pub name: &'static str,
    pub explicit: Option<&'static str>,
    pub renames: &'static [(&'static str, &'static str)],
    pub doc: Option<&'static str>,
    pub fields: &'static [RecordField],
}

impl RecordDesc {
    pub fn name_for(&self, host: &str) -> &'static str {
        fixed(self.renames, self.explicit, host).unwrap_or(self.name)
    }
}

#[derive(Debug)]
pub struct RecordField {
    pub name: Field,
    pub ty: TyOf,
}

/// A struct declared with `#[record]`.
pub trait Record: 'static {
    const DESC: &'static RecordDesc;
}

// ---- Typed ----------------------------------------------------------------------------------------

macro_rules! typed {
    ($($t:ty => $ty:expr;)*) => {$(
        impl Typed for $t {
            const TY: Ty = $ty;
        }
    )*};
}

typed! {
    () => Ty::Void;
    bool => Ty::Bool;
    Flag => Ty::Bool;
    f32 => Ty::Float(32);
    f64 => Ty::Float(64);
    i8 => Ty::Int(IntKind::new(8, true, false));
    u8 => Ty::Int(IntKind::new(8, false, false));
    i16 => Ty::Int(IntKind::new(16, true, false));
    u16 => Ty::Int(IntKind::new(16, false, false));
    i32 => Ty::Int(IntKind::new(32, true, false));
    u32 => Ty::Int(IntKind::new(32, false, false));
    i64 => Ty::Int(IntKind::new(64, true, false));
    u64 => Ty::Int(IntKind::new(64, false, false));
    isize => Ty::Int(IntKind::new(64, true, true));
    usize => Ty::Int(IntKind::new(64, false, true));
    i128 => Ty::Any;
    BigInt => Ty::BigInt;
    char => Ty::Char;
    str => Ty::Str;
    String => Ty::Str;
    Cow<'_, str> => Ty::Str;
    [u8] => Ty::Bytes;
    Vec<u8> => Ty::Bytes;
    Box<[u8]> => Ty::Bytes;
    Index => Ty::Index;
    Data => Ty::Any;
}

impl<T: Typed + ?Sized> Typed for &T {
    const TY: Ty = T::TY;
}
impl<T: Typed + ?Sized> Typed for &mut T {
    const TY: Ty = T::TY;
}
impl<T: Typed> Typed for Option<T> {
    const TY: Ty = Ty::Option(&T::TY);
}
impl<T: Typed> Typed for Passed<T> {
    const TY: Ty = Ty::Option(&T::TY);
}
impl<T: Typed> Typed for Lenient<T> {
    const TY: Ty = T::TY;
}
impl<T: Typed + Elem> Typed for Vec<T> {
    const TY: Ty = Ty::List(&T::TY);
}
impl<A, B> Typed for Either<A, B> {
    const TY: Ty = Ty::Any;
}
impl<T: Typed, E> Typed for Result<T, E> {
    const TY: Ty = T::TY;
}
impl<T: Enum> Typed for EnumSet<T> {
    const TY: Ty = Ty::Set(T::DESC);
}
impl<T: Typed> Typed for Var<T> {
    const TY: Ty = T::TY;
}
impl<T: Typed> Typed for Out<T> {
    const TY: Ty = T::TY;
}

macro_rules! typed_tuple {
    ($($n:ident),+) => {
        impl<$($n: Typed),+> Typed for ($($n,)+) {
            const TY: Ty = Ty::Tuple(&[$($n::TY),+]);
        }
    };
}
typed_tuple!(A);
typed_tuple!(A, B);
typed_tuple!(A, B, C);
typed_tuple!(A, B, C, D);
typed_tuple!(A, B, C, D, E);
