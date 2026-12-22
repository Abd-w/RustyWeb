//! (De)serialization of compiled [`Chunk`]s for ahead-of-time blobs (the bytecode section of
//! [`crate::precompiled`]).
//!
//! A serialized chunk carries exactly what [`compile`](super::compile) derives from the AST:
//! the op stream, constants, name/slot tables, parameter and `arguments` layout, the inner
//! function templates (as indices into the unit's function list — see below), the capture
//! seeding plan, and the *sizes* of the per-site caches. Runtime state is never written: inline
//! caches, name caches and their pins, object-literal templates and the optimizing tier's state
//! are rebuilt empty on decode exactly as `compile` builds them, and the activation layout is
//! recomputed from the capture plan with the same constructor `compile` uses.
//!
//! ## Function indices
//! A unit's functions are numbered in the order the stripped AST codec
//! ([`crate::snapshot`]) *enters* them: a preorder walk, a function's index assigned before
//! its params and body are written. The decoder numbers them the same way, so a chunk's inner
//! function templates (`Op::MakeClosure` targets, hoisted declarations) resolve to the very
//! `Rc<Function>` nodes of the decoded tree, as they would after a fresh compile.
//!
//! ## Section layout (one per unit; LEB128 varints unless noted)
//! ```text
//! fn_count                       functions in the unit (checked against the decoded AST)
//! string_count, strings          uv len + UTF-8 bytes each (names, slot names, string consts)
//! entry_count, entries           ascending fn index, delta-coded: uv delta, u8 kind
//!                                  kind 0 = the compiler refused this function (AST path)
//!                                  kind 1 = uv byte_len, then the chunk
//! ```
//! A function with no entry was never compiled at build time or its chunk could not be
//! serialized; it tiers up at run time as usual.
//!
//! ## Loading
//! [`attach_unit`] puts recorded refusals straight into the decoded functions' code caches and,
//! by default, only *registers* chunks (function identity → byte range; the string table is
//! not even parsed yet). [`super::compile`] consults [`take_precompiled`] first, so when a
//! function tiers up — the point a source-loaded function would compile — its chunk is decoded
//! instead (~8x cheaper than compiling it). Eager attachment (every chunk decoded at load, so
//! first calls run on the VM) is the `eager` mode, used by `LUMEN_AOT_EAGER` and verification.
//!
//! ## Chunk layout
//! ```text
//! max_stack      uv maximum operand-stack entries (checked by control-flow analysis)
//! ops            uv count, then per op: u8 tag + operands (u32/u16 as uv, bool/enums as u8)
//! consts         uv count, then per const: u8 tag (0 undefined, 1 null, 2 false, 3 true,
//!                4 number: f64 bits LE, 5 string: uv string index, 6 bigint: u8 sign + uv
//!                string index of the magnitude in hex)
//! names          uv count, uv string index each (interned like the compiler interns them)
//! slot_names     uv count, uv string index each (n_slots is their count)
//! n_params       uv
//! flags          u8: 1 uses_this, 2 env_this, 4 has arguments_slot, 8 has rest_slot
//! arguments_slot uv (only with flag 4)
//! rest_slot      uv (only with flag 8)
//! var_force_resets  uv count, uv each
//! funcs          uv count, uv unit function index each
//! cap_inits      uv count, u8 tag (0 Param(k,name) 1 Var(name) 2 Fn(k,name) 3 Lexical(name,
//!                const)) + operands
//! cache sizes    uv caches, uv obj_maps, uv name_caches (name_paths/name_pins follow
//!                name_caches; cap_caches/cap_pins follow names)
//! positions      uv length, the call-site position table
//! trailer        uv length, then (when non-empty) the chunk's shared-loop prototype: the
//!                image fingerprint (u64 LE) and the prototype image of
//!                `lumen_vm::bytecode::image` (see `shared::image`); empty when the chunk does
//!                not translate or the writer has no shared loop
//! ```
//!
//! ## Native tail
//! Bytes after the section's own total length (a header field, see [`encode_unit`]) are a native
//! image of the unit's chunks (see `shared::image::native_tail`); a loader without it ignores them.
//!
//! The op codec is generated from one table (`op_codec!` below) with an exhaustive `match`,
//! so adding an `Op` variant (or changing an operand type) fails to compile here until the
//! table is updated; the table's text is hashed into [`FINGERPRINT`], which the blob header
//! records, so a blob built against a different op set is rejected on load rather than
//! misdecoded. Decoded chunks validate operand ranges, stack depths and handler flow before
//! entering the code cache. Invalid chunks use the existing AST compilation fallback;
//! strict tooling validation reports the corruption instead.

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{
    activation, intern_name, prim_const, ArithKind, CapInit, Chunk, CmpKind, NameIc, Op,
    TypeofKind, UpdKind,
};
use crate::ast::Function;

type R<T> = Result<T, String>;

/// Bump on any change to the chunk layout that the tables below do not capture.
const CODEC_VERSION: u32 = 5;

// ---- runtime counters (verification / diagnostics) --------------------------------------------

// Process-wide (a tree-walked async body can run on a coroutine thread).
static COMPILES: AtomicU64 = AtomicU64::new(0);
static ATTACHED: AtomicU64 = AtomicU64::new(0);
static REGISTERED: AtomicU64 = AtomicU64::new(0);
static REFUSALS: AtomicU64 = AtomicU64::new(0);

/// Called by [`super::compile`] on every real compile (not on a precompiled chunk).
#[inline]
pub(crate) fn note_compile() {
    COMPILES.fetch_add(1, Relaxed);
}

/// (compiles, chunks registered for on-demand decode, chunks decoded into a code cache,
/// compiler refusals attached) since the last [`reset_counters`].
pub(crate) fn counters() -> (u64, u64, u64, u64) {
    (
        COMPILES.load(Relaxed),
        REGISTERED.load(Relaxed),
        ATTACHED.load(Relaxed),
        REFUSALS.load(Relaxed),
    )
}

pub(crate) fn reset_counters() {
    for c in [&COMPILES, &REGISTERED, &ATTACHED, &REFUSALS] {
        c.store(0, Relaxed);
    }
}

// ---- primitive writer / reader ----------------------------------------------------------------

fn uv(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

struct Rd<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Rd<'a> {
    fn u8(&mut self) -> R<u8> {
        let v = *self.b.get(self.pos).ok_or("bytecode: truncated")?;
        self.pos += 1;
        Ok(v)
    }
    fn uv(&mut self) -> R<u64> {
        lumen_common::aot::read_varint(self.b, &mut self.pos).map_err(|e| format!("bytecode: {e}"))
    }
    fn usize(&mut self) -> R<usize> {
        usize::try_from(self.uv()?).map_err(|_| "bytecode: value exceeds pointer width".into())
    }
    fn len(&mut self) -> R<usize> {
        let n = self.usize()?;
        // Every counted item takes at least one byte: a count past the remaining input is
        // corruption, not a reason to allocate.
        if n > self.b.len() - self.pos {
            return Err("bytecode: bad count".into());
        }
        Ok(n)
    }
    fn bytes(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or("bytecode: bad length")?;
        let s = self.b.get(self.pos..end).ok_or("bytecode: truncated")?;
        self.pos = end;
        Ok(s)
    }
}

/// One operand type of the op codec.
trait Operand: Sized {
    fn put(self, w: &mut Vec<u8>);
    fn get(r: &mut Rd) -> R<Self>;
}

impl Operand for u32 {
    fn put(self, w: &mut Vec<u8>) {
        uv(w, self as u64);
    }
    fn get(r: &mut Rd) -> R<Self> {
        u32::try_from(r.uv()?).map_err(|_| "bytecode: u32 operand out of range".into())
    }
}

impl Operand for u16 {
    fn put(self, w: &mut Vec<u8>) {
        uv(w, self as u64);
    }
    fn get(r: &mut Rd) -> R<Self> {
        u16::try_from(r.uv()?).map_err(|_| "bytecode: u16 operand out of range".into())
    }
}

impl Operand for u8 {
    fn put(self, w: &mut Vec<u8>) {
        w.push(self);
    }
    fn get(r: &mut Rd) -> R<Self> {
        r.u8()
    }
}

impl Operand for bool {
    fn put(self, w: &mut Vec<u8>) {
        w.push(self as u8);
    }
    fn get(r: &mut Rd) -> R<Self> {
        match r.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            t => Err(format!("bytecode: bad bool {t}")),
        }
    }
}

/// A fieldless operand enum: exhaustive both ways, and its table text feeds the fingerprint.
macro_rules! enum_codec {
    ($sig:ident, $ty:ident { $($tag:literal => $v:ident),* $(,)? }) => {
        const $sig: &str = stringify!($ty { $($tag => $v),* });
        impl Operand for $ty {
            fn put(self, w: &mut Vec<u8>) {
                w.push(match self { $($ty::$v => $tag),* });
            }
            fn get(r: &mut Rd) -> R<Self> {
                Ok(match r.u8()? {
                    $($tag => $ty::$v,)*
                    t => return Err(format!(concat!("bytecode: bad ", stringify!($ty), " {}"), t)),
                })
            }
        }
    };
}

enum_codec!(UPD_SIG, UpdKind {
    0 => PreInc, 1 => PreDec, 2 => PostInc, 3 => PostDec, 4 => IncDiscard, 5 => DecDiscard,
});
enum_codec!(TYPEOF_SIG, TypeofKind {
    0 => Undefined, 1 => Object, 2 => Boolean, 3 => Number, 4 => BigInt, 5 => String,
    6 => Symbol, 7 => Function,
});
enum_codec!(ARITH_SIG, ArithKind {
    0 => Add, 1 => Sub, 2 => Mul, 3 => Div, 4 => Mod, 5 => BitAnd, 6 => BitOr, 7 => BitXor,
    8 => Shl, 9 => Shr, 10 => UShr,
});
enum_codec!(CMP_SIG, CmpKind {
    0 => Lt, 1 => Gt, 2 => Le, 3 => Ge, 4 => EqEq, 5 => NotEq, 6 => StrictEq, 7 => StrictNotEq,
});

/// The op table: `tag => Variant(operand: Type, …);`. Generates `enc_op`/`dec_op` (exhaustive
/// over `Op`: a new variant is a compile error here) and `OP_SIG`, the table's text.
macro_rules! op_codec {
    ($($tag:literal => $name:ident $(( $($f:ident : $t:ty),* ))? ;)*) => {
        const OP_SIG: &str = stringify!($($tag => $name $(( $($t),* ))? ;)*);
        #[cfg(test)]
        const OP_TAGS: &[u8] = &[$($tag),*];
        fn enc_op(w: &mut Vec<u8>, op: Op) {
            match op {
                $(Op::$name $(( $($f),* ))? => {
                    w.push($tag);
                    $($(<$t as Operand>::put($f, w);)*)?
                })*
            }
        }
        fn dec_op(r: &mut Rd) -> R<Op> {
            Ok(match r.u8()? {
                $($tag => Op::$name $(( $(<$t as Operand>::get(r)?),* ))?,)*
                t => return Err(format!("bytecode: bad op tag {t}")),
            })
        }
    };
}

op_codec! {
    0 => Const(a: u32);
    1 => Undef;
    2 => Dup;
    3 => Pop;
    4 => LoadLocal(a: u16);
    5 => StoreLocal(a: u16);
    6 => LoadCap(a: u32);
    7 => StoreCap(a: u32);
    8 => StoreCapInit(a: u32);
    9 => UpdateCap(a: u32, b: UpdKind);
    10 => UpdateName(a: u32, b: UpdKind);
    11 => UpdateNameCached(a: u32, b: u32, c: UpdKind);
    12 => MakeClosure(a: u32, b: u32);
    13 => UpdateLocal(a: u16, b: UpdKind);
    14 => Tdz(a: u16);
    15 => LoadName(a: u32, b: u32);
    16 => StoreName(a: u32);
    17 => StoreNameCached(a: u32, b: u32);
    18 => LoadThis;
    19 => LoadLexicalThis;
    20 => GetProp(a: u32, b: u32);
    21 => GetPropThis(a: u32, b: u32);
    22 => GetPropLocal(a: u16, b: u32, c: u32);
    23 => SetProp(a: u32, b: u32);
    24 => SetPropDrop(a: u32, b: u32);
    25 => SetPropThisDrop(a: u32, b: u32);
    26 => SetPropLocalDrop(a: u16, b: u32, c: u32);
    27 => ToStr;
    28 => GetIter;
    29 => ForInKeys;
    30 => ForInStepL(a: u16, b: u16, c: u16);
    31 => IterStepL(a: u16, b: u16);
    32 => IterCloseL(a: u16);
    33 => IterAbortL(a: u16);
    34 => DestructureGuard;
    35 => DestructureArr(a: u16);
    36 => DeleteProp(a: u32, b: bool);
    37 => DeleteElem(a: bool);
    38 => CallSpread(a: u16);
    39 => CallSpreadThis(a: u16);
    40 => AppendProp(a: u32, b: u32);
    41 => GetElem;
    42 => SetElem;
    43 => SetElemDrop;
    44 => GetElemLocal(a: u16);
    45 => SetElemLocal(a: u16);
    46 => SetElemLocalDrop(a: u16);
    47 => UpdateProp(a: u32, b: u32, c: UpdKind);
    48 => UpdateElem(a: UpdKind);
    49 => ToPropKey;
    50 => ToPropKeyLocal(a: u16);
    51 => Dup2;
    52 => GetMethod(a: u32, b: u32);
    53 => GetMethodElem;
    54 => Add;
    55 => Sub;
    56 => Mul;
    57 => Div;
    58 => Mod;
    59 => BitAnd;
    60 => BitOr;
    61 => BitXor;
    62 => Shl;
    63 => Shr;
    64 => UShr;
    65 => Lt;
    66 => Gt;
    67 => Le;
    68 => Ge;
    69 => EqEq;
    70 => NotEq;
    71 => StrictEq;
    72 => StrictNotEq;
    73 => InstanceOf(a: u32);
    74 => GenBin(a: u32);
    75 => Neg;
    76 => Plus;
    77 => Not;
    78 => BitNot;
    79 => Typeof;
    80 => TypeofIs(a: TypeofKind, b: bool);
    81 => LoadNameOrUndef(a: u32, b: u32);
    82 => Void;
    83 => Jump(a: u32);
    84 => JumpIfFalse(a: u32);
    85 => JumpIfNotCmp(a: CmpKind, b: u32);
    86 => JumpIfNotCmpLL(a: CmpKind, b: u16, c: u16, d: u32);
    87 => JumpIfNotCmpLK(a: CmpKind, b: u16, c: u32, d: u32);
    88 => ArithLL(a: ArithKind, b: u16, c: u16, d: u16);
    89 => ArithLK(a: ArithKind, b: u16, c: u16, d: u32);
    90 => JumpIfFalsePeek(a: u32);
    91 => JumpIfTruePeek(a: u32);
    92 => JumpIfNotNullishPeek(a: u32);
    93 => Call(a: u16);
    94 => LoadNameForCall(a: u32, b: u32);
    95 => CallWithThis(a: u16);
    96 => New(a: u16);
    97 => MakeRegExp(a: u32, b: u32);
    98 => MakeArray(a: u16);
    99 => MakeObject(a: u32, b: u16, c: u32);
    100 => Throw;
    101 => Return;
    102 => ReturnUndef;
    103 => Await;
    104 => PushHandler(a: u32);
    105 => PopHandler;
    106 => GetPrivate(a: u32);
    107 => SetPrivate(a: u32);
    108 => GetPrivateMethod(a: u32);
    109 => PrivateIn(a: u32);
    110 => UpdatePrivate(a: u32, b: UpdKind);
    111 => NewObject;
    112 => InitProp(a: u32, b: bool);
    113 => InitPropComputed(a: bool);
    114 => InitMethod(a: u32, b: u32, c: u16);
    115 => CopyDataProps;
    116 => SetProtoLit;
    117 => MakeClass(a: u32, b: u32);
    118 => Nip;
    119 => SuperGet(a: u32);
    120 => SuperGetElem;
    121 => SuperBase;
    122 => SuperMethod(a: u32, b: bool);
    123 => SuperMethodElem(a: bool);
    124 => ObjRest(a: u32, b: u16);
    125 => NewArrayLit;
    126 => ArrayAppend;
    127 => ArrayAppendSpread;
    128 => ArrayHole;
    129 => SwitchLK(a: u16, b: u32);
    130 => SuperCtor;
    131 => SuperCall(a: u16);
    132 => SuperCallSpread(a: u16);
    133 => DerivedReturn;
    134 => InitialYield;
    135 => Yield;
    136 => YieldDelegate(a: u16);
    137 => LoadCallee;
    138 => DefineField(a: u32, b: bool);
    139 => BlkNew(a: u16, b: u16);
    140 => BlkDecl(a: u16, b: u32, c: bool);
    141 => BlkCopy(a: u16);
    142 => BlkLoad(a: u16, b: u32);
    143 => BlkStore(a: u16, b: u32);
    144 => BlkInit(a: u16, b: u32);
    145 => BlkUpdate(a: u16, b: u32, c: UpdKind);
    146 => InEnv(a: u16);
    147 => TailCall(a: u16, b: bool);
    148 => ImportCall(a: u8, b: bool);
    149 => GetAsyncIter;
    150 => AsyncIterNext(a: u16, b: u16, c: u16);
    151 => AsyncIterResult(a: u16);
    152 => AsyncCloseCall(a: u16, b: u16);
    153 => AsyncCloseCheck(a: u16);
    154 => AsyncDelegateInit;
    155 => AsyncDelegateCall(a: u16, b: u16, c: u16);
    156 => AsyncDelegateResult(a: u16, b: u16);
    157 => AsyncDelegateCloseReject(a: u16, b: u16);
    158 => AsyncDelegateSpecial(a: u16, b: bool);
    159 => NewSpread(a: u16);
    160 => IterRestL(a: u16, b: u16);
    161 => TailCallSpread(a: u16, b: bool);
    162 => ArrayCbGuard(a: u8);
    163 => ArrayCbHas;
    164 => ArrayCbDone(a: u32);
    165 => ArgsLen(a: u16, b: u16);
    166 => ArgsGet(a: u16, b: u16);
    167 => LoadNewTarget;
    168 => Concat(a: u16);
    169 => ApplyArgs(a: u16, b: u16);
    170 => Debugger;
    171 => TemplateObject(a: u32, b: u32, c: u16);
}

/// The chunk fields this codec writes, in order (hand-maintained next to `enc_chunk`, whose
/// exhaustive destructuring of `Chunk` forces a look here when a field is added).
const CHUNK_SIG: &str = "max_stack ops consts(undef null false true num str bigint) names slot_names \
    n_params flags(uses_this env_this arguments_slot rest_slot derived reflect_args virt_base) var_force_resets funcs \
    cap_inits(param var fn lexical) caches obj_maps name_caches positions";

use lumen_common::fasthash::{fnv1a64 as fnv, FNV1A64_OFFSET};

/// The bytecode encoding's identity: codec version, the op table, the operand enum tables and
/// the chunk field list, hashed. Recorded in a blob's header (`layout_fp`); a blob whose value
/// differs from the loading lumen's is rejected. Never 0 (0 means "no bytecode").
pub(crate) const FINGERPRINT: u64 = {
    let mut h = FNV1A64_OFFSET;
    h = fnv(h, &CODEC_VERSION.to_le_bytes());
    h = fnv(h, OP_SIG.as_bytes());
    h = fnv(h, UPD_SIG.as_bytes());
    h = fnv(h, TYPEOF_SIG.as_bytes());
    h = fnv(h, ARITH_SIG.as_bytes());
    h = fnv(h, CMP_SIG.as_bytes());
    h = fnv(h, CHUNK_SIG.as_bytes());
    if h == 0 {
        1
    } else {
        h
    }
};

// ---- string table -----------------------------------------------------------------------------

#[derive(Default)]
struct Strings {
    list: Vec<Rc<str>>,
    map: HashMap<Rc<str>, u32>,
}

impl Strings {
    fn idx(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.map.get(s) {
            return i;
        }
        let i = self.list.len() as u32;
        let rc: Rc<str> = Rc::from(s);
        self.list.push(rc.clone());
        self.map.insert(rc, i);
        i
    }
}

/// The decoded side: strings read in place from the section, interned on first use as a name.
/// A unit's table runs to thousands of entries of which a run touches a few hundred, so nothing
/// is built per string and only the pages of the strings used become resident.
struct StrTable {
    /// `u32` LE offset of each string within `data`.
    offsets: lumen_common::bytes::Bytes,
    /// Each string as `uv len` + UTF-8 bytes.
    data: lumen_common::bytes::Bytes,
    interned: crate::fasthash::FastMap<u32, Rc<str>>,
}

impl StrTable {
    fn raw(&self, i: u64) -> R<&str> {
        let at = (i as usize)
            .checked_mul(4)
            .and_then(|o| self.offsets.get(o..o + 4))
            .ok_or("bytecode: bad string index")?;
        let mut r = Rd {
            b: &self.data,
            pos: u32::from_le_bytes([at[0], at[1], at[2], at[3]]) as usize,
        };
        let len = r.len()?;
        let bytes = r.bytes(len)?;
        std::str::from_utf8(bytes).map_err(|_| "bytecode: bad utf8".into())
    }
    /// The shared `Rc<str>` for entry `i`, interned exactly as the compiler interns names (so
    /// pointer-keyed caches see the same allocation a fresh compile would hand them).
    fn name(&mut self, i: u64) -> R<Rc<str>> {
        let key = u32::try_from(i).map_err(|_| "bytecode: bad string index")?;
        if let Some(s) = self.interned.get(&key) {
            return Ok(s.clone());
        }
        let s = intern_name(self.raw(i)?);
        self.interned.insert(key, s.clone());
        Ok(s)
    }
}

// ---- constants --------------------------------------------------------------------------------

const CONST_TAGS: prim_const::Tags = prim_const::Tags {
    undefined: 0,
    empty: None,
    null: 1,
    false_: 2,
    true_: 3,
    num: 4,
    str: 5,
    bigint: 6,
};

/// Strings are string-table indices; numbers are the little-endian bits.
struct ConstSink<'a> {
    out: &'a mut Vec<u8>,
    strings: &'a mut Strings,
}

impl prim_const::Sink for ConstSink<'_> {
    fn tag(&mut self, tag: u8) {
        self.out.push(tag);
    }
    fn num(&mut self, n: f64) {
        self.out.extend_from_slice(&n.to_bits().to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        let i = self.strings.idx(s);
        uv(self.out, i as u64);
    }
    fn sign(&mut self, negative: bool) {
        self.out.push(negative as u8);
    }
}

struct ConstSource<'a, 'b> {
    r: &'a mut Rd<'b>,
    strings: &'a StrTable,
}

impl prim_const::Source for ConstSource<'_, '_> {
    fn tag(&mut self) -> R<u8> {
        self.r.u8()
    }
    fn num(&mut self) -> R<f64> {
        Ok(f64::from_bits(u64::from_le_bytes(
            self.r.bytes(8)?.try_into().unwrap(),
        )))
    }
    fn str(&mut self) -> R<&str> {
        let i = self.r.uv()?;
        self.strings.raw(i)
    }
    fn sign(&mut self) -> R<bool> {
        Ok(self.r.u8()? != 0)
    }
}

// ---- chunk encode -----------------------------------------------------------------------------

/// Serialize one chunk. `fn_index` maps each inner function template (by `Rc` identity) to its
/// unit function index. `Err` = the chunk holds something this codec does not carry (the
/// function then simply has no entry and compiles at run time).
fn enc_chunk(
    out: &mut Vec<u8>,
    strings: &mut Strings,
    fn_index: &HashMap<*const Function, u32>,
    chunk: &Chunk,
) -> R<()> {
    // Exhaustive: a new `Chunk` field is a compile error here until the codec decides whether
    // it is compile output (serialize it) or runtime state (rebuild it in `dec_chunk`).
    let Chunk {
        debug_name: _,
        ops,
        consts,
        names,
        n_slots,
        slot_names,
        n_params,
        arguments_slot,
        var_force_resets,
        uses_this,
        funcs,
        classes,
        rest_slot,
        virt_base,
        cap_inits,
        activation_layout: _, // recomputed from cap_inits/env_this/names
        env_this,
        caches,
        obj_maps,
        name_caches,
        name_chains: _,
        name_paths,
        name_pins,
        cap_caches,
        cap_pins,
        switch_tables: _, // runtime state; sized from the SwitchLK ops on decode
        derived,
        reflect_args,
        positions,
        inline_cbs: _, // runtime state; rescanned from the ops
        #[cfg(feature = "compiler")]
        #[cfg(feature = "compiler")]
        shared: _,
    } = chunk;
    if !classes.is_empty() {
        return Err("class definitions are not carried by the codec".into());
    }
    if *n_slots != slot_names.len()
        || name_paths.len() != name_caches.len()
        || name_pins.borrow().len() != name_caches.len()
        || cap_caches.len() != names.len()
        || cap_pins.borrow().len() != names.len()
    {
        return Err("chunk tables disagree with the compiler's invariants".into());
    }
    uv(out, super::verify::validate(chunk)? as u64);
    uv(out, ops.len() as u64);
    for &op in ops {
        enc_op(out, op);
    }
    uv(out, consts.len() as u64);
    for c in consts {
        prim_const::encode(&mut ConstSink { out, strings }, &CONST_TAGS, c)?;
    }
    uv(out, names.len() as u64);
    for n in names {
        uv(out, strings.idx(n) as u64);
    }
    uv(out, slot_names.len() as u64);
    for n in slot_names {
        uv(out, strings.idx(n) as u64);
    }
    uv(out, *n_params as u64);
    out.push(
        (*uses_this as u8)
            | (*env_this as u8) << 1
            | (arguments_slot.is_some() as u8) << 2
            | (rest_slot.is_some() as u8) << 3
            | (*derived as u8) << 4
            | (*reflect_args as u8) << 5
            | (virt_base.is_some() as u8) << 6,
    );
    if let Some(s) = arguments_slot {
        uv(out, *s as u64);
    }
    if let Some(s) = rest_slot {
        uv(out, *s as u64);
    }
    if let Some(s) = virt_base {
        uv(out, *s as u64);
    }
    uv(out, var_force_resets.len() as u64);
    for &s in var_force_resets {
        uv(out, s as u64);
    }
    uv(out, funcs.len() as u64);
    for f in funcs {
        let i = fn_index
            .get(&Rc::as_ptr(f))
            .ok_or("inner function is not a node of the unit's AST")?;
        uv(out, *i as u64);
    }
    uv(out, cap_inits.len() as u64);
    for ci in cap_inits {
        match ci {
            CapInit::Param(k, name) => {
                out.push(0);
                uv(out, *k as u64);
                uv(out, strings.idx(name) as u64);
            }
            CapInit::Var(name) => {
                out.push(1);
                uv(out, strings.idx(name) as u64);
            }
            CapInit::Fn(k, name) => {
                out.push(2);
                uv(out, *k as u64);
                uv(out, strings.idx(name) as u64);
            }
            CapInit::Lexical(name, is_const) => {
                out.push(3);
                uv(out, strings.idx(name) as u64);
                out.push(*is_const as u8);
            }
        }
    }
    uv(out, caches.len() as u64);
    uv(out, obj_maps.len() as u64);
    uv(out, name_caches.len() as u64);
    // The call-site position table, already a compact byte string (see `positions`).
    uv(out, positions.len() as u64);
    out.extend_from_slice(positions);
    Ok(())
}

// ---- chunk decode -----------------------------------------------------------------------------

fn dec_chunk(
    r: &mut Rd,
    strings: &mut StrTable,
    funcs_of_unit: &dyn Fn(usize) -> Option<Rc<Function>>,
) -> R<Chunk> {
    let n = r.len()?;
    let mut ops = Vec::with_capacity(n);
    for _ in 0..n {
        ops.push(dec_op(r)?);
    }
    let n = r.len()?;
    let mut consts = Vec::with_capacity(n);
    for _ in 0..n {
        consts.push(prim_const::decode(
            &mut ConstSource { r, strings },
            &CONST_TAGS,
        )?);
    }
    let n = r.len()?;
    let mut names = Vec::with_capacity(n);
    for _ in 0..n {
        let i = r.uv()?;
        names.push(strings.name(i)?);
    }
    let n = r.len()?;
    let mut slot_names = Vec::with_capacity(n);
    for _ in 0..n {
        let i = r.uv()?;
        slot_names.push(Rc::from(strings.raw(i)?));
    }
    let n_params = r.usize()?;
    let flags = r.u8()?;
    let arguments_slot = if flags & 4 != 0 {
        Some(u16::get(r)?)
    } else {
        None
    };
    let rest_slot = if flags & 8 != 0 {
        Some(u16::get(r)?)
    } else {
        None
    };
    let virt_base = if flags & 64 != 0 {
        Some(u16::get(r)?)
    } else {
        None
    };
    let n = r.len()?;
    let mut var_force_resets = Vec::with_capacity(n);
    for _ in 0..n {
        var_force_resets.push(u16::get(r)?);
    }
    let n = r.len()?;
    let mut funcs = Vec::with_capacity(n);
    for _ in 0..n {
        let i = r.usize()?;
        funcs.push(funcs_of_unit(i).ok_or("bytecode: bad function index")?);
    }
    let n = r.len()?;
    let mut cap_inits = Vec::with_capacity(n);
    for _ in 0..n {
        cap_inits.push(match r.u8()? {
            0 => {
                let k = u16::get(r)?;
                let i = r.uv()?;
                CapInit::Param(k, Rc::from(strings.raw(i)?))
            }
            1 => {
                let i = r.uv()?;
                CapInit::Var(Rc::from(strings.raw(i)?))
            }
            2 => {
                let k = u16::get(r)?;
                let i = r.uv()?;
                CapInit::Fn(k, Rc::from(strings.raw(i)?))
            }
            3 => {
                let i = r.uv()?;
                let name = Rc::from(strings.raw(i)?);
                CapInit::Lexical(name, bool::get(r)?)
            }
            t => return Err(format!("bytecode: bad cap init tag {t}")),
        });
    }
    let n_caches = r.usize()?;
    let n_obj_maps = r.usize()?;
    let n_name_caches = r.usize()?;
    let n_positions = r.len()?;
    let positions: Box<[u8]> = r.bytes(n_positions)?.into();
    if n_caches > r.b.len() || n_obj_maps > r.b.len() || n_name_caches > r.b.len() {
        return Err("bytecode: bad cache count".into());
    }
    let env_this = flags & 2 != 0;
    // Runtime state below: built exactly as `compile` builds it.
    let cap_cache_len = names.len();
    let n_switch_tables = ops
        .iter()
        .filter_map(|op| match op {
            Op::SwitchLK(_, t) => Some(*t as usize + 1),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    if n_switch_tables > ops.len() {
        return Err("bytecode: bad switch table count".into());
    }
    let activation_layout = activation::ActivationLayout::new(&cap_inits, env_this, &names);
    Ok(Chunk {
        debug_name: "<precompiled>".into(),
        ops,
        consts,
        names,
        n_slots: slot_names.len(),
        slot_names,
        n_params,
        arguments_slot,
        var_force_resets,
        uses_this: flags & 1 != 0,
        funcs,
        classes: Vec::new(),
        rest_slot,
        virt_base,
        cap_inits,
        activation_layout,
        env_this,
        caches: super::PropCaches::new(n_caches),
        obj_maps: (0..n_obj_maps).map(|_| OnceCell::new()).collect(),
        name_pins: RefCell::new(vec![None; n_name_caches]),
        name_paths: (0..n_name_caches).map(|_| RefCell::new(None)).collect(),
        name_caches: (0..n_name_caches)
            .map(|_| Cell::new(NameIc::EMPTY))
            .collect(),
        name_chains: vec![Cell::new(super::NameChain::EMPTY); n_name_caches],
        cap_caches: vec![Cell::new(NameIc::EMPTY); cap_cache_len],
        cap_pins: RefCell::new(vec![None; cap_cache_len]),
        switch_tables: (0..n_switch_tables).map(|_| OnceCell::new()).collect(),
        derived: flags & 16 != 0,
        reflect_args: flags & 32 != 0,
        positions,
        inline_cbs: Default::default(),
        #[cfg(feature = "compiler")]
        #[cfg(feature = "compiler")]
        shared: Default::default(),
    })
}

// ---- unit sections ----------------------------------------------------------------------------

/// What building a unit's bytecode section did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SectionStats {
    /// Functions in the unit.
    pub functions: usize,
    /// Functions whose chunk is in the section.
    pub chunks: usize,
    /// Functions the bytecode compiler refused (recorded, so run time does not retry).
    pub refused: usize,
    /// Functions that compiled but whose chunk this codec could not carry (compile at run time).
    pub unserializable: usize,
}

/// Compile every function of a unit (`funcs`: the unit's functions in function-index order,
/// as the stripped AST encoder returns them) and serialize the results.
/// The directive that marks a function as run-once (see [`encode_unit`]).
pub const RUN_ONCE: &str = "lumen:run-once";

/// Whether `body` opens with the [`RUN_ONCE`] directive.
pub(crate) fn opens_run_once(body: &[crate::ast::Stmt]) -> bool {
    matches!(body.first(), Some(crate::ast::Stmt::Expr(crate::ast::Expr::Str(s))) if &**s == RUN_ONCE)
}

fn is_run_once(f: &Function) -> bool {
    f.parsed_body().is_some_and(|body| opens_run_once(&body))
}

#[cfg(feature = "compiler")]
fn chunk_trailer(chunk: &Chunk) -> Vec<u8> {
    super::shared::image::trailer(chunk)
}

#[cfg(not(feature = "compiler"))]
fn chunk_trailer(_: &Chunk) -> Vec<u8> {
    Vec::new()
}

pub(crate) fn encode_unit(funcs: &[Rc<Function>]) -> (Vec<u8>, SectionStats) {
    let fn_index: HashMap<*const Function, u32> = funcs
        .iter()
        .enumerate()
        .map(|(i, f)| (Rc::as_ptr(f), i as u32))
        .collect();
    let mut strings = Strings::default();
    let mut stats = SectionStats {
        functions: funcs.len(),
        ..SectionStats::default()
    };
    // (index, None = refused | Some(chunk bytes))
    let mut entries: Vec<(u32, Option<Vec<u8>>)> = Vec::new();
    for (i, f) in funcs.iter().enumerate() {
        // A function whose body opens with the `"lumen:run-once"` directive (a lazily loaded
        // glue file's body, a module factory) is left to the tree-walker: its chunk would stay
        // attached to the function node for good, while a body the tree-walker ran is released
        // again by the collector.
        let run_once = is_run_once(f);
        match if run_once { None } else { super::compile(f) } {
            None => {
                stats.refused += 1;
                entries.push((i as u32, None));
            }
            Some(chunk) => {
                let mut buf = Vec::new();
                match enc_chunk(&mut buf, &mut strings, &fn_index, &chunk) {
                    Ok(()) => {
                        let trailer = chunk_trailer(&chunk);
                        uv(&mut buf, trailer.len() as u64);
                        buf.extend_from_slice(&trailer);
                        stats.chunks += 1;
                        entries.push((i as u32, Some(buf)));
                    }
                    Err(_) => stats.unserializable += 1,
                }
            }
        }
    }
    // Layout: function count, string count, string data length, the section's total length (a
    // truncated section is rejected without reading it), the strings' offsets (u32 LE), the
    // strings, one (start, len) u32 LE pair per function, then the chunks' bytes. The tables
    // are fixed-width so a loader finds a string or a function's chunk without reading the
    // rest of the section.
    let mut data = Vec::new();
    let mut offsets = Vec::with_capacity(strings.list.len() * 4);
    for s in &strings.list {
        offsets.extend_from_slice(&(data.len() as u32).to_le_bytes());
        uv(&mut data, s.len() as u64);
        data.extend_from_slice(s.as_bytes());
    }
    let mut counts = Vec::new();
    uv(&mut counts, funcs.len() as u64);
    uv(&mut counts, strings.list.len() as u64);
    uv(&mut counts, data.len() as u64);
    let tables = offsets.len() + data.len() + funcs.len() * 8;
    let chunk_bytes: usize = entries
        .iter()
        .map(|(_, e)| e.as_ref().map_or(0, Vec::len))
        .sum();
    // The total length is itself a varint, so its width is settled by trying widths until it fits.
    let mut total_len = Vec::new();
    loop {
        let mut next = Vec::new();
        uv(
            &mut next,
            (counts.len() + total_len.len() + tables + chunk_bytes) as u64,
        );
        let settled = next.len() == total_len.len();
        total_len = next;
        if settled {
            break;
        }
    }
    let mut head = counts;
    head.extend_from_slice(&total_len);
    head.extend_from_slice(&offsets);
    head.extend_from_slice(&data);
    let chunks_at = head.len() + funcs.len() * 8;
    let mut table = vec![0u8; funcs.len() * 8];
    let mut chunks = Vec::new();
    for (i, e) in &entries {
        let (start, len) = match e {
            None => (u32::MAX, 0),
            Some(bytes) => {
                let start = (chunks_at + chunks.len()) as u32;
                chunks.extend_from_slice(bytes);
                (start, bytes.len() as u32)
            }
        };
        let at = *i as usize * 8;
        table[at..at + 4].copy_from_slice(&start.to_le_bytes());
        table[at + 4..at + 8].copy_from_slice(&len.to_le_bytes());
    }
    head.extend_from_slice(&table);
    head.extend_from_slice(&chunks);
    (head, stats)
}

/// A bytecode section's tables, located (not read): the string offsets and data, and the
/// per-function entries.
struct Section<'a> {
    offsets: &'a [u8],
    data: &'a [u8],
    /// Where the (start, len) pairs begin within the section.
    entries_at: usize,
    /// The section's own length: what follows is its native tail.
    base_len: usize,
}

fn parse_section(section: &[u8], fn_count: usize) -> R<Section<'_>> {
    let mut r = Rd { b: section, pos: 0 };
    if r.usize()? != fn_count {
        return Err("bytecode: function count does not match the unit's AST".into());
    }
    let strings = r.usize()?;
    let data_len = r.usize()?;
    let base_len = r.usize()?;
    if base_len > section.len() {
        return Err("bytecode: section length does not match".into());
    }
    let section = &section[..base_len];
    let bad = || "bytecode: truncated tables".to_string();
    let offsets_end = r
        .pos
        .checked_add(strings.checked_mul(4).ok_or_else(bad)?)
        .ok_or_else(bad)?;
    let data_end = offsets_end.checked_add(data_len).ok_or_else(bad)?;
    let entries_at = data_end;
    let entries_end = entries_at
        .checked_add(fn_count.checked_mul(8).ok_or_else(bad)?)
        .ok_or_else(bad)?;
    if entries_end > section.len() {
        return Err(bad());
    }
    Ok(Section {
        offsets: &section[r.pos..offsets_end],
        data: &section[offsets_end..data_end],
        entries_at,
        base_len,
    })
}

/// A chunk of a section and the shared-loop trailer stored after it.
fn dec_chunk_at<'a>(
    bytes: &'a [u8],
    strings: &mut StrTable,
    funcs: &dyn Fn(usize) -> Option<Rc<Function>>,
) -> R<(Chunk, &'a [u8])> {
    let mut cr = Rd { b: bytes, pos: 0 };
    let max_stack = cr.usize()?;
    let chunk = dec_chunk(&mut cr, strings, funcs)?;
    if super::verify::validate(&chunk)? > max_stack {
        return Err("bytecode: declared stack bound exceeded".into());
    }
    let n = cr.len()?;
    let trailer = cr.bytes(n)?;
    if cr.pos != bytes.len() {
        return Err("bytecode: trailing bytes in chunk".into());
    }
    Ok((chunk, trailer))
}

/// A unit whose chunks decode on demand (see [`attach_unit`]): the unit's AST holds it, and a
/// function finds its chunk by its own index.
pub(crate) struct LazyUnit {
    section: lumen_common::bytes::Bytes,
    strings: RefCell<StrTable>,
    /// Where each function's entry begins within `section`, by function index: 8 bytes of
    /// `(start, len)` u32 LE, [`NO_ENTRY`], [`REFUSED`], or the chunk's range within `section`.
    entries_at: usize,
    /// The section's own length; a native image follows it, if there is one.
    #[cfg_attr(not(feature = "compiler"), allow(dead_code))]
    base_len: usize,
}

impl LazyUnit {
    fn entry(&self, idx: usize) -> (u32, u32) {
        let at = self.entries_at + idx * 8;
        match self.section.get(at..at + 8) {
            Some(b) => (
                u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            ),
            None => NO_ENTRY,
        }
    }

    /// The native image stored after the section, if any.
    #[cfg(feature = "compiler")]
    fn tail(&self) -> Option<lumen_common::bytes::Bytes> {
        if self.base_len >= self.section.len() {
            return None;
        }
        self.section.slice(self.base_len..self.section.len())
    }

    /// The decoded chunk of function `idx` and its shared-loop trailer.
    fn chunk(
        &self,
        ast: &Rc<crate::snapshot::SplitUnit>,
        idx: usize,
    ) -> R<Option<(Chunk, &[u8])>> {
        let (start, len) = self.entry(idx);
        if (start, len) == NO_ENTRY || (start, len) == REFUSED {
            return Ok(None);
        }
        let end = (start as usize)
            .checked_add(len as usize)
            .ok_or("bytecode: bad chunk length")?;
        let bytes = self
            .section
            .get(start as usize..end)
            .ok_or("bytecode: bad chunk range")?;
        let lookup = |i: usize| ast.function(i).ok();
        let (mut chunk, trailer) = dec_chunk_at(bytes, &mut self.strings.borrow_mut(), &lookup)?;
        if let Ok(function) = ast.function(idx) {
            chunk.debug_name = function
                .name
                .clone()
                .unwrap_or_else(|| "<anonymous>".into());
        }
        Ok(Some((chunk, trailer)))
    }
}

/// Strict tooling validation, without running JavaScript or populating code caches.
pub(crate) fn validate_unit(ast: &Rc<crate::snapshot::SplitUnit>) -> R<()> {
    if let Some(unit) = ast.chunks() {
        for idx in 0..ast.fn_count() {
            #[cfg(feature = "compiler")]
            if let Some((chunk, trailer)) = unit.chunk(ast, idx)? {
                super::shared::image::validate(&Rc::new(chunk), trailer)?;
            }
            #[cfg(not(feature = "compiler"))]
            unit.chunk(ast, idx)?;
        }
    }
    Ok(())
}

/// Every function of `ast` that has a chunk in its attached section, decoded (not attached to
/// the functions), with its function index. A chunk gets the prototype of its trailer.
#[cfg(feature = "compiler")]
pub(crate) fn unit_chunks(ast: &Rc<crate::snapshot::SplitUnit>) -> R<Vec<(usize, Rc<Chunk>)>> {
    let Some(unit) = ast.chunks() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for idx in 0..ast.fn_count() {
        if let Some((chunk, trailer)) = unit.chunk(ast, idx)? {
            let chunk = Rc::new(chunk);
            let _ = super::shared::image::attach(&chunk, trailer);
            out.push((idx, chunk));
        }
    }
    Ok(out)
}

/// The native image stored after `ast`'s attached bytecode section, if there is one.
#[cfg(feature = "compiler")]
pub(crate) fn native_tail(ast: &Rc<crate::snapshot::SplitUnit>) -> Option<lumen_common::bytes::Bytes> {
    ast.chunks()?.tail()
}

const NO_ENTRY: (u32, u32) = (0, 0);
const REFUSED: (u32, u32) = (u32::MAX, 0);

/// Attach a unit's bytecode section to its AST: every function the unit decodes (now or
/// later — function headers decode on demand, see [`crate::snapshot::SplitUnit`]) is passed
/// here. A recorded refusal goes straight into the function's code cache (it stays on the
/// tree-walker, no compile attempt); a chunk is registered and decoded when the function first
/// tiers up (`compile` consults [`take_precompiled`]) — decoding every chunk of a large bundle
/// costs far more than the few compiles a typical load performs. A function whose cache is
/// already filled is left alone.
pub(crate) fn attach_unit(
    section: impl Into<lumen_common::bytes::Bytes>,
    ast: &Rc<crate::snapshot::SplitUnit>,
) -> R<()> {
    let section = section.into();
    let _mem = crate::memstats::enter(crate::memstats::Cat::ChunkDecode);
    let Section {
        offsets,
        data,
        entries_at,
        base_len,
    } = parse_section(&section, ast.fn_count())?;
    let offsets_start = offsets.as_ptr() as usize - section.as_ptr() as usize;
    let data_start = data.as_ptr() as usize - section.as_ptr() as usize;
    let offsets = section
        .slice(offsets_start..offsets_start + offsets.len())
        .unwrap();
    let data = section.slice(data_start..data_start + data.len()).unwrap();
    let unit = Rc::new(LazyUnit {
        section,
        strings: RefCell::new(StrTable {
            offsets,
            data,
            interned: Default::default(),
        }),
        entries_at,
        base_len,
    });
    ast.set_chunks(unit.clone());
    ast.set_hook(Box::new(move |idx, f| register(&unit, idx, f)));
    Ok(())
}

/// [`attach_unit`]'s per-function step.
fn register(unit: &Rc<LazyUnit>, idx: usize, f: &Rc<Function>) {
    match unit.entry(idx) {
        NO_ENTRY => {}
        REFUSED => {
            if f.code.set(None).is_ok() {
                REFUSALS.fetch_add(1, Relaxed);
            }
        }
        _ => {
            if f.code.get().is_some() {
                return;
            }
            // Tier up on the first call: the chunk is ready, and running the function on the
            // tree-walker first would decode its (deferred) body.
            f.calls.set(f.calls.get().max(u32::MAX - 1));
            REGISTERED.fetch_add(1, Relaxed);
        }
    }
}

/// Decode `f`'s registered chunk into its code cache now (`LUMEN_AOT_EAGER`, verification).
pub(crate) fn attach_now(f: &Rc<Function>) {
    if f.code.get().is_none() {
        if let Some(chunk) = take_precompiled(f) {
            let _ = f.code.set(Some(chunk));
        }
    }
}

/// Precompiled chunks registered and not yet decoded (for the `LUMEN_MEM_STATS` report).
pub(crate) fn lazy_registered() -> usize {
    REGISTERED
        .load(Relaxed)
        .saturating_sub(ATTACHED.load(Relaxed)) as usize
}

/// The precompiled chunk registered for `func`, decoded (the caller caches it in `func.code`).
/// `None` = nothing registered, or its bytes failed to decode — the caller compiles as usual.
pub(crate) fn take_precompiled(func: &Function) -> Option<Rc<Chunk>> {
    let _mem = crate::memstats::enter(crate::memstats::Cat::ChunkDecode);
    let (ast, idx) = {
        let lazy = func.lazy.borrow();
        let aot = lazy.as_ref()?.aot.as_ref()?;
        (aot.unit.clone(), aot.idx)
    };
    let unit = ast.chunks()?;
    let (chunk, trailer) = unit.chunk(&ast, idx).ok()??;
    ATTACHED.fetch_add(1, Relaxed);
    let chunk = Rc::new(chunk);
    #[cfg(feature = "compiler")]
    let _ = super::shared::image::attach(&chunk, trailer);
    #[cfg(not(feature = "compiler"))]
    let _ = trailer;
    Some(chunk)
}

/// Verification: for every function of a decoded unit, compile it afresh and compare with what
/// its code cache holds (attached from a blob) — byte for byte under this codec, with the op
/// listings in the error. Returns (chunks compared, refusals confirmed).
pub(crate) fn verify_unit(funcs: &[Rc<Function>]) -> R<(usize, usize)> {
    let fn_index: HashMap<*const Function, u32> = funcs
        .iter()
        .enumerate()
        .map(|(i, f)| (Rc::as_ptr(f), i as u32))
        .collect();
    let mut strings = Strings::default();
    let (mut compared, mut refusals) = (0, 0);
    for (i, f) in funcs.iter().enumerate() {
        let Some(attached) = f.code.get() else {
            continue;
        };
        let fresh = super::compile(f);
        match (attached, fresh) {
            (None, None) => refusals += 1,
            (Some(a), Some(b)) => {
                let (mut ea, mut eb) = (Vec::new(), Vec::new());
                enc_chunk(&mut ea, &mut strings, &fn_index, a)?;
                enc_chunk(&mut eb, &mut strings, &fn_index, &b)?;
                if ea != eb {
                    return Err(format!(
                        "function #{i} ({:?}): attached chunk differs from a fresh compile\n\
                         attached: {:?}\nfresh:    {:?}",
                        f.name, a.ops, b.ops
                    ));
                }
                compared += 1;
            }
            (a, b) => {
                return Err(format!(
                    "function #{i} ({:?}): attached {} but a fresh compile {}",
                    f.name,
                    if a.is_some() { "a chunk" } else { "a refusal" },
                    if b.is_some() { "succeeds" } else { "refuses" },
                ))
            }
        }
    }
    Ok((compared, refusals))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn op_tags_are_distinct_and_dense() {
        let mut seen = [false; 256];
        for (i, &t) in OP_TAGS.iter().enumerate() {
            assert!(!seen[t as usize], "op tag {t} used twice");
            seen[t as usize] = true;
            assert_eq!(t as usize, i, "op tags should be dense and in table order");
        }
    }

    #[test]
    fn fingerprint_is_nonzero_and_covers_the_op_table() {
        assert_ne!(FINGERPRINT, 0);
        assert!(OP_SIG.contains("MakeClosure"));
    }

    /// `src`'s functions (in index order) and its split AST, as an ahead-of-time blob holds
    /// them; the unit decodes a second, independent set of functions.
    fn unit_of(src: &str) -> (Vec<Rc<Function>>, Rc<crate::snapshot::SplitUnit>) {
        let body =
            crate::parser::with_eager_bodies(|| crate::parser::parse_script(src, false)).unwrap();
        let unit = crate::snapshot::encode_split(&body, None);
        let ast: &'static [u8] = Box::leak(unit.ast.into_boxed_slice());
        let bodies: &'static [u8] = Box::leak(unit.bodies.into_boxed_slice());
        let split = crate::snapshot::SplitUnit::new(
            ast,
            Rc::from(""),
            None,
            Box::new(move |start, len| Ok(std::borrow::Cow::Borrowed(&bodies[start..start + len]))),
        )
        .unwrap();
        (unit.funcs, split)
    }

    /// Attach `section` to `unit` and decode all its functions: `(functions, chunks
    /// registered, refusals attached)`.
    fn attach_all(
        section: &'static [u8],
        unit: &Rc<crate::snapshot::SplitUnit>,
    ) -> (Vec<Rc<Function>>, usize, usize) {
        attach_unit(section, unit).unwrap();
        let funcs = unit.all_functions().unwrap();
        let chunks = funcs
            .iter()
            .enumerate()
            .filter(|(i, f)| {
                f.code.get().is_none()
                    && unit
                        .chunks()
                        .is_some_and(|u| !matches!(u.entry(*i), NO_ENTRY | REFUSED))
            })
            .count();
        let refusals = funcs
            .iter()
            .filter(|f| matches!(f.code.get(), Some(None)))
            .count();
        (funcs, chunks, refusals)
    }

    #[test]
    fn chunks_roundtrip_byte_for_byte() {
        let src = r#"
            function add(a, b) { return a + b; }
            function loop(n) { let s = 0; for (let i = 0; i < n; i++) s += i * 2.5; return s; }
            function consts() { return [1n, -0, NaN, "str\u{1F600}", null, true, false, 1e300]; }
            function closures(x) { const inc = () => x++; function h() { return x; } return inc() + h(); }
            function objs(o) { const p = { a: 1, b: o.c, d: /re+/gi }; delete p.a; return typeof o === "object" && o instanceof Object; }
            function args() { return arguments.length; }
            async function aw(p) { try { return await p; } catch (e) { throw e; } }
            function* gen() { yield 1; }
            async function* agen() { yield 1; }
            function refused(o) { with (o) { return x; } }
            function sw(x) { switch (x) { case 1: return 'a'; default: return 'b'; } }
        "#;
        let (funcs, unit) = unit_of(src);
        let (section, stats) = encode_unit(&funcs);
        assert!(stats.chunks >= 7, "{stats:?}");
        assert!(stats.refused >= 1, "the `with` body is refused: {stats:?}");
        // Decode against a second, independent parse of the same program.
        let section: &'static [u8] = Box::leak(section.into_boxed_slice());
        let (funcs2, chunks, refusals) = attach_all(section, &unit);
        assert_eq!((chunks, refusals), (stats.chunks, stats.refused));
        funcs2.iter().for_each(attach_now);
        let (compared, confirmed) = verify_unit(&funcs2).unwrap();
        assert_eq!((compared, confirmed), (chunks, refusals));
    }

    #[test]
    fn lazily_registered_chunks_decode_on_first_compile() {
        let src = "function f(a) { let s = 0; for (const x of a) s += x; return s; } function g() { return () => f([1, 2]); } function* h() {}";
        let (funcs, unit) = unit_of(src);
        let (section, stats) = encode_unit(&funcs);
        let section: &'static [u8] = Box::leak(section.into_boxed_slice());
        let (funcs2, chunks, refusals) = attach_all(section, &unit);
        assert_eq!((chunks, refusals), (stats.chunks, stats.refused));
        let fn_index: HashMap<*const Function, u32> = funcs2
            .iter()
            .enumerate()
            .map(|(i, f)| (Rc::as_ptr(f), i as u32))
            .collect();
        let mut strings = Strings::default();
        let mut decoded = 0;
        for f in &funcs2 {
            if f.code.get().is_some() {
                assert!(f.is_generator, "only the refusal is attached up front");
                continue;
            }
            // The registered chunk (consumed), then a real compile: identical.
            let pre = super::super::compile(f).expect("a registered chunk");
            let fresh = super::super::compile(f).expect("compiles");
            assert!(!Rc::ptr_eq(&pre, &fresh));
            let (mut a, mut b) = (Vec::new(), Vec::new());
            enc_chunk(&mut a, &mut strings, &fn_index, &pre).unwrap();
            enc_chunk(&mut b, &mut strings, &fn_index, &fresh).unwrap();
            assert_eq!(a, b);
            decoded += 1;
        }
        assert_eq!(decoded, chunks);
    }

    #[test]
    fn run_once_functions_are_left_to_the_tree_walker() {
        let src = r#"var a = function () { "lumen:run-once"; for (;;) break; }; var b = function () { for (;;) break; };"#;
        let (funcs, unit) = unit_of(src);
        let (section, stats) = encode_unit(&funcs);
        assert_eq!((stats.chunks, stats.refused), (1, 1), "{stats:?}");
        let section: &'static [u8] = Box::leak(section.into_boxed_slice());
        let (funcs2, chunks, refusals) = attach_all(section, &unit);
        assert_eq!((chunks, refusals), (1, 1));
        assert!(matches!(funcs2[0].code.get(), Some(None)));
    }

    #[test]
    fn invalid_chunk_operands_fall_back_to_compiling_the_ast() {
        let (funcs, unit) = unit_of("function f(a) { return a * 2 + 1; }");
        let (mut section, _) = encode_unit(&funcs);
        let at = parse_section(&section, funcs.len()).unwrap().entries_at;
        let start = u32::from_le_bytes(section[at..at + 4].try_into().unwrap()) as usize;
        let mut r = Rd {
            b: &section,
            pos: start,
        };
        r.uv().unwrap(); // declared stack bound
        r.uv().unwrap(); // instruction count
        let op = r.pos;
        assert!(matches!(dec_op(&mut r).unwrap(), Op::LoadLocal(0)));
        // Same encoded width, but a constant index that cannot exist in this function.
        section[op] = 0; // Const
        section[op + 1] = 63;
        attach_unit(lumen_common::bytes::Bytes::owned(section.into()), &unit).unwrap();
        let f = unit.function(0).unwrap();
        assert!(validate_unit(&unit).is_err());
        assert!(take_precompiled(&f).is_none());
        let compiled = super::super::compile(&f).unwrap();
        assert!(matches!(compiled.ops.first(), Some(Op::LoadLocal(0))));
    }

    #[test]
    fn declared_stack_bound_is_enforced() {
        let (funcs, unit) = unit_of("function f(a) { return a * 2 + 1; }");
        let (mut section, _) = encode_unit(&funcs);
        let at = parse_section(&section, funcs.len()).unwrap().entries_at;
        let start = u32::from_le_bytes(section[at..at + 4].try_into().unwrap()) as usize;
        assert!(section[start] > 0 && section[start] < 128);
        section[start] = 0;
        attach_unit(lumen_common::bytes::Bytes::owned(section.into()), &unit).unwrap();
        assert!(validate_unit(&unit).unwrap_err().contains("stack bound"));
        let f = unit.function(0).unwrap();
        assert!(take_precompiled(&f).is_none());
        assert!(super::super::compile(&f).is_some());
    }

    #[test]
    fn corrupt_sections_are_errors_not_panics() {
        let (funcs, unit) =
            unit_of("function f(a) { return a * 2 + 1; } function g() { return f(3); }");
        let (section, _) = encode_unit(&funcs);
        let section: &'static [u8] = Box::leak(section.into_boxed_slice());
        for cut in 0..section.len() {
            assert!(attach_unit(&section[..cut], &unit).is_err(), "cut at {cut}");
        }
        let (_, other) = unit_of("function f() {}");
        assert!(
            attach_unit(section, &other).is_err(),
            "function count mismatch"
        );
    }
}
