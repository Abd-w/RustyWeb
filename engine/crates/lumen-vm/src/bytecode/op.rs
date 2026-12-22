//! The core opcode set, instruction formats and per-op metadata.
//!
//! An instruction is one 32-bit word with the opcode in the low byte:
//!
//! | format | bits 8..16 | bits 16..24 | bits 24..32 |
//! |---|---|---|---|
//! | `Abc` | `A` | `B` | `C` |
//! | `Ad`  | `A` | `D` (signed 16 bits) ||
//! | `E`   | `E` (signed 24 bits) |||
//!
//! Some ops are followed by auxiliary words ([`Aux`]). Jump offsets (`D`, `E`) are relative to
//! the pc after the whole instruction (its auxiliary words included). Opcodes below
//! [`Op::COUNT`] are core ops; [`EXT_BASE`]`..=255` belong to the language ([`Lang::ext`]).
//!
//! [`Lang::ext`]: super::Lang::ext

/// First opcode of the language's extension range.
pub const EXT_BASE: u8 = 128;

/// The operand layout of an instruction word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Abc,
    Ad,
    E,
}

/// Auxiliary words after an instruction word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aux {
    None,
    /// One word.
    One,
    /// A constant index and an IC slot: one word `k | ic << 16` when `C == 0`, two words
    /// (`k`, `ic`) when `C == 1` (see [`Insn::k`](super::Insn::k)).
    KeyIc,
}

/// Static facts about an op, for decoders, verifiers and JIT front ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpInfo {
    pub name: &'static str,
    pub format: Format,
    pub aux: Aux,
    /// `flags::*` bits.
    pub flags: u16,
}

/// [`OpInfo::flags`] bits.
pub mod flags {
    /// `D` / `E` is a relative branch offset.
    pub const JUMP: u16 = 1;
    /// Never falls through to the next instruction.
    pub const TERM: u16 = 1 << 1;
    /// A taken branch is a loop backedge (tier counting).
    pub const BACK: u16 = 1 << 2;
    /// Carries an IC slot.
    pub const IC: u16 = 1 << 3;
    /// Calls a value (the instruction is one word: callers' pcs point after it).
    pub const CALL: u16 = 1 << 4;
    /// May call into the language's slow path.
    pub const SLOW: u16 = 1 << 5;
}

macro_rules! ops {
    ($( $(#[$m:meta])* $name:ident = $fmt:ident, $aux:ident $(, $flag:ident)* ; )*) => {
        /// A core opcode. `R(x)` is register `x` of the frame, `K(x)` constant `x`, `U(x)`
        /// upvalue `x`, `P(x)` child prototype `x`.
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Op {
            $( $(#[$m])* $name, )*
        }

        impl Op {
            /// Every core op, by opcode.
            pub const ALL: &'static [Op] = &[$(Op::$name),*];
            /// Number of core opcodes.
            pub const COUNT: usize = Self::ALL.len();

            const INFO: [OpInfo; Self::COUNT] = [
                $(OpInfo {
                    name: stringify!($name),
                    format: Format::$fmt,
                    aux: Aux::$aux,
                    flags: 0 $(| flags::$flag)*,
                },)*
            ];

            #[inline]
            pub const fn info(self) -> OpInfo {
                Self::INFO[self as usize]
            }
        }
    };
}

ops! {
    /// No operation.
    Nop = E, None;
    /// `R(A) = R(B)`
    Move = Abc, None;
    /// `R(A..=A+B) = nil`
    LoadNil = Abc, None;
    /// `R(A) = B != 0`, then skip `C` words.
    LoadBool = Abc, None, JUMP;
    /// `R(A) = D` (a small integer).
    LoadInt = Ad, None;
    /// `R(A) = K(D)`
    LoadK = Ad, None;
    /// `R(A) = K(aux)`
    LoadKX = Abc, One;
    /// `R(A) = U(B)`
    GetUpval = Abc, None;
    /// `R(A) = *U(B)` (the upvalue holds a cell).
    GetUpvalCell = Abc, None;
    /// `*U(B) = R(A)`
    SetUpvalCell = Abc, None;
    /// `R(A) = cell(R(B))`: box a captured-and-assigned local. Executed again at each
    /// declaration (each loop iteration), it gives every iteration a fresh variable.
    NewCell = Abc, None;
    /// `R(A) = *R(B)`
    GetCell = Abc, None;
    /// `*R(A) = R(B)`
    SetCell = Abc, None;
    /// `R(A) = closure(P(D))`, followed by one [`Op::Capture`] word per upvalue of `P(D)`.
    NewClosure = Ad, None;
    /// Not executed: an upvalue of the preceding [`Op::NewClosure`]. `A` is the kind
    /// ([`CAPTURE_REG`]: `R(B)`, [`CAPTURE_UPVAL`]: `U(B)`).
    Capture = Abc, None;
    /// `R(A) = globals[K(k)]`
    GetGlobal = Abc, KeyIc, IC, SLOW;
    /// `globals[K(k)] = R(A)`
    SetGlobal = Abc, KeyIc, IC, SLOW;
    /// `R(A) = R(B)[R(C)]`
    GetIndex = Abc, None, SLOW;
    /// `R(B)[R(C)] = R(A)`
    SetIndex = Abc, None, SLOW;
    /// `R(A) = R(B)[K(k)]`
    GetField = Abc, KeyIc, IC, SLOW;
    /// `R(B)[K(k)] = R(A)`
    SetField = Abc, KeyIc, IC, SLOW;
    /// `R(A+1) = R(B); R(A) = method R(B).K(k)`: the `obj:name(...)` prologue.
    Method = Abc, KeyIc, IC, SLOW;
    /// `R(A) = R(B) + R(C)`
    Add = Abc, None, SLOW;
    Sub = Abc, None, SLOW;
    Mul = Abc, None, SLOW;
    Div = Abc, None, SLOW;
    /// Floor division.
    IDiv = Abc, None, SLOW;
    Mod = Abc, None, SLOW;
    Pow = Abc, None, SLOW;
    /// `R(A) = R(B) + K(C)`
    AddK = Abc, None, SLOW;
    SubK = Abc, None, SLOW;
    MulK = Abc, None, SLOW;
    DivK = Abc, None, SLOW;
    IDivK = Abc, None, SLOW;
    ModK = Abc, None, SLOW;
    PowK = Abc, None, SLOW;
    /// `R(A) = -R(B)`
    Neg = Abc, None, SLOW;
    /// `R(A) = not R(B)`
    Not = Abc, None, SLOW;
    /// `R(A) = #R(B)`
    Len = Abc, None, SLOW;
    /// `R(A) = R(B) .. ... .. R(C)`
    Concat = Abc, None, SLOW;
    /// `R(A) = R(B) == R(C)`
    Eq = Abc, None, SLOW;
    Ne = Abc, None, SLOW;
    Lt = Abc, None, SLOW;
    Le = Abc, None, SLOW;
    Gt = Abc, None, SLOW;
    Ge = Abc, None, SLOW;
    /// `pc += D`
    Jump = Ad, None, JUMP, TERM;
    /// `pc += D` (a loop backedge).
    JumpBack = Ad, None, JUMP, TERM, BACK;
    /// `pc += E`
    JumpX = E, None, JUMP, TERM;
    /// `if R(A) then pc += D`
    JumpIf = Ad, None, JUMP, SLOW;
    /// `if not R(A) then pc += D`
    JumpIfNot = Ad, None, JUMP, SLOW;
    /// `if (R(A) == R(aux & 0xff)) != negated then pc += D` ([`CMP_NEGATE`] in `aux`).
    JumpIfEq = Ad, One, JUMP, SLOW;
    JumpIfNe = Ad, One, JUMP, SLOW;
    JumpIfLt = Ad, One, JUMP, SLOW;
    JumpIfLe = Ad, One, JUMP, SLOW;
    JumpIfGt = Ad, One, JUMP, SLOW;
    JumpIfGe = Ad, One, JUMP, SLOW;
    /// `R(A..A+C-1) = R(A)(R(A+1..A+B))`: `B - 1` arguments (`B == 0`: up to the top), `C - 1`
    /// results (`C == 0`: all, setting the top).
    Call = Abc, None, CALL, SLOW;
    /// `return R(A)(R(A+1..A+B))` (`B` as in [`Op::Call`]).
    TailCall = Abc, None, CALL, TERM, SLOW;
    /// `return R(A..A+B-1)` (`B == 0`: up to the top).
    Return = Abc, None, TERM;
    /// `R(A..A+B-1) = ...` (`B == 0`: all, setting the top).
    Varargs = Abc, None;
    /// Numeric `for` prologue over `R(A)` limit, `R(A+1)` step, `R(A+2)` index: check them, and
    /// `pc += D` (past the loop) when it runs no iteration.
    ForNPrep = Ad, None, JUMP, SLOW;
    /// `R(A+2) += R(A+1)`; while in range `pc += D` (back to the body).
    ForNLoop = Ad, None, JUMP, BACK;
    /// Generic `for` prologue over `R(A)` generator, `R(A+1)` state, `R(A+2)` control
    /// ([`Lang::iter_prep`](super::Lang::iter_prep)), then `pc += D` (to the
    /// [`Op::ForGenCall`]).
    ForGenPrep = Ad, None, JUMP, SLOW;
    /// `R(A+3..A+3+C) = R(A)(R(A+1), R(A+2))` (or the language's
    /// [`Lang::iter_next`](super::Lang::iter_next) fast path).
    ForGenCall = Abc, None, CALL, SLOW;
    /// `if R(A+3) != nil then R(A+2) = R(A+3); pc += D` (back to the body).
    ForGenLoop = Ad, None, JUMP, BACK;
    /// Enter a protected region: a throw continues at `pc + D` with the exception in `R(A)`.
    PushHandler = Ad, None, JUMP;
    /// Leave the innermost protected region of the frame.
    PopHandler = Abc, None;
    /// Suspend the coroutine yielding `R(A..A+B-1)` (`B == 0`: up to the top); the resume
    /// values land in `R(A..A+C-1)` (`C == 0`: all, setting the top).
    Yield = Abc, None;
    /// `R(A) = R(aux)`: reads a register beyond the 8-bit operands (frames of more than 256
    /// registers keep their extra registers out of every other op).
    MoveFrom = Abc, One;
    /// `R(aux) = R(A)`
    MoveTo = Abc, One;
    // Keep these groups in RegType order and append future opcodes after them.
    // R(A) = R(B) op R(C), with the indicated register representation as a
    // hint. A tag mismatch has exactly the semantics of the untyped op.
    AddI32 = Abc, None, SLOW;
    SubI32 = Abc, None, SLOW;
    MulI32 = Abc, None, SLOW;
    DivI32 = Abc, None, SLOW;
    RemI32 = Abc, None, SLOW;
    AddI64 = Abc, None, SLOW;
    SubI64 = Abc, None, SLOW;
    MulI64 = Abc, None, SLOW;
    DivI64 = Abc, None, SLOW;
    RemI64 = Abc, None, SLOW;
    AddF32 = Abc, None, SLOW;
    SubF32 = Abc, None, SLOW;
    MulF32 = Abc, None, SLOW;
    DivF32 = Abc, None, SLOW;
    RemF32 = Abc, None, SLOW;
    AddF64 = Abc, None, SLOW;
    SubF64 = Abc, None, SLOW;
    MulF64 = Abc, None, SLOW;
    DivF64 = Abc, None, SLOW;
    RemF64 = Abc, None, SLOW;
}

/// [`Op::Capture`] kind: the enclosing frame's register.
pub const CAPTURE_REG: u8 = 0;
/// [`Op::Capture`] kind: the enclosing closure's upvalue.
pub const CAPTURE_UPVAL: u8 = 1;

/// Bit of a compare-and-jump's aux word: jump when the comparison is false.
pub const CMP_NEGATE: u32 = 1 << 31;

const _: () = assert!(Op::COUNT <= EXT_BASE as usize);

impl Op {
    /// The core op of an opcode byte.
    #[inline]
    pub fn from_u8(b: u8) -> Option<Op> {
        Op::ALL.get(b as usize).copied()
    }

    #[inline]
    pub const fn has(self, flag: u16) -> bool {
        self.info().flags & flag != 0
    }
}

/// Representation known for a register at this instruction, not a promise
/// about the slot for the lifetime of the frame. A translator can propagate
/// these facts through copies and discard them at incompatible joins.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegType {
    I32,
    I64,
    F32,
    F64,
}

impl RegType {
    /// Specialize a register/register operation only when the two facts agree.
    pub fn binary(self, op: ArithOp, rhs: Self) -> Option<Op> {
        if self != rhs {
            return None;
        }
        let offset = match op {
            ArithOp::Add => 0,
            ArithOp::Sub => 1,
            ArithOp::Mul => 2,
            ArithOp::Div => 3,
            ArithOp::Mod => 4,
            _ => return None,
        };
        Op::from_u8(self.first() + offset)
    }

    pub(super) const fn first(self) -> u8 {
        Op::AddI32 as u8 + self as u8 * 5
    }
}

impl Op {
    pub fn reg_type(self) -> Option<RegType> {
        use Op::*;
        Some(match self {
            AddI32 | SubI32 | MulI32 | DivI32 | RemI32 => RegType::I32,
            AddI64 | SubI64 | MulI64 | DivI64 | RemI64 => RegType::I64,
            AddF32 | SubF32 | MulF32 | DivF32 | RemF32 => RegType::F32,
            AddF64 | SubF64 | MulF64 | DivF64 | RemF64 => RegType::F64,
            _ => return None,
        })
    }

    /// The same operation without register representation hints.
    #[inline]
    pub const fn untyped(self) -> Self {
        use Op::*;
        match self {
            AddI32 | AddI64 | AddF32 | AddF64 => Add,
            SubI32 | SubI64 | SubF32 | SubF64 => Sub,
            MulI32 | MulI64 | MulF32 | MulF64 => Mul,
            DivI32 | DivI64 | DivF32 | DivF64 => Div,
            RemI32 | RemI64 | RemF32 | RemF64 => Mod,
            _ => self,
        }
    }
}

/// An arithmetic operator (see [`Lang::arith_num`](super::Lang::arith_num)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    IDiv,
    Mod,
    Pow,
}

impl ArithOp {
    /// The operator of a register, constant or specialized arithmetic instruction.
    pub fn of(op: Op) -> Option<ArithOp> {
        use ArithOp::*;
        Some(match op.untyped() {
            Op::Add | Op::AddK => Add,
            Op::Sub | Op::SubK => Sub,
            Op::Mul | Op::MulK => Mul,
            Op::Div | Op::DivK => Div,
            Op::IDiv | Op::IDivK => IDiv,
            Op::Mod | Op::ModK => Mod,
            Op::Pow | Op::PowK => Pow,
            _ => return None,
        })
    }
}

/// A comparison. Each is its own op: languages differ in how `>` relates to `<` (operand
/// evaluation order, reflected dunders) and `!=` to `==` (`__ne__`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    /// The comparison of `Eq..=Ge` or `JumpIfEq..=JumpIfGe`.
    pub fn of(op: Op) -> Option<CmpOp> {
        use CmpOp::*;
        Some(match op {
            Op::Eq | Op::JumpIfEq => Eq,
            Op::Ne | Op::JumpIfNe => Ne,
            Op::Lt | Op::JumpIfLt => Lt,
            Op::Le | Op::JumpIfLe => Le,
            Op::Gt | Op::JumpIfGt => Gt,
            Op::Ge | Op::JumpIfGe => Ge,
            _ => return None,
        })
    }

    /// IEEE comparison of two numbers.
    #[inline(always)]
    pub fn num(self, a: f64, b: f64) -> bool {
        match self {
            CmpOp::Eq => a == b,
            CmpOp::Ne => a != b,
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
        }
    }

    #[inline(always)]
    pub fn int(self, a: i64, b: i64) -> bool {
        match self {
            CmpOp::Eq => a == b,
            CmpOp::Ne => a != b,
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
        }
    }
}
