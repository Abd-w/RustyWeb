//! `impl Lang for JsLang`: the JS semantics of the shared loop's hooks, and the extension ops.

use std::cell::Cell;

#[cfg(feature = "jit")]
use lumen_vm::bytecode::jit::{ElemSpec, IcFieldSpec, PackFns};
use lumen_vm::bytecode::jit::{CallSpec, ExtJit, Int32Op, JitMode, JitSpec, RcSpec, Truth};
use lumen_vm::bytecode::{
    ArithOp, CallOther, Callee, CmpOp, ExtCtx, ExtFlow, FoldUses, FrameEntry, Insn, Lang, MathCall, Moved, NativeCall,
    NativeRet, Thread, VmError,
};

use super::translate::{ext, Data, Mark, BIT_KINDS};
use crate::bytecode::{IcFront, IcState, UpdKind};
use crate::interpreter::{Abrupt, Interp};
use crate::value::Value;

/// The interpreter as the shared loop's language. `repr(transparent)`: a `&mut Interp` is a
/// `&mut JsLang`.
#[repr(transparent)]
pub struct JsLang(pub(crate) Interp);

pub(crate) type JsThread = Thread<JsLang>;

impl JsLang {
    #[inline(always)]
    pub(crate) fn of(i: &mut Interp) -> &mut JsLang {
        // SAFETY: `repr(transparent)` over `Interp`.
        unsafe { &mut *(i as *mut Interp as *mut JsLang) }
    }

    /// The thrown value of `a`; a non-throw completion is parked in the state and travels as
    /// the uncatchable `Empty`.
    #[cold]
    pub(super) fn abrupt(&mut self, a: Abrupt) -> Value {
        match a {
            Abrupt::Throw(v) => v,
            other => {
                self.0.vm_shared.abrupt = Some(other);
                Value::Empty
            }
        }
    }

    fn lift<T>(&mut self, r: Result<T, Abrupt>) -> Result<T, Value> {
        r.map_err(|a| self.abrupt(a))
    }

    /// The call window of an accessor function that runs on the loop, its receiver below it.
    #[inline]
    fn accessor_window(&self, th: &mut JsThread, this: Value, f: Value) -> Option<(usize, usize)> {
        if !matches!(self.callee_in(&f), Callee::Closure(_)) {
            return None;
        }
        let at = th.top();
        let w = th.window_mut(at, at + 2);
        w[0] = this;
        w[1] = f;
        Some((at + 1, 0))
    }

    /// The chunk name of a field key constant (see `translate::T::name_key`).
    fn field_name(&self, key: &Value) -> std::rc::Rc<str> {
        self.field_name_ref(key).clone()
    }

    #[inline(always)]
    fn field_name_ref<'a>(&self, key: &Value) -> &'a std::rc::Rc<str> {
        let Value::Num(n) = key else {
            unreachable!("field keys are name indices")
        };
        let f = self.0.vm_shared.frames.last().expect("a JS frame runs");
        // SAFETY: the frame's chunk is alive while the frame runs, and its names never change.
        unsafe { &(&*f.chunk).names[*n as usize] }
    }
}

fn binary_name(op: ArithOp) -> &'static str {
    match op {
        ArithOp::Add => "+",
        ArithOp::Sub => "-",
        ArithOp::Mul => "*",
        ArithOp::Div => "/",
        ArithOp::Mod => "%",
        ArithOp::IDiv => "//",
        ArithOp::Pow => "**",
    }
}

fn cmp_name(op: CmpOp) -> &'static str {
    match op {
        CmpOp::Eq => "===",
        CmpOp::Ne => "!==",
        CmpOp::Lt => "<",
        CmpOp::Le => "<=",
        CmpOp::Gt => ">",
        CmpOp::Ge => ">=",
    }
}

/// `===` (never calls back).
#[inline]
pub(crate) fn strict_equals(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Undefined, Value::Undefined) | (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Num(x), Value::Num(y)) => x == y,
        (Value::BigInt(x), Value::BigInt(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Sym(x), Value::Sym(y)) => x.id == y.id,
        (Value::Obj(x), Value::Obj(y)) => crate::value::Gc::ptr_eq(x, y),
        _ => false,
    }
}

impl Lang for JsLang {
    type Value = Value;
    type Ic = IcState;
    type ProtoData = Data;

    // `===`: undefined and null are units, booleans, numbers and objects compare by payload,
    // and no two values of different tags are equal. Strings, BigInts and symbols compare by
    // content: the helper's.
    const JIT_EQ: Option<lumen_vm::bytecode::jit::EqSpec> = Some(lumen_vm::bytecode::jit::EqSpec {
        identity: 1 << 3 | 1 << 4 | 1 << 8,
        unit: 1 << 0 | 1 << 2,
        distinct: 0x1ff,
    });

    const JIT: Option<JitSpec> = if cfg!(feature = "jit") {
        Some(JitSpec {
            num_tag: 4,
            nil_tag: 0,
            // Undefined, Empty, Null, Bool, Num.
            trivial: 0b1_1111,
            truth: &[
                Truth::False,
                Truth::False,
                Truth::False,
                Truth::Bool,
                Truth::NonzeroNotNan,
                Truth::Slow,
                Truth::Slow,
                Truth::True,
                Truth::Slow,
            ],
            ieee: &[ArithOp::Add, ArithOp::Sub, ArithOp::Mul, ArithOp::Div],
            // Strings (`StrCore`) and objects (`Gc`) count in a saturating `u32` at the start of
            // their allocation; symbols and BigInts are `Rc`s (released by helpers).
            rc: Some(RcSpec {
                tags: 1 << 6 | 1 << 8,
                offset: 0,
                wide: false,
                sticky: true,
            }),
            cell: None,
            call: Some(CallSpec {
                tag: 8,
                kind: None,
                closure: || 0,
            }),
            int_tag: None,
            num_ints: true,
            int_div: None,
            float_mod: Some(lumen_vm::bytecode::jit::FloatMod::Fmod),
            vector: None,
        })
    } else {
        None
    };

    fn jit_mode(&self) -> JitMode {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("LUMEN_NO_JIT").is_some()) {
            return JitMode::Off;
        }
        match self.0.jit_mode {
            crate::JitMode::Disabled => JitMode::Off,
            crate::JitMode::Eager => JitMode::Eager,
            crate::JitMode::Hot => JitMode::from_env(),
        }
    }

    const CALL_RECEIVER: bool = true;
    const KIND_FEEDBACK: bool = true;

    fn jit_ext_reads(p: &lumen_vm::bytecode::Proto<Self>, insn: &Insn) -> Option<[(u8, u8); 2]> {
        const NONE: (u8, u8) = (0, 0);
        let (a, b, c) = (insn.a() as u8, insn.b() as u8, insn.c() as u8);
        Some(match insn.opcode() {
            // A virtual `arguments` op reads the count's slot and the parameters.
            ext::OP_LEAF
                if matches!(
                    p.data.chunk().ops.get(insn.aux as usize),
                    Some(crate::bytecode::Op::ArgsLen(..) | crate::bytecode::Op::ArgsGet(..))
                ) =>
            {
                [(a, b), (0, p.data.s0 - 1)]
            }
            ext::OP | ext::OP_LEAF | ext::OP_EXIT => [(a, b), (p.data.s0 - 1, 1)],
            ext::LOAD_LOCAL => [(b, 1), NONE],
            ext::LOOSE_EQ | ext::LOOSE_NE => [(b, 1), (c, 1)],
            op if (ext::BIT..ext::BIT_END).contains(&op) => [(b, 1), (c, 1)],
            ext::LOAD_NAME | ext::LOAD_NAME_CALL => [NONE, NONE],
            ext::STORE_NAME => [(a, 1), NONE],
            ext::NEW_PREP => [(a, b.saturating_add(1)), NONE],
            ext::APPLY_PREP => [(a, 3), (0, p.data.s0 - 1)],
            ext::APPEND_PROP => [(a, 3), NONE],
            _ => return None,
        })
    }

    fn jit_ext(insn: &Insn) -> ExtJit {
        let (a, b, c) = (insn.a() as u8, insn.b() as u8, insn.c() as u8);
        let range = |first: u8, n: u16| match n {
            0 => None,
            n => Some((first, n.min(255 - first as u16) as u8)),
        };
        let writes = match insn.opcode() {
            ext::OP => range(a, c as u16),
            ext::OP_LEAF => return ExtJit::Leaf { writes: range(a, b.max(c) as u16), leaf: super::ext::op_leaf },
            ext::OP_SLOTS => range(0, a as u16 + c as u16),
            ext::APPLY_PREP => {
                return ExtJit::LeafBranch {
                    writes: Some((a, 255 - a)),
                    leaf: super::ext::apply_leaf,
                    branch: insn.aux2 as usize,
                    idle: None,
                }
            }
            ext::APPEND_PROP => {
                return ExtJit::LeafBranch {
                    writes: range(a, 3),
                    leaf: super::ext::append_leaf,
                    branch: insn.aux2 as usize,
                    idle: Some((a + 1, a + 2)),
                }
            }
            ext::NEW_PREP => {
                return ExtJit::LeafBranch {
                    writes: range(a, b as u16 + 2),
                    leaf: super::ext::new_leaf,
                    branch: insn.aux2 as usize,
                    idle: None,
                }
            }
            ext::LOOSE_EQ | ext::LOOSE_NE => {
                const BIT: fn(u8) -> u64 = |t| 1 << t;
                return ExtJit::Equal {
                    dst: a,
                    x: b,
                    y: c,
                    negate: insn.opcode() == ext::LOOSE_NE,
                    // Value tags: Bool, Num, Sym, Obj compare by payload; Undefined and Null alike.
                    identity: BIT(3) | BIT(4) | BIT(7) | BIT(8),
                    alike: BIT(0) | BIT(2),
                };
            }
            ext::TO_KEY => return ExtJit::Pass { reg: a, tags: 1 << 4 | 1 << 6, // Num, Str
                writes: range(a, 1) },
            // A TDZ read: a plain move unless the slot holds `Empty` (tag 1).
            ext::LOAD_LOCAL => return ExtJit::Move { dst: a, src: b, deny: 1 << 1 },
            ext::LOAD_NAME => return name_jit(range(a, 1), a),
            ext::LOAD_NAME_CALL => return name_jit(range(a, 2), a + 1),
            ext::STORE_NAME => return store_jit(a),
            op if (ext::BIT..ext::BIT_END).contains(&op) => {
                const OPS: [Int32Op; 6] = [Int32Op::And, Int32Op::Or, Int32Op::Xor, Int32Op::Shl, Int32Op::Shr, Int32Op::UShr];
                return ExtJit::Int32 { op: OPS[(op - ext::BIT) as usize], dst: a, x: b, y: c };
            }
            _ => return ExtJit::Deopt,
        };
        ExtJit::Call { writes, branch: None }
    }

    #[inline(always)]
    fn num(v: &Value) -> Option<f64> {
        match v {
            Value::Num(n) => Some(*n),
            _ => None,
        }
    }
    #[inline(always)]
    fn from_num(n: f64) -> Value {
        // One full-width store wherever it goes, so that a later move of the register does not
        // wait for a tag and a payload stored apart.
        // SAFETY: tag 4 is a number (see `Value`).
        unsafe { crate::value::value_from_words(4, n.to_bits()) }
    }
    #[inline(always)]
    fn from_bool(b: bool) -> Value {
        Value::Bool(b)
    }
    #[inline(always)]
    unsafe fn put_num(slot: *mut Value, n: f64) {
        if !Self::trivial(&*slot) {
            Value::release(slot);
        }
        crate::bytecode::vm_regs::write_num(slot, n);
    }
    #[inline(always)]
    unsafe fn put_bool(slot: *mut Value, b: bool) {
        if !Self::trivial(&*slot) {
            Value::release(slot);
        }
        crate::bytecode::vm_regs::write_bool(slot, b);
    }
    #[inline(always)]
    unsafe fn put(slot: *mut Value, v: Value) {
        Value::store(slot, v);
    }
    #[inline(always)]
    unsafe fn copy(dst: *mut Value, src: *const Value) {
        Value::copy(dst, src);
    }
    #[inline(always)]
    fn trivial(v: &Value) -> bool {
        !v.is_handle()
    }
    const CHAIN: bool = true;
    const CHAIN_QUICK: u32 = {
        let mut ops = 1 << (ext::LOAD_LOCAL - ext::OP) | 1 << (ext::LOAD_NAME - ext::OP) | 1 << (ext::LOAD_NAME_CALL - ext::OP);
        let mut op = ext::BIT;
        while op < ext::BIT_END {
            ops |= 1 << (op - ext::OP);
            op += 1;
        }
        ops
    };
    const CHAIN_LEAF: u32 = 1 << (ext::LOOSE_EQ - ext::OP)
        | 1 << (ext::LOOSE_NE - ext::OP)
        | 1 << (ext::STORE_NAME - ext::OP)
        | 1 << (ext::APPEND_PROP - ext::OP)
        | 1 << (ext::OP_LEAF - ext::OP)
        | 1 << (ext::OP_SLOTS - ext::OP);
    /// All others but the debugger's, which may change what the loop runs.
    const CHAIN_EXT: u32 = 1 << (ext::OP - ext::OP)
        | 1 << (ext::OP_EXIT - ext::OP)
        | 1 << (ext::TO_KEY - ext::OP)
        | 1 << (ext::NEW_PREP - ext::OP)
        | 1 << (ext::APPLY_PREP - ext::OP);

    #[inline(always)]
    unsafe fn release_quick(slot: *mut Value) -> bool {
        Value::release_quick(slot)
    }
    #[inline(always)]
    unsafe fn copy_quick(dst: *mut Value, src: *const Value) -> bool {
        Value::copy_quick(dst, src)
    }
    #[inline(always)]
    unsafe fn write_num(slot: *mut Value, n: f64) {
        crate::bytecode::vm_regs::write_num(slot, n);
    }
    #[inline(always)]
    unsafe fn write_bool(slot: *mut Value, b: bool) {
        crate::bytecode::vm_regs::write_bool(slot, b);
    }
    #[inline(always)]
    unsafe fn field_quick(obj: *const Value, front: IcFront, dst: *mut Value) -> bool {
        let Value::Obj(o) = &*obj else { return false };
        Interp::ic_data_entry(o, front).is_some_and(|p| p.value_quick(dst))
    }
    #[inline(always)]
    unsafe fn field_ways(&mut self, obj: *const Value, name: &Value, ic: &Cell<IcState>, dst: *mut Value) -> bool {
        let Value::Obj(o) = &*obj else { return false };
        let Some(v) = self.0.ic_get_ways(o, self.field_name_ref(name), ic) else { return false };
        Value::store(dst, v);
        true
    }
    #[inline(always)]
    unsafe fn set_field_quick(obj: &Value, val: *const Value, front: IcFront) -> bool {
        let Value::Obj(o) = obj else { return false };
        Interp::ic_set_quick(o, val, front)
    }
    #[inline(always)]
    fn jit_eager(&self) -> bool {
        match self.0.jit_mode {
            crate::JitMode::Disabled => false,
            crate::JitMode::Eager => true,
            crate::JitMode::Hot => JitMode::process_eager(),
        }
    }

    #[inline(always)]
    fn is_nil(v: &Value) -> bool {
        matches!(v, Value::Undefined)
    }

    #[inline(always)]
    fn arith_num(op: ArithOp, a: f64, b: f64) -> Option<f64> {
        Some(match op {
            ArithOp::Add => a + b,
            ArithOp::Sub => a - b,
            ArithOp::Mul => a * b,
            ArithOp::Div => a / b,
            ArithOp::Mod => crate::eval::js_mod(a, b),
            ArithOp::IDiv | ArithOp::Pow => return None,
        })
    }

    fn arith_slow(&mut self, th: &mut JsThread, op: ArithOp, a: Value, b: Value) -> Result<Value, Value> {
        // String + string: never an update op's increment.
        if let (ArithOp::Add, Value::Str(x), Value::Str(y)) = (op, &a, &b) {
            if x.len() + y.len() <= crate::interpreter::MAX_STR_LEN {
                if let Some(s) = crate::lstr::LStr::concat_all(&[x, y]) {
                    return Ok(Value::Str(s));
                }
            }
        }        let mark = th.frames().next().and_then(|f| f.proto.data.mark(f.pc));
        if let Some(m) = mark {
            let kind = match m {
                Mark::Inc => UpdKind::PreInc,
                Mark::Dec => UpdKind::PreDec,
                Mark::ToNumeric => UpdKind::PostInc,
            };
            let r = crate::bytecode::step_value(&mut self.0, kind, a, |_, _| Ok(()));
            return self.lift(r).map(|v| v.unwrap_or_default());
        }
        if op == ArithOp::Add {
            let joined = match (&a, &b) {
                (Value::Str(s), Value::Num(n)) => concat_int(s, *n, true),
                (Value::Num(n), Value::Str(s)) => concat_int(s, *n, false),
                _ => None,
            };
            if let Some(s) = joined {
                return Ok(Value::Str(s));
            }
        }
        let r = self.0.binary(binary_name(op), a, b);
        self.lift(r)
    }

    fn neg_slow(&mut self, _: &mut JsThread, a: Value) -> Result<Value, Value> {
        let r = crate::native_ops::unary(&mut self.0, "-", a);
        self.lift(r)
    }

    #[inline]
    fn compare_fast(op: CmpOp, a: &Value, b: &Value) -> Option<bool> {
        match op {
            CmpOp::Eq => Some(strict_equals(a, b)),
            CmpOp::Ne => Some(!strict_equals(a, b)),
            _ => None,
        }
    }

    fn compare_slow(&mut self, _: &mut JsThread, op: CmpOp, a: Value, b: Value) -> Result<Value, Value> {
        let r = self.0.binary(cmp_name(op), a, b);
        self.lift(r)
    }

    fn compare_truth_slow(&mut self, th: &mut JsThread, op: CmpOp, a: Value, b: Value) -> Result<bool, Value> {
        let v = self.compare_slow(th, op, a, b)?;
        Ok(self.0.to_boolean(&v))
    }

    #[inline(always)]
    fn eq_quick(x: &Value, y: &Value) -> Option<bool> {
        if x.tag() != y.tag() {
            return Some(false);
        }
        match (x, y) {
            (Value::Undefined, _) | (Value::Null, _) => Some(true),
            (Value::Bool(x), Value::Bool(y)) => Some(x == y),
            (Value::Obj(x), Value::Obj(y)) => Some(crate::value::Gc::ptr_eq(x, y)),
            _ => None,
        }
    }

    #[inline(always)]
    fn truthy_quick(v: &Value) -> Option<bool> {
        match v {
            Value::Bool(b) => Some(*b),
            Value::Undefined | Value::Null => Some(false),
            Value::Num(n) => Some(*n != 0.0 && !n.is_nan()),
            // SAFETY: the borrow ends here.
            Value::Obj(o) => unsafe { o.try_borrow_unguarded() }.is_ok_and(|b| b.ic_plain.get()).then_some(true),
            _ => None,
        }
    }

    #[inline(always)]
    fn truthy(v: &Value) -> Option<bool> {
        Some(match v {
            Value::Undefined | Value::Empty | Value::Null => false,
            Value::Bool(b) => *b,
            Value::Num(n) => *n != 0.0 && !n.is_nan(),
            Value::Str(s) => !s.is_empty(),
            Value::Sym(_) => true,
            // The [[IsHTMLDDA]] objects are never `ic_plain`.
            Value::Obj(o) => match o.try_borrow() {
                Ok(b) if b.ic_plain.get() => true,
                _ => return None,
            },
            Value::BigInt(_) => return None,
        })
    }

    fn truthy_slow(&mut self, _: &mut JsThread, v: Value) -> Result<bool, Value> {
        Ok(self.0.to_boolean(&v))
    }

    fn len_slow(&mut self, _: &mut JsThread, _: Value) -> Result<Value, Value> {
        Err(self.vm_error(VmError::BadOp(lumen_vm::bytecode::Op::Len as u8)))
    }

    fn concat(&mut self, _: &mut JsThread, _: usize, _: usize) -> Result<Value, Value> {
        Err(self.vm_error(VmError::BadOp(lumen_vm::bytecode::Op::Concat as u8)))
    }

    #[inline]
    fn get_index_fast(&mut self, obj: &Value, key: &Value) -> Option<Value> {
        match (obj, key) {
            (Value::Obj(o), Value::Num(n)) => match self.0.elem_hit(o, *n) {
                Some(v) => Some(v),
                None => self.0.fast_get_elem(o, *n),
            },
            (Value::Str(s), Value::Num(n)) => {
                crate::bytecode::str_index_fast(s, *n).or_else(|| crate::bytecode::str_index_units(&mut self.0, s, *n))
            }
            (Value::Obj(o), Value::Str(k)) => self.0.fast_get_str(o, k),
            _ => None,
        }
    }

    fn get_index_slow(&mut self, _: &mut JsThread, obj: Value, key: Value) -> Result<Value, Value> {
        if matches!(obj, Value::Undefined | Value::Null) {
            let msg = self.0.null_read_message(&obj, Some(&key));
            let e = self.0.throw("TypeError", msg);
            return Err(self.abrupt(e));
        }
        let r = self.0.get_elem_slow(&obj, &key);
        self.lift(r)
    }

    #[inline]
    fn set_index_fast(&mut self, obj: &Value, key: &Value, val: &Value) -> bool {
        match (obj, key) {
            (Value::Obj(o), Value::Num(n)) => self.0.fast_set_elem(o, *n, val.clone()).is_ok(),
            (Value::Obj(o), Value::Str(k)) => self.0.fast_set_str(o, k, val.clone()).is_ok(),
            _ => false,
        }
    }

    fn set_index_slow(&mut self, _: &mut JsThread, obj: Value, key: Value, val: Value) -> Result<(), Value> {
        let r = self.0.set_elem_slow(&obj, &key, val);
        self.lift(r)
    }

    #[inline(always)]
    fn get_field_fast(&mut self, obj: &Value, name: &Value, ic: &Cell<IcState>) -> Option<Value> {
        match obj {
            Value::Obj(_) => Interp::ic_data_hit(obj, ic),
            Value::Str(_) => self.0.ic_string_proto_hit(self.field_name_ref(name), ic),
            _ => None,
        }
    }

    #[inline(always)]
    unsafe fn get_field_to(&mut self, obj: *const Value, name: &Value, ic: &Cell<IcState>, dst: *mut Value) -> bool {
        if matches!(*obj, Value::Obj(_)) {
            return object_field_to(obj, ic, dst);
        }
        match self.get_field_fast(&*obj, name, ic) {
            Some(v) => {
                Value::store(dst, v);
                true
            }
            None => false,
        }
    }

    fn get_field_slow(&mut self, _: &mut JsThread, obj: Value, name: &Value, ic: &Cell<IcState>) -> Result<Value, Value> {
        let name = self.field_name(name);
        let r = self.0.get_prop_ic(&obj, &name, ic);
        self.lift(r)
    }

    const FIELD_CALLS: bool = true;

    #[inline]
    fn get_field_call(&mut self, th: &mut JsThread, obj: &Value, name: &Value, ic: &Cell<IcState>) -> Option<(usize, usize)> {
        let Value::Obj(o) = obj else { return None };
        let getter = self.0.try_ic_getter(o, self.field_name_ref(name), ic)?;
        self.accessor_window(th, obj.clone(), getter)
    }

    #[inline]
    fn set_field_call(
        &mut self,
        th: &mut JsThread,
        obj: &Value,
        name: &Value,
        val: &Value,
        ic: &Cell<IcState>,
    ) -> Option<(usize, usize)> {
        let Value::Obj(o) = obj else { return None };
        let setter = self.0.known_ic_setter(o, self.field_name_ref(name), ic)?;
        let val = val.clone();
        let (func, _) = self.accessor_window(th, obj.clone(), setter)?;
        th.set_slot(func + 1, val);
        Some((func, 1))
    }

    #[inline]
    fn set_field_fast(&mut self, obj: &Value, name: &Value, val: &Value, ic: &Cell<IcState>) -> bool {
        match obj {
            Value::Obj(o) => {
                Interp::ic_set_hit(o, val, ic) || {
                    let name = self.field_name_ref(name);
                    self.0.try_ic_set(o, name, val, ic)
                }
            }
            _ => false,
        }
    }

    fn set_field_slow(
        &mut self,
        _: &mut JsThread,
        obj: Value,
        name: &Value,
        val: Value,
        ic: &Cell<IcState>,
    ) -> Result<(), Value> {
        let name = self.field_name(name);
        let r = self.0.set_prop_ic(&obj, &name, val, ic);
        self.lift(r)
    }

    fn get_global_slow(&mut self, _: &mut JsThread, _: &Value, _: &Cell<IcState>) -> Result<Value, Value> {
        Err(self.vm_error(VmError::BadOp(lumen_vm::bytecode::Op::GetGlobal as u8)))
    }

    fn set_global_slow(&mut self, _: &mut JsThread, _: &Value, _: Value, _: &Cell<IcState>) -> Result<(), Value> {
        Err(self.vm_error(VmError::BadOp(lumen_vm::bytecode::Op::SetGlobal as u8)))
    }

    fn new_cell(&mut self, v: Value) -> Value {
        v
    }
    fn cell_get(cell: &Value) -> Value {
        cell.clone()
    }
    fn cell_set(_: &Value, _: Value) {}
    fn new_closure(&mut self, _: lumen_vm::bytecode::Closure<Self>) -> Value {
        Value::Undefined
    }

    #[inline]
    fn callee(v: &Value) -> Callee<'_, Self> {
        match v {
            Value::Obj(o) if !super::any_multi_realm() => super::direct_closure(o).map_or(Callee::Other, Callee::Closure),
            _ => Callee::Other,
        }
    }

    #[inline]
    fn callee_in<'a>(&self, v: &'a Value) -> Callee<'a, Self> {
        match v {
            Value::Obj(o) if !self.0.multi_realm() || !self.0.foreign_function(o) => {
                super::direct_closure(o).map_or(Callee::Other, Callee::Closure)
            }
            _ => Callee::Other,
        }
    }

    fn call_other(&mut self, th: &mut JsThread, call: NativeCall) -> Result<CallOther, Value> {
        if leaf_call(&mut self.0, th, call.func, call.nargs) {
            return Ok(CallOther::Return(1));
        }
        if let Some(nargs) = forward_call(th, &call) {
            // `hasOwnProperty.call(o, k)`
            if leaf_call(&mut self.0, th, call.func, nargs) {
                return Ok(CallOther::Return(1));
            }
            return Ok(CallOther::Retry { nargs });
        }
        let callee = th.slot(call.func).clone();
        let this = th.slot(call.func - 1).clone();
        let site = th.frames().next().and_then(|f| Some((f.proto.data.call_site(f.pc.checked_sub(1)?)?, f.proto.data.chunk)));
        if let Some((jpc, _)) = site {
            self.0.cur_site = crate::interpreter::frames::SITE_PC | jpc as u32;
        }
        match self.0.call(callee.clone(), this, th.args(&call)) {
            Ok(v) => {
                th.push(v);
                Ok(CallOther::Return(1))
            }
            Err(e) => {
                let e = match site {
                    // SAFETY: the chunk owns the running prototype.
                    Some((jpc, chunk)) => crate::bytecode::call_error(&mut self.0, unsafe { &*chunk }, jpc, &callee, e),
                    None => e,
                };
                Err(self.abrupt(e))
            }
        }
    }

    #[inline(always)]
    fn call_quick(&mut self, th: &mut JsThread, call: NativeCall) -> bool {
        let (i, func) = (&mut self.0, call.func);
        let Some(f) = i.leaf_native(th.slot(func)) else { return false };
        let w = th.window_mut(func - 1, func + 1 + call.nargs);
        if let Some(leaf) = crate::builtins::leaf::leaf_fn(f as usize) {
            let Some(v) = leaf(i, w) else { return false };
            w[1] = v;
            return true;
        }
        // `hasOwnProperty.call(o, k)`: from [f, call, o, k..] to [f, o, call, k..], a call of `f` one
        // up in the place of `call`.
        if call.nargs == 0 || f as usize != crate::builtins::nf_function_call as crate::value::NativeFn as usize {
            return false;
        }
        let Some(leaf) = i.leaf_native(&w[0]).and_then(|f| crate::builtins::leaf::leaf_fn(f as usize)) else {
            return false;
        };
        w.swap(1, 2);
        let v = leaf(i, &mut w[1..]);
        w.swap(1, 2);
        let Some(v) = v else { return false };
        w[1] = v;
        true
    }

    #[inline(never)]
    fn throw_at(&mut self, exc: &mut Value, at: lumen_vm::bytecode::Site<'_, Self>) {
        if at.raised {
            let (chunk, pc) = (at.proto.data.chunk(), at.proto.data.js_pc(at.pc));
            self.0.thrown_at(exc, chunk, pc);
        }
    }

    const FRAME_HOOKS: bool = true;

    #[inline]
    fn frame_enter(&mut self, th: &mut JsThread, at: FrameEntry) -> Result<(), Value> {
        let r = super::enter_direct(&mut self.0, th, at);
        self.lift(r)
    }

    #[inline]
    fn frame_leave(&mut self, th: &mut JsThread, ret: Option<(usize, usize)>) {
        super::leave_direct(&mut self.0, th, ret);
    }

    #[inline(always)]
    unsafe fn enter_quick(
        &mut self,
        callee: *mut Value,
        closure: &lumen_vm::bytecode::Closure<Self>,
        nargs: usize,
        caller: &lumen_vm::bytecode::Proto<Self>,
        at: usize,
    ) -> bool {
        super::enter_quick(&mut self.0, callee, &closure.proto.data, nargs, &caller.data, at)
    }

    #[inline(always)]
    fn leave_quick(&mut self) -> bool {
        super::leave_quick(&mut self.0)
    }

    const JIT_RESOLVE: Option<unsafe extern "C-unwind" fn(*const u8) -> *const u8> = Some(resolve_direct);

    const JIT_FRAME: Option<lumen_vm::bytecode::jit::FrameLeaves> = Some(lumen_vm::bytecode::jit::FrameLeaves {
        enter: super::enter_fast,
        leave: super::leave_fast,
        inline: Some((2, super::SITE_INLINE)),
    });

    const CALL_FEEDBACK: bool = true;

    const MATH: bool = true;

    #[inline]
    fn math_call(&self, f: &Value, _: &[Value]) -> Option<MathCall> {
        let Value::Obj(o) = f else { return None };
        let b = o.try_borrow().ok()?;
        let crate::value::Callable::Native(f) = &b.call else { return None };
        crate::builtins::math::math_fn(*f as usize).map(|f| MathCall { f: *f, at: 0 })
    }

    fn ext_target_aux(insn: &Insn) -> Option<usize> {
        matches!(insn.opcode(), ext::NEW_PREP | ext::APPLY_PREP | ext::APPEND_PROP).then_some(2)
    }

    fn fold_uses(insn: &Insn) -> Option<FoldUses> {
        const NONE: (u8, u8) = (0, 0);
        let (a, b, c) = (insn.a() as u8, insn.b() as u8, insn.c() as u8);
        let (reads, writes) = match insn.opcode() {
            // The operands leave their registers, the results arrive in the same ones.
            ext::OP | ext::OP_LEAF => ([(a, b), NONE], (a, b.max(c))),
            ext::LOAD_LOCAL => ([(b, 1), NONE], (a, 1)),
            ext::LOOSE_EQ | ext::LOOSE_NE => ([(b, 1), (c, 1)], (a, 1)),
            op if (ext::BIT..ext::BIT_END).contains(&op) => ([(b, 1), (c, 1)], (a, 1)),
            ext::LOAD_NAME => ([NONE, NONE], (a, 1)),
            ext::LOAD_NAME_CALL => ([NONE, NONE], (a, 2)),
            ext::STORE_NAME | ext::TO_KEY => ([(a, 1), NONE], (a, 1)),
            ext::NEW_PREP => ([(a, b.saturating_add(1)), NONE], (a, b.saturating_add(2))),
            _ => return None,
        };
        Some(FoldUses { reads, writes })
    }

    fn fold_ext<'a>(insn: &Insn, reg: &dyn Fn(usize) -> Option<&'a Value>) -> Option<Value> {
        let pair = || Some((reg(insn.b())?, reg(insn.c())?));
        match insn.opcode() {
            ext::LOOSE_EQ | ext::LOOSE_NE => {
                // Only operands that need no conversion.
                let eq = match pair()? {
                    (Value::Undefined | Value::Null, Value::Undefined | Value::Null) => true,
                    (x @ Value::Num(_), y @ Value::Num(_))
                    | (x @ Value::Bool(_), y @ Value::Bool(_))
                    | (x @ Value::Str(_), y @ Value::Str(_)) => strict_equals(x, y),
                    _ => return None,
                };
                Some(Value::Bool(eq != (insn.opcode() == ext::LOOSE_NE)))
            }
            op if (ext::BIT..ext::BIT_END).contains(&op) => match pair()? {
                (Value::Num(x), Value::Num(y)) => Some(Value::Num(BIT_KINDS[(op - ext::BIT) as usize].num(*x, *y))),
                _ => None,
            },
            _ => None,
        }
    }

    fn forward_ext(insn: &Insn) -> (bool, bool) {
        match insn.opcode() {
            ext::LOOSE_EQ | ext::LOOSE_NE => (true, true),
            op if (ext::BIT..ext::BIT_END).contains(&op) => (true, true),
            // The op at the aux pc names the slot it reads.
            ext::LOAD_LOCAL | ext::LOAD_NAME => (false, true),
            _ => (false, false),
        }
    }

    fn fold_moved(data: &mut Data, moved: &Moved) {
        data.moved(moved);
    }

    fn jit_entry_reg(p: &lumen_vm::bytecode::Proto<Self>, r: usize, nargs: usize) -> lumen_vm::bytecode::jit::EntryReg {
        use super::translate::{FN_ARROW, FN_PLAIN, FN_STRICT};
        use lumen_vm::bytecode::jit::EntryReg;
        let flags = p.data.entry.get().flags;
        let chunk = p.data.chunk();
        if flags & FN_PLAIN == 0 {
            return EntryReg::Unknown;
        }
        if r < chunk.n_params {
            return if r < nargs { EntryReg::Arg(r) } else { EntryReg::Nil };
        }
        if r < chunk.n_slots {
            return EntryReg::Nil;
        }
        if r > chunk.n_slots || flags & FN_ARROW != 0 {
            return EntryReg::Unknown;
        }
        // A sloppy function's `this` is its receiver only when that is an object.
        if flags & FN_STRICT != 0 {
            EntryReg::Receiver
        } else {
            EntryReg::ReceiverTagged(8)
        }
    }

    fn jit_bind(&mut self, callee: &Value, caller: &lumen_vm::bytecode::Proto<Self>, pc: usize) -> [u64; 4] {
        super::bind_site(&self.0, callee, caller, pc)
    }

    #[inline]
    fn jit_rebind(&mut self, callee: &Value, words: &mut [u64; 4], _: &lumen_vm::bytecode::Proto<Self>, _: usize) {
        super::rebind_site(callee, words);
    }

    fn jit_call_epoch(&self) -> *const u32 {
        self.0.vm_shared.call_epoch()
    }

    #[cfg(feature = "jit")]
    const JIT_ELEM: Option<ElemSpec> = Some(ElemSpec {
        get: elem_get,
        set_num: Some(elem_set_num),
        get_native: Some(elem_get_native),
        set_num_native: Some(elem_set_num_native),
        words: PackFns::of::<crate::value::JsPack>(),
    });

    #[cfg(feature = "jit")]
    const JIT_FIELD: Option<IcFieldSpec<crate::bytecode::IcState>> = Some(IcFieldSpec {
        get: field_get,
        words: PackFns::of::<crate::value::JsPack>(),
        num: Some(lumen_vm::bytecode::jit::FieldNum { key: length_key, get: length_get }),
        set: Some(lumen_vm::bytecode::jit::FieldSet {
            plain_ref: field_plain_ref,
            plain_put: super::emit::layout::prop_put_plain,
            create: field_create,
        }),
    });

    #[cfg(feature = "jit")]
    const JIT_SLOT_FIELD: Option<lumen_vm::bytecode::jit::SlotSpec<crate::bytecode::IcState>> = Some(lumen_vm::bytecode::jit::SlotSpec {
        layout: lumen_vm::bytecode::jit::SlotLayout::Word(PackFns::of::<crate::value::JsPack>()),
        class: super::emit::layout::VALUE_CLASS,
        get: None,
        set: Some(field_slot),
    });

    fn call_native(&mut self, _: &mut JsThread, _: NativeCall) -> Result<NativeRet, Value> {
        Err(self.vm_error(VmError::BadOp(lumen_vm::bytecode::Op::Call as u8)))
    }

    fn ext_len(op: u8, _: u32) -> usize {
        if op == ext::NEW_PREP || op == ext::APPLY_PREP || op == ext::APPEND_PROP {
            3
        } else {
            2
        }
    }

    fn ext(&mut self, th: &mut JsThread, cx: ExtCtx<'_, Self>) -> Result<ExtFlow<Value>, Value> {
        super::ext::run(self, th, cx)
    }

    const EXT_QUICK: bool = true;

    #[inline(always)]
    unsafe fn ext_quick(&mut self, cl: &lumen_vm::bytecode::Closure<Self>, op: u8, [a, b, c]: [usize; 3], regs: *mut Value) -> bool {
        let kind = op.wrapping_sub(ext::BIT);
        if kind < ext::BIT_END - ext::BIT {
            let (Value::Num(x), Value::Num(y)) = (&*regs.add(b), &*regs.add(c)) else {
                return false;
            };
            let v = BIT_KINDS[kind as usize].num(*x, *y);
            Self::put_num(regs.add(a), v);
            return true;
        }
        if op == ext::LOAD_LOCAL {
            let src = regs.add(b);
            if matches!(*src, Value::Empty) {
                return false;
            }
            Value::copy(regs.add(a), src);
            return true;
        }
        if op != ext::LOAD_NAME && op != ext::LOAD_NAME_CALL {
            return false;
        }
        let Some(site) = ext::name_site(b, c) else { return false };
        let call = op == ext::LOAD_NAME_CALL;
        let done = name_to(cl.proto.data.chunk(), site, self.0.vm_shared.cur_env, regs.add(a + call as usize));
        if done && call {
            Value::store(regs.add(a), Value::Undefined);
        }
        done
    }

    const EXT_LEAF: bool = true;

    #[inline(always)]
    unsafe fn ext_leaf(&mut self, p: &lumen_vm::bytecode::Proto<Self>, pc: usize, insn: &Insn, regs: *mut Value) -> bool {
        let (a, b, c) = (insn.a(), insn.b(), insn.c());
        let op = insn.opcode();
        match op {
            ext::LOAD_LOCAL => {
                let src = &*regs.add(b);
                if matches!(src, Value::Empty) {
                    return false;
                }
                Value::copy(regs.add(a), src);
                true
            }
            ext::LOOSE_EQ | ext::LOOSE_NE => {
                let eq = match (&*regs.add(b), &*regs.add(c)) {
                    (Value::Num(x), Value::Num(y)) => x == y,
                    (Value::Undefined | Value::Null, Value::Undefined | Value::Null) => true,
                    (Value::Undefined | Value::Null, Value::Num(_) | Value::Bool(_))
                    | (Value::Num(_) | Value::Bool(_), Value::Undefined | Value::Null) => false,
                    (Value::Bool(x), Value::Bool(y)) => x == y,
                    _ => return false,
                };
                Self::put_bool(regs.add(a), eq != (op == ext::LOOSE_NE));
                true
            }
            ext::APPEND_PROP => {
                !matches!((&*regs.add(a + 1), &*regs.add(a + 2)), (Value::Str(_), Value::Str(_)))
            }
            ext::LOAD_NAME | ext::LOAD_NAME_CALL => {
                super::ext::name_leaf(self as *mut Self as *mut u8, p as *const _ as *const u8, pc as u32, regs as *mut u8) == 0
            }
            ext::STORE_NAME => {
                super::ext::store_leaf(self as *mut Self as *mut u8, p as *const _ as *const u8, pc as u32, regs as *mut u8) == 0
            }
            ext::OP_LEAF => {
                super::ext::op_leaf(self as *mut Self as *mut u8, p as *const _ as *const u8, pc as u32, regs as *mut u8) == 0
            }
            ext::OP_SLOTS => super::ext::slots_leaf(&mut self.0, p, pc, a, regs),
            _ => false,
        }
    }

    fn vm_error(&mut self, e: VmError<'_, Value>) -> Value {
        let a = match e {
            VmError::StackOverflow => self.0.throw("RangeError", "Maximum call stack size exceeded"),
            VmError::NotCallable(_) => self.0.throw("TypeError", "not a function"),
            VmError::ForLoop(..) | VmError::YieldOutside => self.0.throw("TypeError", "invalid operation"),
            VmError::BadOp(op) => self.0.throw("InternalError", format!("shared loop: bad op {op}")),
        };
        self.abrupt(a)
    }

    #[inline]
    fn catchable(&self, exc: &Value) -> bool {
        !matches!(exc, Value::Empty) && !self.0.terminating
    }

    #[inline(always)]
    fn debug_slot(&mut self) -> Option<&mut lumen_vm::bytecode::debug::DebugSlot<Self>> {
        Some(&mut self.0.vm_shared.debug)
    }

    fn debug_repr(&mut self, v: &Value) -> String {
        self.0.console_format(std::slice::from_ref(v)).unwrap_or_else(|| "?".into())
    }

    const SAFEPOINTS: bool = true;

    fn safepoint(&mut self, _: &mut JsThread) -> Result<(), Value> {
        let r = self.0.gc_check();
        self.lift(r)
    }
}

/// `*dst = obj.name` for a data property the site's cache `ic` finds (see
/// [`Interp::ic_data_hit`]); whether it did. A call of its own, not part of the loop: the loop then
/// keeps its state in registers over the most frequent op, where the code inlined spilled it.
///
/// # Safety
/// `obj` is a live value, `dst` an initialized register (perhaps the same one).
#[inline(never)]
unsafe fn object_field_to(obj: *const Value, ic: &Cell<IcState>, dst: *mut Value) -> bool {
    let Value::Obj(o) = &*obj else { return false };
    match Interp::ic_data_entry(o, ic.get().front()) {
        Some(p) => {
            p.value_to(dst);
            true
        }
        None => false,
    }
}

/// `*dst` = the binding name cache `site` of `chunk` resolves to under the running environment
/// `env` ([`Chunk::name_direct`](crate::bytecode::Chunk::name_direct)); whether it did. A call of
/// its own as [`object_field_to`] is.
///
/// # Safety
/// As for `name_direct`; `dst` is an initialized register.
#[inline(never)]
unsafe fn name_to(chunk: &crate::bytecode::Chunk, site: usize, env: usize, dst: *mut Value) -> bool {
    match chunk.name_direct(site, env) {
        Some(v) => {
            Value::copy(dst, v);
            true
        }
        None => false,
    }
}

/// `Lang::JIT_ELEM`: dense elements of plain arrays and ordinary objects (the engine's layout
/// emitters).
#[cfg(feature = "jit")]
fn elem_get(fb: &mut lumen_codegen::FunctionBuilder<'_>, obj: lumen_codegen::Value, idx: lumen_codegen::Value, miss: lumen_codegen::Block) -> lumen_codegen::Value {
    super::emit::layout::elem_get_word(fb, obj, idx, miss)
}

/// `Lang::JIT_FIELD`: the engine's property-IC emitter over the site's cache state.
#[cfg(feature = "jit")]
fn field_get(
    fb: &mut lumen_codegen::FunctionBuilder<'_>,
    cells: *const Cell<crate::bytecode::IcState>,
    obj: lumen_codegen::Value,
    miss: lumen_codegen::Block,
) -> Option<lumen_codegen::Value> {
    let ic = super::emit::layout::prop_ic_cells(site_cells(cells))?;
    Some(super::emit::layout::prop_word(fb, obj, &ic, miss))
}

/// The site's cache cells (`FieldSet`'s `cells`).
#[cfg(feature = "jit")]
fn site_cells<'a>(cells: *const Cell<crate::bytecode::IcState>) -> &'a [Cell<crate::bytecode::IcState>] {
    // SAFETY: the shared JIT passes a site's first cell; a site owns `IC_WAYS` consecutive cells.
    unsafe { std::slice::from_raw_parts(cells, lumen_vm::bytecode::IC_WAYS) }
}

/// `FieldSet::plain_ref`: the own writable property the site's ways resolve, its value droppable.
#[cfg(feature = "jit")]
fn field_plain_ref(
    fb: &mut lumen_codegen::FunctionBuilder<'_>,
    cells: *const Cell<crate::bytecode::IcState>,
    obj: lumen_codegen::Value,
    miss: lumen_codegen::Block,
) -> Option<lumen_codegen::Value> {
    let ic = super::emit::layout::prop_ic_cells(site_cells(cells)).filter(|ic| ic.has_own())?;
    Some(super::emit::layout::prop_plain_ref(fb, obj, &ic, miss))
}

/// `JIT_SLOT_FIELD`'s store: the value word of the own writable property the site's ways resolve.
#[cfg(feature = "jit")]
fn field_slot(
    fb: &mut lumen_codegen::FunctionBuilder<'_>,
    cells: *const Cell<crate::bytecode::IcState>,
    _name: *const u8,
    obj: lumen_codegen::Value,
    miss: lumen_codegen::Block,
) -> Option<lumen_codegen::Value> {
    let ic = super::emit::layout::prop_ic_cells(site_cells(cells)).filter(|ic| ic.has_own())?;
    Some(super::emit::layout::prop_word_ref(fb, obj, &ic, miss))
}
/// `FieldSet::create`: the engine's property creation over the site's creation ways.
#[cfg(feature = "jit")]
fn field_create(
    fb: &mut lumen_codegen::FunctionBuilder<'_>,
    cells: *const Cell<crate::bytecode::IcState>,
    obj: lumen_codegen::Value,
    word: lumen_codegen::Value,
    miss: lumen_codegen::Block,
) -> bool {
    let ways = super::emit::layout::create_ways(site_cells(cells).iter());
    if ways.is_empty() {
        return false;
    }
    super::emit::layout::prop_create(fb, obj, &ways, word, miss);
    true
}

#[cfg(feature = "jit")]
fn elem_set_num(
    fb: &mut lumen_codegen::FunctionBuilder<'_>,
    obj: lumen_codegen::Value,
    idx: lumen_codegen::Value,
    n: lumen_codegen::Value,
    miss: lumen_codegen::Block,
) {
    super::emit::layout::elem_set_num(fb, obj, idx, n, miss)
}

/// `ElemSpec::get_native`: the same, and typed arrays through the element window.
#[cfg(feature = "jit")]
fn elem_get_native(fb: &mut lumen_codegen::FunctionBuilder<'_>, obj: lumen_codegen::Value, idx: lumen_codegen::Value, miss: lumen_codegen::Block) -> lumen_codegen::Value {
    super::emit::layout::elem_get_word_native(fb, obj, idx, miss)
}

/// `ElemSpec::set_num_native`: the same, and typed arrays through the element window.
#[cfg(feature = "jit")]
fn elem_set_num_native(
    fb: &mut lumen_codegen::FunctionBuilder<'_>,
    obj: lumen_codegen::Value,
    idx: lumen_codegen::Value,
    n: lumen_codegen::Value,
    miss: lumen_codegen::Block,
) {
    super::emit::layout::elem_set_num_native(fb, obj, idx, n, miss)
}

/// `f.call(t, ..args)`, `f.apply(t, array)`, `Reflect.apply(f, t, array)` and a bound function:
/// the call window becomes that of the function they forward to, which then runs on this loop.
/// Returns its argument count, or `None` (nothing changed) for any other callee.
#[inline]
fn forward_call(th: &mut JsThread, call: &NativeCall) -> Option<usize> {
    use crate::value::NativeFn;
    let Value::Obj(o) = th.slot(call.func) else { return None };
    let b = o.try_borrow().ok()?;
    match &b.call {
        crate::value::Callable::Native(f) if *f as usize == crate::builtins::nf_function_call as NativeFn as usize => {
            drop(b);
            if !th.slot(call.func - 1).is_callable() {
                return None;
            }
            let end = call.func + 1 + call.nargs;
            let w = th.window_mut(call.func - 1, end);
            if call.nargs == 0 {
                w[1] = std::mem::take(&mut w[0]);
                return Some(0);
            }
            // [f, call, t, args..] -> [t, f, args.., undefined]
            w.swap(0, 1);
            w.swap(0, 2);
            w[2..].rotate_left(1);
            w[call.nargs + 1] = Value::Undefined;
            Some(call.nargs - 1)
        }
        crate::value::Callable::Native(f) if *f as usize == crate::builtins::nf_function_apply as NativeFn as usize => {
            drop(b);
            forward_apply(th, call, call.func - 1, call.func + 1)
        }
        crate::value::Callable::Native(f) if *f as usize == crate::builtins::nf_reflect_apply as NativeFn as usize => {
            drop(b);
            // Its argument list is required.
            if call.nargs < 3 || !matches!(th.slot(call.func + 3), Value::Obj(_)) {
                return None;
            }
            forward_apply(th, call, call.func + 1, call.func + 2)
        }
        crate::value::Callable::Bound(bound) => {
            let bound = bound.clone();
            drop(b);
            let k = bound.args.len();
            let first = call.func + 1;
            let w = th.window_mut(call.func - 1, first + call.nargs + k);
            w[0] = bound.this.clone();
            w[1] = Value::Obj(bound.target.clone());
            if k != 0 {
                for n in (2..2 + call.nargs).rev() {
                    w[n + k] = std::mem::take(&mut w[n]);
                }
                w[2..2 + k].clone_from_slice(&bound.args);
            }
            Some(call.nargs + k)
        }
        _ => None,
    }
}

/// The most arguments [`forward_apply`] spreads over the thread's stack, which never shrinks.
const APPLY_MAX: usize = 1024;

/// [`forward_call`] of `apply`: the function to call is in slot `f`, its receiver and argument
/// list in slots `t` and `t + 1` (where the call passes them). Only a list that reads without
/// running code: none, or a packed plain Array.
fn forward_apply(th: &mut JsThread, call: &NativeCall, f: usize, t: usize) -> Option<usize> {
    let end = call.func + 1 + call.nargs;
    if !th.slot(f).is_callable() {
        return None;
    }
    let list = if t + 1 < end { th.slot(t + 1).clone() } else { Value::Undefined };
    let borrowed = match &list {
        Value::Undefined | Value::Null => None,
        Value::Obj(o) => Some(o.try_borrow().ok()?),
        _ => return None,
    };
    let args = match &borrowed {
        None => &[][..],
        Some(b) => {
            let packed = b.props.packed_elements()?;
            let len = b.props.length_property().filter(|p| !p.accessor())?.value();
            if b.exotic != crate::value::Exotic::Array
                || !b.ic_plain.get()
                || packed.len() > APPLY_MAX
                || !matches!(len, Value::Num(n) if n == packed.len() as f64)
                || packed.iter().any(|p| p.is_hole())
            {
                return None;
            }
            packed
        }
    };
    let first = call.func + 1;
    let w = th.window_mut(call.func - 1, end.max(first + args.len()));
    let at = call.func - 1;
    let callee = std::mem::take(&mut w[f - at]);
    let this = if t < end { std::mem::take(&mut w[t - at]) } else { Value::Undefined };
    w[0] = this;
    w[1] = callee;
    for (slot, p) in w[2..].iter_mut().zip(args) {
        *slot = p.unpack();
    }
    for slot in &mut w[(2 + args.len()).min(end - at)..end - at] {
        *slot = Value::Undefined;
    }
    Some(args.len())
}

/// Make the call of slot `func` with `nargs` arguments when it is of a native with a direct path
/// that takes it (see `builtins::leaf`): the result is then on top, in slot `func`.
#[inline]
fn leaf_call(i: &mut Interp, th: &mut JsThread, func: usize, nargs: usize) -> bool {
    let Some(leaf) = i.leaf_native(th.slot(func)).and_then(|f| crate::builtins::leaf::leaf_fn(f as usize)) else {
        return false;
    };
    let w = th.window_mut(func - 1, func + 1 + nargs);
    let Some(v) = leaf(i, w) else { return false };
    w[1] = v;
    th.set_top(func + 1);
    true
}

/// `Lang::JIT_RESOLVE`: the closure native code calls directly for the value at `v`.
unsafe extern "C-unwind" fn resolve_direct(v: *const u8) -> *const u8 {
    match &*(v as *const Value) {
        Value::Obj(o) if !super::any_multi_realm() => super::direct_closure(o).map_or(std::ptr::null(), |c| c as *const _ as *const u8),
        _ => std::ptr::null(),
    }
}

// The IC layouts agree: a JS property site's ways are a shared IC slot's.
const _: () = assert!(lumen_vm::bytecode::IC_WAYS == crate::bytecode::PROP_IC_WAYS);

/// `ext::LOAD_NAME` / `LOAD_NAME_CALL` writing the value to `R(reg)`: the name cache's
/// global entry inline, else the leaf.
fn name_jit(writes: Option<(u8, u8)>, reg: u8) -> ExtJit {
    #[cfg(feature = "jit")]
    {
        ExtJit::LeafRead {
            writes,
            leaf: super::ext::name_leaf,
            read: lumen_vm::bytecode::jit::ExtRead {
                get: name_read,
                words: PackFns::of::<crate::value::JsPack>(),
                slot: Some(binding_read),
                slot_flags: super::emit::layout::binding_flags(),
                reg,
            },
        }
    }
    #[cfg(not(feature = "jit"))]
    {
        let _ = reg;
        ExtJit::Leaf { writes, leaf: super::ext::name_leaf }
    }
}

/// `ExtRead::get` of a name read whose cache resolves to the global object (or a static path
/// to it): the entry's word, through the engine's name-cache emitter under the innermost
/// frame's environment (`State::cur_env`).
#[cfg(feature = "jit")]
fn name_read(
    fb: &mut lumen_codegen::FunctionBuilder<'_>,
    lang: lumen_codegen::Value,
    proto: *const u8,
    pc: usize,
    miss: lumen_codegen::Block,
) -> Option<lumen_codegen::Value> {
    use lumen_codegen::BinaryOp;
    use std::mem::offset_of;
    // SAFETY: the shared JIT passes a prototype of this language.
    let p = unsafe { &*(proto as *const lumen_vm::bytecode::Proto<JsLang>) };
    let chunk = p.data.chunk();
    let c = match chunk.ops[*p.code.get(pc + 1)? as usize] {
        crate::bytecode::Op::LoadName(_, c) | crate::bytecode::Op::LoadNameForCall(_, c) => c,
        _ => return None,
    };
    if chunk.name_site_kind(c) != Some(true) {
        return None;
    }
    let ptr = lumen_vm::exec::native::PTR;
    let io = fb.iconst(ptr, offset_of!(JsLang, 0) as i64);
    let interp = fb.binary(BinaryOp::Iadd, lang, io);
    let eo = fb.iconst(ptr, (offset_of!(Interp, vm_shared) + offset_of!(super::State, cur_env)) as i64);
    let envp = fb.binary(BinaryOp::Iadd, interp, eo);
    let e = super::emit::glob_entry_ir(fb, chunk, envp, interp, c, miss)?;
    Some(super::emit::layout::entry_word(fb, e, 0, miss))
}

/// `ext::STORE_NAME` moving `R(reg)` into a binding: the chunk's caches inline, else the op.
fn store_jit(reg: u8) -> ExtJit {
    #[cfg(feature = "jit")]
    {
        let store = lumen_vm::bytecode::jit::ExtStore {
            slot: binding_store,
            flags: super::emit::layout::binding_flags(),
            leaf: Some(super::ext::store_leaf),
        };
        ExtJit::Store { reg, store }
    }
    #[cfg(not(feature = "jit"))]
    {
        ExtJit::Call { writes: Some((reg, 1)), branch: None }
    }
}

/// `ExtStore::slot` of a store to an initialized captured binding or through a free name
/// resolving to a scope binding (see [`binding_read`]).
#[cfg(feature = "jit")]
fn binding_store(
    fb: &mut lumen_codegen::FunctionBuilder<'_>,
    lang: lumen_codegen::Value,
    proto: *const u8,
    pc: usize,
    miss: lumen_codegen::Block,
) -> Option<lumen_codegen::Value> {
    // SAFETY: the shared JIT passes a prototype of this language.
    let p = unsafe { &*(proto as *const lumen_vm::bytecode::Proto<JsLang>) };
    let chunk = p.data.chunk();
    match chunk.ops[*p.code.get(pc + 1)? as usize] {
        crate::bytecode::Op::StoreCap(n) => {
            let envp = env_addr(fb, lang);
            super::emit::cap_value_ir(fb, chunk, envp, n, miss)
        }
        crate::bytecode::Op::StoreNameCached(_, c) => {
            let envp = env_addr(fb, lang);
            super::emit::name_store_ir(fb, chunk, envp, c, miss)
        }
        _ => None,
    }
}

/// The address of the innermost frame's environment (`State::cur_env`) off the `*mut JsLang`.
#[cfg(feature = "jit")]
fn env_addr(fb: &mut lumen_codegen::FunctionBuilder<'_>, lang: lumen_codegen::Value) -> lumen_codegen::Value {
    use std::mem::offset_of;
    let eo = offset_of!(JsLang, 0) + offset_of!(Interp, vm_shared) + offset_of!(super::State, cur_env);
    let eo = fb.iconst(lumen_vm::exec::native::PTR, eo as i64);
    fb.binary(lumen_codegen::BinaryOp::Iadd, lang, eo)
}
/// `ExtRead::slot` of a read of a captured binding or of a free name resolving to a scope
/// binding: the binding's value through the chunk's caches under the innermost frame's
/// environment (`State::cur_env`).
#[cfg(feature = "jit")]
fn binding_read(
    fb: &mut lumen_codegen::FunctionBuilder<'_>,
    lang: lumen_codegen::Value,
    proto: *const u8,
    pc: usize,
    miss: lumen_codegen::Block,
) -> Option<lumen_codegen::Value> {
    // SAFETY: the shared JIT passes a prototype of this language.
    let p = unsafe { &*(proto as *const lumen_vm::bytecode::Proto<JsLang>) };
    let chunk = p.data.chunk();
    let op = chunk.ops[*p.code.get(pc + 1)? as usize];

    let envp = env_addr(fb, lang);
    match op {
        crate::bytecode::Op::LoadCap(n) => super::emit::cap_value_ir(fb, chunk, envp, n, miss),
        crate::bytecode::Op::LoadName(_, c) | crate::bytecode::Op::LoadNameForCall(_, c) => {
            super::emit::name_value_ir(fb, chunk, envp, c, miss)
        }
        _ => None,
    }
}
/// `FieldNum::key`: the key constant names `length`.
#[cfg(feature = "jit")]
fn length_key(proto: *const u8, k: usize) -> bool {
    // SAFETY: the shared JIT passes a prototype of this language.
    let p = unsafe { &*(proto as *const lumen_vm::bytecode::Proto<JsLang>) };
    match p.consts.get(k) {
        Some(Value::Num(n)) => p.data.chunk().names.get(*n as usize).is_some_and(|s| &**s == "length"),
        _ => false,
    }
}

/// `FieldNum::get`: `length` of an array or an all-ASCII string (the engine's layout emitter).
#[cfg(feature = "jit")]
fn length_get(fb: &mut lumen_codegen::FunctionBuilder<'_>, obj: lumen_codegen::Value, miss: lumen_codegen::Block) -> lumen_codegen::Value {
    super::emit::layout::length(fb, obj, miss)
}

/// `s + n` or `n + s` for a short string and an integral number: the digits are copied into the
/// result directly, with no string made for the number. `None` leaves the case to the generic path.
fn concat_int(s: &crate::lstr::LStr, n: f64, str_first: bool) -> Option<crate::lstr::LStr> {
    if s.len() >= crate::lstr::CONS_MIN || s.is_cons() {
        return None;
    }
    let (buf, at) = crate::eval::int_str(n)?;
    // SAFETY: `int_str` writes ASCII digits (and a sign) only.
    let digits = unsafe { std::str::from_utf8_unchecked(&buf[at..]) };
    // Digits are ASCII, so no smuggled surrogate pair can form at the seam.
    Some(if str_first {
        crate::lstr::LStr::concat2(s.as_str(), digits)
    } else {
        crate::lstr::LStr::concat2(digits, s.as_str())
    })
}

#[cfg(test)]
mod concat_int_tests {
    use super::concat_int;
    use crate::lstr::LStr;

    #[test]
    fn joins_digits_on_either_side() {
        let s = LStr::from("item");
        assert_eq!(concat_int(&s, 42.0, true).unwrap().as_str(), "item42");
        assert_eq!(concat_int(&s, -7.0, false).unwrap().as_str(), "-7item");
        assert_eq!(concat_int(&s, -0.0, true).unwrap().as_str(), "item0");
    }

    #[test]
    fn leaves_other_cases_to_the_generic_path() {
        let s = LStr::from("item");
        assert!(concat_int(&s, 1.5, true).is_none());
        assert!(concat_int(&s, f64::NAN, true).is_none());
        assert!(concat_int(&LStr::from("x".repeat(300)), 1.0, true).is_none());
    }
}
