use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

use lumen_vm::bytecode::jit::{CallSpec, CellSpec, ExtJit, FloatMod, JitMode, JitSpec, RcSpec, Truth};
use lumen_vm::bytecode::*;
use lumen_vm::exec::{Coroutine, FramePool, IcSlot, Suspend};
use lumen_vm::value::VmValue;

pub type NativeFn = fn(&mut Toy, &mut Thread<Toy>, NativeCall) -> Result<NativeRet, Value>;

#[repr(u8)]
#[derive(Clone, Default)]
pub enum Value {
    #[default]
    Nil = 0,
    Bool(bool) = 1,
    Num(f64) = 2,
    Str(Rc<String>) = 3,
    Func(Rc<Closure<Toy>>) = 4,
    Native(NativeFn) = 5,
    Table(Rc<RefCell<Table>>) = 6,
    Cell(Rc<RefCell<Value>>) = 7,
    Co(Rc<RefCell<Coroutine<Thread<Toy>>>>) = 8,
    /// Only with `TOY_INT`.
    Int(i64) = 9,
    Address(usize) = 10,
}

// SAFETY: `repr(u8)` with fixed discriminants, payloads at offset 8, one-pointer handles,
// `Nil` (tag 0) has no payload.
unsafe impl VmValue for Value {
    const BOOL_TAG: u8 = 1;
}
lumen_vm::assert_value_layout!(Value, num: Value::Num(-1.5), bool: Value::Bool(true));

impl Value {
    pub fn str(s: &str) -> Value {
        Value::Str(Rc::new(s.to_string()))
    }
    pub fn table() -> Value {
        Value::Table(Rc::new(RefCell::new(Table::default())))
    }
    pub fn num(&self) -> f64 {
        match self {
            Value::Num(n) => *n,
            Value::Int(i) => *i as f64,
            v => panic!("not a number: {v:?}"),
        }
    }
}

impl PartialEq for Value {
    fn eq(&self, o: &Value) -> bool {
        match (self, o) {
            (Value::Nil, Value::Nil) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Num(a), Value::Num(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Address(a), Value::Address(b)) => a == b,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Func(a), Value::Func(b)) => Rc::ptr_eq(a, b),
            (Value::Native(a), Value::Native(b)) => *a as usize == *b as usize,
            (Value::Table(a), Value::Table(b)) => Rc::ptr_eq(a, b),
            (Value::Cell(a), Value::Cell(b)) => Rc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Nil => write!(f, "nil"),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Num(n) => write!(f, "{n}"),
            Value::Int(i) => write!(f, "{i}i"),
            Value::Address(p) => write!(f, "&{p:#x}"),
            Value::Str(s) => write!(f, "{s:?}"),
            Value::Func(c) => write!(f, "function {}", c.proto.name),
            Value::Native(_) => write!(f, "native"),
            Value::Table(_) => write!(f, "table"),
            Value::Cell(c) => write!(f, "cell({:?})", c.borrow()),
            Value::Co(_) => write!(f, "coroutine"),
        }
    }
}

/// Positional items (keys `0..`) and string keys.
#[derive(Default)]
pub struct Table {
    /// Inline scalar fields for the guarded memory tests.
    pub fields: [Cell<f64>; 3],
    pub arr: Vec<Value>,
    pub map: HashMap<String, Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToyIc(pub u32);

impl IcSlot for ToyIc {
    const EMPTY: ToyIc = ToyIc(0);
    type Front = ();
    const NO_FRONT: () = ();
    fn front(&self) {}
}

pub const EXT_ADDI: u8 = EXT_BASE;
pub const EXT_JNIL: u8 = EXT_BASE + 1;
pub const EXT_AWAIT: u8 = EXT_BASE + 2;
/// `R(A) = top` (the thread's top slot, as a number).
pub const EXT_TOP: u8 = EXT_BASE + 3;
/// The debugger's trap (twins only).
pub const EXT_TRAP: u8 = EXT_BASE + 4;
/// `R(A) = R(B)`, throwing when `R(B)` holds a native function (the toy's stand-in for a hole: a
/// value only constants produce).
pub const EXT_CHECKED: u8 = EXT_BASE + 5;
/// An unimplemented operation (always raises BadOp).
pub const EXT_BAD: u8 = EXT_BASE + 6;
pub const EXT_FIELD_LOAD: u8 = EXT_BASE + 7;
pub const EXT_FIELD_STORE: u8 = EXT_BASE + 8;
pub const EXT_FIELD_SHIFT: u8 = EXT_BASE + 12;
pub const EXT_FIELD_ADDR: u8 = EXT_BASE + 10;
pub const EXT_OWNER_XFER: u8 = EXT_BASE + 11;
pub const EXT_OWNER_ADOPT: u8 = EXT_BASE + 13;

/// When prototypes compile: eager in the `*_jit` test binaries (the suite again with every
/// prototype compiled at its first entry), else as `LUMEN_VM_JIT` says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToyJit(pub JitMode);

impl Default for ToyJit {
    fn default() -> Self {
        ToyJit(if env!("CARGO_CRATE_NAME").ends_with("_jit") {
            JitMode::Eager
        } else {
            JitMode::from_env()
        })
    }
}

/// Where a `Value::Cell`'s value sits relative to the `Rc` pointer in its payload (`RefCell`'s
/// layout is Rust's choice, so measure it).
fn cell_offset() -> i32 {
    let rc = Rc::new(RefCell::new(Value::Nil));
    let value = rc.as_ptr() as usize;
    let v = Value::Cell(rc);
    // SAFETY: a handle's pointer is the payload word at offset 8.
    let bits = unsafe { *((&v as *const Value as *const u8).add(8) as *const usize) };
    (value - bits) as i32
}

/// Where a `Value::Func`'s closure sits relative to the `Rc` pointer in its payload.
fn closure_offset() -> i32 {
    let rc = Rc::new(0u64);
    let value = Rc::as_ptr(&rc) as usize;
    // SAFETY: an `Rc` is one pointer.
    let word: usize = unsafe { std::mem::transmute_copy(&rc) };
    (value - word) as i32
}

/// Whether this binary forces eager compilation.
pub fn jit_eager() -> bool {
    ToyJit::default().0 == JitMode::Eager
}

#[derive(Default)]
pub struct Toy {
    pub retained: Vec<Value>,
    pub adoption_helpers: usize,
    pub globals: Vec<Value>,
    pub global_names: HashMap<String, usize>,
    /// `(function, line, raised)` per `throw_at`.
    pub trace: Vec<(String, u32, bool)>,
    pub pool: FramePool<Value>,
    pub hot_entries: u32,
    pub hot_backedges: u32,
    pub slow_adds: u32,
    pub global_misses: u32,
    /// Calls of the math natives that went through the native call protocol.
    pub math_calls: u32,
    /// `Lang::safepoint` calls.
    pub safepoints: u32,
    pub jit: ToyJit,
    pub debug: lumen_vm::bytecode::debug::DebugSlot<Toy>,
}

fn err(msg: impl Into<String>) -> Value {
    Value::Str(Rc::new(msg.into()))
}

fn key_str(v: &Value) -> Option<&str> {
    match v {
        Value::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

fn index(v: &Value) -> Option<usize> {
    match v {
        Value::Num(n) if *n >= 0.0 && n.fract() == 0.0 => Some(*n as usize),
        Value::Int(i) if *i >= 0 => Some(*i as usize),
        _ => None,
    }
}

fn as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Num(n) => Some(*n),
        Value::Int(i) => Some(*i as f64),
        _ => None,
    }
}

fn to_text(v: &Value) -> Option<String> {
    match v {
        Value::Str(s) => Some(s.to_string()),
        Value::Num(n) => Some(n.to_string()),
        Value::Int(i) => Some(i.to_string()),
        _ => None,
    }
}

impl Toy {
    pub fn set_global(&mut self, name: &str, v: Value) {
        match self.global_names.get(name) {
            Some(&i) => self.globals[i] = v,
            None => {
                self.global_names.insert(name.to_string(), self.globals.len());
                self.globals.push(v);
            }
        }
    }

    pub fn global(&self, name: &str) -> Value {
        self.global_names.get(name).map_or(Value::Nil, |&i| self.globals[i].clone())
    }
}

impl Lang for Toy {
    type Value = Value;
    type Ic = ToyIc;
    type ProtoData = ();

    const HAS_INT: bool = TOY_INT;
    // The int variant promotes overflow, so only opt in for the float toy.
    const TYPED_ARITH: bool = !TOY_INT;

    const JIT: Option<JitSpec> = Some(JitSpec {
        num_tag: 2,
        nil_tag: 0,
        trivial: 1 << 0 | 1 << 1 | 1 << 2 | 1 << 5 | 1 << 9 | 1 << 10,
        truth: &[
            Truth::False,
            Truth::Bool,
            Truth::True,
            Truth::True,
            Truth::True,
            Truth::True,
            Truth::True,
            Truth::True,
            Truth::True,
            Truth::Nonzero,
            Truth::True,
        ],
        ieee: &[ArithOp::Add, ArithOp::Sub, ArithOp::Mul, ArithOp::Div],
        // `Rc`: the strong count is the first word of the allocation the pointer names.
        rc: Some(RcSpec {
            tags: 1 << 3 | 1 << 4 | 1 << 6 | 1 << 7 | 1 << 8,
            offset: 0,
            wide: true,
            sticky: false,
        }),
        cell: Some(CellSpec {
            tag: 7,
            offset: cell_offset,
        }),
        call: Some(CallSpec {
            tag: 4,
            kind: None,
            closure: closure_offset,
        }),
        int_tag: if TOY_INT { Some(9) } else { None },
        num_ints: !TOY_INT,
        int_div: None,
        float_mod: Some(FloatMod::Fmod),
        vector: None,
    });

    fn jit_pin_operand(i: &Insn) -> Option<u8> {
        (i.opcode() == EXT_OWNER_XFER).then_some(i.a() as u8)
    }

    fn jit_transfer_pin(&mut self, owner: &Value) {
        self.retained.push(owner.clone());
    }

    fn jit_adopt_dst(i: &Insn) -> Option<u8> {
        (i.opcode() == EXT_OWNER_ADOPT).then_some(i.a() as u8)
    }

    fn jit_can_adopt_pin(&self, owner: &Value) -> bool {
        self.retained.is_empty() && matches!(owner, Value::Table(_))
    }

    fn jit_memory(i: &Insn) -> Option<jit::MemoryOp> {
        use jit::{MemoryBase, MemoryOp};
        if !matches!(i.opcode(), EXT_FIELD_LOAD | EXT_FIELD_STORE | EXT_FIELD_SHIFT | EXT_FIELD_ADDR) {
            return None;
        }
        let rc = Rc::new(RefCell::new(Table::default()));
        let fields = rc.borrow().fields.as_ptr() as usize;
        let v = Value::Table(rc);
        // SAFETY: the tagged Rc handle has its pointer at payload offset 8.
        let ptr = unsafe { *((&v as *const Value as *const u8).add(8) as *const usize) };
        let base = |reg: usize, k: usize| MemoryBase {
            integer: None,
            reg: reg as u8, tag: 6, offset: (fields - ptr + k * 8) as i32, header: None,
        };
        match i.opcode() {
            EXT_FIELD_ADDR => Some(MemoryOp::Address {
                body: None,
                base: base(i.b(), 0), dst: i.a() as u8, tag: 10,
            }),
            EXT_FIELD_LOAD if i.c() < 3 => Some(MemoryOp::Load {
                base: base(i.b(), i.c()), dst: i.a() as u8, tag: 2, width: lumen_vm::bytecode::jit::MemWidth::Wide,
            }),
            EXT_FIELD_STORE if i.c() < 3 => Some(MemoryOp::Store {
                base: base(i.a(), i.c()), src: i.b() as u8, tag: 2, width: lumen_vm::bytecode::jit::MemWidth::Wide,
            }),
            EXT_FIELD_SHIFT => Some(MemoryOp::Copy {
                dst: base(i.a(), 1), src: Some(base(i.a(), 0)), bytes: 16,
            }),
            _ => None,
        }
    }

    fn jit_ext(insn: &Insn) -> ExtJit {
        match insn.opcode() {
            EXT_OWNER_ADOPT | EXT_FIELD_ADDR | EXT_FIELD_LOAD => ExtJit::Call { writes: Some((insn.a() as u8, 1)), branch: None },
            EXT_OWNER_XFER | EXT_FIELD_STORE | EXT_FIELD_SHIFT => ExtJit::Call { writes: None, branch: None },
            EXT_ADDI => ExtJit::Call { writes: Some((insn.a() as u8, 1)), branch: None },
            EXT_BAD => ExtJit::Call { writes: None, branch: None },
            EXT_CHECKED => ExtJit::Move {
                dst: insn.a() as u8,
                src: insn.b() as u8,
                deny: 1 << 5,
            },
            _ => ExtJit::Deopt,
        }
    }

    fn jit_ext_fast(insn: &Insn) -> bool {
        matches!(insn.opcode(), EXT_ADDI | EXT_BAD)
    }

    #[inline(always)]
    fn arith_num(op: ArithOp, a: f64, b: f64) -> Option<f64> {
        Some(match op {
            ArithOp::Add => a + b,
            ArithOp::Sub => a - b,
            ArithOp::Mul => a * b,
            ArithOp::Div => a / b,
            ArithOp::IDiv => (a / b).floor(),
            ArithOp::Mod => a % b,
            ArithOp::Pow => a.powf(b),
        })
    }

    #[inline(always)]
    fn jit_mode(&self) -> JitMode {
        self.jit.0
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
        Value::Num(n)
    }
    #[inline(always)]
    fn int(v: &Value) -> Option<i64> {
        match v {
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }
    #[inline(always)]
    fn from_int(i: i64) -> Value {
        if TOY_INT {
            Value::Int(i)
        } else {
            Value::Num(i as f64)
        }
    }
    #[inline(always)]
    fn arith_int(op: ArithOp, a: i64, b: i64) -> Option<Value> {
        match op {
            ArithOp::Add => a.checked_add(b),
            ArithOp::Sub => a.checked_sub(b),
            ArithOp::Mul => a.checked_mul(b),
            _ => None,
        }
        .map(Value::Int)
    }
    #[inline(always)]
    fn from_bool(b: bool) -> Value {
        Value::Bool(b)
    }
    #[inline(always)]
    fn trivial(v: &Value) -> bool {
        matches!(v, Value::Nil | Value::Bool(_) | Value::Num(_) | Value::Address(_)) || (TOY_INT && matches!(v, Value::Int(_)))
    }
    #[inline(always)]
    fn is_nil(v: &Value) -> bool {
        matches!(v, Value::Nil)
    }

    fn arith_slow(&mut self, th: &mut Thread<Toy>, op: ArithOp, a: Value, b: Value) -> Result<Value, Value> {
        // Integers that overflow, and integers mixed with floats, compute in floats.
        if let (Some(x), Some(y)) = (as_f64(&a), as_f64(&b)) {
            if matches!(a, Value::Int(_)) || matches!(b, Value::Int(_)) {
                if let Some(z) = Toy::arith_num(op, x, y) {
                    return Ok(Value::Num(z));
                }
            }
        }
        if let (ArithOp::Add, Value::Str(x), Value::Str(y)) = (op, &a, &b) {
            return Ok(Value::str(&format!("{x}{y}")));
        }
        if let Value::Table(t) = &a {
            let f = t.borrow().map.get("add").cloned();
            if let Some(f) = f {
                return call1(self, th, f, &[a.clone(), b]);
            }
        }
        Err(err(format!("attempt to perform arithmetic ({op:?}) on {a:?} and {b:?}")))
    }

    fn neg_slow(&mut self, _: &mut Thread<Toy>, a: Value) -> Result<Value, Value> {
        if let Value::Int(i) = a {
            return Ok(i.checked_neg().map_or(Value::Num(-(i as f64)), Value::Int));
        }
        Err(err(format!("attempt to negate {a:?}")))
    }

    #[inline]
    fn compare_fast(op: CmpOp, a: &Value, b: &Value) -> Option<bool> {
        let eq = match (a, b) {
            (Value::Nil, Value::Nil) => true,
            (Value::Bool(x), Value::Bool(y)) => x == y,
            (Value::Str(x), Value::Str(y)) => x == y,
            _ => return None,
        };
        match op {
            CmpOp::Eq => Some(eq),
            CmpOp::Ne => Some(!eq),
            _ => None,
        }
    }

    fn compare_slow(&mut self, _: &mut Thread<Toy>, op: CmpOp, a: Value, b: Value) -> Result<Value, Value> {
        if let (Some(x), Some(y)) = (as_f64(&a), as_f64(&b)) {
            return Ok(Value::Bool(op.num(x, y)));
        }
        let r = match (op, &a, &b) {
            (CmpOp::Eq, _, _) => a == b,
            (CmpOp::Ne, _, _) => a != b,
            (_, Value::Str(x), Value::Str(y)) => match op {
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                _ => x >= y,
            },
            _ => return Err(err(format!("attempt to compare {a:?} with {b:?}"))),
        };
        Ok(Value::Bool(r))
    }

    #[inline(always)]
    fn truthy(v: &Value) -> Option<bool> {
        Some(!(matches!(v, Value::Nil | Value::Bool(false)) || (TOY_INT && matches!(v, Value::Int(0)))))
    }

    #[inline]
    fn len_fast(&mut self, v: &Value) -> Option<Value> {
        match v {
            Value::Str(s) => Some(Value::Num(s.len() as f64)),
            Value::Table(t) => Some(Value::Num(t.borrow().arr.len() as f64)),
            _ => None,
        }
    }

    fn len_slow(&mut self, _: &mut Thread<Toy>, v: Value) -> Result<Value, Value> {
        Err(err(format!("attempt to get length of {v:?}")))
    }

    fn concat(&mut self, th: &mut Thread<Toy>, first: usize, n: usize) -> Result<Value, Value> {
        let mut s = String::new();
        for i in first..first + n {
            match to_text(th.slot(i)) {
                Some(t) => s += &t,
                None => return Err(err(format!("attempt to concatenate {:?}", th.slot(i)))),
            }
        }
        Ok(Value::str(&s))
    }

    #[inline]
    fn get_index_fast(&mut self, obj: &Value, key: &Value) -> Option<Value> {
        let Value::Table(t) = obj else { return None };
        let t = t.borrow();
        match (index(key), key_str(key)) {
            (Some(i), _) => Some(t.arr.get(i).cloned().unwrap_or_default()),
            (_, Some(k)) => Some(t.map.get(k).cloned().unwrap_or_default()),
            _ => None,
        }
    }

    fn get_index_slow(&mut self, _: &mut Thread<Toy>, obj: Value, key: Value) -> Result<Value, Value> {
        Err(err(format!("attempt to index {obj:?} with {key:?}")))
    }

    #[inline]
    fn set_index_fast(&mut self, obj: &Value, key: &Value, val: &Value) -> bool {
        let Value::Table(t) = obj else { return false };
        let mut t = t.borrow_mut();
        match (index(key), key_str(key)) {
            (Some(i), _) => {
                if i >= t.arr.len() {
                    t.arr.resize(i + 1, Value::Nil);
                }
                t.arr[i] = val.clone();
                true
            }
            (_, Some(k)) => {
                t.map.insert(k.to_string(), val.clone());
                true
            }
            _ => false,
        }
    }

    fn set_index_slow(&mut self, _: &mut Thread<Toy>, obj: Value, key: Value, _: Value) -> Result<(), Value> {
        Err(err(format!("attempt to index {obj:?} with {key:?}")))
    }

    #[inline]
    fn get_field_fast(&mut self, obj: &Value, name: &Value, _: &Cell<ToyIc>) -> Option<Value> {
        self.get_index_fast(obj, name)
    }

    fn get_field_slow(&mut self, th: &mut Thread<Toy>, obj: Value, name: &Value, _: &Cell<ToyIc>) -> Result<Value, Value> {
        self.get_index_slow(th, obj, name.clone())
    }

    #[inline]
    fn set_field_fast(&mut self, obj: &Value, name: &Value, val: &Value, _: &Cell<ToyIc>) -> bool {
        self.set_index_fast(obj, name, val)
    }

    fn set_field_slow(
        &mut self,
        th: &mut Thread<Toy>,
        obj: Value,
        name: &Value,
        val: Value,
        _: &Cell<ToyIc>,
    ) -> Result<(), Value> {
        self.set_index_slow(th, obj, name.clone(), val)
    }

    #[inline]
    fn get_global_fast(&mut self, _: &Value, ic: &Cell<ToyIc>) -> Option<Value> {
        let i = ic.get().0;
        (i != 0).then(|| self.globals[i as usize - 1].clone())
    }

    fn get_global_slow(&mut self, _: &mut Thread<Toy>, name: &Value, ic: &Cell<ToyIc>) -> Result<Value, Value> {
        self.global_misses += 1;
        let name = key_str(name).unwrap_or("");
        match self.global_names.get(name) {
            Some(&i) => {
                ic.set(ToyIc(i as u32 + 1));
                Ok(self.globals[i].clone())
            }
            None => Ok(Value::Nil),
        }
    }

    #[inline]
    fn set_global_fast(&mut self, _: &Value, val: &Value, ic: &Cell<ToyIc>) -> bool {
        let i = ic.get().0;
        if i == 0 {
            return false;
        }
        self.globals[i as usize - 1] = val.clone();
        true
    }

    fn set_global_slow(&mut self, _: &mut Thread<Toy>, name: &Value, val: Value, ic: &Cell<ToyIc>) -> Result<(), Value> {
        self.global_misses += 1;
        let name = key_str(name).unwrap_or("").to_string();
        self.set_global(&name, val);
        ic.set(ToyIc(self.global_names[&name] as u32 + 1));
        Ok(())
    }

    fn new_cell(&mut self, v: Value) -> Value {
        Value::Cell(Rc::new(RefCell::new(v)))
    }

    #[inline(always)]
    fn cell_get(cell: &Value) -> Value {
        match cell {
            Value::Cell(c) => c.borrow().clone(),
            _ => Value::Nil,
        }
    }

    #[inline(always)]
    fn cell_set(cell: &Value, v: Value) {
        if let Value::Cell(c) = cell {
            *c.borrow_mut() = v;
        }
    }

    fn new_closure(&mut self, c: Closure<Toy>) -> Value {
        Value::Func(Rc::new(c))
    }

    #[inline(always)]
    fn callee(v: &Value) -> Callee<'_, Toy> {
        match v {
            Value::Func(c) => Callee::Closure(c),
            Value::Native(_) => Callee::Native,
            _ => Callee::Other,
        }
    }

    fn call_native(&mut self, th: &mut Thread<Toy>, call: NativeCall) -> Result<NativeRet, Value> {
        let Value::Native(f) = th.slot(call.func) else {
            unreachable!()
        };
        let f = *f;
        f(self, th, call)
    }

    fn call_other(&mut self, th: &mut Thread<Toy>, call: NativeCall) -> Result<CallOther, Value> {
        let callee = th.slot(call.func).clone();
        let f = match &callee {
            Value::Table(t) => t.borrow().map.get("call").cloned(),
            _ => None,
        };
        let Some(f) = f else {
            return Err(self.vm_error(VmError::NotCallable(&callee)));
        };
        // `t(args...)` becomes `t.call(t, args...)`.
        th.push(Value::Nil);
        for i in (0..call.nargs).rev() {
            let v = th.slot(call.first() + i).clone();
            th.set_slot(call.first() + i + 1, v);
        }
        th.set_slot(call.first(), callee);
        th.set_callee(&call, f);
        Ok(CallOther::Retry { nargs: call.nargs + 1 })
    }

    fn iter_next(&mut self, th: &mut Thread<Toy>, a: usize, _: usize) -> Result<IterStep, Value> {
        let Value::Table(t) = th.slot(a) else {
            return Ok(IterStep::Call);
        };
        let t = t.clone();
        let i = match th.slot(a + 2) {
            Value::Num(n) => *n as usize + 1,
            _ => 0,
        };
        let t = t.borrow();
        if i >= t.arr.len() {
            return Ok(IterStep::Done);
        }
        th.set_slot(a + 3, Value::Num(i as f64));
        th.set_slot(a + 4, t.arr[i].clone());
        Ok(IterStep::Values)
    }

    const EXT_FAST: bool = true;

    #[inline(always)]
    unsafe fn ext_fast(i: &Insn, regs: *mut Value, _consts: *const Value) -> bool {
        // Only register 0 is guaranteed to exist even in programs assembled
        // without reserving registers for their extension operands.
        if i.opcode() == EXT_ADDI && i.a() == 0 && i.b() == 0 {
            if let Value::Num(x) = &mut *regs {
                *x += i.c() as f64;
                return true;
            }
        }
        false
    }

    fn ext_len(op: u8, _: u32) -> usize {
        if op == EXT_JNIL {
            2
        } else {
            1
        }
    }

    const DEBUG_TRAP: Option<u32> = Some(lumen_vm::bytecode::insn::abc(EXT_TRAP, 0, 0, 0));

    fn twin_data(_: &Proto<Toy>, _: &[usize]) {}

    fn debug_slot(&mut self) -> Option<&mut lumen_vm::bytecode::debug::DebugSlot<Toy>> {
        Some(&mut self.debug)
    }

    fn debug_repr(&mut self, v: &Value) -> String {
        format!("{v:?}")
    }

    fn ext_target_aux(insn: &Insn) -> Option<usize> {
        (insn.opcode() == EXT_JNIL).then_some(1)
    }

    fn fold_uses(i: &Insn) -> Option<FoldUses> {
        let (a, b) = (i.a() as u8, i.b() as u8);
        match i.opcode() {
            EXT_ADDI => Some(FoldUses { reads: [(b, 1), (0, 0)], writes: (a, 1) }),
            EXT_JNIL => Some(FoldUses { reads: [(a, 1), (0, 0)], writes: (0, 0) }),
            _ => None,
        }
    }

    fn fold_ext<'a>(i: &Insn, reg: &dyn Fn(usize) -> Option<&'a Value>) -> Option<Value> {
        match (i.opcode(), reg(i.b())?) {
            (EXT_ADDI, Value::Num(x)) => Some(Value::Num(x + i.c() as f64)),
            _ => None,
        }
    }

    const MATH: bool = true;

    fn math_call(&self, f: &Value, _: &[Value]) -> Option<MathCall> {
        let Value::Native(n) = f else { return None };
        let is = |g: NativeFn| *n as usize == g as usize;
        let f = if is(n_floor) {
            MathFn::new(F64Op::Floor).ints(IntArgs::Own(IntMath::Same))
        } else if is(n_sqrt) {
            MathFn::new(F64Op::Sqrt).ints(IntArgs::Float).finite()
        } else if is(n_min) {
            MathFn::new(F64Op::Select { op: CmpOp::Lt, swap: true }).ints(IntArgs::Own(IntMath::Min))
        } else {
            return None;
        };
        Some(MathCall { f, at: 0 })
    }

    fn ext(&mut self, th: &mut Thread<Toy>, cx: ExtCtx<'_, Toy>) -> Result<ExtFlow<Value>, Value> {
        let i = cx.insn;
        match i.opcode() {
            // R(A) = R(B) + C
            EXT_ADDI => {
                self.slow_adds += 1;
                let v = th.slot(cx.base + i.b()).num() + i.c() as f64;
                th.set_slot(cx.base + i.a(), Value::Num(v));
                Ok(ExtFlow::Next)
            }
            // if R(A) == nil then goto aux
            EXT_JNIL => Ok(if matches!(th.slot(cx.base + i.a()), Value::Nil) {
                ExtFlow::Jump(i.aux as usize)
            } else {
                ExtFlow::Next
            }),
            // R(A) = await R(B)
            EXT_AWAIT => Ok(ExtFlow::Suspend {
                s: Suspend::Await(th.slot(cx.base + i.b()).clone()),
                dst: i.a() as u8,
                want: 1,
            }),
            EXT_CHECKED => {
                let v = th.slot(cx.base + i.b()).clone();
                if matches!(v, Value::Native(_)) {
                    return Err(err("uninitialized"));
                }
                th.set_slot(cx.base + i.a(), v);
                Ok(ExtFlow::Next)
            }
            EXT_FIELD_ADDR => {
                let Value::Table(t) = th.slot(cx.base + i.b()) else { return Err(err("not a table")) };
                let ptr = t.borrow().fields.as_ptr() as usize;
                th.set_slot(cx.base + i.a(), Value::Address(ptr));
                Ok(ExtFlow::Next)
            }
            EXT_OWNER_ADOPT => {
                self.adoption_helpers += 1;
                if self.retained.len() > 1 {
                    self.retained.clear();
                    return Err(err("multiple owners"));
                }
                if let Some(owner) = self.retained.pop() {
                    th.set_slot(cx.base + i.a(), owner);
                }
                Ok(ExtFlow::Next)
            }
            EXT_OWNER_XFER => {
                self.jit_transfer_pin(th.slot(cx.base + i.a()));
                Ok(ExtFlow::Next)
            }
            EXT_FIELD_LOAD => {
                let Value::Table(t) = th.slot(cx.base + i.b()) else { return Err(err("not a table")) };
                let n = t.borrow().fields[i.c()].get();
                th.set_slot(cx.base + i.a(), num(n));
                Ok(ExtFlow::Next)
            }
            EXT_FIELD_STORE | EXT_FIELD_SHIFT => {
                let Value::Table(t) = th.slot(cx.base + i.a()) else { return Err(err("not a table")) };
                let t = t.borrow();
                if i.opcode() == EXT_FIELD_SHIFT {
                    t.fields[2].set(t.fields[1].get());
                    t.fields[1].set(t.fields[0].get());
                } else {
                    let Value::Num(x) = th.slot(cx.base + i.b()) else { return Err(err("not a number")) };
                    t.fields[i.c()].set(*x);
                }
                Ok(ExtFlow::Next)
            }
            EXT_TRAP => lumen_vm::bytecode::debug::trap_op(self, th, &cx),
            EXT_TOP => {
                th.set_slot(cx.base + i.a(), Value::Num(th.top() as f64));
                Ok(ExtFlow::Next)
            }
            op => Err(self.vm_error(VmError::BadOp(op))),
        }
    }

    fn vm_error(&mut self, e: VmError<'_, Value>) -> Value {
        err(match e {
            VmError::StackOverflow => "stack overflow".to_string(),
            VmError::NotCallable(v) => format!("attempt to call {v:?}"),
            VmError::ForLoop(p, v) => format!("'for' {p:?} value must be a number, got {v:?}"),
            VmError::YieldOutside => "attempt to yield outside a coroutine".to_string(),
            VmError::BadOp(op) => format!("bad opcode {op}"),
        })
    }

    fn throw_at(&mut self, _: &mut Value, at: Site<'_, Toy>) {
        self.trace.push((at.proto.name.to_string(), at.line(), at.raised));
    }

    fn hot_entry(&mut self, _: &Proto<Toy>) {
        self.hot_entries += 1;
    }

    fn hot_backedge(&mut self, _: &Proto<Toy>, _: usize) {
        self.hot_backedges += 1;
    }

    fn frame_pool(&mut self) -> Option<&mut FramePool<Value>> {
        Some(&mut self.pool)
    }

    fn safepoint(&mut self, _: &mut Thread<Self>) -> Result<(), Value> {
        self.safepoints += 1;
        Ok(())
    }
}

// ---- natives -------------------------------------------------------------------------------

/// `error(v)`: throw `v`.
pub fn n_error(_: &mut Toy, th: &mut Thread<Toy>, c: NativeCall) -> Result<NativeRet, Value> {
    Err(th.arg(&c, 0).cloned().unwrap_or_default())
}

/// `sumdiff(a, b)`: `a + b, a - b`.
pub fn n_sumdiff(_: &mut Toy, th: &mut Thread<Toy>, c: NativeCall) -> Result<NativeRet, Value> {
    let (a, b) = (th.args(&c)[0].num(), th.args(&c)[1].num());
    th.push(Value::Num(a + b));
    th.push(Value::Num(a - b));
    Ok(NativeRet::Return(2))
}

/// `count(...)`: the number of arguments.
pub fn n_count(_: &mut Toy, th: &mut Thread<Toy>, c: NativeCall) -> Result<NativeRet, Value> {
    th.push(Value::Num(c.nargs as f64));
    Ok(NativeRet::Return(1))
}

/// `floor(x)`: an integer is its own.
pub fn n_floor(toy: &mut Toy, th: &mut Thread<Toy>, c: NativeCall) -> Result<NativeRet, Value> {
    toy.math_calls += 1;
    let v = match th.arg(&c, 0) {
        Some(Value::Num(x)) => Value::Num(x.floor()),
        Some(Value::Int(i)) => Value::Int(*i),
        v => return Err(err(format!("floor of {v:?}"))),
    };
    th.push(v);
    Ok(NativeRet::Return(1))
}

/// `sqrt(x)`: throws for a negative number.
pub fn n_sqrt(toy: &mut Toy, th: &mut Thread<Toy>, c: NativeCall) -> Result<NativeRet, Value> {
    toy.math_calls += 1;
    let x = th.arg(&c, 0).and_then(as_f64).ok_or_else(|| err("not a number"))?;
    if x < 0.0 {
        return Err(err("domain"));
    }
    th.push(Value::Num(x.sqrt()));
    Ok(NativeRet::Return(1))
}

/// `min(x, y)`: the first of equal and of unordered ones.
pub fn n_min(toy: &mut Toy, th: &mut Thread<Toy>, c: NativeCall) -> Result<NativeRet, Value> {
    toy.math_calls += 1;
    let (Some(x), Some(y)) = (th.arg(&c, 0), th.arg(&c, 1)) else { return Err(err("two arguments")) };
    let (Some(a), Some(b)) = (as_f64(x), as_f64(y)) else { return Err(err("not a number")) };
    let v = if b < a { y.clone() } else { x.clone() };
    th.push(v);
    Ok(NativeRet::Return(1))
}

/// `yield(...)`: suspend the coroutine yielding the arguments.
pub fn n_yield(_: &mut Toy, th: &mut Thread<Toy>, c: NativeCall) -> Result<NativeRet, Value> {
    let args = th.args(&c).to_vec();
    for a in args {
        th.push(a);
    }
    Ok(NativeRet::Yield(c.nargs))
}

/// `apply(f, x)`: `f(x)` through a reentrant call.
pub fn n_apply(toy: &mut Toy, th: &mut Thread<Toy>, c: NativeCall) -> Result<NativeRet, Value> {
    let (f, x) = (th.args(&c)[0].clone(), th.args(&c)[1].clone());
    let v = call1(toy, th, f, &[x])?;
    th.push(v);
    Ok(NativeRet::Return(1))
}

// ---- assembly helpers ----------------------------------------------------------------------

pub fn build(b: Builder<Toy>) -> Rc<Proto<Toy>> {
    match b.finish(()) {
        Ok(p) => Rc::new(p),
        Err(e) => panic!("{e}"),
    }
}

pub fn func(p: Rc<Proto<Toy>>) -> Value {
    Value::Func(Rc::new(Closure {
        proto: p,
        upvals: Box::new([]),
    }))
}

pub fn num(n: f64) -> Value {
    Value::Num(n)
}

/// Run `f(args...)` on a fresh thread, returning all results.
pub fn run_fn(toy: &mut Toy, f: Value, args: &[Value]) -> Result<Vec<Value>, Value> {
    let mut th = Thread::new();
    let r = call(toy, &mut th, f, args)?;
    let v = th.rets(r).to_vec();
    th.pop_rets(r);
    Ok(v)
}

/// `fib(n)`: `if n < 2 then return n end return fib(n - 1) + fib(n - 2)` with `fib` in upvalue
/// cell 0.
pub fn fib_proto() -> Rc<Proto<Toy>> {
    let mut b = Builder::<Toy>::new("fib", 1, false);
    b.upvals(1);
    let one = b.konst(num(1.0));
    let two = b.konst(num(2.0));
    b.load_int(1, 2).unwrap();
    let small = b.cmp_jump(Op::JumpIfLt, 0, 1, false);
    b.abc(Op::GetUpvalCell, 1, 0, 0);
    b.abc(Op::SubK, 2, 0, one as u8);
    b.abc(Op::Call, 1, 2, 2);
    b.abc(Op::GetUpvalCell, 2, 0, 0);
    b.abc(Op::SubK, 3, 0, two as u8);
    b.abc(Op::Call, 2, 2, 2);
    b.abc(Op::Add, 1, 1, 2);
    b.abc(Op::Return, 1, 2, 0);
    b.here(small).unwrap();
    b.abc(Op::Return, 0, 2, 0);
    build(b)
}

/// A closure `fib` capturing itself through a cell.
pub fn fib_closure(toy: &mut Toy) -> Value {
    let cell = toy.new_cell(Value::Nil);
    let f = Value::Func(Rc::new(Closure {
        proto: fib_proto(),
        upvals: Box::new([cell.clone()]),
    }));
    Toy::cell_set(&cell, f.clone());
    f
}

/// `function(n) local s = 0; for i = 1, n do s = s + i end; return s end`
pub fn sum_loop() -> Value {
    let mut b = Builder::<Toy>::new("sum", 1, false);
    b.load_int(1, 0).unwrap();
    b.abc(Op::Move, 2, 0, 0);
    b.load_int(3, 1).unwrap();
    b.load_int(4, 1).unwrap();
    // R2 limit, R3 step, R4 index
    let exit = b.jump(Op::ForNPrep, 2);
    let body = b.pc();
    b.abc(Op::Add, 1, 1, 4);
    b.jump_to(Op::ForNLoop, 2, None, body).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::Return, 1, 2, 0);
    func(build(b))
}

/// `function(n) local f = make(1); local s = 0; for i = 1, n do s = f(s) end; return s end`
/// where `make(k)` returns `function(x) return x + k end` (`k` captured by value).
pub fn closure_loop() -> Value {
    let mut add = Builder::<Toy>::new("add", 1, false);
    add.upvals(1);
    add.abc(Op::GetUpval, 1, 0, 0);
    add.abc(Op::Add, 1, 0, 1);
    add.abc(Op::Return, 1, 2, 0);
    let add = build(add);

    let mut make = Builder::<Toy>::new("make", 1, false);
    let child = make.child(add);
    make.closure(1, child, &[(CAPTURE_REG, 0)]);
    make.abc(Op::Return, 1, 2, 0);
    let make = build(make);

    let mut b = Builder::<Toy>::new("closure_loop", 1, false);
    let mk = b.child(make);
    b.closure(1, mk, &[]);
    b.load_int(2, 1).unwrap();
    b.abc(Op::Call, 1, 2, 2); // R1 = make(1)
    b.load_int(2, 0).unwrap(); // s
    b.abc(Op::Move, 3, 0, 0);
    b.load_int(4, 1).unwrap();
    b.load_int(5, 1).unwrap();
    let exit = b.jump(Op::ForNPrep, 3);
    let body = b.pc();
    b.abc(Op::Move, 6, 1, 0);
    b.abc(Op::Move, 7, 2, 0);
    b.abc(Op::Call, 6, 2, 2);
    b.abc(Op::Move, 2, 6, 0);
    b.jump_to(Op::ForNLoop, 3, None, body).unwrap();
    b.here(exit).unwrap();
    b.abc(Op::Return, 2, 2, 0);
    func(build(b))
}
