//! Callees run in place of their call (`Lang::CALL_FEEDBACK`): when the interpreter saw a call
//! site enter one prototype whose body is a short straight line of reads, arithmetic and
//! stores of numbers and booleans, native code evaluates that body on the caller's registers
//! without a frame. Its stores wait until the body's last guard, so any guard that fails
//! (another callee, a cache miss, a non-number operand) branches to the real call, which starts
//! over.
mod memory;

use std::rc::Rc;

use lumen_codegen::{BinaryOp, Block, ConvOp, FloatCC, IntCC, MemKind, Type, Value as V};

use super::{fcc, Fallback, Src, Tr, PAYLOAD};
use crate::bytecode::jit::analyze::Kind;
use crate::bytecode::jit::{off, EntryReg, ExtJit, PackFns};
use crate::bytecode::op::{CmpOp, Op, CMP_NEGATE};
use crate::bytecode::{ArithOp, Callee, Lang, Proto};
use crate::exec::native::PTR;
use crate::value::{PackLayoutInfo, VmValue};

/// Code words of the longest body run in place.
const MAX_WORDS: usize = 96;
/// Forward conditional jumps of one body.
const MAX_BRANCHES: usize = 3;

/// What a callee register holds while its body is evaluated.
#[derive(Clone, Copy)]
enum Iv {
    /// The value of a caller register (in its slot: the call synced its window).
    Reg(usize),
    Nil,
    Num(V),
    Bool(V),
    /// A borrowed word read from an object.
    Word(V, PackFns),
}

impl Iv {
    /// Whether both are the same value of one evaluation.
    fn same(self, other: Iv) -> bool {
        match (self, other) {
            (Iv::Reg(x), Iv::Reg(y)) => x == y,
            (Iv::Word(x, _), Iv::Word(y, _)) => x == y,
            _ => false,
        }
    }
}

/// A call whose callee runs in place.
struct Body<'a, L: Lang> {
    pc: usize,
    q: &'a Proto<L>,
    /// The call's window in the caller.
    a: usize,
    nargs: usize,
    bail: Block,
    join: Block,
}

/// What is known on one way through a [`Body`].
#[derive(Clone)]
struct Path {
    env: Vec<Option<Iv>>,
    /// The fields it read or wrote, with what they hold.
    reads: Vec<Field>,
    /// The stores to do once no guard is left, in order.
    writes: Vec<Write>,
}

#[derive(Clone, Copy)]
struct Field {
    obj: Iv,
    key: usize,
    value: Iv,
}

#[derive(Clone, Copy)]
struct Write {
    obj: Iv,
    key: usize,
    at: V,
    word: V,
}

impl<L: Lang> Tr<'_, '_, L> {
    /// The prototype to run in place of the call at `pc`, if its body qualifies.
    pub(super) fn inline_target(&self, pc: usize, c: usize) -> Option<Rc<Proto<L>>> {
        if self.aot || !L::CALL_FEEDBACK || c != 2 || L::JIT_FRAME.and_then(|f| f.inline).is_none() {
            return None;
        }
        let q = self.p.jit.callee_at::<L>(pc)?;
        let refused = leaf_refusal(&q);
        if crate::bytecode::jit::log_enabled() {
            eprintln!("[vm-jit] {}@{pc}: callee {} {}", self.p.name, q.name, refused.as_deref().unwrap_or("runs in place"));
        }
        refused.is_none().then_some(q)
    }

    /// Evaluate `q` for the call in `R(a)` with `nargs` arguments and store its result in
    /// `R(a)`, then jump to `join`; every guard branches to `bail`, and so does the block
    /// built so far when the body turns out not to qualify.
    pub(super) fn inline_leaf(&mut self, pc: usize, q: &Proto<L>, a: usize, nargs: usize, bail: Block, join: Block) {
        let body = Body { pc, q, a, nargs, bail, join };
        let path = Path { env: vec![None; q.max_stack as usize], reads: Vec::new(), writes: Vec::new() };
        self.inline_path(&body, path, 0, &mut { MAX_BRANCHES });
    }

    /// One path of the body from `at` to its `Return` (a forward conditional jump evaluates
    /// both of its paths separately, so no values merge).
    fn inline_path(&mut self, body: &Body<'_, L>, path: Path, at: usize, branches: &mut usize) {
        if self.inline_body(body, path, at, branches).is_none() && !self.fb.is_filled() {
            self.fb.jump(body.bail, &[]);
        }
    }

    fn inline_body(&mut self, body: &Body<'_, L>, mut path: Path, mut at: usize, branches: &mut usize) -> Option<()> {
        let &Body { pc, q, a, nargs, bail, join } = body;
        loop {
            let i = q.insn(at)?;
            let (ia, ib, ic) = (i.a(), i.b(), i.c());
            let Some(op) = i.op() else {
                match L::jit_ext(&i) {
                    ExtJit::LeafBranch { idle: Some((x, y)), .. } => {
                        let x = self.entry_value(q, &mut path.env, x as usize, a, nargs, bail)?;
                        if !matches!(x, Iv::Num(_)) {
                            let v = self.entry_value(q, &mut path.env, y as usize, a, nargs, bail)?;
                            let n = self.value_num(v, bail)?;
                            path.env[y as usize] = Some(Iv::Num(n));
                        }
                    }
                    // What it reads may be a field with a store to come.
                    ExtJit::LeafRead { writes, read, .. } if path.writes.is_empty() => {
                        let qp = q as *const Proto<L> as *const u8;
                        let w = (read.get)(&mut self.fb, self.lang, qp, at, bail)?;
                        if let Some((first, count)) = writes {
                            for r in first as usize..first as usize + count as usize {
                                *path.env.get_mut(r)? = Some(Iv::Nil);
                            }
                        }
                        *path.env.get_mut(read.reg as usize)? = Some(Iv::Word(w, read.words));
                    }
                    ExtJit::Equal { dst, x, y, negate, identity, .. } => {
                        let x = self.entry_value(q, &mut path.env, x as usize, a, nargs, bail)?;
                        let y = self.entry_value(q, &mut path.env, y as usize, a, nargs, bail)?;
                        let e = self.value_equal(x, y, identity, bail)?;
                        let v = if negate {
                            let one = self.i32c(1);
                            self.fb.binary(BinaryOp::Bxor, e, one)
                        } else {
                            e
                        };
                        *path.env.get_mut(dst as usize)? = Some(Iv::Bool(v));
                    }
                    _ => return None,
                }
                at += i.len as usize;
                continue;
            };
            match op {
                Op::Nop => {}
                Op::Jump | Op::JumpX => {
                    at = i.target(at).filter(|&t| t > at)?;
                    continue;
                }
                Op::JumpIf | Op::JumpIfNot | Op::JumpIfEq | Op::JumpIfNe | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt
                | Op::JumpIfGe
                    if *branches > 0 =>
                {
                    *branches -= 1;
                    let target = i.target(at).filter(|&t| t > at)?;
                    let (cond, negate) = if matches!(op, Op::JumpIf | Op::JumpIfNot) {
                        match self.entry_value(q, &mut path.env, ia, a, nargs, bail)? {
                            Iv::Bool(v) => (v, op == Op::JumpIfNot),
                            _ => return None,
                        }
                    } else {
                        let x = self.entry_value(q, &mut path.env, ia, a, nargs, bail)?;
                        let x = self.value_num(x, bail)?;
                        let y = self.entry_value(q, &mut path.env, (i.aux & 0xff) as usize, a, nargs, bail)?;
                        let y = self.value_num(y, bail)?;
                        (self.fb.fcmp(fcc(CmpOp::of(op)?), x, y), i.aux & CMP_NEGATE != 0)
                    };
                    let (yes, no) = (self.fb.create_block(), self.fb.create_block());
                    self.fb.brif(cond, yes, &[], no, &[]);
                    let (taken, fall) = if negate { (no, yes) } else { (yes, no) };
                    self.fb.switch_to_block(taken);
                    self.inline_path(body, path.clone(), target, branches);
                    self.fb.switch_to_block(fall);
                }
                Op::Not => match self.entry_value(q, &mut path.env, ib, a, nargs, bail)? {
                    Iv::Bool(v) => {
                        let one = self.i32c(1);
                        let n = self.fb.binary(BinaryOp::Bxor, v, one);
                        *path.env.get_mut(ia)? = Some(Iv::Bool(n));
                    }
                    _ => return None,
                },
                Op::Move => {
                    let v = self.entry_value(q, &mut path.env, ib, a, nargs, bail)?;
                    *path.env.get_mut(ia)? = Some(v);
                }
                Op::LoadNil => {
                    for r in ia..=ia + ib {
                        *path.env.get_mut(r)? = Some(Iv::Nil);
                    }
                }
                Op::LoadBool if ic == 0 => {
                    let v = self.i32c((ib != 0) as i64);
                    *path.env.get_mut(ia)? = Some(Iv::Bool(v));
                }
                Op::LoadK => {
                    let k = L::num(q.consts.get(i.du())?)?;
                    let v = self.fb.f64const(k);
                    *path.env.get_mut(ia)? = Some(Iv::Num(v));
                }
                Op::GetField => {
                    let fs = L::JIT_FIELD.filter(|f| f.words.layout.word_size == 8)?;
                    let obj = self.entry_value(q, &mut path.env, ib, a, nargs, bail)?;
                    let known = path.reads.iter().find(|r| r.key == i.k() && r.obj.same(obj)).map(|r| r.value);
                    let v = match known {
                        Some(v) => v,
                        None => {
                            for w in path.writes.iter().filter(|w| w.key == i.k()) {
                                let (x, y) = (self.value_handle(w.obj)?, self.value_handle(obj)?);
                                let other = self.fb.icmp(IntCC::Ne, x, y);
                                self.guard_or(other, bail);
                            }
                            let addr = self.value_addr(obj, bail)?;
                            let qp = q as *const Proto<L> as *const u8;
                            let v = match fs.num.filter(|n| (n.key)(qp, i.k())) {
                                Some(n) => Iv::Num((n.get)(&mut self.fb, addr, bail)),
                                None => {
                                    let cells = q.ic(i.ic()) as *const std::cell::Cell<L::Ic>;
                                    Iv::Word((fs.get)(&mut self.fb, cells, addr, bail)?, fs.words)
                                }
                            };
                            path.reads.push(Field { obj, key: i.k(), value: v });
                            v
                        }
                    };
                    *path.env.get_mut(ia)? = Some(v);
                }
                Op::GetIndex => {
                    let es = L::JIT_ELEM.filter(|e| e.words.layout.word_size == 8)?;
                    let obj = self.entry_value(q, &mut path.env, ib, a, nargs, bail)?;
                    let idx = self.entry_value(q, &mut path.env, ic, a, nargs, bail)?;
                    let idx = self.value_num(idx, bail)?;
                    let obj = self.value_addr(obj, bail)?;
                    let get = es.get_fn(self.aot);
                    let w = get(&mut self.fb, obj, idx, bail);
                    *path.env.get_mut(ia)? = Some(Iv::Word(w, es.words));
                }
                op @ (Op::Add | Op::Sub | Op::Mul | Op::Div | Op::AddK | Op::SubK | Op::MulK | Op::DivK) => {
                    let x = self.entry_value(q, &mut path.env, ib, a, nargs, bail)?;
                    let x = self.value_num(x, bail)?;
                    let y = if matches!(op, Op::AddK | Op::SubK | Op::MulK | Op::DivK) {
                        let k = L::num(q.consts.get(ic)?)?;
                        self.fb.f64const(k)
                    } else {
                        let y = self.entry_value(q, &mut path.env, ic, a, nargs, bail)?;
                        self.value_num(y, bail)?
                    };
                    let bop = match op {
                        Op::Add | Op::AddK => BinaryOp::Fadd,
                        Op::Sub | Op::SubK => BinaryOp::Fsub,
                        Op::Mul | Op::MulK => BinaryOp::Fmul,
                        _ => BinaryOp::Fdiv,
                    };
                    let v = self.fb.binary(bop, x, y);
                    *path.env.get_mut(ia)? = Some(Iv::Num(v));
                }
                Op::Neg => {
                    let x = self.entry_value(q, &mut path.env, ib, a, nargs, bail)?;
                    let x = self.value_num(x, bail)?;
                    // `-0.0 - x` is the negation of every number, zeros and NaN included.
                    let zero = self.fb.f64const(-0.0);
                    let v = self.fb.binary(BinaryOp::Fsub, zero, x);
                    *path.env.get_mut(ia)? = Some(Iv::Num(v));
                }
                op @ (Op::Lt | Op::Le | Op::Gt | Op::Ge) => {
                    let x = self.entry_value(q, &mut path.env, ib, a, nargs, bail)?;
                    let x = self.value_num(x, bail)?;
                    let y = self.entry_value(q, &mut path.env, ic, a, nargs, bail)?;
                    let y = self.value_num(y, bail)?;
                    let v = self.fb.fcmp(fcc(CmpOp::of(op)?), x, y);
                    *path.env.get_mut(ia)? = Some(Iv::Bool(v));
                }
                Op::SetField => {
                    let fs = L::JIT_FIELD.filter(|f| f.words.layout.word_size == 8)?;
                    let v = match self.entry_value(q, &mut path.env, ia, a, nargs, bail)? {
                        v @ (Iv::Nil | Iv::Bool(_)) => v,
                        v => Iv::Num(self.value_num(v, bail)?),
                    };
                    let word = self.plain_word(fs.words.layout, v)?;
                    let obj = self.entry_value(q, &mut path.env, ib, a, nargs, bail)?;
                    let addr = self.value_addr(obj, bail)?;
                    let cells = q.ic(i.ic()) as *const std::cell::Cell<L::Ic>;
                    let at = (fs.set?.plain_ref)(&mut self.fb, cells, addr, bail)?;
                    path.reads.retain(|r| r.key != i.k());
                    path.reads.push(Field { obj, key: i.k(), value: v });
                    path.writes.push(Write { obj, key: i.k(), at, word });
                }
                Op::Return => {
                    let v = match ib {
                        1 => Iv::Nil,
                        2 => self.entry_value(q, &mut path.env, ia, a, nargs, bail)?,
                        _ => return None,
                    };
                    return self.inline_result(pc, v, a, &path.writes, bail, join);
                }
                _ => return None,
            }
            at += i.len as usize;
        }
    }

    /// The value of callee register `r`, from the body or from the call (`Lang::jit_entry_reg`).
    #[allow(clippy::too_many_arguments)]
    fn entry_value(&mut self, q: &Proto<L>, env: &mut [Option<Iv>], r: usize, a: usize, nargs: usize, bail: Block) -> Option<Iv> {
        if let Some(v) = *env.get(r)? {
            return Some(v);
        }
        let v = match L::jit_entry_reg(q, r, nargs) {
            EntryReg::Arg(k) if k < nargs => Iv::Reg(a + 1 + k),
            EntryReg::Receiver if L::CALL_RECEIVER && a > 0 => Iv::Reg(a - 1),
            EntryReg::ReceiverTagged(tag) if L::CALL_RECEIVER && a > 0 => {
                let t = self.tag(a - 1);
                let ok = self.is_tag(t, tag);
                self.guard_or(ok, bail);
                Iv::Reg(a - 1)
            }
            EntryReg::Nil => Iv::Nil,
            _ => return None,
        };
        env[r] = Some(v);
        Some(v)
    }

    fn value_num(&mut self, v: Iv, bail: Block) -> Option<V> {
        match v {
            Iv::Num(x) => Some(x),
            Iv::Reg(r) => match (self.var(r), self.kind(r)) {
                (Some(var), Kind::Num) => Some(self.fb.use_var(var)),
                _ => {
                    let t = self.tag(r);
                    let ok = self.is_tag(t, self.spec.num_tag);
                    self.guard_or(ok, bail);
                    Some(self.payload_f64(r))
                }
            },
            Iv::Word(w, words) => {
                let ok = self.word_is_num(words.layout, w);
                self.guard_or(ok, bail);
                Some(self.fb.convert(ConvOp::Bitcast, Type::F64, w))
            }
            Iv::Nil | Iv::Bool(_) => None,
        }
    }

    /// Whether `x` equals `y` under an `ExtJit::Equal` (an `I32` truth value): two numbers, or
    /// two words that are the same bits or differ within one tag of `identity`; any other pair
    /// goes to `bail`.
    fn value_equal(&mut self, x: Iv, y: Iv, identity: u64, bail: Block) -> Option<V> {
        let (Iv::Word(wx, words), Iv::Word(wy, _)) = (x, y) else {
            if !matches!(x, Iv::Num(_)) && !matches!(y, Iv::Num(_)) {
                return None;
            }
            let (a, b) = (self.value_num(x, bail)?, self.value_num(y, bail)?);
            return Some(self.fb.fcmp(FloatCC::Eq, a, b));
        };
        let lay = words.layout;
        let done = self.fb.create_block();
        let e = self.fb.append_block_param(done, Type::I32);
        let (nx, ny) = (self.word_is_num(lay, wx), self.word_is_num(lay, wy));
        let any = self.fb.binary(BinaryOp::Bor, nx, ny);
        let nums = self.fb.create_block();
        let others = self.fb.create_block();
        self.fb.brif(any, nums, &[], others, &[]);
        self.fb.switch_to_block(nums);
        let both = self.fb.binary(BinaryOp::Band, nx, ny);
        self.guard_or(both, bail);
        let (a, b) = (self.fb.convert(ConvOp::Bitcast, Type::F64, wx), self.fb.convert(ConvOp::Bitcast, Type::F64, wy));
        let r = self.fb.fcmp(FloatCC::Eq, a, b);
        self.fb.jump(done, &[r]);
        self.fb.switch_to_block(others);
        let same = self.fb.icmp(IntCC::Eq, wx, wy);
        let differ = self.fb.create_block();
        let one = self.i32c(1);
        self.fb.brif(same, done, &[one], differ, &[]);
        self.fb.switch_to_block(differ);
        let npm = self.i64c(!lay.payload_mask as i64);
        let (hx, hy) = (self.fb.binary(BinaryOp::Band, wx, npm), self.fb.binary(BinaryOp::Band, wy, npm));
        let one_tag = self.fb.icmp(IntCC::Eq, hx, hy);
        self.guard_or(one_tag, bail);
        let zero = self.i32c(0);
        for (t, &bw) in lay.by_tag.iter().enumerate().take(64) {
            let unique = lay.by_tag.iter().filter(|&&w| w == bw).count() == 1;
            if identity >> t & 1 == 0 || t as u8 == lay.num_tag || !unique || bw == lay.hole {
                continue;
            }
            let c = self.i64c(bw as i64);
            let is = self.fb.icmp(IntCC::Eq, hx, c);
            let next = self.fb.create_block();
            self.fb.brif(is, done, &[zero], next, &[]);
            self.fb.switch_to_block(next);
        }
        self.fb.jump(bail, &[]);
        self.fb.switch_to_block(done);
        Some(e)
    }

    /// The address of a value holding `v` (for the language's access emitters): a register's
    /// slot, or the frame's scratch value given the handle a word names (not retained).
    fn value_addr(&mut self, v: Iv, bail: Block) -> Option<V> {
        match v {
            Iv::Reg(r) => Some(self.slot_addr(r)),
            Iv::Word(w, words) => {
                let lay = words.layout;
                let handles = self.inline_handles_of(lay);
                if handles == 0 {
                    return None;
                }
                let npm = self.i64c(!lay.payload_mask as i64);
                let hi = self.fb.binary(BinaryOp::Band, w, npm);
                let pm = self.i64c(lay.payload_mask as i64);
                let pay = self.fb.binary(BinaryOp::Band, w, pm);
                let have = self.fb.create_block();
                for (t, &bw) in lay.by_tag.iter().enumerate().take(64) {
                    if handles >> t & 1 == 0 {
                        continue;
                    }
                    let c = self.i64c(bw as i64);
                    let eq = self.fb.icmp(IntCC::Eq, hi, c);
                    let hit = self.fb.create_block();
                    let next = self.fb.create_block();
                    self.fb.brif(eq, hit, &[], next, &[]);
                    self.fb.switch_to_block(hit);
                    let tag = self.i32c(t as i64);
                    self.fb.store(MemKind::I32U8, self.frame, tag, off::SCRATCH);
                    self.fb.store(MemKind::I64, self.frame, pay, off::SCRATCH + PAYLOAD);
                    self.fb.jump(have, &[]);
                    self.fb.switch_to_block(next);
                }
                self.fb.jump(bail, &[]);
                self.fb.switch_to_block(have);
                Some(self.scratch_addr())
            }
            _ => None,
        }
    }

    /// The handle `v` holds, when it is one (any bits otherwise).
    fn value_handle(&mut self, v: Iv) -> Option<V> {
        match v {
            Iv::Reg(r) => {
                let s = self.slots();
                Some(self.fb.load(MemKind::I64, s, Self::roff(r) + PAYLOAD))
            }
            Iv::Word(w, words) => {
                let m = self.i64c(words.layout.payload_mask as i64);
                Some(self.fb.binary(BinaryOp::Band, w, m))
            }
            _ => None,
        }
    }

    /// The word of a number, a boolean or nil.
    fn plain_word(&mut self, lay: PackLayoutInfo, v: Iv) -> Option<V> {
        match v {
            Iv::Num(n) => Some(self.num_word_of(lay, n)),
            Iv::Nil => Some(self.i64c(*lay.by_tag.get(self.spec.nil_tag as usize)? as i64)),
            Iv::Bool(b) => {
                let tag = self.i64c(*lay.by_tag.get(<L::Value as VmValue>::BOOL_TAG as usize)? as i64);
                let b = self.fb.convert(ConvOp::Uext, Type::I64, b);
                Some(self.fb.binary(BinaryOp::Bor, tag, b))
            }
            Iv::Reg(_) | Iv::Word(..) => None,
        }
    }

    /// Store the body's `writes` and its result `v`, past its last guard.
    fn inline_result(&mut self, pc: usize, v: Iv, a: usize, writes: &[Write], bail: Block, join: Block) -> Option<()> {
        if let Iv::Word(w, words) = v {
            let hole = self.i64c(words.layout.hole as i64);
            let ok = self.fb.icmp(IntCC::Ne, w, hole);
            self.guard_or(ok, bail);
        }
        if !writes.is_empty() {
            let put = L::JIT_FIELD?.set?.plain_put;
            for w in writes {
                put(&mut self.fb, w.at, w.word);
            }
        }
        match v {
            Iv::Nil => {
                self.drop_reg(a);
                self.store_tag(a, self.spec.nil_tag);
            }
            Iv::Num(x) => {
                self.drop_reg(a);
                self.raw_num(a, x);
            }
            Iv::Bool(b) => {
                self.drop_reg(a);
                let s = self.slots();
                self.fb.store(MemKind::I32U8, s, b, Self::roff(a) + Self::BOOL);
                self.store_tag(a, <L::Value as VmValue>::BOOL_TAG);
            }
            Iv::Reg(r) => self.move_boxed(a, Src::Reg(r), pc, Fallback::Move(a, r)),
            Iv::Word(w, words) => {
                let numb = self.fb.create_block();
                let other = self.fb.create_block();
                let isn = self.word_is_num(words.layout, w);
                self.fb.brif(isn, numb, &[], other, &[]);
                self.fb.switch_to_block(numb);
                self.drop_reg(a);
                let s = self.slots();
                self.fb.store(MemKind::I64, s, w, Self::roff(a) + PAYLOAD);
                self.store_tag(a, self.spec.num_tag);
                self.fb.jump(join, &[]);
                self.fb.switch_to_block(other);
                self.store_word(words, a, w, join);
                return Some(());
            }
        }
        self.fb.jump(join, &[]);
        Some(())
    }
}

/// Why `q` is not a body [`Tr::inline_leaf`] may evaluate (short, straight-line, ending in a
/// `Return`, made of the ops it knows); `None` when it is.
fn leaf_refusal<L: Lang>(q: &Proto<L>) -> Option<String> {
    if q.vararg || q.bind || q.code.len() > MAX_WORDS {
        return Some(format!("is not a short fixed-arity body ({} words)", q.code.len()));
    }
    let (mut at, mut returns) = (0, false);
    while let Some(i) = q.insn(at) {
        match i.op() {
            Some(Op::Return) => returns = true,
            Some(
                Op::Nop | Op::Move | Op::LoadNil | Op::LoadBool | Op::LoadK | Op::GetField | Op::GetIndex | Op::SetField
                | Op::Add | Op::Sub | Op::Mul | Op::Div | Op::AddK | Op::SubK | Op::MulK | Op::DivK | Op::Lt | Op::Le
                | Op::Gt | Op::Ge | Op::Not | Op::Neg | Op::Jump | Op::JumpX | Op::JumpIf | Op::JumpIfNot | Op::JumpIfEq | Op::JumpIfNe
                | Op::JumpIfLt | Op::JumpIfLe | Op::JumpIfGt | Op::JumpIfGe,
            ) => {}
            Some(op) => return Some(format!("has {op:?} at {at}")),
            None if matches!(L::jit_ext(&i), ExtJit::LeafRead { .. } | ExtJit::Equal { .. } | ExtJit::LeafBranch { idle: Some(_), .. }) => {}
            None => return Some(format!("has extension op {} at {at}", i.opcode())),
        }
        at += i.len as usize;
    }
    (!returns).then(|| "does not return".into())
}
// Constant script callees can be evaluated without frame hooks or call-site
// feedback. Flatten only small, pure expressions and exact-arity forwarders.
// Keep the original call intact until every guard has passed.
const MAX_INLINE_WORDS: usize = 32;
const MAX_INLINE_CALLS: usize = 3;
const MAX_INLINE_SITES: usize = 8;

struct Target<L: Lang> {
    proto: std::rc::Weak<Proto<L>>,
    generation: u32,
    /// None for the actual caller slot, otherwise (parent, constant).
    source: Option<(usize, usize)>,
}

pub(super) struct Check<L: Lang> {
    slot: usize,
    extent: usize,
    targets: Vec<Target<L>>,
    /// A pure identity or projection returns an argument by moving it.
    projection: Option<usize>,
}

#[derive(Clone, Copy)]
enum Input {
    Arg(usize),
    Constant(usize),
    Value(usize),
}

#[derive(Clone, Copy)]
enum Calc {
    F64(f64),
    F32(f32),
    I32(i32),
    Bin(Type, BinaryOp, Input, Input),
}

struct Expression<L: Lang> {
    check: Check<L>,
    ops: Vec<Calc>,
    words: usize,
}

impl<L: Lang> Expression<L> {
    fn push(&mut self, op: Calc) -> Input {
        self.ops.push(op);
        Input::Value(self.ops.len() - 1)
    }

    fn number(&mut self, k: &L::Value) -> Option<Input> {
        if let Some(n) = L::num(k) {
            Some(self.push(Calc::F64(n)))
        } else if let Some(n) = L::int32(k).filter(|_| L::JIT_I32.is_some()) {
            Some(self.push(Calc::I32(n)))
        } else {
            Some(self.push(Calc::F32(L::float32(k).filter(|_| L::JIT_F32.is_some())?)))
        }
    }

    fn expand(&mut self, q: &Rc<Proto<L>>, args: &[Input], source: Option<(usize, usize)>, base: usize) -> Option<Input> {
        if self.check.targets.len() >= MAX_INLINE_CALLS || self.words + q.code.len() > MAX_INLINE_WORDS
            || q.vararg || q.bind || q.debug.locked() || q.nparams as usize != args.len()
            || q.max_stack > 64 || q.nupvals != 0
            || self.check.targets.iter().any(|t| std::ptr::eq(t.proto.as_ptr(), Rc::as_ptr(q)))
        {
            return None;
        }
        let parent = self.check.targets.len();
        self.check.targets.push(Target {
            proto: Rc::downgrade(q),
            generation: q.tier.generation.get(),
            source,
        });
        self.check.extent = self.check.extent.max(base + q.max_stack as usize);
        self.words += q.code.len();
        let mut env = vec![None; q.max_stack as usize];
        for (r, &v) in args.iter().enumerate() {
            env[r] = Some(v);
        }
        for (_, i) in q.insns() {
            let (a, b, c) = (i.a(), i.b(), i.c());
            let op = i.op()?;
            let result = match op {
                Op::Nop => continue,
                Op::Move => env[b]?,
                Op::LoadInt => self.number(&L::from_int(i.d() as i64))?,
                Op::LoadK | Op::LoadKX => {
                    let k = if op == Op::LoadK { i.du() } else { i.aux as usize };
                    self.number(q.consts.get(k)?).unwrap_or(Input::Constant(k))
                }
                Op::Call if b > 0 && c == 2 => {
                    let Input::Constant(k) = env[a]? else { return None };
                    let Callee::Closure(cl) = L::callee(q.consts.get(k)?) else { return None };
                    let actual: Vec<_> = env.get(a + 1..a + b)?.iter().copied().collect::<Option<_>>()?;
                    if actual.iter().any(|v| matches!(v, Input::Constant(_))) {
                        return None;
                    }
                    // A completed call clears its argument and temporary window.
                    env[a..].fill(None);
                    self.expand(&cl.proto, &actual, Some((parent, k)), base + a + 1)?
                }
                Op::Return if b == 2 => return env[a].filter(|v| !matches!(v, Input::Constant(_))),
                _ => {
                    let ty = match op {
                        Op::AddI32 | Op::SubI32 | Op::MulI32 if L::TYPED_ARITH && L::JIT_I32.is_some() => Type::I32,
                        Op::AddF32 | Op::SubF32 | Op::MulF32 | Op::DivF32 if L::TYPED_ARITH && L::JIT_F32.is_some() => Type::F32,
                        Op::Add | Op::Sub | Op::Mul | Op::Div | Op::AddK | Op::SubK | Op::MulK | Op::DivK
                        | Op::AddF64 | Op::SubF64 | Op::MulF64 | Op::DivF64 => Type::F64,
                        _ => return None,
                    };
                    if ty == Type::F64 && !L::JIT?.ieee.contains(&ArithOp::of(op)?) {
                        return None;
                    }
                    let op = match (ty, op.untyped()) {
                        (Type::I32, Op::Add) => BinaryOp::Iadd,
                        (Type::I32, Op::Sub) => BinaryOp::Isub,
                        (Type::I32, Op::Mul) => BinaryOp::Imul,
                        (_, Op::Add | Op::AddK) => BinaryOp::Fadd,
                        (_, Op::Sub | Op::SubK) => BinaryOp::Fsub,
                        (_, Op::Mul | Op::MulK) => BinaryOp::Fmul,
                        _ => BinaryOp::Fdiv,
                    };
                    let y = if matches!(i.op()?, Op::AddK | Op::SubK | Op::MulK | Op::DivK) {
                        self.number(q.consts.get(c)?)?
                    } else {
                        env[c]?
                    };
                    self.push(Calc::Bin(ty, op, env[b]?, y))
                }
            };
            env[a] = Some(result);
        }
        None
    }
}

// Check every target against the live call chain. A generation change includes
// debugger patching. Keep weak references so the addresses cannot be reused.
// SAFETY: native code passes a live JIT frame and a Check owned by its payload.
unsafe extern "C-unwind" fn commit<L: Lang>(frame: *mut crate::bytecode::jit::Frame<L>, check: *const Check<L>) -> u32 {
    let check = &*check;
    let th = &mut *(*(*frame).interp).th;
    let count = check.targets.len();
    if th.attention != 0 || th.frames.len() + count >= th.limit as usize
        || (L::SAFEPOINTS && th.entry_budget <= count as i32)
    {
        return 0;
    }
    let func = th.frames.last().unwrap_unchecked().base as usize + check.slot;
    for target in &check.targets {
        let parent;
        let v = match target.source {
            None => &th.stack[func],
            Some((index, k)) => {
                let Some(p) = check.targets[index].proto.upgrade() else { return 0 };
                parent = p;
                &parent.consts[k]
            }
        };
        let Callee::Closure(c) = L::callee(v) else { return 0 };
        if !std::ptr::eq(Rc::as_ptr(&c.proto), target.proto.as_ptr())
            || c.proto.tier.generation.get() != target.generation || c.proto.debug.locked()
        {
            return 0;
        }
    }
    if L::SAFEPOINTS {
        th.entry_budget -= count as i32;
    }
    // A real fixed-result return clears all the slots touched by the calls
    // and leaves top immediately past its result. No frame was pushed.
    let result = check.projection.map(|r| std::mem::take(&mut th.stack[func + 1 + r]));
    let hi = (func + 1 + check.extent).max(th.top).min(th.stack.len());
    th.clear(func, hi);
    th.top = func + 1;
    if let Some(v) = result {
        th.stack[func] = v;
    }
    1
}

impl<L: Lang> Tr<'_, '_, L> {
    /// Resolve a candidate from the argument setup. This is only a prediction:
    /// control flow can reach the call with a different value in the same slot.
    fn constant_callee(&self, pc: usize, a: usize) -> Option<Callee<'_, L>> {
        let mut at = pc;
        let k = loop {
            at = at.checked_sub(1)?;
            if pc - at > 16 {
                return None;
            }
            if !self.p.is_start(at) {
                continue;
            }
            let i = self.p.insn(at)?;
            match i.op()? {
                Op::LoadK if i.a() == a => break i.du(),
                Op::LoadKX if i.a() == a => break i.aux as usize,
                Op::Move | Op::LoadInt | Op::LoadK | Op::LoadKX if i.a() != a => {}
                _ => return None,
            }
        };
        Some(L::callee(self.p.consts.get(k)?))
    }

    /// Avoid generating an entire direct-entry sequence in each Wasm module
    /// for known script targets without native entries and known host calls.
    /// The helper still resolves the live callee, including later upgrades.
    pub(super) fn compact_call(&self, pc: usize, a: usize) -> bool {
        if !cfg!(target_family = "wasm") || self.aot || L::JIT_FRAME.is_some() {
            return false;
        }
        match self.constant_callee(pc, a) {
            Some(Callee::Closure(c)) => c.proto.jit.dentry.get() == 0,
            Some(Callee::Native | Callee::Other) => true,
            None => false,
        }
    }

    fn expression(&self, pc: usize, a: usize, n: usize) -> Option<(Expression<L>, Input)> {
        if self.aot || self.outer.is_some() || L::FRAME_HOOKS || L::CALL_RECEIVER
            || L::JIT_FRAME_VISIBLE || self.inline_checks.len() >= MAX_INLINE_SITES || n > 8
        {
            return None;
        }
        let Callee::Closure(c) = self.constant_callee(pc, a)? else { return None };
        let mut expr = Expression {
            check: Check { slot: a, extent: 0, targets: Vec::new(), projection: None },
            ops: Vec::new(),
            words: 0,
        };
        let args = (0..n).map(Input::Arg).collect::<Vec<_>>();
        let output = expr.expand(&c.proto, &args, None, 0)?;
        if let Input::Arg(i) = output {
            expr.check.projection = Some(i);
        }
        Some((expr, output))
    }

    fn scalar_input(&mut self, a: usize, input: Input, ty: Type, values: &[(Type, V)], slow: Block) -> Option<V> {
        match input {
            Input::Value(index) => Some(values[index].1).filter(|_| values[index].0 == ty),
            Input::Constant(_) => None,
            Input::Arg(i) => {
                let r = a + 1 + i;
                let (tag, kind) = match ty {
                    Type::I32 => (L::JIT_I32?, MemKind::I32),
                    Type::F32 => (L::JIT_F32?, MemKind::F32),
                    _ => (self.spec.num_tag, MemKind::F64),
                };
                let actual = self.tag(r);
                let ok = self.is_tag(actual, tag);
                self.guard_or(ok, slow);
                let slots = self.slots();
                Some(self.fb.load(kind, slots, Self::roff(r) + PAYLOAD))
            }
        }
    }

    fn emit_expression(&mut self, expr: Expression<L>, output: Input, slow: Block, join: Block) -> Option<()> {
        let a = expr.check.slot;
        let mut values = Vec::new();
        for op in expr.ops {
            let item = match op {
                Calc::F64(v) => (Type::F64, self.fb.f64const(v)),
                Calc::F32(v) => (Type::F32, self.fb.f32const(v)),
                Calc::I32(v) => (Type::I32, self.i32c(v as i64)),
                Calc::Bin(ty, op, x, y) => {
                    let x = self.scalar_input(a, x, ty, &values, slow)?;
                    let y = self.scalar_input(a, y, ty, &values, slow)?;
                    (ty, self.fb.binary(op, x, y))
                }
            };
            values.push(item);
        }
        let check = Box::new(expr.check);
        let ptr = self.ptrc(&*check as *const Check<L> as i64);
        self.inline_checks.push(check);
        let helper = self.helper(commit::<L> as *const () as usize, &[PTR, PTR], Some(Type::I32));
        let ok = self.fb.call_fn(helper, &[self.frame, ptr])[0];
        self.guard_or(ok, slow);
        if let Input::Value(index) = output {
            let (ty, v) = values[index];
            let (tag, kind) = match ty {
                Type::I32 => (L::JIT_I32.expect("guarded i32"), MemKind::I32),
                Type::F32 => (L::JIT_F32.expect("guarded f32"), MemKind::F32),
                _ => (self.spec.num_tag, MemKind::F64),
            };
            let slots = self.slots();
            self.fb.store(kind, slots, v, Self::roff(a) + PAYLOAD);
            self.store_tag(a, tag);
        }
        self.fb.jump(join, &[]);
        Some(())
    }

    /// The caller already synced its call window. Every guard precedes
    /// mutation and can run the exact original call, including on coroutines.
    pub(super) fn inline_constant_call(&mut self, pc: usize, a: usize, n: usize) -> bool {
        let Some((expr, output)) = self.expression(pc, a, n) else { return false };
        if crate::bytecode::jit::log_enabled() {
            crate::bytecode::jit::log(format_args!("{}@{pc}: inline {} callees, {} words",
                self.p.name, expr.check.targets.len(), expr.words));
        }
        let slow = self.fb.create_block();
        let join = self.fb.create_block();
        if self.emit_expression(expr, output, slow, join).is_none() {
            self.fb.jump(slow, &[]);
        }
        self.fb.switch_to_block(slow);
        self.fb.mark_cold();
        let st = self.call_pc(super::helpers::h_call::<L> as super::helpers::H1<L> as usize, pc, None);
        self.status(st, pc);
        self.fb.jump(join, &[]);
        self.fb.switch_to_block(join);
        true
    }
}

// Fixed-arity wrappers that return a script call unchanged. The final body
// may branch, throw or call other functions. It still runs as a normal call.
impl<L: Lang> Tr<'_, '_, L> {
    fn forward_target(&self, pc: usize, a: usize, n: usize) -> Option<Rc<Proto<L>>> {
        if self.aot || self.outer.is_some() || L::FRAME_HOOKS || L::CALL_RECEIVER
            || L::JIT_FRAME_VISIBLE || L::UNWIND_HOOK || L::FRAME_CATCH
            || n > 8 || self.inlined.len() >= MAX_INLINE_SITES
        {
            return None;
        }
        let Callee::Closure(c) = self.constant_callee(pc, a)? else { return None };
        let q = &c.proto;
        if q.debug.locked() || q.vararg || q.bind || q.nupvals != 0 || q.nparams as usize != n
            || q.code.len() > n + 4
        {
            return None;
        }
        let mut code = q.insns().map(|(_, i)| i);
        let load = code.next()?;
        let r = load.a();
        if load.op() != Some(Op::LoadK) || r < n {
            return None;
        }
        for arg in 0..n {
            let m = code.next()?;
            if m.op() != Some(Op::Move) || m.a() != r + 1 + arg || m.b() != arg {
                return None;
            }
        }
        let call = code.next()?;
        if call.op() != Some(Op::Call) || call.a() != r || call.b() != n + 1 || call.c() != 2 {
            return None;
        }
        let mut ret = code.next()?;
        let mut result = r;
        if ret.op() == Some(Op::Move) && ret.b() == r {
            result = ret.a();
            ret = code.next()?;
        }
        if ret.op() != Some(Op::Return) || ret.a() != result || ret.b() != 2 || code.next().is_some() {
            return None;
        }
        let Callee::Closure(inner) = L::callee(q.consts.get(load.du())?) else { return None };
        if Rc::ptr_eq(&inner.proto, q) || inner.proto.vararg || inner.proto.bind || inner.proto.nparams as usize != n {
            return None;
        }
        Some(q.clone())
    }

    pub(super) fn forward_call(&mut self, pc: usize, a: usize, n: usize) -> bool {
        let Some(q) = self.forward_target(pc, a, n) else { return false };
        if crate::bytecode::jit::log_enabled() {
            crate::bytecode::jit::log(format_args!("{}@{pc}: forward through {}", self.p.name, q.name));
        }
        self.inlined.push(Rc::downgrade(&q));
        let target = self.ptrc(Rc::as_ptr(&q) as i64);
        let generation = self.i32c(q.tier.generation.get() as i64);
        let pos = self.i32c(pc as i64);
        let helper = self.helper(forward::<L> as *const () as usize, &[PTR, Type::I32, PTR, Type::I32], Some(Type::I32));
        let status = self.fb.call_fn(helper, &[self.frame, pos, target, generation])[0];
        self.reload();
        self.status(status, pc);
        true
    }
}

// SAFETY: the live frame's original call at pc has the fixed shape checked
// above. The weak target only identifies the wrapper, it is never dereferenced.
unsafe extern "C-unwind" fn forward<L: Lang>(
    frame: *mut crate::bytecode::jit::Frame<L>, pc: u32, target: *const Proto<L>, generation: u32,
) -> u32 {
    let th = &mut *(*(*frame).interp).th;
    let call = (*(*frame).chunk).insn(pc as usize).unwrap_unchecked();
    let func = th.frames.last().unwrap_unchecked().base as usize + call.a();
    let next = match L::callee(&th.stack[func]) {
        Callee::Closure(c) if std::ptr::eq(Rc::as_ptr(&c.proto), target)
            && c.proto.tier.generation.get() == generation && !c.proto.debug.locked()
            && th.frames.len() + 2 < th.limit as usize && th.attention == 0 && !th.yieldable
            && (!L::SAFEPOINTS || th.entry_budget > 2) => {
            let q = &c.proto;
            let load = q.insn(0).unwrap_unchecked();
            let inner = &q.consts[load.du()];
            match L::callee(inner) {
                Callee::Closure(i) if !i.proto.vararg && !i.proto.bind && i.proto.nparams == q.nparams
                    && !i.proto.debug.locked() => Some((inner.clone(), q.max_stack as usize)),
                _ => None,
            }
        }
        _ => None,
    };
    let Some((next, extent)) = next else { return super::helpers::h_call(frame, pc) };
    if L::SAFEPOINTS {
        th.entry_budget -= 1;
    }
    let old = std::mem::replace(&mut th.stack[func], next);
    // Keep the skipped wrapper charged against the logical depth cap for
    // recursive calls made by the real callee.
    let max = th.max_depth;
    th.max_depth -= 1;
    th.limit -= 1;
    let status = super::helpers::h_call(frame, pc);
    let th = &mut *(*(*frame).interp).th;
    if th.max_depth == max - 1 {
        th.max_depth = max;
        if th.limit != 0 {
            th.limit = th.limit.saturating_add(1);
        }
    }
    if status == crate::bytecode::jit::STATUS_DEOPT {
        th.stack[func] = old;
        if L::SAFEPOINTS {
            th.entry_budget += 1;
        }
    } else {
        th.clear(func + 1, (func + 1 + extent).min(th.stack.len()));
        // Preserve the omitted call site's contribution to the traceback.
        // Its call follows one constant load and one move per parameter.
        if status == crate::exec::STATUS_THROW {
            if let Callee::Closure(c) = L::callee(&old) {
                let lang = &mut *(*(*frame).interp).lang;
                lang.throw_at(&mut (*frame).exception, crate::bytecode::Site {
                    proto: &c.proto,
                    closure: c,
                    pc: 1 + c.proto.nparams as usize,
                    raised: (*frame).tail.raised != 0,
                });
                (*frame).tail.raised = 0;
            }
        }
    }
    status
}
