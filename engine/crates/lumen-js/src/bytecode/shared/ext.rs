//! The JS extension ops of the shared loop (see `translate::ext`).

use lumen_vm::bytecode::{ExtCtx, ExtFlow};

use super::lang::{JsLang, JsThread};
use super::translate::{ext, BIT_KINDS};
use crate::bytecode::{ctor_plan, run_vm, Op, VmStep};
use crate::interpreter::frames::SITE_PC;
use crate::interpreter::Abrupt;
use crate::value::Value;

pub(super) fn run(l: &mut JsLang, th: &mut JsThread, cx: ExtCtx<'_, JsLang>) -> Result<ExtFlow<Value>, Value> {
    let data = &cx.proto.data;
    let chunk = data.chunk();
    let (a, b, c) = (cx.insn.a(), cx.insn.b(), cx.insn.c());
    let base = cx.base;
    match cx.insn.opcode() {
        ext::NEW_PREP => new_prep(l, th, &cx),
        ext::APPLY_PREP => apply_prep(l, th, &cx),
        ext::APPEND_PROP => {
            let Op::AppendProp(n, _) = chunk.ops[cx.insn.aux as usize] else { unreachable!("not an AppendProp") };
            let regs = th.slots_mut(base + a, 3);
            if append_in_place(&mut l.0, &chunk.names[n as usize], regs) {
                Ok(ExtFlow::Jump(cx.insn.aux2 as usize))
            } else {
                Ok(ExtFlow::Next)
            }
        }
        ext::LOAD_LOCAL => {
            let v = th.slot(base + b).clone();
            if matches!(v, Value::Empty) {
                let msg = format!("Cannot access '{}' before initialization", chunk.slot_names[b]);
                let e = l.0.throw("ReferenceError", msg);
                return Err(l.abrupt(e));
            }
            th.set_slot(base + a, v);
            Ok(ExtFlow::Next)
        }
        ext::LOOSE_EQ | ext::LOOSE_NE => {
            let (x, y) = (th.slot(base + b), th.slot(base + c));
            let eq = match (x, y) {
                (Value::Num(p), Value::Num(q)) => p == q,
                _ => {
                    let (x, y) = (x.clone(), y.clone());
                    match l.0.loose_equals(&x, &y) {
                        Ok(t) => t,
                        Err(e) => return Err(l.abrupt(e)),
                    }
                }
            };
            th.set_slot(base + a, Value::Bool(eq != (cx.insn.opcode() == ext::LOOSE_NE)));
            Ok(ExtFlow::Next)
        }
        op if (ext::BIT..ext::BIT_END).contains(&op) => {
            let kind = BIT_KINDS[(op - ext::BIT) as usize];
            let v = match (th.slot(base + b), th.slot(base + c)) {
                (Value::Num(p), Value::Num(q)) => Value::Num(kind.num(*p, *q)),
                (x, y) => {
                    let (x, y) = (x.clone(), y.clone());
                    match l.0.binary(kind.name(), x, y) {
                        Ok(v) => v,
                        Err(e) => return Err(l.abrupt(e)),
                    }
                }
            };
            th.set_slot(base + a, v);
            Ok(ExtFlow::Next)
        }
        ext::LOAD_NAME | ext::LOAD_NAME_CALL | ext::STORE_NAME => names(l, th, &cx),
        ext::DEBUGGER => {
            lumen_vm::bytecode::debug::stop(l, th, cx.pc);
            Ok(ExtFlow::Next)
        }
        _ => generic(l, th, &cx),
    }
}

/// `ext::NEW_PREP`: set up a direct construct, or construct here and skip the call.
fn new_prep(l: &mut JsLang, th: &mut JsThread, cx: &ExtCtx<'_, JsLang>) -> Result<ExtFlow<Value>, Value> {
    let (a, argc) = (cx.base + cx.insn.a(), cx.insn.b());
    l.0.cur_site = SITE_PC | cx.insn.aux;
    let callee = th.slot(a).clone();
    let r = ctor_plan::construct_with_plan(&mut l.0, &callee, &callee, &th.slots_mut(a + 1, argc)[..]);
    let r = match r {
        Some(r) => r,
        None => match super::direct_instance(&mut l.0, &callee) {
            Ok(Some(inst)) => {
                let regs = th.slots_mut(a, argc + 2);
                for k in (0..=argc).rev() {
                    regs[k + 1] = std::mem::take(&mut regs[k]);
                }
                regs[0] = Value::Obj(inst);
                l.0.vm_shared.construct_next = true;
                return Ok(ExtFlow::Next);
            }
            Ok(None) => l.0.construct(callee, &th.slots_mut(a + 1, argc)[..]),
            Err(e) => Err(e),
        },
    };
    match r {
        Ok(v) => {
            let regs = th.slots_mut(a, argc + 1);
            for r in &mut regs[1..] {
                *r = Value::Undefined;
            }
            regs[0] = v;
            Ok(ExtFlow::Jump(cx.insn.aux2 as usize))
        }
        Err(e) => Err(l.abrupt(e)),
    }
}

/// `ext::APPLY_PREP`: lay out a plain `f.apply(t, <virtual arguments>)` for the call that
/// follows, or run the op here and skip the calls.
fn apply_prep(l: &mut JsLang, th: &mut JsThread, cx: &ExtCtx<'_, JsLang>) -> Result<ExtFlow<Value>, Value> {
    let chunk = cx.proto.data.chunk();
    let jpc = cx.insn.aux as usize;
    let Op::ApplyArgs(s, tag) = chunk.ops[jpc] else { unreachable!("not an ApplyArgs") };
    let (at, base) = (cx.insn.a(), cx.insn.c());
    let w = chunk.n_params - base;
    let regs = th.slots_mut(cx.base, cx.proto.max_stack as usize);
    if apply_forward(regs, at, s as usize, base, w) {
        return Ok(ExtFlow::Next);
    }
    l.0.cur_site = SITE_PC | jpc as u32;
    let fat = [std::mem::take(&mut regs[at]), std::mem::take(&mut regs[at + 1]), std::mem::take(&mut regs[at + 2])];
    match crate::bytecode::virt_apply(&mut l.0, &regs[..chunk.n_slots], s, tag, &fat) {
        Ok(v) => {
            regs[at] = v;
            Ok(ExtFlow::Jump(cx.insn.aux2 as usize))
        }
        Err(e) => {
            let e = crate::bytecode::call_error(&mut l.0, chunk, jpc, &fat[1], e);
            Err(l.abrupt(e))
        }
    }
}

/// The plain case of [`apply_prep`]: `[f, apply, t]` at `regs[at..]` with the virtual
/// arguments object's count in `regs[s]` becomes `[t, f, args.., count]` (`w` argument
/// registers, the arguments from `regs[base..]`). Whether it was that case.
fn apply_forward(regs: &mut [Value], at: usize, s: usize, base: usize, w: usize) -> bool {
    let Value::Num(n) = regs[s] else { return false };
    let n = n as usize;
    if n > w || !crate::bytecode::is_apply_intrinsic(&regs[at + 1]) || !regs[at].is_callable() {
        return false;
    }
    regs.swap(at, at + 2);
    regs.swap(at + 1, at + 2);
    for k in 0..w {
        regs[at + 2 + k] = if k < n { regs[base + k].clone() } else { Value::Undefined };
    }
    regs[at + 2 + w] = Value::Num(n as f64);
    true
}

/// `ExtJit::LeafBranch` of `ext::APPLY_PREP`: the plain case of [`apply_prep`], which runs
/// nothing; anything else declines.
pub(super) unsafe extern "C-unwind" fn apply_leaf(_lang: *mut u8, proto: *const u8, pc: u32, regs: *mut u8) -> u32 {
    let p = &*(proto as *const lumen_vm::bytecode::Proto<JsLang>);
    let w = p.code[pc as usize];
    let (at, base) = (lumen_vm::bytecode::insn::a_of(w), lumen_vm::bytecode::insn::c_of(w));
    let chunk = p.data.chunk();
    let Op::ApplyArgs(s, _) = chunk.ops[p.code[pc as usize + 1] as usize] else { return 1 };
    let regs = std::slice::from_raw_parts_mut(regs as *mut Value, p.max_stack as usize);
    u32::from(!apply_forward(regs, at, s as usize, base, chunk.n_params - base))
}

/// `ext::APPEND_PROP` on `[obj, old, rhs]`: append the string `rhs` to the property `name` of
/// `obj` in place when `old` is the string it holds. Whether it did, the registers then spent;
/// when not, they are as they were.
fn append_in_place(i: &mut crate::interpreter::Interp, name: &str, regs: &mut [Value]) -> bool {
    let [obj, old, rhs] = regs else { return false };
    let (Value::Obj(o), Value::Str(x)) = (&*obj, &*rhs) else { return false };
    if !matches!(old, Value::Str(_)) {
        return false;
    }
    match i.append_prop_fast(o, name, std::mem::take(old), x) {
        Ok(()) => {
            *obj = Value::Undefined;
            *rhs = Value::Undefined;
            true
        }
        Err(back) => {
            *old = back;
            false
        }
    }
}

/// `ExtJit::LeafBranch` of `ext::APPEND_PROP`: [`append_in_place`], which never needs the
/// helper.
pub(super) unsafe extern "C-unwind" fn append_leaf(lang: *mut u8, proto: *const u8, pc: u32, regs: *mut u8) -> u32 {
    let i = &mut (*(lang as *mut JsLang)).0;
    let p = &*(proto as *const lumen_vm::bytecode::Proto<JsLang>);
    let at = lumen_vm::bytecode::insn::a_of(p.code[pc as usize]);
    let Op::AppendProp(n, _) = p.data.chunk().ops[p.code[pc as usize + 1] as usize] else { return 1 };
    let regs = std::slice::from_raw_parts_mut((regs as *mut Value).add(at), 3);
    if append_in_place(i, &p.data.chunk().names[n as usize], regs) {
        2
    } else {
        0
    }
}

/// Whether `new callee(args)` is this realm's `new Array(..)` making the array of its arguments:
/// not the one-Number form, which sets a length and may throw. Its prototype is always
/// `%Array.prototype%` (`Array.prototype` is not writable).
fn array_literal_new(i: &crate::interpreter::Interp, callee: &Value, args: &[Value]) -> bool {
    let Value::Obj(o) = callee else { return false };
    if matches!(args, [Value::Num(_)]) {
        return false;
    }
    let native = o.try_borrow().is_ok_and(|b| matches!(b.call, crate::value::Callable::Native(_)));
    native && crate::bytecode::inline_callback::is_array_ctor(i, o)
}

/// `ExtJit::LeafBranch` of `ext::NEW_PREP`: [`new_prep`] when no collector poll is due and
/// the construct neither runs code nor throws (a planned constructor, or a direct one whose
/// `prototype` is a data property); anything else declines.
pub(super) unsafe extern "C-unwind" fn new_leaf(lang: *mut u8, proto: *const u8, pc: u32, regs: *mut u8) -> u32 {
    let i = &mut (*(lang as *mut JsLang)).0;
    let p = &*(proto as *const lumen_vm::bytecode::Proto<JsLang>);
    let w = p.code[pc as usize];
    let (a, argc) = (lumen_vm::bytecode::insn::a_of(w), lumen_vm::bytecode::insn::b_of(w) as usize);
    let tick = i.gc_tick.wrapping_add(1);
    if tick & crate::interpreter::GC_CALL_POLL_MASK == 0
        || i.terminating
        || lumen_common::buffer::gc_pressure()
        || (crate::cpuprof::pending() && i.cpu_prof.is_some())
    {
        return 1;
    }
    let regs = (regs as *mut Value).add(a);
    let callee = &*regs;
    if let Some((plan, proto)) = ctor_plan::planned(i, callee, callee) {
        i.gc_tick = tick;
        i.cur_site = SITE_PC | p.code[pc as usize + 1];
        let v = plan.instantiate_taking(proto, std::slice::from_raw_parts_mut(regs.add(1), argc));
        for k in 1..=argc {
            *regs.add(k) = Value::Undefined;
        }
        *regs = Value::Obj(v);
        return 2;
    }
    if array_literal_new(i, callee, std::slice::from_raw_parts(regs.add(1), argc)) {
        i.gc_tick = tick;
        let vals = std::slice::from_raw_parts_mut(regs.add(1), argc);
        let v = i.make_array_iter(vals.iter_mut().map(std::mem::take));
        *regs = v;
        return 2;
    }
    let Some(inst) = super::direct_instance_plain(i, callee) else { return 1 };
    i.cur_site = SITE_PC | p.code[pc as usize + 1];
    std::ptr::drop_in_place(regs.add(argc + 1));
    for k in (0..=argc).rev() {
        std::ptr::write(regs.add(k + 1), std::ptr::read(regs.add(k)));
    }
    std::ptr::write(regs, Value::Obj(inst));
    i.vm_shared.construct_next = true;
    0
}

/// `ExtStore::leaf` of `ext::STORE_NAME`: a free-name write that hits the chunk's name cache (a
/// live mutable binding, or a writable data property of the global object); anything else
/// declines with the value still in its register.
pub(super) unsafe extern "C-unwind" fn store_leaf(lang: *mut u8, proto: *const u8, pc: u32, regs: *mut u8) -> u32 {
    let l = &*(lang as *const JsLang);
    let p = &*(proto as *const lumen_vm::bytecode::Proto<JsLang>);
    let (w, jpc) = (p.code[pc as usize], p.code[pc as usize + 1] as usize);
    let chunk = p.data.chunk();
    let Op::StoreNameCached(_, c) = chunk.ops[jpc] else { return 1 };
    let Some(f) = l.0.vm_shared.frames.last() else { return 1 };
    let env: &crate::interpreter::Env = &f.env;
    let slot = (regs as *mut Value).add(lumen_vm::bytecode::insn::a_of(w));
    match chunk.store_name_hit(&l.0, env, c, std::mem::take(&mut *slot)) {
        Ok(()) => 0,
        Err(v) => {
            *slot = v;
            1
        }
    }
}

/// Binding reads and writes by name or capture (`ext::LOAD_NAME`, `LOAD_NAME_CALL`,
/// `STORE_NAME`), through the chunk's name and capture caches.
fn names(l: &mut JsLang, th: &mut JsThread, cx: &ExtCtx<'_, JsLang>) -> Result<ExtFlow<Value>, Value> {
    let chunk = cx.proto.data.chunk();
    let jpc = cx.insn.aux as usize;
    let at = cx.base + cx.insn.a();
    let f = l.0.vm_shared.frames.last().expect("a JS frame runs");
    // A bitwise copy owning no count, since a getter that runs may move the frame stack.
    // SAFETY: the frame keeps its environment for the whole op.
    let env = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*f.env) });
    let env: &crate::interpreter::Env = &env;
    let i = &mut l.0;
    let r = match chunk.ops[jpc] {
        Op::LoadName(n, c) => chunk.load_name_ic(i, env, n, c).map(|v| th.set_slot(at, v)),
        Op::LoadCap(n) => chunk.load_cap_ic(i, env, n).map(|v| th.set_slot(at, v)),
        Op::LoadNameForCall(n, c) => match chunk.name_ic_hit(i, env, c).or_else(|| chunk.name_ic_fill(i, env, n, c)) {
            Some(v) => {
                th.set_slot(at, Value::Undefined);
                th.set_slot(at + 1, v);
                Ok(())
            }
            None => i.get_var_with(&chunk.names[n as usize], env).map(|(callee, with_this)| {
                th.set_slot(at, with_this.unwrap_or(Value::Undefined));
                th.set_slot(at + 1, callee);
            }),
        },
        Op::StoreNameCached(n, c) => {
            let v = std::mem::take(&mut th.slots_mut(at, 1)[0]);
            chunk.store_name_ic(i, env, n, c, v)
        }
        Op::StoreCap(n) | Op::StoreCapInit(n) => {
            let init = matches!(chunk.ops[jpc], Op::StoreCapInit(_));
            let v = std::mem::take(&mut th.slots_mut(at, 1)[0]);
            chunk.store_cap_ic(i, env, n, v, init)
        }
        op => unreachable!("not a binding op: {op:?}"),
    };
    match r {
        Ok(()) => Ok(ExtFlow::Next),
        Err(e) => Err(l.abrupt(e)),
    }
}

/// `IterStepL` on an encoded for-of state (see `iter_fast`), straight into the stack registers:
/// `[value, true]`, or `[undefined, false]` once done. `false`: not an encoded state, or one
/// that just materialized; the op then runs the protocol.
fn iter_step_direct(l: &mut JsLang, th: &mut JsThread, cx: &ExtCtx<'_, JsLang>, is: u16, nx: u16) -> bool {
    let data = &cx.proto.data;
    let at = cx.insn.a() - data.s0 as usize;
    let regs = th.slots_mut(cx.base, cx.proto.max_stack as usize);
    let (slots, rest) = regs.split_at_mut(data.chunk().n_slots);
    let Some(step) = crate::bytecode::iter_fast::step_slots(&l.0, slots, is, nx) else {
        return false;
    };
    let sregs = &mut rest[1..];
    match step {
        Some(v) => {
            sregs[at] = v;
            sregs[at + 1] = Value::Bool(true);
        }
        None => {
            sregs[at] = Value::Undefined;
            sregs[at + 1] = Value::Bool(false);
        }
    }
    true
}

/// The frequent ops of [`generic`] in their usual cases, straight on the registers. `None`:
/// nothing was touched, the op runs whole.
#[inline]
fn on_registers(
    l: &mut JsLang,
    th: &mut JsThread,
    cx: &ExtCtx<'_, JsLang>,
    op: Op,
) -> Option<Result<ExtFlow<Value>, Abrupt>> {
    let i = &mut l.0;
    let at = cx.base + cx.insn.a();
    match op {
        Op::SwitchLK(s, t) => {
            let data = &cx.proto.data;
            let table = data.chunk().switch_tables[t as usize].get()?;
            let to = table.target(th.slot(cx.base + s as usize))?;
            return Some(Ok(ExtFlow::Jump(data.pc_map[to as usize] as usize)));
        }
        Op::ForInStepL(base, keys, cursor) => {
            let n = cx.proto.data.chunk().n_slots;
            let key = match crate::bytecode::for_in::step(i, th.slots_mut(cx.base, n), base, keys, cursor) {
                Ok(key) => key,
                Err(e) => return Some(Err(e)),
            };
            th.set_slot(at + 1, Value::Bool(key.is_some()));
            th.set_slot(at, key.unwrap_or(Value::Undefined));
        }
        Op::ForInKeys => {
            let Value::Obj(o) = th.slot(at) else { return None };
            let keys = match i.for_in_snapshot(o) {
                Some(keys) => Value::Obj(keys),
                None => i.make_array(i.for_in_keys_fast(o)?),
            };
            th.set_slot(at, keys);
        }
        Op::ToPropKeyLocal(_) => match th.slot(at) {
            Value::Num(_) | Value::Str(_) => {}
            _ => return None,
        },
        op => {
            if on_members(l, th, cx, op).is_some() {
                return Some(Ok(ExtFlow::Next));
            }
            return on_operands(l, th, cx, op).map(|r| r.map(|()| ExtFlow::Next));
        }
    }
    Some(Ok(ExtFlow::Next))
}

/// Ops that hand their operands, taken from the registers, to the function that does them.
fn on_operands(l: &mut JsLang, th: &mut JsThread, cx: &ExtCtx<'_, JsLang>, op: Op) -> Option<Result<(), Abrupt>> {
    use crate::bytecode::{array_iterator_step, block_env, class_fields, iter_fast, UpdKind};
    let i = &mut l.0;
    let at = cx.base + cx.insn.a();
    let chunk = cx.proto.data.chunk();
    let name = |n: u32| &chunk.names[n as usize];
    let take = |th: &mut JsThread, k: usize| std::mem::take(&mut th.slots_mut(at + k, 1)[0]);
    let env = || crate::interpreter::Env::clone(&i.vm_shared.frames.last().expect("a JS frame runs").env);
    let v = match op {
        Op::DestructureGuard if !matches!(th.slot(at), Value::Undefined | Value::Null) => return Some(Ok(())),
        Op::BitNot => match th.slot(at) {
            Value::Num(n) => Ok(Value::Num(f64::from(!crate::eval::to_int32(*n)))),
            _ => return None,
        },
        Op::GenBin(n) => {
            let (a, b) = (take(th, 0), take(th, 1));
            i.binary(name(n), a, b)
        }
        Op::DeleteProp(n, strict) => {
            let base = take(th, 0);
            crate::native_ops::delete_property(i, base, name(n), strict)
        }
        Op::DeleteElem(strict) => {
            let (base, key) = (take(th, 0), take(th, 1));
            crate::native_ops::delete_element(i, base, key, strict)
        }
        Op::ToStr => match th.slot(at) {
            Value::Str(_) => return Some(Ok(())),
            v => {
                let v = v.clone();
                i.to_string(&v).map(Value::Str)
            }
        },
        Op::Concat(n) => {
            let r = crate::bytecode::concat_strs(i, th.slots_mut(at, n as usize));
            for k in 0..n as usize {
                take(th, k);
            }
            r
        }
        Op::NewArrayLit => Ok(i.make_array(Vec::new())),
        Op::NewObject => Ok(Value::Obj(i.new_object())),
        Op::LoadLexicalThis => {
            let env = env();
            i.lexical_this(&env)
        }
        Op::DefineField(n, named) => {
            let (this, v) = (take(th, 0), take(th, 1));
            return Some(class_fields::define_field(i, this, name(n), named, v));
        }
        Op::UpdateCap(n, kind) => {
            let env = env();
            let mut scope = env.borrow_mut();
            let binding = scope.vars.get_mut(name(n))?;
            let Value::Num(old) = binding.value else { return None };
            if !binding.initialized {
                return None;
            }
            let new = match kind {
                UpdKind::PreInc | UpdKind::PostInc | UpdKind::IncDiscard => old + 1.0,
                UpdKind::PreDec | UpdKind::PostDec | UpdKind::DecDiscard => old - 1.0,
            };
            binding.value = Value::Num(new);
            match kind {
                UpdKind::PreInc | UpdKind::PreDec => Ok(Value::Num(new)),
                UpdKind::PostInc | UpdKind::PostDec => Ok(Value::Num(old)),
                UpdKind::IncDiscard | UpdKind::DecDiscard => return Some(Ok(())),
            }
        }
        Op::BlkNew(dst, parent) => {
            block_env::new_env(&env(), th.slots_mut(cx.base, chunk.n_slots), dst, parent);
            return Some(Ok(()));
        }
        Op::BlkDecl(s, n, is_const) => {
            block_env::declare(th.slots_mut(cx.base, chunk.n_slots), s, name(n), is_const);
            return Some(Ok(()));
        }
        Op::BlkCopy(s) => {
            block_env::copy(th.slots_mut(cx.base, chunk.n_slots), s);
            return Some(Ok(()));
        }
        Op::BlkLoad(s, n) => block_env::load(i, th.slots_mut(cx.base, chunk.n_slots), s, name(n)),
        Op::BlkStore(s, n) | Op::BlkInit(s, n) => {
            let v = take(th, 0);
            let init = matches!(op, Op::BlkInit(..));
            return Some(block_env::store(i, th.slots_mut(cx.base, chunk.n_slots), s, name(n), v, init));
        }
        Op::GetIter => {
            // Taken, so that a fresh collection iterator is seen to have no other holder.
            let v = take(th, 0);
            let pair = if let Some(state) = iter_fast::open(i, &v) {
                Ok((Value::Num(state), v))
            } else if let Some((state, coll)) = iter_fast::open_coll_iter(i, &v) {
                Ok((Value::Num(state), coll))
            } else {
                i.get_iterator(&v)
            };
            pair.map(|(it, next)| {
                th.set_slot(at + 1, next);
                it
            })
        }
        Op::IterStepL(is, ns) => {
            let (it, next) = (th.slot(cx.base + is as usize), th.slot(cx.base + ns as usize));
            let step = match array_iterator_step::try_yield(i, it, next) {
                Some(v) => Ok(Some(v)),
                None => {
                    let (it, next) = (it.clone(), next.clone());
                    i.iterator_step(&it, &next)
                }
            };
            step.map(|step| {
                th.set_slot(at + 1, Value::Bool(step.is_some()));
                step.unwrap_or(Value::Undefined)
            })
        }
        Op::IterCloseL(s) => {
            if iter_fast::close_is_noop(i, th.slots_mut(cx.base, chunk.n_slots), s) {
                return Some(Ok(()));
            }
            let it = th.slot(cx.base + s as usize).clone();
            return Some(i.iterator_close_normal(&it));
        }
        Op::InEnv(s) => {
            let Op::MakeClosure(fidx, n) = chunk.ops[cx.insn.aux as usize + 1] else { return None };
            let env = block_env::env_of(th.slot(cx.base + s as usize));
            let f = i.make_function(chunk.funcs[fidx as usize].clone(), env);
            if n != u32::MAX {
                i.set_fn_name(&f, name(n));
            }
            Ok(f)
        }
        _ => return None,
    };
    Some(v.map(|v| th.set_slot(at, v)))
}

/// The private-name and `super` reads and writes that reach a data property.
fn on_members(l: &mut JsLang, th: &mut JsThread, cx: &ExtCtx<'_, JsLang>, op: Op) -> Option<()> {
    let i = &mut l.0;
    let at = cx.base + cx.insn.a();
    let chunk = cx.proto.data.chunk();
    // SAFETY: the frame's environment outlives the op (see `names`).
    let env = unsafe { &*(&*i.vm_shared.frames.last()?.env as *const crate::interpreter::Env) };
    match op {
        Op::GetPrivate(n) | Op::GetPrivateMethod(n) | Op::SetPrivate(n) => {
            let Value::Obj(o) = th.slot(at) else { return None };
            let Value::Str(key) = i.peek_binding(&chunk.names[n as usize], env)? else { return None };
            if matches!(op, Op::SetPrivate(_)) {
                if !i.set_own_data(o, &key, th.slot(at + 1)) {
                    return None;
                }
                let v = std::mem::take(&mut th.slots_mut(at + 1, 1)[0]);
                th.set_slot(at, v);
            } else {
                let v = i.own_data(o, &key)?;
                th.set_slot(at + usize::from(matches!(op, Op::GetPrivateMethod(_))), v);
            }
        }
        Op::SuperBase => {
            let Value::Obj(home) = i.peek_binding("%homeobject%", env)? else { return None };
            let base = home.borrow().proto.clone().map_or(Value::Null, Value::Obj);
            th.set_slot(at, base);
        }
        Op::SuperMethod(n, false) => {
            let key = i.interned(&chunk.names[n as usize]);
            let f = i.plain_get(th.slot(at), &key)?;
            let this = th.slot(cx.base + chunk.n_slots).clone();
            th.set_slot(at, this);
            th.set_slot(at + 1, f);
        }
        Op::SuperGet(n) => {
            let Value::Obj(home) = i.peek_binding("%homeobject%", env)? else { return None };
            let base = home.borrow().proto.clone().map(Value::Obj)?;
            let key = i.interned(&chunk.names[n as usize]);
            let v = i.plain_get(&base, &key)?;
            th.set_slot(at, v);
        }
        _ => return None,
    }
    Some(())
}

/// The most elements [`spread_call`] writes to the thread's stack, which never shrinks.
const SPREAD_MAX: usize = 1024;

/// `CallSpread(argc)` / `CallSpreadThis(argc)` (`has_this`) whose spread operand, the last, is a
/// pristine Array: its elements are laid out as arguments after the others, for the loop to make
/// the call. `None`: nothing was touched, the op runs whole.
fn spread_call(
    l: &mut JsLang,
    th: &mut JsThread,
    cx: &ExtCtx<'_, JsLang>,
    argc: usize,
    has_this: bool,
) -> Option<ExtFlow<Value>> {
    let a = cx.base + cx.insn.a();
    let callee = a + usize::from(has_this);
    let spread = callee + argc;
    if !th.slot(callee).is_callable() {
        return None;
    }
    let list = th.slot(spread).clone();
    // Without a receiver the window moves up by one, over the operand spread.
    let first = spread + usize::from(!has_this);
    let mut end = first;
    if !crate::bytecode::iter_fast::array_packed(&l.0, &list, SPREAD_MAX, |v| {
        th.set_slot(end, v);
        end += 1;
    }) {
        return None;
    }
    let w = th.slots_mut(a, (end - a).max(argc + 2));
    if has_this {
        if end == first {
            w[1 + argc] = Value::Undefined;
        }
    } else {
        for k in (0..argc).rev() {
            w[k + 1] = std::mem::take(&mut w[k]);
        }
    }
    l.0.cur_site = SITE_PC | cx.insn.aux;
    Some(ExtFlow::Call { func: a + 1, nargs: argc - 1 + (end - first), dst: cx.insn.a() as u8 })
}

/// `DestructureArr(n)` of a pristine Array, its elements written over the operand in the stack
/// registers. `false`: nothing was touched, the op runs whole.
fn destructure_direct(l: &mut JsLang, th: &mut JsThread, cx: &ExtCtx<'_, JsLang>, n: u16) -> bool {
    let data = &cx.proto.data;
    let at = cx.insn.a() - data.s0 as usize;
    let regs = th.slots_mut(cx.base, cx.proto.max_stack as usize);
    let (_, rest) = regs.split_at_mut(data.chunk().n_slots);
    let sregs = &mut rest[1..];
    if at + n as usize > sregs.len() {
        return false;
    }
    let input = std::mem::take(&mut sregs[at]);
    let mut k = 0;
    let ok = crate::bytecode::array_destructure::try_dense(&l.0, &input, n, |x| {
        sregs[at + k] = x;
        k += 1;
    });
    if !ok {
        sregs[at] = input;
    }
    ok
}

/// Run the JS op at the instruction's aux pc on the JS interpreter (one step), its operands
/// the stack registers `R(A..A+B)`.
#[inline(never)]
fn generic(l: &mut JsLang, th: &mut JsThread, cx: &ExtCtx<'_, JsLang>) -> Result<ExtFlow<Value>, Value> {
    let data = &cx.proto.data;
    let chunk = data.chunk();
    let jpc = cx.insn.aux as usize;
    let (a, pops) = (cx.insn.a(), cx.insn.b());
    let ns = chunk.n_slots;
    let s0 = data.s0 as usize;
    match chunk.ops[jpc] {
        Op::IterStepL(is, nx) if iter_step_direct(l, th, cx, is, nx) => return Ok(ExtFlow::Next),
        Op::DestructureArr(n) if destructure_direct(l, th, cx, n) => return Ok(ExtFlow::Next),
        op @ (Op::CallSpread(argc) | Op::CallSpreadThis(argc)) => {
            let has_this = matches!(op, Op::CallSpreadThis(_));
            if let Some(flow) = spread_call(l, th, cx, argc as usize, has_this) {
                return Ok(flow);
            }
        }
        op => {
            if let Some(flow) = on_registers(l, th, cx, op) {
                return flow.map_err(|e| l.abrupt(e));
            }
        }
    }
    // `Env::clone`, not `.clone()`: the frame's field is a `ManuallyDrop`, whose clone would
    // never release its count.
    let env = crate::interpreter::Env::clone(&l.0.vm_shared.frames.last().expect("a JS frame runs").env);
    let mut stack = std::mem::take(&mut l.0.vm_shared.scratch);
    stack.clear();
    let regs = th.slots_mut(cx.base, cx.proto.max_stack as usize);
    let (slots, rest) = regs.split_at_mut(ns);
    let (this, sregs) = rest.split_at_mut(1);
    let at = a - s0;
    for r in &mut sregs[at..at + pops] {
        stack.push(std::mem::take(r));
    }
    let mut next = jpc;
    let mut handlers = Vec::new();
    let r = run_vm::<true>(&mut l.0, chunk, &env, slots, &mut stack, &mut next, &this[0], &mut handlers);
    let flow = match r {
        Ok(VmStep::Done(Value::Empty)) => {
            for (k, v) in stack.drain(..).enumerate() {
                sregs[at + k] = v;
            }
            let len = if matches!(chunk.ops[jpc], Op::InEnv(_)) { 2 } else { 1 };
            if next == jpc + len {
                Ok(ExtFlow::Next)
            } else {
                Ok(ExtFlow::Jump(data.pc_map[next] as usize))
            }
        }
        Ok(VmStep::Done(v)) => {
            stack.clear();
            sregs[0] = v;
            Ok(ExtFlow::Jump(data.epilogue as usize))
        }
        Ok(VmStep::Await(_)) => {
            stack.clear();
            let e = l.0.throw("InternalError", "await in a synchronous body");
            Err(l.abrupt(e))
        }
        Err(e) => {
            stack.clear();
            Err(l.abrupt(e))
        }
    };
    l.0.vm_shared.scratch = stack;
    flow
}

/// `ExtJit::Leaf` of `ext::OP_LEAF`: the ops of `translate::leafable` when they neither throw
/// nor run code (allocations, conversions of primitives, a cached `instanceof`, a virtual `arguments` object's count and
/// its elements below the count, `++` / `--` of a free name holding a Number through the name
/// cache); anything else declines.
pub(super) unsafe extern "C-unwind" fn op_leaf(lang: *mut u8, proto: *const u8, pc: u32, regs: *mut u8) -> u32 {
    let i = &mut (*(lang as *mut JsLang)).0;
    let p = &*(proto as *const lumen_vm::bytecode::Proto<JsLang>);
    let (w, jpc) = (p.code[pc as usize], p.code[pc as usize + 1] as usize);
    let chunk = p.data.chunk();
    let slots = regs as *const Value;
    let regs = (regs as *mut Value).add(lumen_vm::bytecode::insn::a_of(w));
    let v = match chunk.ops[jpc] {
        Op::UpdateNameCached(_, c, kind) => {
            use crate::bytecode::UpdKind;
            let Some(f) = i.vm_shared.frames.last() else { return 1 };
            // SAFETY: the frame's environment outlives the op (see `names`).
            let env = &*(&*f.env as *const crate::interpreter::Env);
            let Some(Value::Num(old)) = chunk.name_ic_hit(i, env, c) else { return 1 };
            let new = match kind {
                UpdKind::PreInc | UpdKind::PostInc | UpdKind::IncDiscard => old + 1.0,
                UpdKind::PreDec | UpdKind::PostDec | UpdKind::DecDiscard => old - 1.0,
            };
            if chunk.store_name_hit(i, env, c, Value::Num(new)).is_err() {
                return 1;
            }
            match kind {
                UpdKind::PreInc | UpdKind::PreDec => Value::Num(new),
                UpdKind::PostInc | UpdKind::PostDec => Value::Num(old),
                UpdKind::IncDiscard | UpdKind::DecDiscard => return 0,
            }
        }
        Op::ArgsLen(s, _) => match &*slots.add(s as usize) {
            Value::Num(n) => Value::Num(*n),
            _ => return 1,
        },
        Op::ArgsGet(s, tag) => match (&*slots.add(s as usize), &*regs) {
            (Value::Num(n), Value::Num(k)) if *k >= 0.0 && k < n && k.trunc() == *k => {
                let base = (tag & !crate::bytecode::VIRT_REST) as usize;
                (*slots.add(base + *k as usize)).clone()
            }
            _ => return 1,
        },
        Op::InstanceOf(c) => match i.instanceof_ic_hit(&*regs, &*regs.add(1), chunk.caches.at(c as usize)) {
            Some(hit) => {
                *regs.add(1) = Value::Undefined;
                Value::Bool(hit)
            }
            None => return 1,
        },
        Op::TypeofIs(kind, negated) => Value::Bool((crate::bytecode::TypeofKind::of(i, &*regs) == kind) != negated),
        Op::MakeClosure(fidx, name_n) => {
            let Some(f) = i.vm_shared.frames.last() else { return 1 };
            // SAFETY: the frame's environment outlives the op (see `names`).
            let env = &*(&*f.env as *const crate::interpreter::Env);
            crate::bytecode::make_closure(i, chunk, fidx, name_n, env)
        }
        Op::MakeRegExp(body, flags) => {
            match i.make_regexp_literal(&chunk.names[body as usize], &chunk.names[flags as usize]) {
                Ok(v) => v,
                Err(_) => return 1,
            }
        }
        Op::LoadNameOrUndef(_, c) => {
            let Some(f) = i.vm_shared.frames.last() else { return 1 };
            // SAFETY: the frame's environment outlives the op (see `names`).
            let env = &*(&*f.env as *const crate::interpreter::Env);
            match chunk.name_ic_hit(i, env, c) {
                Some(v) => v,
                None => return 1,
            }
        }
        Op::TemplateObject(site, ..) => match i.template_cache.get(&site) {
            Some(v) => v.clone(),
            None => return 1,
        },
        Op::MakeArray(n) => {
            let vals = std::slice::from_raw_parts_mut(regs, n as usize);
            i.make_array_iter(vals.iter_mut().map(std::mem::take))
        }
        Op::MakeObject(start, count, tidx) => {
            let keys = &chunk.names[start as usize..start as usize + count as usize];
            let vals = std::slice::from_raw_parts_mut(regs, count as usize).iter_mut().map(std::mem::take);
            if tidx != u32::MAX {
                i.make_plain_object_templated(&chunk.obj_maps[tidx as usize], keys, vals)
            } else {
                i.make_plain_object_vm(keys, vals.collect())
            }
        }
        Op::GenBin(n) => match (&*regs, &*regs.add(1)) {
            (Value::Str(k), Value::Obj(o)) if &*chunk.names[n as usize] == "in" => {
                match crate::interpreter::Interp::has_property_plain(o, k) {
                    Some(has) => {
                        *regs.add(1) = Value::Undefined;
                        Value::Bool(has)
                    }
                    None => return 1,
                }
            }
            _ => return 1,
        },
        Op::DestructureGuard => return u32::from(matches!(&*regs, Value::Undefined | Value::Null)),
        Op::ToStr => match &*regs {
            // See `Op::ToStr` in the JS interpreter.
            Value::Str(_) | Value::Num(_) => return 0,
            _ => return 1,
        },
        Op::Concat(n) => {
            let parts = std::slice::from_raw_parts_mut(regs, n as usize);
            let Some(v) = crate::bytecode::concat_short(parts) else { return 1 };
            for r in &mut parts[1..] {
                *r = Value::Undefined;
            }
            v
        }
        Op::Plus => match &*regs {
            Value::Num(_) => return 0,
            Value::Bool(b) => Value::Num(f64::from(u8::from(*b))),
            Value::Undefined => Value::Num(f64::NAN),
            Value::Null => Value::Num(0.0),
            v @ Value::Str(_) => match i.to_number(v) {
                Ok(n) => Value::Num(n),
                Err(_) => return 1,
            },
            _ => return 1,
        },
        Op::BitNot => match &*regs {
            Value::Num(n) => Value::Num(!crate::eval::to_int32(*n) as f64),
            _ => return 1,
        },
        Op::Typeof => match crate::native_ops::unary(i, "typeof", (*regs).clone()) {
            Ok(v) => v,
            Err(_) => return 1,
        },
        Op::ToPropKey => return u32::from(!matches!(&*regs.add(1), Value::Num(_) | Value::Str(_))),
        Op::NewObject => Value::Obj(i.new_object()),
        Op::NewArrayLit => i.make_array(Vec::new()),
        Op::ArrayAppend => {
            let Value::Obj(o) = &*regs else { return 1 };
            crate::bytecode::ext_ops::append_one(o, std::mem::take(&mut *regs.add(1)));
            return 0;
        }
        Op::InitProp(n, false) => {
            let Value::Obj(o) = &*regs else { return 1 };
            let v = std::mem::take(&mut *regs.add(1));
            i.init_literal_prop(o, &chunk.names[n as usize], v);
            return 0;
        }
        Op::CopyDataProps => {
            let (Value::Obj(to), Value::Obj(from)) = (&*regs, &*regs.add(1)) else { return 1 };
            let copy = match i.copy_into_fresh(to, from) {
                Some(copy) => Value::Obj(copy),
                None if i.copy_data_props_fast(to, from) => std::mem::take(&mut *regs),
                None => return 1,
            };
            *regs.add(1) = Value::Undefined;
            copy
        }
        Op::LoadCallee => match i.fn_frames.last() {
            Some(f) => Value::Obj(f.callee()),
            None => return 1,
        },
        _ => return 1,
    };
    *regs = v;
    0
}

/// [`op_leaf`] for ops that write slots ([`ext::OP_SLOTS`]): a for-in step over a shared key
/// snapshot and a for-of step over an encoded state, where they run no code. For the interpreter
/// only: native code would have to be told of the slots written.
pub(super) unsafe fn slots_leaf(i: &mut crate::interpreter::Interp, p: &lumen_vm::bytecode::Proto<JsLang>, pc: usize, a: usize, regs: *mut Value) -> bool {
    let chunk = p.data.chunk();
    let slots = std::slice::from_raw_parts_mut(regs, chunk.n_slots);
    let step = match chunk.ops[p.code[pc + 1] as usize] {
        Op::ForInStepL(base, keys, cursor) => crate::bytecode::for_in::step_shared(slots, base, keys, cursor),
        Op::IterStepL(is, nx) => crate::bytecode::iter_fast::step_slots(i, slots, is, nx),
        _ => None,
    };
    let Some(v) = step else { return false };
    *regs.add(a + 1) = Value::Bool(v.is_some());
    *regs.add(a) = v.unwrap_or(Value::Undefined);
    true
}

/// `ExtJit::Leaf` of `ext::LOAD_NAME` / `LOAD_NAME_CALL`: a binding read that hits the chunk's
/// name or capture cache, written to its registers; anything else declines.
pub(super) unsafe extern "C-unwind" fn name_leaf(lang: *mut u8, proto: *const u8, pc: u32, regs: *mut u8) -> u32 {
    let l = &*(lang as *const JsLang);
    let p = &*(proto as *const lumen_vm::bytecode::Proto<JsLang>);
    let (w, jpc) = (p.code[pc as usize], p.code[pc as usize + 1] as usize);
    let a = lumen_vm::bytecode::insn::a_of(w);
    let chunk = p.data.chunk();
    let Some(f) = l.0.vm_shared.frames.last() else { return 1 };
    let env: &crate::interpreter::Env = &f.env;
    let regs = regs as *mut Value;
    match chunk.ops[jpc] {
        Op::LoadName(_, c) => match chunk.name_ic_hit(&l.0, env, c) {
            Some(v) => *regs.add(a) = v,
            None => return 1,
        },
        Op::LoadCap(n) => match chunk.cap_ic_hit(env, n) {
            Some(v) => *regs.add(a) = v,
            None => return 1,
        },
        Op::LoadNameForCall(_, c) => match chunk.name_ic_hit(&l.0, env, c) {
            Some(v) => {
                *regs.add(a) = Value::Undefined;
                *regs.add(a + 1) = v;
            }
            None => return 1,
        },
        _ => return 1,
    }
    0
}
