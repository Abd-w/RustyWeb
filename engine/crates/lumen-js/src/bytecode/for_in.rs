//! Compiled for-in with uncaptured lexical heads and shared oracle enumeration.
#[cfg(feature = "compiler")]
use super::{Bail, CResult, Compiler, Home, LoopCtx, Op};
#[cfg(feature = "compiler")]
use crate::ast::{DeclKind, Expr, Stmt};
use crate::interpreter::{Abrupt, Interp};
use crate::value::Value;

#[cfg(feature = "compiler")]
impl Compiler {
    pub(crate) fn for_in_statement(
        &mut self,
        kind: DeclKind,
        name: &str,
        right: &Expr,
        body: &Stmt,
    ) -> CResult {
        let labels = std::mem::take(&mut self.pending_labels);
        self.scopes.push(Vec::new());
        let depth = self.blk_envs.len();
        let result = if self.blk_names.contains(name) {
            // Captured: a fresh block env per iteration (the first one is the TDZ env the
            // right-hand side evaluates in).
            self.for_in_blk(kind, name, right, body, labels)
        } else if self.env_names.contains_key(name) && !self.homed_lets.contains(name) {
            Err(Bail)
        } else {
            self.for_in_scope(kind, name, right, body, labels)
        };
        self.blk_envs.truncate(depth);
        self.scopes.pop();
        result
    }

    fn for_in_blk(
        &mut self,
        kind: DeclKind,
        name: &str,
        right: &Expr,
        body: &Stmt,
        labels: Vec<String>,
    ) -> CResult {
        let names = vec![(name.to_string(), kind == DeclKind::Const)];
        let (slot, parent) = self.blk_open(&names)?;
        self.expr(right)?;
        let n = self.name_idx(name);
        let store = vec![
            Op::BlkNew(slot, parent),
            Op::BlkDecl(slot, n, kind == DeclKind::Const),
            Op::BlkInit(slot, n),
        ];
        self.for_in_loop(&store, body, labels)
    }

    /// `for (var x in o)` / `for (x in o)`: each key is written to the existing binding
    /// (hoisted var, outer local, captured name or global), as PutValue does.
    pub(crate) fn for_in_assign(&mut self, name: &str, right: &Expr, body: &Stmt) -> CResult {
        let store = match self.home(name) {
            Some(Home::Slot(_, true)) | Some(Home::Env(true)) | Some(Home::Blk(_, true)) => {
                return Err(Bail)
            }
            Some(Home::Blk(c, false)) => Op::BlkStore(c, self.name_idx(name)),
            Some(Home::Slot(slot, false)) if !self.tdz_pending.contains(&slot) => {
                Op::StoreLocal(slot)
            }
            Some(Home::Slot(..)) => return Err(Bail),
            Some(Home::Env(false)) => Op::StoreCap(self.name_idx(name)),
            None => {
                let n = self.name_idx(name);
                let cache = self.new_name_cache();
                Op::StoreNameCached(n, cache)
            }
        };
        let labels = std::mem::take(&mut self.pending_labels);
        self.expr(right)?;
        self.for_in_loop(&[store], body, labels)
    }

    fn for_in_scope(
        &mut self,
        kind: DeclKind,
        name: &str,
        right: &Expr,
        body: &Stmt,
        labels: Vec<String>,
    ) -> CResult {
        let binding = self.fresh_slot(name);
        self.scope_bind(name, binding, kind == DeclKind::Const);
        self.tdz_slots.insert(binding);
        self.emit(Op::Tdz(binding)); // Head binding shadows outer names while RHS evaluates.
        self.expr(right)?;
        self.for_in_loop(&[Op::StoreLocal(binding)], body, labels)
    }

    /// The enumeration loop over the object on the stack; `store` binds each key.
    fn for_in_loop(&mut self, store: &[Op], body: &Stmt, labels: Vec<String>) -> CResult {
        let base = self.fresh_slot("%for-in-base%");
        let keys = self.fresh_slot("%for-in-keys%");
        let cursor = self.fresh_slot("%for-in-cursor%");
        self.emit(Op::Dup);
        self.emit(Op::StoreLocal(base));
        self.emit(Op::ForInKeys);
        self.emit(Op::StoreLocal(keys));
        let zero = self.const_idx(Value::Num(0.0));
        self.emit(Op::Const(zero));
        self.emit(Op::StoreLocal(cursor));
        let head = self.ops.len();
        self.emit(Op::ForInStepL(base, keys, cursor));
        let exit = self.emit(Op::JumpIfFalse(0));
        for &op in store {
            self.emit(op);
            if let Op::StoreLocal(s) = op {
                self.tdz_pending.remove(&s); // a lexical head is initialized from here on
            }
        }
        self.loops.push(LoopCtx {
            labels,
            entry_try_depth: self.try_depth,
            ..LoopCtx::default()
        });
        let result = self.stmt(body);
        let ctx = self.loops.pop().unwrap();
        result?;
        for at in ctx.continues {
            self.ops[at] = Op::Jump(head as u32);
        }
        self.emit(Op::Jump(head as u32));
        self.patch(exit);
        self.emit(Op::Pop); // Exhaustion's undefined placeholder.
        for at in ctx.breaks {
            self.patch(at);
        }
        Ok(())
    }
}

/// The snapshot is an internal array, never exposed to JS. Read its own storage directly so
/// array-prototype changes cannot alter enumeration. Release the borrow before proxy callbacks.
///
/// A snapshot shared by every object of a shape ends in the shape's id (see
/// `Interp::for_in_snapshot`): while `base` still has that shape it still has the key, and no
/// lookup is needed.
pub(crate) fn step(
    i: &mut Interp,
    slots: &mut [Value],
    base: u16,
    keys: u16,
    cursor: u16,
) -> Result<Option<Value>, Abrupt> {
    if let Some(key) = step_shared(slots, base, keys, cursor) {
        return Ok(key);
    }
    let Value::Num(mut index) = slots[cursor as usize] else {
        unreachable!("private cursor")
    };
    loop {
        let key = slots[keys as usize]
            .as_obj()
            .expect("private key snapshot")
            .borrow()
            .props
            .get_index(index as u32)
            .map(|p| p.value());
        let Some(key @ Value::Str(_)) = key else { return Ok(None) };
        index += 1.0;
        slots[cursor as usize] = Value::Num(index);
        let base = slots[base as usize].clone();
        let Value::Str(name) = &key else { unreachable!("matched above") };
        if !matches!(base, Value::Obj(_)) || i.js_has_property(&base, name)? {
            return Ok(Some(key));
        }
    }
}

/// [`step`] over a snapshot shared by the objects of a shape, which `base` still has: the next
/// key, or `Some(None)` at the end. `None`: nothing was touched, [`step`] decides.
#[inline]
pub(crate) fn step_shared(slots: &mut [Value], base: u16, keys: u16, cursor: u16) -> Option<Option<Value>> {
    let (Value::Num(index), Value::Obj(keys), Value::Obj(o)) =
        (&slots[cursor as usize], &slots[keys as usize], &slots[base as usize])
    else {
        return None;
    };
    let snapshot = keys.borrow();
    let elems = snapshot.props.packed_elements()?;
    let shape = elems.last()?.as_num()?;
    let (index, len) = (*index as usize, elems.len() - 1);
    if index >= len {
        return Some(None);
    }
    let b = o.try_borrow().ok()?;
    if b.props.shape() as f64 != shape || !b.ic_plain.get() {
        return None;
    }
    let key = elems[index].unpack();
    drop((b, snapshot));
    slots[cursor as usize] = Value::Num(index as f64 + 1.0);
    Some(Some(key))
}

#[cfg(test)]
mod tests {
    use crate::ast::Stmt;
    use crate::bytecode::{compile, Op};

    #[test]
    fn lexical_enumeration_compiles_without_iterator_protocol() {
        let body = crate::parser::parse_script(
            "function f(obj) { let s=''; for(const k in obj) s+=k; return s; }",
            false,
        )
        .unwrap_or_else(|e| panic!("{}", e.message));
        let Stmt::FuncDecl(f) = &body[0] else {
            panic!("function expected")
        };
        let chunk = compile(f).expect("for-in should compile");
        assert!(chunk
            .jit_ops()
            .iter()
            .any(|op| matches!(op, Op::ForInStepL(..))));
    }
}
