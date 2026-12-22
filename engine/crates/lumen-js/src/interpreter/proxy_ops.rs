//! The shared parts of the Proxy internal methods: finding a trap, the key it is given, the
//! calls of the `get` and `set` traps, and reads and writes of a plain target that need none of
//! the generic walk.

use super::*;
use crate::bytecode::{PropCaches, PROP_IC_WAYS};
use crate::lstr::LStr;

/// The traps looked up through a cache of their own (see [`ProxyTraps`]).
const CACHED_TRAPS: [&str; 7] =
    ["get", "set", "has", "deleteProperty", "ownKeys", "getOwnPropertyDescriptor", "defineProperty"];

const TRAP_KEYS: usize = 128;
/// Longer keys are not kept alive by the memo.
const TRAP_KEY_MAX: usize = 64;

/// Caches of the proxy operations: where handlers hold their traps, and the string values of the
/// property keys traps were given (by content, direct-mapped).
pub(crate) struct ProxyTraps {
    names: [Rc<str>; CACHED_TRAPS.len()],
    caches: PropCaches,
    keys: Box<[Option<LStr>]>,
}

impl ProxyTraps {
    pub(super) fn new() -> ProxyTraps {
        ProxyTraps {
            names: CACHED_TRAPS.map(Rc::from),
            caches: PropCaches::new(CACHED_TRAPS.len() * PROP_IC_WAYS),
            keys: (0..TRAP_KEYS).map(|_| None).collect(),
        }
    }
}

impl Interp {
    /// GetMethod(handler, name) for a proxy internal method. Every proxy forwarding step goes
    /// through here, so a chain of trap-less proxies hits the stack guard instead of overflowing.
    #[inline]
    pub(crate) fn proxy_trap(&mut self, handler: &Value, name: &str) -> Result<Value, Abrupt> {
        self.check_native_stack()?;
        match self.plain_trap(handler, name) {
            Some(trap) => Ok(trap),
            None => self.get_member(handler, name),
        }
    }

    /// `handler[name]` when reading it runs no code; `undefined` for a missing trap.
    #[inline]
    fn plain_trap(&self, handler: &Value, name: &str) -> Option<Value> {
        let Value::Obj(h) = handler else { return None };
        let traps = &self.proxy_traps;
        let k = CACHED_TRAPS.iter().position(|t| *t == name)?;
        self.try_ic_get(h, &traps.names[k], traps.caches.at(k * PROP_IC_WAYS))
    }

    /// The value of property key `key` (a symbol for a symbol's): for the traps, which are called
    /// with it, and for the memos keyed by a string's identity.
    pub(crate) fn interned(&mut self, key: &str) -> Value {
        let bytes = key.as_bytes();
        let (Some(&first), Some(&last)) = (bytes.first(), bytes.last()) else {
            return Value::str(key);
        };
        if first == 0 {
            return self.sym_from_key(key).unwrap_or_else(|| Value::str(key));
        }
        if bytes.len() > TRAP_KEY_MAX {
            return Value::str(key);
        }
        let mid = bytes[bytes.len() / 2];
        let h = bytes.len() ^ (first as usize) << 1 ^ (mid as usize) << 2 ^ (last as usize) << 3;
        let way = &mut self.proxy_traps.keys[h % TRAP_KEYS];
        match way {
            Some(k) if k.as_str() == key => Value::Str(k.clone()),
            _ => {
                let k = LStr::from(key);
                *way = Some(k.clone());
                Value::Str(k)
            }
        }
    }

    /// `o[key]` with an explicit receiver when `o` is an author proxy; `None` for any other object.
    #[inline]
    pub(crate) fn proxy_get(&mut self, o: &Gc, key: &str, receiver: &Value) -> Option<Result<Value, Abrupt>> {
        if self.proxies.is_empty() || o.borrow().ic_plain.get() {
            return None;
        }
        let (target, handler) = self.proxies.get(&(Gc::as_ptr(o) as usize))?.clone();
        if self.is_host_exotic(o) {
            return None;
        }
        Some(self.proxy_get_through(o, target, handler, key, receiver))
    }

    /// `[[Get]]` of the proxy `o` over `target`: the `get` trap, or the target's own `[[Get]]`.
    pub(super) fn proxy_get_through(
        &mut self,
        o: &Gc,
        target: Value,
        handler: Value,
        key: &str,
        receiver: &Value,
    ) -> Result<Value, Abrupt> {
        #[cfg(feature = "embed")]
        if let Some(result) =
            crate::embed_convert::indexed_wrapper_get(self, o, &target, &handler, key, receiver)
        {
            let result = result?;
            self.proxy_get_invariant(&target, key, &result)?;
            return Ok(result);
        }
        #[cfg(not(feature = "embed"))]
        let _ = o;
        let trap = self.proxy_trap(&handler, "get")?;
        if matches!(trap, Value::Undefined | Value::Null) {
            // Forward to the target's [[Get]], preserving the original Receiver.
            let k = self.interned(key);
            return match self.plain_get(&target, &k) {
                Some(v) => Ok(v),
                None => self.get_member_recv(&target, key, receiver.clone()),
            };
        }
        if !trap.is_callable() {
            return Err(self.throw("TypeError", "proxy 'get' trap is not callable"));
        }
        let k = self.interned(key);
        let res = self.call(trap, handler, &[target.clone(), k, receiver.clone()])?;
        self.proxy_get_invariant(&target, key, &res)?;
        Ok(res)
    }

    /// `[[Set]]` of a proxy over `target`: the `set` trap, or the target's own `[[Set]]`.
    pub(super) fn proxy_set_through(
        &mut self,
        target: Value,
        handler: Value,
        key: &str,
        value: Value,
        receiver: Value,
    ) -> Result<bool, Abrupt> {
        let trap = self.proxy_trap(&handler, "set")?;
        if matches!(trap, Value::Undefined | Value::Null) {
            // Forward to the target's [[Set]], preserving the original Receiver.
            return self.set_member_recv(&target, key, value, receiver);
        }
        if !trap.is_callable() {
            return Err(self.throw("TypeError", "proxy 'set' trap is not callable"));
        }
        let k = self.interned(key);
        let ok = self.call(trap, handler, &[target.clone(), k, value.clone(), receiver])?;
        // A successful `set` can't contradict a non-configurable property on the target.
        let success = self.to_boolean(&ok);
        if success {
            self.proxy_set_invariant(&target, key, &value)?;
        }
        Ok(success)
    }

    /// `target[key]` for a string key when it is a data property (or absent) of plain objects,
    /// so that no receiver matters. `None`: take the generic path.
    #[inline]
    pub(crate) fn plain_get(&mut self, target: &Value, key: &Value) -> Option<Value> {
        let (Value::Obj(o), Value::Str(k)) = (target, key) else {
            return None;
        };
        match k.as_bytes().first() {
            Some(b) if b.is_ascii_digit() => {
                let n = crate::value::canonical_index(k)?;
                self.fast_get_elem(o, n as f64)
            }
            _ => self.fast_get_str(o, k),
        }
    }

    /// `target[[Set]](key, value, receiver)` when it only writes a data property of the plain
    /// object `target`: the receiver is `target` itself, or a proxy of it without the traps such
    /// a write calls. `Err(value)`: take the generic path.
    pub(crate) fn plain_set(
        &mut self,
        target: &Value,
        key: &Value,
        value: Value,
        receiver: &Value,
    ) -> Result<(), Value> {
        let (Value::Obj(o), Value::Str(k), Value::Obj(r)) = (target, key, receiver) else {
            return Err(value);
        };
        if !Gc::ptr_eq(o, r) {
            let forwards = match self.proxies.get(&(Gc::as_ptr(r) as usize)) {
                Some((Value::Obj(t), handler)) => {
                    Gc::ptr_eq(t, o)
                        && ["getOwnPropertyDescriptor", "defineProperty"]
                            .iter()
                            .all(|t| matches!(self.plain_trap(handler, t), Some(Value::Undefined)))
                }
                _ => false,
            };
            if !forwards || self.is_host_exotic(r) {
                return Err(value);
            }
        }
        match k.as_bytes().first() {
            Some(b) if b.is_ascii_digit() => match crate::value::canonical_index(k) {
                Some(n) => self.fast_set_elem(o, n as f64, value),
                None => Err(value),
            },
            _ => self.fast_set_str(o, k, value).map(|_| ()),
        }
    }

    /// Whether the plain object `target` has no own `key`, or a configurable one: every
    /// invariant about it then holds.
    #[inline]
    fn unpinned(target: &Value, key: &str) -> bool {
        matches!(target, Value::Obj(o) if o.try_borrow().is_ok_and(|b| {
            b.ic_plain.get() && b.props.get(key).is_none_or(|p| p.configurable())
        }))
    }

    /// Proxy `[[Get]]` invariant: a non-configurable non-writable data property on the target must be
    /// reported with its actual value; a non-configurable accessor with no getter must report
    /// undefined. (`Abrupt` carries the thrown TypeError.)
    fn proxy_get_invariant(
        &mut self,
        target: &Value,
        key: &str,
        result: &Value,
    ) -> Result<(), Abrupt> {
        if Self::unpinned(target, key) {
            return Ok(());
        }
        let prop =
            crate::builtins::proxy_target_property(self, target, key).map_err(Abrupt::Throw)?;
        if let Some(p) = prop {
            if !p.configurable() {
                let bad = if p.accessor() {
                    matches!(p.getter(), None | Some(Value::Undefined))
                        && !matches!(result, Value::Undefined)
                } else {
                    !p.writable() && !crate::builtins::same_value_pub(result, &p.value())
                };
                if bad {
                    return Err(self.throw(
                        "TypeError",
                        "proxy 'get' trap violated an invariant for a non-configurable property",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Proxy `[[Set]]` invariant: a `true` result can't contradict a non-configurable non-writable
    /// data property (value must match) or a non-configurable accessor with no setter.
    pub(crate) fn proxy_set_invariant(
        &mut self,
        target: &Value,
        key: &str,
        value: &Value,
    ) -> Result<(), Abrupt> {
        if Self::unpinned(target, key) {
            return Ok(());
        }
        let prop =
            crate::builtins::proxy_target_property(self, target, key).map_err(Abrupt::Throw)?;
        if let Some(p) = prop {
            if !p.configurable() {
                let bad = if p.accessor() {
                    matches!(p.setter(), None | Some(Value::Undefined))
                } else {
                    !p.writable() && !crate::builtins::same_value_pub(value, &p.value())
                };
                if bad {
                    return Err(self.throw(
                        "TypeError",
                        "proxy 'set' trap violated an invariant for a non-configurable property",
                    ));
                }
            }
        }
        Ok(())
    }
}
