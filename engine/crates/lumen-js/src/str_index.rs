//! UTF-16 positions in a UTF-8 engine string, without a UTF-16 copy: the UTF-16 instance of
//! [`lumen_vm::string::index`].

use lumen_vm::string::index::{self, Utf16};

/// See [`lumen_vm::string::index::PosIndex`].
pub(crate) type UnitIndex = index::PosIndex<Utf16>;

/// The code unit at position `(byte, mid)` of `s`.
#[inline]
pub(crate) fn unit_at_pos(s: &str, byte: usize, mid: bool) -> u16 {
    index::utf16_unit_at_pos(s, byte, mid)
}

/// UTF-16 length of a string with no index (short strings).
#[inline]
pub(crate) fn unit_len(s: &str) -> usize {
    index::unit_len::<Utf16>(s)
}

/// Position of unit `t` in a string with no index (short strings).
#[inline]
pub(crate) fn locate_scan(s: &str, t: usize) -> (usize, bool) {
    index::locate_scan::<Utf16>(s, t)
}

/// Unit offset of char boundary `byte` in a string with no index.
#[inline]
pub(crate) fn unit_of_byte_scan(s: &str, byte: usize) -> usize {
    index::unit_of_byte_scan::<Utf16>(s, byte)
}

#[cfg(test)]
mod tests {
    /// String methods on non-ASCII strings (short ones walked, long ones indexed) against naive
    /// implementations over the code-unit array the string was built from.
    #[test]
    fn methods_match_code_unit_reference() {
        let source = r#"
        function assert(c, m) { if (!c) throw new Error(m); }
        function eqU(s, u, m) {
            assert(s.length === u.length, m + ' length ' + s.length + ' ' + u.length);
            for (let k = 0; k < u.length; k++) assert(s.charCodeAt(k) === u[k], m + ' unit ' + k);
        }
        function find(u, n, from) {
            for (let k = Math.max(0, from); k + n.length <= u.length; k++) {
                let ok = true;
                for (let j = 0; j < n.length; j++) if (u[k + j] !== n[j]) { ok = false; break; }
                if (ok) return k;
            }
            return -1;
        }
        function findLast(u, n, lim) {
            let r = -1;
            for (let k = 0; k <= lim && k + n.length <= u.length; k++) {
                let ok = true;
                for (let j = 0; j < n.length; j++) if (u[k + j] !== n[j]) { ok = false; break; }
                if (ok) r = k;
            }
            return r;
        }
        const pieces = [[0x61], [0x62], [0xE9], [0x4E2D], [0xD83D, 0xDE00], [0xD800], [0xDC00],
            [0xDBFF, 0xDFFF], [0x7A], [0x20]];
        let seed = 7;
        const rnd = (n) => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) % n;
        for (const size of [5, 20, 300]) {
            const u = [];
            for (let k = 0; k < size; k++) u.push(...pieces[rnd(pieces.length)]);
            const s = String.fromCharCode(...u);
            eqU(s, u, 'whole');
            for (let k = 0; k < u.length; k++) {
                assert(s[k] === String.fromCharCode(u[k]), 'index ' + k);
                assert(s.at(-1 - k) === String.fromCharCode(u[u.length - 1 - k]), 'at ' + k);
                const cp = s.codePointAt(k);
                const pair = u[k] >= 0xD800 && u[k] < 0xDC00 && u[k + 1] >= 0xDC00 && u[k + 1] < 0xE000;
                assert(cp === (pair ? 0x10000 + ((u[k] - 0xD800) << 10) + (u[k + 1] - 0xDC00) : u[k]), 'cp ' + k);
            }
            assert(s[u.length] === undefined && s.charCodeAt(u.length) !== s.charCodeAt(u.length), 'oob');
            for (let t = 0; t < 60; t++) {
                const a = rnd(u.length + 2), b = rnd(u.length + 2);
                eqU(s.slice(a, b), u.slice(a, b), 'slice ' + a + ' ' + b);
                eqU(s.slice(-a, -b || undefined), u.slice(-a, -b || undefined), 'slice- ' + a + ' ' + b);
                eqU(s.substring(a, b), u.slice(Math.min(a, b), Math.max(a, b)), 'substring ' + a + ' ' + b);
                eqU(s.substr(a, b), u.slice(a, a + b), 'substr ' + a + ' ' + b);
                const nl = rnd(4), ns = rnd(u.length);
                const n = u.slice(ns, ns + nl), ndl = String.fromCharCode(...n);
                assert(s.indexOf(ndl, a) === find(u, n, Math.min(a, u.length)), 'indexOf ' + a + ' ' + ns + ' ' + nl);
                assert(s.includes(ndl, a) === (find(u, n, Math.min(a, u.length)) >= 0), 'includes');
                assert(s.lastIndexOf(ndl, a) === findLast(u, n, Math.min(a, u.length)), 'lastIndexOf ' + a + ' ' + ns + ' ' + nl);
                assert(s.lastIndexOf(ndl) === findLast(u, n, u.length), 'lastIndexOf all');
                const e = Math.min(a, u.length);
                assert(s.startsWith(ndl, a) === (find(u.slice(0, e + n.length), n, e) === e), 'startsWith ' + a);
                assert(s.endsWith(ndl, a) === (e >= n.length && find(u, n, e - n.length) === e - n.length), 'endsWith ' + a);
            }
        }
        'passed'
        "#;
        for tier in [
            crate::bytecode::Tier::Interp,
            crate::bytecode::Tier::Bytecode,
        ] {
            let mut engine = crate::Engine::new();
            engine.set_tier(tier);
            engine.set_tier_threshold(0);
            match engine.eval(source, false).unwrap() {
                crate::Completion::Value(v) => assert_eq!(v, "passed", "{tier:?}"),
                crate::Completion::Throw { name, message } => panic!("{tier:?}: {name}: {message}"),
            }
        }
    }
}
