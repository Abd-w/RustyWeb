// Long runs of every kind of frequent operation. The interpreter's handlers jump from one to the
// next (lumen-vm/src/bytecode/chain.rs). Where the compiler made a call of a jump, the stack grows
// with every operation until something leaves the handlers, which happens every 1024 turns of a loop
// at the latest. The loops here are long enough to overflow it before. Run this on an optimized
// build without debug assertions, with LUMEN_VM_JIT=off.
"use strict";
const TURNS = 2500, COPIES = 800;

class Point {
  constructor(x, y) { this.x = x; this.y = y; }
  sum() { return this.x + this.y; }
}
const env = {
  Point,
  has: Object.prototype.hasOwnProperty,
  add: (a, b) => a + b,
  none() {},
  part(a) { let b; if (a) b = a; return b; },
};

// What is set up before the loop, and what the loop does `COPIES` times a turn.
const tests = {
  "moves and constants": ["let a = 1, b = 2, c", "c = a; a = b; b = c; c = 7; c = true; c = null; c = undefined; c = 'x';"],
  "arithmetic": ["let a = 1", "a = a + 1; a = a * 1 - 1; a = a / 1; a = a + i - i;"],
  "bits": ["let a = 1", "a = ((a ^ i) & 0xffff | 1) << 1 >> 1 >>> 0;"],
  "comparisons": ["let a = 1, t, s = 'a', o = {}", "t = i < 5; t = i >= a; t = i === a; t = s !== 'b'; t = o == null; t = !t;"],
  "branches": ["let a = 0", "if (i < 5) a = 1; if (i !== a) a = 2; if (!a) a = 3; a = a ? 4 : 5; a = a && 6;"],
  "strings compared": ["let a = 0, s = ['ab'][0] + 'c', t", "if (s === 'abc') a = 1; t = s < 'b';"],
  "fields": ["const p = new Point(1, 2); let a", "p.x = i; a = p.x; p.y = a; a = p.sum;"],
  "elements": ["const q = [1, 2, 3, 4], o = { k: 1 }; let k = 'k', a", "q[i & 3] = i; a = q[1]; o[k] = a; a = o[k];"],
  "calls": ["const p = new Point(1, 2); let a", "a = add(i, 1); none(); a = part(i); a = p.sum();"],
  "calls of built-in functions": ["const o = { a: 1 }; let a", "a = has.call(o, 'a'); a = o.hasOwnProperty('b'); a = Math.floor(1.5);"],
  "captured names": ["let c = 0; const f = () => c; let a", "c = i; a = c;"],
};
for (const [name, [before, body]] of Object.entries(tests)) {
  const names = Object.keys(env);
  const code = `"use strict"; ${before}; for (let i = 0; i < ${TURNS}; i++) { ${body.repeat(COPIES)} } return 1`;
  if (new Function(...names, code)(...names.map((n) => env[n])) !== 1) throw new Error(name);
  console.log(name);
}
