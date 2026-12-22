# lumen-vm: the shared VM core

Lumen runs several languages (JavaScript in `crates/lumen-js`, Python in `crates/lumen-py`, Luau in
`crates/lumen-luau`). Each engine used to have its own heap, collector, strings, containers,
frames and coroutine machinery. `crates/lumen-vm` is the one implementation of those pieces;
each language keeps only what is its semantics.

Overview and the per-language pages: [architecture.md](architecture.md), [languages/js.md](languages/js.md),
[languages/python.md](languages/python.md), [languages/luau.md](languages/luau.md).

| Shared (`lumen-vm`) | Per language |
|---|---|
| Object heap: `Gc<T>` boxes, slab allocator, refcount header protocol, weak handles, deferred drop, heap counters, per-thread heap state with park/unpark | The object payload type `T` (JS `Object`, Py `Object`, Luau `LuauObj`) and its `GcPayload` impl |
| Cycle collector driver: internal-edge counting, roots, mark with strong / weak / guarded (ephemeron) edges, host weak pass, finalizers with resurrection check, clear + sweep, generational schedule | `CollectHost` impl: side tables, extra roots, finalizer semantics (`__del__`, WeakRef callbacks) |
| Value layout contract and NaN-box packing (`PackSpec`), the JIT layout descriptor | The `Value` enum and its tag table |
| String core: refcounted byte buffer header, in-place append, cons ropes, views, cached hash | Encoding layer: JS UTF-8 + UTF-16 index (`LStr`), Py code-point index, Luau raw bytes |
| Containers: ordered hash map with pluggable hash / eq (slow-path re-entry), dense array storage (packed, holes, f64 mirror), hidden-class shapes generic over key | Which container a language object uses and its semantics (JS props + attributes, Py dict order + version tags, Luau array/hash split + metatables) |
| Execution: frame pool, handler stack + unwind, frame-based suspension (`Coroutine`, `Resume` / `Suspend`), tier state machine, OSR / exit-word protocol, `JitFrame` header, inline-cache pages, shared register bytecode + dispatch loop (`Lang` trait), shared JIT front end for core ops | Compiler to the shared bytecode, extension ops and their handlers, slow paths (coercion, metamethods, dunder protocol), IC state semantics, JIT lowering of extension ops |

`lumen-codegen` stays its own crate (target-neutral SSA IR and backends); `lumen-vm` holds the
VM side of the JIT contract. `lumen-common` stays OS-free algorithms; `lumen-vm` may depend on
it, never the reverse. `lumen-bind` stays the native declaration layer every host implements.

## Decisions

- **One heap design, refcounted.** `Gc<T>` keeps the JS header protocol (`u32` strong, `u16` weak,
  `u16` borrow, sticky saturation) and its slab chunks. Refcount death stays deterministic,
  which Python's `__del__` / weakref semantics need. A traced, generational heap (regions with mark bitmaps, sticky mark bits, card-marking write
  barrier, native handles counted and heap edges uncounted) remains a possible later step; it must
  keep a deterministic-death mode for Python.
- **One payload type per language and heap.** A language with several object kinds uses an enum
  payload (as Py's `Kind`). JS scopes (`Env`) are a second node kind the collector reaches through
  `CollectHost` until they move onto the heap.
- **No shared `Value` enum.** Variant sets differ (JS `Undefined`/`Sym`, Py `NotImplemented`, Luau
  `Vector`). Every language's `Value` follows one layout contract instead: 16 bytes, tag byte at
  offset 0, payload at offset 8 (also on 32-bit hosts), one-word refcounted handles. Packing to
  8-byte NaN-boxed slots is generic over a per-language tag table.
- **One shared bytecode and interpreter loop, extended per language.** A register instruction set
  in `lumen_vm::bytecode`: core ops every language shares (moves, constants, number arithmetic and
  compares with a per-language slow path, jumps, calls / returns / tail calls, closures and
  upvalues, numeric and generic loops, handler push / pop, yield / resume, table get / set with IC
  slots) plus an extension opcode range each language fills with its own ops (JS `typeof` / spread
  / private names, Py `__add__` dispatch / `with` / comprehension helpers, Luau `NAMECALL` /
  `FASTCALL` / metamethod ops). One dispatch loop is generic over a `Lang` trait (value type, slow
  paths, extension-op handler); monomorphized per language so the slow-path calls inline. The
  JIT front end is shared the same way: one translator for core ops, a per-language hook for
  extension ops, all over `lumen-codegen`.
- **Performance gate.** No language may get slower. JS moves onto the shared loop only when its
  benchmarks (`cargo bench -p lumen-js --bench engine`, the v8-v7 / Octane / ARES-6 scripts) are on
  par with the baseline recorded at `54992c94`; until then its current loop stays. Python moves
  when its corpus timings are on par or better. Each step records before / after numbers.
- **Coroutines are frame-based.** `exec::Coroutine` parks frames on the heap (as the JS bytecode
  tier's `VmCoro` and Python generators do). JS's OS-thread `ThreadCoro` stays in `crates/lumen-js`
  as the tree-walker's fallback only.
- **No copies.** Code moves from an engine into `lumen-vm`; the engine then uses it (type aliases
  such as `pub type Gc = lumen_vm::heap::Gc<Object>` keep call sites unchanged). Never leave two
  implementations.

## Modules and their contracts

### `heap`
- `GcBox<T>` (alias `ObjCell<T>`; `repr(C)`: `u32` strong, `u16` weak with `WEAK_FLAG`, `u16`
  borrow, then `T` at offset 8), `Gc<T>` (one pointer, `Clone` = strong increment),
  `WeakGc<T>`, `Ref` / `RefMut` with the borrow state in the header, `BorrowError`,
  `BorrowMutError`. Strong and weak counts saturate (sticky). `GcBox::<T>::VALUE_OFFSET` /
  `STRONG_OFFSET` / `WEAK_OFFSET` / `BORROW_OFFSET` are the JIT layout constants; JS pins them
  with `const` assertions.
- `unsafe trait GcPayload: Sized + 'static`:
  - `fn trace<V: Visitor<Self>>(&self, from, limit, v) -> Option<usize>`: report edges at
    positions `from..from + limit` (head edges at `from == 0`), typed `strong` / `weak` /
    `guarded(target, guard)` (the edge kinds of `lumen_common::cycle::Edge`) or `reach`
    (uncounted, keeps the target reachable: JS's promise resolver pair). Returns where to resume,
    so a huge payload is marked in bounded steps. `Visitor` is monomorphized per phase.
  - `fn clear(&mut self)`: drop the payload's references (the object is garbage).
  - `fn sweep_weak(&mut self, is_garbage)`: drop weak / guarded edges into the garbage.
  - `clear_box` / `sweep_weak_box`: how the collector reaches those two from a box (default: a
    mutable borrow). A `SharedPayload` overrides them to work through interior mutability.
  - `SLOT_SIZES` / `SLOT_ALIGN`: slot classes with inline tails (JS: inline property / element
    slots; default: the bare box only). Checked at compile time.
  - `unsafe fn drop_in_box` (JS fast teardown) and `LAST_BUT_ONE` + `unsafe fn last_but_one`
    (called as a box carrying `WEAK_FLAG` drops to one strong reference: JS's `FN_PAIR_FLAG`).
  - `SCRATCH_OFFSET`: where the payload keeps the collector's `GcScratch` word. The scratch is
    owned and typed by `lumen-vm` but sits in the payload's padding: the header is the 8-byte
    JIT contract (value at offset 8), and a field after the payload would cost 8 bytes per JS
    object.
- `unsafe trait SharedPayload`: a payload only ever accessed shared (every mutable field a
  `Cell` / `RefCell`; Python's `Object`). Its boxes hand out `&T` without borrow-flag traffic
  (`GcBox::get`), the way `Rc<T>` does; the contract is that nothing borrows such a box mutably
  (`Gc::get_mut`, which needs the sole handle, stays allowed). `GcBox::get_mut` reaches the payload
  of an exclusively borrowed box.
- `Heap<T>`: the slab (256 KiB size-aligned chunks, one class-wide free list per slot class,
  trim / release, Windows reserve / commit, `absorb`, live enumeration, purge after refcount
  frees) and its `RealmCounters` (`LiveCount`, chunks, coroutine time; `HeapStats` reads them
  from any thread). `unsafe fn new`: a heap must not move once it allocated.
- `thread_state!`: declares the per-thread binding of a language's heap state type (`with`,
  `try_with` (never creates a state: for destructors), `take` / `put` so Python can move it with
  the GIL, `swap` so JS coroutine workers enter their driver's heap, `handle`, `alive`).
- Deferred drop: bounded recursion depth, one pending queue for every payload type. Below the
  nesting limit (64) an object is torn down in place the moment its count reaches zero, so
  refcount death stays deterministic (Python's `__del__` / weakref-callback timing); only a
  teardown nested deeper is queued and runs as the outermost drop returns.

### `collect`
- `fn collect<T: GcPayload, H: CollectHost<T>>(heap: &Heap<T>, host: &mut H) -> Stats`: the whole
  heap. `fn collect_set(heap, set: &mut Vec<Gc<T>>, host) -> Stats`: the same phases over an
  explicit candidate set (scratch bit `in set`; references from outside the set count as
  external, nothing outside is traced or touched), leaving the survivors in `set`; the heap is
  not trimmed. Cost is proportional to the set, which is what young generations need.
- Phases: count internal edges over every live box (scratch in the box), roots
  (`strong > internal`, plus `host.extra_roots`), mark (strong edges; guarded edges once their
  guard is marked; weak edges never; host node kinds through `mark_step` and conditional edges
  through `fixpoint`, to a fixpoint), `host.weak_pass`, hold the garbage, `sweep_weak` on
  reachable weak holders, finalizers (`host.finalize(garbage)` when `H::FINALIZES`, then a
  resurrection recheck over payload edges), `retain` (the host keeps some garbage uncleared:
  Python's `gc.garbage` under `DEBUG_SAVEALL`), `evict_all` / `evict`, clear every garbage
  payload while holding it, drop, trim. `Stats { marked, garbage, resurrected, retained }`.
- `CollectHost<T>` (every hook optional): `count_node` / `extra_edges` (side tables, JS
  scopes), `extra_roots`, `trace_node`, `mark_step`, `fixpoint`, `weak_pass`, `finalize`,
  `retain`, `evict_all`, `evict`, `after_clear`, `after_drop`, `after_sweep`, `reset_scratch`,
  `record_parents`. `Counter` / `Marker` are the visitors a host feeds edges to.
- `collect::generations`: CPython's generational layer, generic over a `Generational` payload
  (a `GenSlot` field: list index, generation, tracking sequence number, a spare flag byte).
  `Generations<T>` keeps the lists of generations 0-2 and the permanent one (raw box pointers;
  a payload untracks in its `Drop`), the allocation-count schedule of
  `lumen_common::cycle::Generations` (counts, thresholds, long-lived heuristic, per-generation
  stats), `track` / `untrack` / `freed`, `members`, `freeze` / `unfreeze`, enable / due /
  re-entry flags, and `collect(heap, gen, host, keep)`: generations `0..=gen` as one
  `collect_set`, survivors promoted, young collections never walk the old heap. Python's `gc`
  module is a thin layer over it.

### `value`
- `ValueLayout` contract (size 16, tag offset 0, payload offset 8) with compile-time checks a
  language applies to its own enum.
- `PackSpec` (per-language tag table) and `Packed<P>` (8-byte NaN box, canonical NaN, 48-bit
  payload, handle words taken / cloned / dropped through the spec).
- `ObjectLayout` / JIT layout descriptor struct: offsets a language exports for its JIT front end.

### `numeric`

`Extremum` implements two min/max rules. `ieee_f32` and `ieee_f64` propagate NaNs and
order negative zero before positive zero. `ordered` retains the first value on a tie
or unordered comparison. `ordered_args` uses that rule on homogeneous primitive integers
or floats. Each language owns coercion, argument validation and fallback comparisons.

### `string`
- `StrCore`: one-pointer refcounted header (`strong`, `len`, `cap` + flag bits) followed by bytes;
  in-place append when unique, cons ropes (lazy flatten, iterative drop), views of large roots with
  compaction, cached hash, ASCII hint. No encoding assumptions.
- Encoding layers on top: `Utf8` (valid UTF-8 with `lumen_common::smuggle` surrogates; JS adds its
  UTF-16 unit index, Python its code-point index), `Bytes` (Luau, arbitrary bytes).
- Header offsets for the JIT.

### `table`
- `OrderedMap<K, V>`: insertion-ordered compact hash map (entries + index, tombstones, linear scan
  for small maps), hash supplied by the caller, equality through a callback that may return
  "needs slow comparison" candidates (Python `__eq__` re-entry), cursor-based iteration that
  survives removal of the current entry (Lua `next`).
- `DenseArray<S>`: packed slots, holes, f64 numeric mirror (from JS `DenseBuffers` / `PackedVec`).
- `Shapes<K>`: hidden-class transition tree with index above a threshold and owned mode (from JS
  `props/shapes.rs`), generic over the key type.
- Small thin vectors (`EntryVec`, inline / shared / owned modes) if a second user needs them.

### `exec`
- `Pool<T, CAP>` / `FramePool<V>` (pooled slot and stack buffers), `Handler` (`catch_pc`,
  `stack_depth`; for a register VM the register / call-info level of a protected call),
  `HandlerStack`, and `unwind(frames, exc) -> Result<catch_pc, exc>` over the language's
  `FrameOps` view of its frame stack (`SingleFrame` for one stack-VM frame).
- `Coroutine<F>` state machine (`Created` / `Suspended` / `Running` / `Done`, frame kept in place
  while it runs), `Resume<V>` / `Suspend<V>`, `Body` (deliver a signal → run with a pending
  throw, or finish unrun; release), `begin` / `park` / `finish` for drivers that move the frame
  out, and `Resumable`, the driver contract every coroutine kind implements.
- `tier`: `TierCounters` (call / backedge counters, `FS_*` states, generation), thresholds and
  `MAX_COMPILES`, `note_deopt`, `Starvation` backoff, `CompileSlot` (background compile result),
  `Eviction` epochs and pins; exit-word codec (`exit`, `exit_kind`, `exit_pc`), `STATUS_*`,
  `SAFEPOINT_BUDGET`, and the `repr(C)` `JitFrame<V, H, C, T>` header with the language's tail `T`.
- `IcPages<S, WAYS>`: lazily allocated per-site cache pages, way stepping and LRU insert, generic
  over an `IcSlot` state.
- `depth_ceiling` / `over_depth`: the call-depth guard over `lumen_common::stack`.

### `bytecode`

The interpreter groups mixed `LoadK` and `Move` runs and enters a following `Call` or
32-bit integer operation directly. It also chains fast extension instructions and a
conditional branch. After a numeric loop backedge it can execute an `Add` at the header
immediately after the tier and polling checks. Breakpoint words end a run. A failed fast instruction
resumes normal dispatch at that instruction. Run
`LUMEN_VM_JIT=off cargo bench -p lumen-vm --bench bytecode` to measure interpreted calls.

- **Typed arithmetic.** A front end passes the current operand types to
  `op::RegType::binary`. Equal operand types select single-word instructions for add,
  subtract, multiply, divide and remainder on i32, i64, f32 or f64. The instruction carries
  a hint that applies only at that pc. The VM checks tags on entry and keeps the last
  result in a scalar register for the next operation of the same type. Each instruction
  also commits its result to the frame for debuggers, branches and exceptions. Languages
  opt in with `Lang::TYPED_ARITH` and supply any narrow numeric accessors they support.
  Mixed operands and integer exceptions retain the language's usual arithmetic semantics.
- **Leaf inlining.** For a statically resolved target, `Builder::inline_leaf` remaps
  arguments, constants and temporary registers into the caller. It stages the whole rewrite
  before publishing it. A front end provides a scratch range, a description of its
  relocatable extension operands (`LeafOp`) and proof that eliding the call is allowed.
  Unsupported bodies, branches, argument writes and insufficient scratch space leave
  the caller unchanged. CIL uses it for simple expressions and value constructors.
  Virtual dispatch, debugging, class initialization and explicit no-inline flags constrain
  which calls the translator can substitute.

- **Encoding** (`op`, `insn`): 32-bit words, opcode in the low byte; formats `Abc` (8-bit `A`,
  `B`, `C`), `Ad` (signed 16-bit `D`), `E` (signed 24-bit). Large operands take extra words:
  `LoadKX` (32-bit constant), `JumpX` (24-bit offset), and the keyed ops (`GetField`, `SetField`,
  `Method`, `GetGlobal`, `SetGlobal`), whose aux word is `k | ic << 16`, or two words (`k`,
  `ic`) when `C == 1`. Compare-and-jumps carry the second register and a negate bit
  (`CMP_NEGATE`) in an aux word. `NewClosure` is followed by one `Capture` word per upvalue
  (`CAPTURE_REG` / `CAPTURE_UPVAL`). Branch offsets are relative to the next instruction.
  Opcodes `0..Op::COUNT` are core, `EXT_BASE (128)..=255` the language's (`Lang::ext_len` gives
  their length).
- **Core ops**: `Nop Move LoadNil LoadBool LoadInt LoadK LoadKX`; `GetUpval GetUpvalCell
  SetUpvalCell NewCell GetCell SetCell NewClosure Capture`; `GetGlobal SetGlobal GetIndex SetIndex
  GetField SetField Method`; `Add Sub Mul Div IDiv Mod Pow` and their `…K` constant forms, `Neg Not
  Len Concat`; `Eq Ne Lt Le Gt Ge` (value results); `Jump JumpBack JumpX JumpIf JumpIfNot
  JumpIfEq JumpIfNe JumpIfLt JumpIfLe JumpIfGt JumpIfGe`; `Call TailCall Return Varargs`
  (Lua conventions: `B == 0` / `C == 0` mean "up to the top" / "all results"); `ForNPrep
  ForNLoop ForGenPrep ForGenCall ForGenLoop`; `PushHandler PopHandler`; `Yield`; `MoveFrom MoveTo`
  (`R(A) = R(aux)` / `R(aux) = R(A)`, the wide register forms below).
  Every comparison is its own op, since languages differ in how `>` relates to `<` and `!=`
  to `==`. `OpInfo` (format, aux, `flags::{JUMP, TERM, BACK, IC, CALL, SLOW}`) describes each.
- **Locals and closures**: registers are locals; a captured-and-assigned local lives in a cell
  (`NewCell` at its declaration, so each loop iteration gets a fresh one; `GetCell` / `SetCell`
  in its own frame, `GetUpvalCell` / `SetUpvalCell` in closures). Locals captured but never
  assigned are captured by value. Cells and function objects are language values
  (`Lang::new_cell`, `Lang::new_closure`) so the language's collector traces them; the
  function object embeds `Closure<L> { proto, upvals }`.
- **`Proto<L>`**: `code`, `consts`, child `protos`, `lines` (`(pc, line)` runs, `line_at`),
  `ics: IcPages<L::Ic, IC_WAYS>` (slot `s` owns cells `s * IC_WAYS..`; `Proto::ic(s)` is its
  first way), `tier: TierCounters`, `jit: ProtoJit` (native code and its compile / deopt
  bookkeeping), `nparams`, `vararg`, `max_stack`, `nupvals`, `name`,
  `data: L::ProtoData`. Only `Builder::finish` makes one, after verifying every register,
  constant, upvalue, child and IC operand, every branch target (instruction starts are kept as
  a bitmap) and that code cannot run off its end: the loop reads operands unchecked.
  `Builder` emits words (`abc`, `ad`, `ext`, `aux`, `load_k`, `load_int`, `keyed` (numbers IC
  slots in order), `closure`, `jump` / `cmp_jump` / `jump_far` + `patch` / `here`, `jump_to`) and
  computes `max_stack`.
- **Wide registers**: operands are bytes, but a frame may have up to `MAX_REGS` (65535)
  registers (`Proto::max_stack` is a `u16`; `Builder::reserve_wide`, `Builder::local_wide`
  and `LocalVar::reg` take `u16`). Registers 256 and up are reached only through `MoveFrom`
  / `MoveTo`, whose aux word names the wide register; a front end keeps its operand stack
  and hot locals low and moves the rest through them, so ordinary code pays nothing. The JIT
  declines prototypes with more than 256 registers.
- **JIT-facing decoder**: `decode::<L>(code, pc) -> Insn` (word, aux words, length; `a/b/c/d/e`,
  `k`, `ic`, `target(pc)`), `Proto::insns()` iterator, `Proto::insn`, `is_start`, `insn_start`,
  `disassemble`, `Op::info`.
- **`trait Lang`**: `type Value: VmValue + Clone + Default` (default = nil), `type Ic: IcSlot`,
  `type ProtoData`, `const HAS_INT`. Fast hooks (borrowed operands, no thread, inlined): `num`,
  `int`, `from_num`, `from_int`, `from_bool`, `is_nil`, `trivial` (no drop glue, bit copy: lets
  the loop skip per-tag drop / clone code), `truthy`, `arith_num` (default: Lua semantics),
  `arith_int`, `compare_fast`, `len_fast`, `get_index_fast`, `set_index_fast`, `get_field_fast`,
  `set_field_fast`, `get_method_fast`, `get_global_fast`, `set_global_fast`, `cell_get`,
  `cell_set`, `callee` (`Closure` / `Native` / `Other`). Slow hooks (thread + owned operands,
  may re-enter the VM through `call`): `arith_slow`, `neg_slow`, `compare_slow`,
  `compare_truth_slow`, `truthy_slow`, `len_slow`, `concat`, `get/set_index_slow`,
  `get/set_field_slow`, `get_method_slow`, `get/set_global_slow`, `call_native` (arguments via
  `Thread::args`, results pushed, `NativeRet::Return(n)` / `Yield(n)`), `call_other`
  (`__call` / `__call__`: `CallOther::Return(n)` or rewrite the window and `Retry`),
  `iter_prep` / `iter_next` (generic `for` fast paths; `IterStep::Call` falls back to calling
  the generator), `ext` (`ExtCtx` → `ExtFlow::{Next, Jump, Suspend}`), `vm_error(VmError)`,
  `throw_at(exc, Site)` (once where raised, once per caller frame passed: positions,
  tracebacks), `catchable`, `throw_event` (the debugger's exception event of a raised throw: `Some(uncaught)` or `None`\n  to stay silent), `hot_entry` / `hot_backedge` (tier hooks of languages without `JIT`),
  `frame_pool`; JIT description: `JIT`, `JIT_TABLE`, `jit_mode`, `jit_ext`, `jit_helper` (see `jit` below). Defaulted
  hooks a language may override: `get/set_global_fast_in` / `_slow_in` and `new_closure_in`
  (per-closure environments, `getfenv`/`setfenv`), `for_coerce` (numeric `for` operands that
  convert to numbers), `gc_step` (a collection point after allocating stores: `Concat`,
  `NewClosure`). `Thread` exposes `FrameInfo { closure, func, base, handlers, .. }` (`handlers`: where the frame's handlers start in `handler_stack()`), `yieldable`, `nest`,
  `deliver_resume`, `catcher` (the handler a throw would land in) and `clear_above_top`.
- **Execution**: `Thread<L>` is one register stack (a callee's registers start right after its
  arguments, so calls copy nothing), the frame stack, `exec::HandlerStack`, and the coroutine
  transfer state. `call(lang, th, f, args) -> Rets` (and `call1`) runs a call to completion,
  re-entrantly from natives and slow hooks; `run(lang, th, pending)` resumes a parked thread;
  `coroutine(lang, f, args) -> exec::Coroutine<Thread<L>>` (`Thread` implements `exec::Body`; a
  coroutine parks its whole frame stack; `Thread::out` / `extra_mut` carry multiple yielded /
  resume values). The dispatch loop (`run::dispatch`, monomorphized per `Lang`) keeps the
  instruction pointer, register pointer, constants and closure in locals, switches frames for
  bytecode calls without native recursion, inlines fast paths, and sends every slow path through
  a `#[cold]` wrapper. Each op's semantics (fast hook, then slow hook with the frame's pc saved and
  the registers reloaded) live once in `bytecode/step.rs` as `#[inline(always)]` functions that
  both the loop and the JIT's helpers call; the loop only adds its control flow (the arithmetic
  and compare-jump fast paths leave their arm directly, which the loop's register allocation
  needs). The thread's register, frame and handler stacks are `bytecode::stack::Stack` (a `Vec`
  with its pointer, length and capacity at fixed offsets), so native code pushes and pops frames. Throws unwind through `exec::unwind` (`Handler { catch_pc, stack_depth:
  the catch register }`); the frame depth is guarded by `exec::over_depth` and reentry by
  `exec::depth_ceiling`; `TierCounters::entry_due` / `backedge_due` run at frame entry and at
  `JumpBack` / `ForNLoop` / `ForGenLoop`.
- **Interpreter dispatch** groups adjacent moves, constant loads and fast extension instructions.
  The loop executes each instruction in order and still stops at individual breakpoints.
  `Lang::ext_fast_for` gives the language access to runtime state. It defaults to `ext_fast`.
  Declining an instruction must leave all state unchanged for the slow path.
- **Virtual calls** can use `exec::VirtualCache` to cache resolved method handles across call
  sites in one runtime. Each hit checks both the selector and receiver identity. If method
  tables can change, include a version in the receiver key or clear the cache before changes.
  The CIL adapter caches method IDs and whether the receiver needs unboxing. It reads the
  current callable on every hit so host rebinding takes effect immediately.
- **Performance** (toy language of `crates/lumen-vm/tests/support/toy.rs`, `cargo bench -p
  lumen-vm --bench bytecode --profile fast`, against `crates/lumen-js` at `--profile fast` with
  `LUMEN_NO_JIT=1` on the same programs, Windows x86-64): fib(30) 105 ms vs 225-231 ms; a 10M-turn
  numeric loop 44 ms vs 124-130 ms; 1M closure calls 50 ms vs 93 ms. With the shared JIT (default
  tier-up, OSR into the loop) the numeric loop runs in 10 ms (JS JIT: 9 ms), fib(30) in 39-41 ms
  (JS JIT: 46 ms) and the closure calls in 14-15 ms (JS JIT: 5 ms) with direct native calls.
  Luau (`lumen-luau` CLI, `fast`, against upstream `luau`, Release build, interpreter): fib(30)
  38 ms vs 39 ms, a 10M-turn numeric loop 16 ms vs 44 ms, 1M closure calls 14 ms vs 15 ms; with inline
  tables a 1M-element array fill and sum runs in 18 ms (upstream 17.5 ms, interpreter 34 ms), a
  200k string-key loop in 89-98 ms (upstream 111-123 ms) and string building in 72 ms (upstream
  92-97 ms; paired runs on a loaded machine).
- **`jit`**: the shared JIT front end, generic over `Lang` (nothing on the interpreter's fast
  path is dynamic: a language without `Lang::JIT` compiles the old hooks in and nothing else).
  - *Language contract.* `Lang::JIT: Option<JitSpec>` describes the value layout as native code
    sees it: `num_tag` / `nil_tag`, the `trivial` tag mask (bit copies, no drop), per-tag
    truthiness (`Truth::{True, False, Bool, Nonzero, NonzeroNotNan, Slow}`), the arithmetic ops
    that are plain IEEE operations on two numbers (`ieee`; the rest call `arith_num` through a
    helper and deopt when it declines), inline reference counting of shared handles (`RcSpec`:
    tag mask, count offset and width, sticky maximum), inline cell reads (`CellSpec`: tag and
    value offset), direct calls (`CallSpec`: the function tag, an optional kind byte and the
    offset from a handle to its `Closure`) and the integer tag of `HAS_INT` languages (`int_tag`). `Lang::jit_ext(insn) -> ExtJit` lowers an extension op as a helper call
    running `Lang::ext` (`Call { writes, branch }`) or exits to the interpreter (`Deopt`, the
    default); `Lang::jit_helper(op)` may keep a core op's slow path out of native code;
    `Lang::jit_mode()` picks `JitMode::{Off, On, Eager, Background}` (default:
    `LUMEN_VM_JIT=0|off|eager|background`). `LUMEN_VM_JIT_DUMP=1` prints each optimized IR
    function; `LUMEN_VM_JIT_DUMP=<dir>` writes its IR, host machine code and wasm module for
    `cargo run -p lumen-codegen --example jitdis` (see `docs/jit-notes/asm-audit.md`).
  - *Translation* (`jit/analyze.rs`, `jit/translate.rs`): one IR function per `Proto`, entered
    at pc 0 or at any loop header (OSR; `JitFrame::resume` picks the entry). A forward analysis
    over the native control flow assigns kinds per web: every register write is a value (and so
    is each register live at an entry), values that meet at a block start where the register is
    live are joined (union-find), and each web gets one kind from a fixpoint: `Num` (unboxed
    `f64` in an SSA variable), `Int` (unboxed `i64`, `HAS_INT` languages), `Bool` (unboxed
    `i32`) or `Boxed` (lives in its stack slot). A register can so be a number in one loop and an
    object elsewhere (stack-VM temporaries). Prototypes with handlers use one web per register.
    A slot that may still own a value (a dirty-slot dataflow) is released at its first unboxed
    write, and entries release the stale slots of registers unboxed later (`entry_drop`). Exits
    write back the unboxed registers live at the exit pc through one shared tail per register
    signature. Integer `+ - *` check overflow and exit
    at the op on overflow (the interpreter then takes the language's slow path, e.g. promotion);
    integer compares and numeric `for` loops stay in integers. Kinds are seeded from the registers' values when the compile starts, so a loop's
    accumulators and counters stay in machine registers. Each entry guards its live unboxed
    registers' tags (`EXIT_ENTRY_FAIL` when one is not as compiled: repeated failures widen
    those registers to `Boxed` in the next compile). Numeric ops on boxed operands guard their
    tags and exit at the op's exact pc (`EXIT_RESUME`): the interpreter runs the op again and
    continues, and `exec::tier::note_deopt` past `DEOPT_LIMIT` widens that pc to the generic
    path in a recompile (at most `MAX_COMPILES`, then the prototype stays interpreted). Moves
    and loads copy trivial values and bump reference counts inline; everything else core
    (`h_op`: tables, globals, upvalue cells, concat, slow arithmetic and compares, handlers)
    runs the interpreter's own semantics in a helper (`h_one::<OP>` for the common table, global
    and length ops, `h_op` for the rest). A loop that leaves native code on every iteration
    (an exit no earlier branch of the loop skips, such as a generator's `yield`) gets no OSR
    entry (`analyze::exits_each_iteration`), and `TierCounters::has_code` is only set when some
    loop has one, so its backward jumps stay on the interpreter's fast path. The outermost
    frame of a thread (a call from native code: a callback, `__init__` from a type call, a
    generator body) running a function of at most `SHORT_ENTRY` code words without loop
    entries is interpreted (not under JitMode::Eager): it returns before native code would pay for its entry and exit,
    and the calls it makes enter native code as usual.
  - *Inline tables* (`translate/table.rs`). `Lang::JIT_TABLE: Option<TableSpec>` (a separate
    constant, so languages without it are untouched) describes a language's tables to native
    code: the table tag, the handle box's borrow state (`GcBox::BORROW_OFFSET`: reads need no
    mutable borrow, writes no borrow at all), fields that must be zero for an inline write
    (`write_ok`: metatable, frozen flag) and for a read that finds nothing to yield the empty
    value (`miss_ok`: metatable), the array part (`ArraySpec`: a `table::PackedVec` of NaN-boxed
    words at an offset, the key of element 0, and `PackFns::of::<P>()` for the `PackSpec`) and
    `Len` (`LenSpec`: zero fields and a leaf `len(handle) -> i64`, negative to decline).
    `GetIndex` / `SetIndex` whose key is a number with an integral value (or an integer) inside
    the array part run inline: tag, key, bounds, borrow and zero-field guards, then the element
    read or written as a word. Numbers, the hole, booleans and counted handles whose `by_tag`
    word is their own convert inline (handles counted inline); anything else (vectors, light
    userdata) goes through the encoding's leaf `pack` / `unpack`, and a replaced word that owns
    something is released by its leaf `release` after the store. A written hole or handle
    clears the vector's `plain` / `flat` proofs (`PACKED_PLAIN`, `PACKED_FLAT`). Any failed
    guard runs the op's helper, which has the interpreter's semantics (metamethods, growth,
    hash keys, errors), and nothing is written before the last guard. `GetField` / `SetField`
    with a constant key whose value is a counted handle use `FieldSpec`: the table's entry
    vector (data pointer and length words, `vec_layout()` measures a `Vec`), entry size and key
    / value offsets; the site's first cache cell (a `u32`) names entry `k + 1`, and an entry
    whose key is bit for bit the constant is a hit. The value is copied (counted inline) or
    replaced (the old one released inline, its last reference by `h_drop_words`), and a write
    zeroes `write_clear` (Luau: the known-absent metamethod bits). Luau interns the string
    constants of each chunk it loads, so the caches hit across its functions.
  - *Language-emitted access.* For objects `TableSpec` does not describe, `Lang::JIT_ELEM:
    Option<ElemSpec>` (an IR emitter for numeric-key reads returning the element's word, and
    optionally for number stores) and `Lang::JIT_FIELD: Option<IcFieldSpec<Lang::Ic>>` (IR
    emitters over the site's `IC_WAYS` cache cells: `get` returns the word of the field a
    `GetField` resolves, `set` (`FieldSet`) stores a number over an existing field (`num`) or
    appends the field a creation cache records (`create`); between the two a store of any value
    over an existing field goes through `JIT_SLOT_FIELD` (below), `num` (`FieldNum`) computes a number from the receiver;
    each returns `None` / `false`, emitting nothing, when the cache has nothing to inline) hand the fast path to the language; every
    guard branches to the op's helper. A read word is converted inline: numbers, booleans,
    payload-free tags and counted handles (`by_tag` reversed, the count taken inline), the rest
    through `PackFns::unpack`. A creation store packs the register without a helper
    (`word_borrowed`) and takes the reference only after the emitter's last guard.
  - *Language slots.* `SlotSpec<Lang::Ic>` is one spec for memory a language finds from a
    site's cache and native code reads or overwrites in place: `get` / `set` emitters
    `(fb, cells, name, obj, miss) -> address` emit the guards from the site's `IC_WAYS` cells
    and return the address of the value, and `layout` says how it is held:
    `SlotLayout::Word(PackFns)` (one NaN-boxed word: JS own properties) or `SlotLayout::Value`
    (a 16-byte `Lang::Value`: Python dict entries); `class` is the alias class of word loads and
    stores (JS: its value class, so a store keeps the object's structure known). `Lang::JIT_SLOT_FIELD` serves `GetField` /
    `SetField` (`obj`: the receiver's slot), `Lang::JIT_SLOT_GLOBAL` serves `GetGlobal` (`obj`:
    the closure's upvalue array). One translator path loads and stores both layouts: a word
    read converts like any table word, a word store packs the register and releases the old
    word through the encoding; a value is copied (counted inline), and a value store first checks
    that the old value is trivial or a counted handle that is not its last reference, writes the
    register (a boxed handle counted inline), then drops the old count, so nothing runs code
    inline.
  - *Fast-hook leaves.* With `Lang::JIT_FAST_HOOKS` the generic path of `GetIndex`,
    `SetIndex`, `GetField`, `SetField`, `Method` and `GetGlobal` first calls
    `helpers::h_fast::<L, OP>`, which runs the language's `*_fast` hook (no code runs, so
    only the op's own operands are written back); only a miss writes every register back and
    runs the op's helper.
  - *Integer feedback.* In languages with `JitSpec::int_tag`, arithmetic whose register
    operands hold integers when a compile starts speculates on integers (`analyze::int_seeds`).
    A number guess (a typed read, a numeric op on boxed operands) whose guard keeps failing on
    integers is not widened: its pc and its reader go to `ProtoJit::int_pcs` and the
    recompile speculates on integers there, guarding boxed operands to hold integers (a failing
    integer guess widens as before). Numeric `for` loops whose limit or step is boxed next to
    an integer one run as integer loops, and compares (value results and compare-and-jumps) of
    integer and boxed registers compare integers inline when the boxed ones hold integers, then
    numbers when both are boxed.
  - *Numbers kept as integers* (`JitSpec::num_ints`, for a language whose numbers are all
    floats). `Kind::Int` is then an I64 holding an exact integer of magnitude at most 2^53,
    never negative zero, written back as a float. Registers that feed an element index or an
    `ExtJit::Int32` operand, directly or through `+`/`-`/constant `*`
    (`analyze::int_wanted`), enter as integers when they hold one; `ExtJit::Int32` results
    and integral constants are integers. An instruction that does not read integers gets its
    operands converted first (`Tr::ints_as_nums`), and a product of two registers is always a
    float product. Integer arithmetic checks the range (and zero for `Neg` and `MulK`) unless
    the range analysis (`Analysis::int_safe`: per-web bounds, widened, checked by the loop
    entry guards in `entry_ints`) proves it; a failing check adds the pc to
    `ProtoJit::num_pcs`, a failing entry guard the register to `num_regs`, and the recompile
    uses floats there. ToInt32 of a float is the low bits of its saturating truncation; only a
    saturated value takes the modular reduction, in a cold block.
  - *Typed reads.* A `GetIndex` / `GetField` whose value the next reader consumes as a number
    (`analyze::num_reader`) gets the `Num` kind; native code exits after the read on anything
    else and the read and its reader are widened. With `Lang::KIND_FEEDBACK` the interpreter
    records per read what it produced (`ProtoJit::fb`, one byte per code word) and a read that
    produced a non-number is not speculated on; one that only produced numbers is typed as a
    number whatever consumes it.
  - *Callees run in place.* With `Lang::CALL_FEEDBACK` the interpreter records the prototype
    each call instruction entered (`ProtoJit::note_callee`; one prototype per site, held
    weakly). A direct call whose bound way names that prototype, at a site the language
    allows (`FrameLeaves::inline`: a bit of a bound word), evaluates the callee's body on the
    caller's registers without a frame (`translate/inline.rs`): at most `MAX_WORDS` code
    words of moves, number constants, `GetField` / `GetIndex` through `JIT_FIELD` /
    `JIT_ELEM` (the callee's own cache cells), `ExtJit::LeafRead` reads, number arithmetic
    and comparisons, `ExtJit::Equal`, forward jumps (each path evaluated separately up to
    `MAX_BRANCHES`, so no values merge) and one number `SetField` right before the
    `Return`. `Lang::jit_entry_reg` says what each callee register holds at entry (an
    argument, the receiver, nil). Nothing is written before the body's last guard, so every
    guard — another callee, a cache miss, a non-number operand, a hole — branches to the real
    call, which starts over; there is no deopt state. Callees that call, loop, allocate or
    run other extension ops are called for real.
  - *Call-site caches and frame leaves.* With `Lang::JIT_FRAME: Option<FrameLeaves>` each
    direct `Call` owns `CALL_WAYS` (4) `CallCell`s: the callee's handle word (pinned by a
    clone), its closure, `Lang::jit_bind`'s `CALL_WORDS` words and the value of
    `*Lang::jit_call_epoch()` when bound. A callee whose word is in a way skips the resolve;
    `h_bind` binds a way otherwise (round-robin, at most `CALL_REBINDS` times per site). After
    the inline frame push a bound call runs `FrameLeaves::enter(lang, words, regs, nargs)` in
    place of `Lang::frame_enter`, and a native return runs `FrameLeaves::leave(lang, regs,
    ret)` in place of `frame_leave`; either declines (nonzero, nothing changed) to the generic
    path. `ExtJit::LeafBranch`'s leaf may return 2: done, and take the branch. The op's
    helper runs right after a leaf declines, so a leaf may also decline after doing work the
    helper finishes (an error it parked), and run code that leaves the thread's slots alone
    (see `ExtLeaf`). An
    `ExtJit::Store` whose inline store misses (or has none) tries `ExtStore::leaf` before the
    helper.
  - *Equality by tags.* `Lang::JIT_EQ: Option<EqSpec>` describes what `Lang::equals` decides
    from tags and payload words: tags compared by payload (`identity`), tags whose values are
    all equal (`unit`), tags never equal to another tag (`distinct`). `JumpIfEq` /
    `JumpIfNe` of two boxed registers test such pairs inline after the number path
    (`Tr::equal_by_tags`, sharing `equal_payloads` with `ExtJit::Equal`); other pairs take
    `h_cmp`. In languages with an integer tag this runs after the integer and number tests.
  - *Checked moves (TDZ).* A language marks a read that may hit a hole (JS: a `let` read before
    its initialization) as `ExtJit::Move { dst, src, deny }`. `analyze::checked_moves_proven` runs a
    forward may-hold-a-hole dataflow over the native-reachable code: the registers some checked
    move reads start as holes at pc 0, a `LoadK` of a constant with a denied tag (JS: the TDZ
    marker) and an extension op writing such a register make one, a plain `Move` copies the state,
    and any other write clears it. A checked move whose source cannot be a hole on any path loses
    its tag test (`Analysis::move_init`): `let i = 0; for (...) i++` reads `i` unchecked, and
    JS `UpdateLocal` on a TDZ-able slot translates to a checked read plus `AddK` / `SubK` like
    any other slot, so the slot stays unboxed. A read some path reaches before a store keeps its
    check (a real TDZ read throws). A loop entry cannot know the frame: it tests the boxed tracked
    registers live at the header for a denied tag (`Analysis::entry_holes`) and fails the entry
    on one, so the loop body sees them as initialized. The contract: only constants and extension
    ops produce a denied tag, and an extension op writes one only into a register its checked
    moves read.
  - *32-bit integers.* `Lang::JIT_I32: Option<u8>` names a tag of trivial values holding an
    `i32` at the payload offset (C#'s `int32`, next to its `int64` integer tag). They stay
    boxed, and native code works on their slots: truthiness and compare-and-jumps of two boxed
    registers test the tag and compare the `i32`s inline (before the integer and number paths),
    `ExtJit::ToNum` converts them, and `ExtJit::I32 { op: I32Op, dst, x, y, leaf }` computes
    wrapping `+ - *`, bit operations, shifts (count modulo 32), signed and unsigned quotients
    and remainders (a zero divisor or `MIN / -1` takes the slow path) and compares (1 / 0) of
    two such registers, writing the result's tag and sign-extended payload. Any other operands
    run the optional leaf, then the op's helper.
  - *Fast returns and the top.* A fast return leaves `Thread::top` just above its results,
    as the interpreter's return does. A native call in the callee had left it above the
    caller's extent, which sent the caller's own return through the interpreter.
  - *Loose equality.* `ExtJit::Equal` also compares unboxed numbers and booleans inline, with
    each other or with a boxed operand (same tag: by payload; an `alike` tag: unequal). `ExtJit::Leaf { writes, leaf }` runs an extension op through a
    language leaf first (`ExtLeaf`: `leaf(lang, proto, pc, slots) -> u32`, registers synced to
    their slots, no helper set-up; 0 = done, its writes stored as boxed values; nonzero = the full
    `Call` path runs the op), for cache hits such as JS binding reads. `ExtJit::Equal` (equal tags compare by payload for an
    `identity` tag set, an `alike` set equals only itself, a boolean result) and `ExtJit::Pass`
    (a no-op for a tag set) inline common extension ops; `Lang::jit_ext_reads` names the
    registers an extension op reads (default: all) and `Lang::CALL_RECEIVER` adds the register
    below a call's function to its reads, so liveness stays precise.
  - *Frame hooks.* A language with `Lang::FRAME_HOOKS` gets `frame_enter(th, FrameEntry { func,
    base, nargs })` after every frame push (interpreter calls, `enter`, JIT direct calls through
    `h_enter`; an error pops the frame without a leave) and `frame_leave(th, ret)` before every
    pop (`ret`: the returned values' first register and count, `None` on unwind). Such languages
    emit no `TailCall`, and native returns finish in `h_finish`. `Lang::JIT_RESOLVE` is a leaf
    the JIT calls to resolve a callee value to its closure (null: not a direct callee), which
    must agree with `Lang::callee`.
  - *Calls.* A `Call` (with a fixed argument count, or `B == 0` with the arguments up to
    `Thread::top`) whose callee is a closure with native code
    (`ProtoJit::dentry`, non-vararg prototypes) is a direct call: the call site checks the
    callee's tag (and kind byte), argument count, the depth limit, frame capacity and register
    stack length, pushes the `thread::Frame` inline, takes a `jit::Frame` from the thread's
    slab (`jit::Slab`, 128 frames) and calls the callee's entry with its registers starting
    right after the callee slot. A `Return` of up to 3 values to a caller wanting exactly those
    (no handler left, nothing above the frame) moves the results, clears the frame's registers,
    pops the frame and returns `EXIT_DONE`; other returns are finished by `h_finish`. Any other
    exit of the callee (throw, deopt, yield, entry guard) leaves it innermost: each caller exits
    after it (its pc already past the call, a throw's exception handed up), `jit::run` accounts
    the exit to the innermost prototype and the interpreter continues the callee, then its
    callers. Retired code stays alive (`ProtoJit::old`) because direct activations hold no
    reference to it. Everything else (natives, other callees, a full slab) runs through `h_call`
    in a nested dispatch (`Thread::call_at`, which counts native code it runs as a nested loop);
    when calls may not nest (inside a coroutine, or native stack headroom low) it exits and the
    interpreter makes the call, except for natives called from a coroutine's own loop
    (`nest == 1`): they run in the helper, and one that yields (`NativeRet::Yield`) parks its
    values as the loop would and returns `STATUS_SUSPEND`; native code exits with
    `EXIT_SUSPEND` (the first value in `frame.exception`, handed up through directly called
    frames like an exception) and the loop suspends the thread (`Outcome::Suspend`). `Return` otherwise
    exits with `EXIT_RETURN` and the loop returns; `TailCall`, `Varargs`, `Yield`
    and `Deopt` extension ops exit with `EXIT_RESUME` at their pc. Throws from helpers exit with
    `EXIT_THROW` at the throwing pc and unwind through the interpreter's handlers (`Site::raised`
    says whether the instruction raised it or a callee did). Every exit writes the unboxed
    registers back to their slots, so the interpreter's state is exact at the exit pc.
  - *Safepoints.* Every native loop header tests the thread's attention word (`Thread::attention`,
    see "Debugging"; one load and compare), and native loops of `Lang::SAFEPOINTS` languages also
    count `SAFEPOINT_BUDGET` down in a machine register. When the word is nonzero or the budget
    runs out, native code writes its live unboxed registers back and calls `h_poll` with the
    frame at the header: a pending debugger pause or `attn::DEBUG` (with a debugger installed)
    exits to the interpreter at the header, whose next backedge moves the frames onto their
    twins; otherwise `Lang::safepoint` runs (budget languages, or `attn::POLL`, which it
    consumes) and the loop continues, or unwinds the error at the header. The interpreter serves
    a nonzero word at every backedge, not only due ones. A cross-thread `PauseHandle` reaches
    native loops at the budget (every real language has `SAFEPOINTS`).
  - *Tier-up* (`run.rs`): `enter` reports whether to run the callee natively (`on_entry`:
    compiles after `FN_CALLS_PER_OP * code.len()` calls, at once when eager or when a loop asked
    for it); `JumpBack` / `ForNLoop` / `ForGenLoop` tick boundaries call `on_backedge`, which
    compiles and returns the OSR entry of that header. Compiles go through a `CompileSlot`
    (synchronous by default, on `exec::native::worker` with `JitMode::Background`); executable
    memory starvation backs off through `exec::tier::Starvation`.
  - *Hints* (`jit/hint.rs`), what a language asks of one prototype beyond the tiering:
    `Proto::request_native()` (native code at the next entry, compiled synchronously even in
    `Background` mode, and without speculation: arithmetic on operands of unknown kinds takes the
    generic path instead of a guard that could exit, so the code stays native as upstream
    Luau's `@native` code does); `jit::compile_now(lang, p)` (compile before the first call, as a
    host compiling a module at load: no argument values are known, parameters guarded to numbers
    or booleans are assumed so); `Proto::set_param_guards(masks)` (at the pc-0 entry, parameter
    `i` needs a tag in `masks[i]`, else the call runs in the interpreter from pc 0 before
    anything ran: typed-parameter specialisation with the interpreter's semantics on a
    mismatch); `Thread::native_caller()` (the innermost frame's native code is making the call
    or running the extension op in progress, set by `h_call` and `h_ext`: a host's
    `is_native()`); `jit::supported(lang)`.
- **Instrumentation** (`instrument`): the one mechanism for tracing and debugging. A prototype
  is never patched in place; `instrument(proto, trap, at, data)` builds a *twin* with the
  language's one-word trap extension op inserted before every selected instruction (line starts
  for a line tracer or stepper, chosen pcs for breakpoints), relocating branch and handler
  offsets, absolute extension-op targets (`Lang::ext_target_aux`) and the line table, and hands
  the old→new pc map to the language to rebuild its `ProtoData`. The language swaps the twin's
  closure in for the frames it wants observed (its `callee` hook); the trap runs through
  `Lang::ext` with the frame (`ExtCtx`) and the thread (`Thread::frames` for the stack), so it
  can report events, inspect or change registers, raise or suspend. Plain prototypes carry no
  check at all, so tracing and debugging cost nothing while off.
- **`exec::native`**: `lumen-codegen` IR to runnable code for every front end (moved from JS's
  JIT): `PTR` / `PTR_MEM` / `HANDLE_AS_I64`, the per-target backend (`config`, `generate` (pure,
  may run on the worker), `load` with eviction retries on `EXEC_EXHAUSTED`; machine code on
  x86-64 / AArch64 / ARM Linux, a module through the embedder's `WasmHost` on wasm32), and the
  background `worker` thread. The host is process-wide (`set_wasm_host`; `lumen::set_wasm_jit_host`
  forwards to it), and the shared JIT is on for wasm32 once one is installed (`has_backend`).
  Pointer-sized fields go through `PTR_MEM` / `U32_AS_PTR` and handle payloads through
  `HANDLE_AS_I64`, so direct calls, inline returns and the inline table paths work with 32-bit
  pointers too; `JitMode::set_process_default` and `jit::set_log_sink` stand in for
  `LUMEN_VM_JIT` / `LUMEN_VM_JIT_LOG` where there is no environment. JS (below) uses the shared JIT
  like every other language.
- **Selective compilation** (`JitMode::LeafLoops`, `LUMEN_VM_JIT=leaf-loops`) waits for
  a hot backward branch. The VM caches eligibility for the whole prototype because the
  compiler emits the entire function. Calls, unconditional exits and extension instructions
  requiring general VM helpers disqualify it. An explicit eager request can still compile it.
  This mode limits synchronous compilation when the host loads one module per function.
- **Loop traces** (`JitMode::Traces`, `LUMEN_VM_JIT=traces`) start at hot loop headers.
  The compiler keeps supported paths that can reach the backedge. A method can have calls
  outside that region. A path through an unsupported operation writes live values back
  and resumes the interpreter at that instruction. A loop with no complete native path
  stays interpreted. Selection uses the control-flow graph, with whole-method liveness
  for side exits. Up to two hot regions share the prototype's compilation budget.
  Trace entry is through the loop header only. An explicit native request can still
  compile the full function.
- **Hot methods** in `JitMode::Traces` can also compile at function entry after 16,384 calls
  on WebAssembly or 4,096 calls on native hosts. Eligible methods are at most 128 bytecode
  words, contain enough inline arithmetic or comparisons to offset entry costs, and have
  no cycles, script calls, or compulsory exits. The VM caches the decision per prototype.
  The usual entry guards, debug traps and compilation budget also apply to these methods.
- **Code variants** (`Proto::specialize` / `Proto::variant`, `kind_key`). One function can run as
  several specialised copies chosen by a small *context key* (`u128`) the language supplies:
  an instantiation's type arguments (CIL generics), the kinds of the arguments at a call site
  (function splitting in a dynamic language). A variant is the base prototype with some
  constants replaced (`overrides: (constant index, value)`) and `Proto::ctx_key` set; it has its
  own tier counters, inline caches and `ProtoJit`, so the shared JIT compiles it as an
  ordinary prototype and sees every override as a literal constant: a dictionary slot the base
  code reads with `LoadK` is folded, and the value kinds that follow are known without guards.
  Parameter kinds that the key fixes are declared through `Lang::jit_entry_reg(p, r, nargs)`,
  which can read `p.ctx_key`. `Proto::variant(key, make)` is the cache: the first request
  builds the variant (`make` returns the overrides and the variant's `ProtoData`, or `None` to
  decline), later ones return the same `Rc`; after `Proto::MAX_VARIANTS` (16) keys, and for a
  declined or invalid build, the base prototype is returned, so a megamorphic site runs one
  shared body (CIL's canonical, dictionary-driven code is such a base). The key `0` is the base.
  `kind_key(values)` packs the layout-contract tags of up to 15 values into a key. There is no
  hook on the call path: the language chooses the variant where it creates the closure (CIL: the
  closure of an exact instantiation) or, for call-site splitting, in `call_other` (return
  `Callee::Other` for the generic closure, compute the key from the arguments, retry on the
  variant). Tests: `crates/lumen-vm/tests/variants.rs` on the toy language.

### Debugging (`bytecode::debug`)

One debugger core for every language on the loop; `lumen-dap` speaks DAP on top of it (see
[debugging.md](debugging.md)).

- **Variable tables.** `Builder::local(name, reg, start, end, cell)` records a local's register
  and live pc range, `Builder::upval_names` the upvalue names; they land in `Proto::debug`
  (`DebugInfo`) and are remapped into twins. The Luau compiler emits exact scopes (repeat-until
  conditions included); the JS translator records every named slot for the whole function.
- **Breakpoints** (`set_breakpoint(p, pc)`, `line_breakpoint(root, line, on)` for the first
  instruction of a line in a chunk and its nested functions) patch the word at the pc to the
  reserved extension op `BREAK` (255); the original word stays in `DebugInfo`, `Proto::insn`
  and the instruction iterators decode it, and the twin is patched too. The loop calls
  `on_break`, then runs the original word. This is the one thing `instrument` cannot do: an
  activation whose instruction pointer is held by a dispatch loop further up the native stack
  (a breakpoint set from a metamethod or native callback into the function that called it, as
  Luau's `breakpointSetFromMetamethod` test does) cannot be moved to a twin, because frames
  below the running loop's `Thread::loop_stop` belong to outer loops. Setting a breakpoint
  retires the prototype's native code and keeps it interpreted (`jit::debug_lock`) until the
  last breakpoint goes. No breakpoint, no cost: the `BREAK` test sits in the extension-op arm.
- **Stepping, pause and trace events** run on twins built by `instrument` with the language's
  trap op (`Lang::DEBUG_TRAP`, executed through `debug::trap_op` from `Lang::ext`) before every
  line start and every `Return`/`TailCall`. Nothing is instrumented until a debugger steps,
  pauses or enables `trace::{CALL, LINE, RETURN}`; then every registered prototype
  (`debug::loaded`, called by the language when it loads a chunk) gets a twin, the plain
  prototype is marked `trapped` so `entry_hook` moves new frames to the twin (`enter_twin`),
  and frames of the running loop are rebased onto their twins (pc remapped through the twin's
  map, the function slot holding a twin closure from `Lang::new_closure`). `detach` drops the
  twins. Twins never tier up (their tier state is dead).
- **Attention word.** `Thread::attention` carries requests the loop serves at its next poll:
  `attn::POLL` (run the language's safepoint) and `attn::DEBUG` (move running frames onto
  twins: step into code that is already running). It is the word the JIT's loop-header safepoint
  poll tests for nonzero, so native loops honour pause and step-into (they exit at the header and
  the interpreter rebases). Breakpoints lock their prototypes out of native code and twins never
  tier up. A breakpoint set while its function runs natively (from a metamethod or a native it
  calls) is not seen by that activation, so Luau still turns its JIT off while a debugger is
  attached (not while limits are set: the budget runs them in native loops). A `PauseHandle` (an `Arc<AtomicBool>`, usable from any OS
  thread) is checked at due backedges; it enables twins and the next trap reports
  `Event::Pause`. A program with no loops notices a pause at the next call into a registered
  function once twins are on.
- **Hook API.** `trait Debugger<L> { fn event(&mut self, lang, th, Event) -> Action; fn
  loaded(&mut self, lang, proto) }` in the language's `DebugSlot` (`Lang::debug_slot`; `attach`,
  `pause_handle`, `trace` bits, `roots`). Events: `Breakpoint`, `Step`, `Pause`, `Trap` (the
  language stopped on its own: JS `debugger;` through `debug::stop`), `Call`, `Line`, `Return`,
  `Exception { value, uncaught }` (from `throw`, `uncaught` when no handler of the thread
  catches it). Actions: `Continue`, `StepIn`, `StepOver`, `StepOut` (by frame depth),
  `Suspend` (yield the coroutine at the stop; it reports again when resumed: Luau's
  `lua_break`). The hook is taken out of the slot while it runs, so code the debugger runs
  (evaluating an expression, a condition) reports nothing.
- **Inspection.** `Thread::debug_frames()` (innermost first: proto, closure, base, pc, line),
  `frame_locals(level)`, `getlocal` / `setlocal` / `getargument` (Luau numbering),
  `write_local`, and `debug::upvalues` / `upvalue` / `set_upvalue` (cells read through
  `Lang::cell_get`). Values render through `Lang::debug_repr` and expand through
  `Lang::debug_children`.
- **Cost while off.** Plain prototypes carry no checks; the loop's additions are the `BREAK`
  compare inside the extension-op arm, a `trapped` flag test in the cold frame-entry hook, a
  slot test in the cold due-backedge block and in `throw`, and saving `loop_stop` once per
  loop entry. `cargo bench -p lumen-vm --bench bytecode --profile fast` (JIT off) shows no
  change.

**Python `sys.settrace` on the same mechanism.** Python's trap op is `Lang::DEBUG_TRAP` and its
twins are the ones `debug::twin` builds, so there is a single trap op and a single twin per
prototype whether a tracer, a debugger or both are active. Python adds trap positions through
`Lang::debug_trap_at` (before every Python op, for instruction events). Its tracer runs inside
the trap op before `debug::trap_op`, rather than as a `Debugger`, because `sys.settrace` /
`sys.monitoring` need instruction events, per-tool filters and `f_lineno` jumps
(`ExtFlow::Jump`) that the generic events do not carry; the `Debugger` slot stays free for
`lumen-dap`. Details in "Python on the shared loop".

## JS on the shared loop

The way compiled JS runs: the JS-specific JIT and its native AOT tier are gone, and the JIT is
the shared one (`lumen_vm::bytecode::jit`, policy from `Engine::set_jit_mode` /
`LUMEN_VM_JIT`). Code: `crates/lumen-js/src/bytecode/shared{.rs,/translate.rs,/lang.rs,/ext.rs}`,
the JS emitters the shared JIT calls in `shared/emit{.rs,/layout.rs,/mem.rs}`.

- **Front end.** The JS compiler is unchanged: each compiled `Chunk` is translated to a
  `Proto<JsLang>` on its first run (`shared::closure`, cached in `Chunk::shared`). A chunk that
  does not translate (generators, async functions, derived constructors, more than 250
  registers, the `f.arguments` reflection) runs on the JS stack VM (`bytecode::drive_vm`);
  `LUMEN_JS_LOOP_LOG=1` prints why.
- **Registers.** Slots `0..n_slots`, then `this`, then the operand stack: stack depth `d` is
  register `n_slots + 1 + d` (the depth at every pc is known statically, `translate::depths`),
  then two scratch registers. Constants: `1`, `0`, the TDZ marker, `null`, then the chunk's
  constants, then field names as `Num(name index)` (the IC miss path maps them back to the
  chunk's interned `Rc<str>`).
- **Entry.** `bytecode::run`, `call_compiled` (`Interp::call`'s shortcut) and the prepared
  calls seed the slots exactly as for the stack VM (`seed_slots`, `enter_frame`) and hand
  them to `shared::run_frame`, which runs the prototype on a pooled `Thread<JsLang>`
  (`lumen_vm::bytecode::call_closure`) with a `shared::Frame { chunk, env }` pushed for the
  extension ops. A non-throw completion (`Abrupt::Return` etc. out of a generic op) travels as
  the uncatchable `Value::Empty` with the completion parked in `State::abrupt`.
- **Opcode mapping** (JS op → shared code):

  | JS ops | shared |
  | --- | --- |
  | `Const`, `Undef`, `Tdz` | `LoadK` / `LoadKX`, `LoadNil`, `LoadK` (marker) |
  | `Dup Dup2 Nip`, `LoadLocal`, `StoreLocal`, `LoadThis`, `Pop` | `Move` (or nothing); TDZ-able `LoadLocal`: ext `LOAD_LOCAL` |
  | `Add Sub Mul Div Mod`, `ArithLL/LK`, `Neg Not` | core arithmetic (`…K` when the constant index fits) |
  | `UpdateLocal`, `PostInc/PostDec` | `AddK`/`SubK` of `1` (and `SubK 0` for ToNumeric) marked in `Data::marks`, so the slow path applies JS update semantics |
  | bitwise / shifts | ext `BIT+k` (JIT: `ExtJit::Int32`, inline for numbers; a number result whenever an operand is a number) |
  | `Lt Le Gt Ge StrictEq StrictNe`, `JumpIfNotCmp*` | core compares / compare-and-jumps (`Eq`/`Ne` are `===`) |
  | `EqEq NotEq` | ext `LOOSE_EQ` / `LOOSE_NE` (JIT: `ExtJit::Equal`: equal tags by payload, `null`/`undefined` alike, a boolean result) |
  | `ToPropKeyLocal` | ext `TO_KEY` (JIT: `ExtJit::Pass`, nothing for number and string keys) |
  | `Jump JumpIfFalse JumpIfTrue` (+ peek forms), `JumpIfNotNullishPeek` | core jumps |
  | `GetProp GetPropThis GetPropLocal GetMethod`, `SetProp*` | `GetField` / `SetField` with the JS property IC (`IcState`); JIT through `Lang::JIT_FIELD`: the engine's layout emitters `prop_word` (reads, every way), `prop_ref` (overwrite of an own writable data property) and `prop_create` (the append a creation way records) |
  | `UpdateProp` (`o.p++`, `--o.p`) | `GetField`, a marked `AddK` / `SubK` (and `SubK 0` for a post-update's ToNumeric), `SetField` |
  | `GetElem*`, `SetElem*` | `GetIndex` / `SetIndex` (JS element fast paths); JIT through `Lang::JIT_ELEM` (`elem_get_word`, `elem_set_num`) |
  | `LoadName LoadCap`, `LoadNameForCall`, `StoreNameCached StoreCap StoreCapInit` | ext `LOAD_NAME`, `LOAD_NAME_CALL`, `STORE_NAME` (the chunk's name / capture caches) |
  | `Call CallWithThis` | `Call A+1, argc+1, 2; Move A, A+1`: the receiver in the register below the callee (`Lang::CALL_RECEIVER`) |
  | `New` | ext `NEW_PREP` (a construct plan, or the instance for a direct construct with the window moved up one register), then the same `Call`; JIT: `ExtJit::LeafBranch` (`ext::new_leaf` does both without the helper when no collector poll is due and `prototype` is a data property) |
  | `ApplyArgs` (`f.apply(t, arguments)` over virtual arguments) | ext `APPLY_PREP` (lays out `[t, f, args..]` and the count above the argument window, or runs the whole op), a compare chain on the count, one `Call` per count; JIT: `ExtJit::LeafBranch` (`ext::apply_leaf` does the layout without the helper) |
  | `InstanceOf`, `TypeofIs`, `MakeClosure`, `MakeRegExp`, `MakeArray`, `MakeObject`, `ArgsLen`, `ArgsGet`, `UpdateNameCached` | ext `OP_LEAF`: the generic op, which native code first tries in `ext::op_leaf` (a cached `instanceof`, the allocations, a virtual `arguments` count or in-range element, `++` / `--` of a Number through the name cache) |
  | `Return ReturnUndef` | `Return` |
  | `PushHandler PopHandler` | core handlers (catch value in the handler's register) |
  | everything else | ext `OP` / `OP_SLOTS` / `OP_EXIT`: the JS interpreter's own arm for that op (`run_vm::<true>`, one step) on the stack registers |

- **`impl Lang for JsLang`.** Fast hooks: numbers, `===`, truthiness (plain objects, else
  slow for [[IsHTMLDDA]]), element reads/writes, property IC probes (`ic_data_hit`,
  `try_ic_set`). Slow hooks call the JS runtime (`binary`, `get_prop_ic`, `set_prop_ic`,
  `get_elem_slow`, ...). `SAFEPOINTS` polls the collector and interrupts at due backedges.
  JIT spec: number tag 4, nil tag 0, trivial tags 0..=4, strings and objects refcounted
  (`u32` at offset 0, sticky), IEEE `+ - * /`.
- **Calls.** A callee that is an ordinary compiled function with a translated chunk (and no
  `f.arguments` reflection, no `with` scope, a single realm) is entered directly on the
  caller's thread: `Lang::callee` returns its closure, and the `Lang` frame hooks
  (`FRAME_HOOKS`, `frame_enter` / `frame_leave` = `shared::enter_direct` / `leave_direct`) do
  what `enter_frame` / `leave_frame` do for an inline frame (depth and stack guard, collector
  poll, `constructing` / `new.target`, the reflection `FnFrame` with its caller site from
  `Data::calls`, the bound `this`, strictness flags, the activation environment, `arguments`,
  the rest parameter, a construct's instance result). The shared JIT's direct calls apply
  (`JIT_RESOLVE` resolves the callee in a leaf). Anything else runs through `Interp::call` in
  `Lang::call_other`.
- **Frame leaves.** `JIT_FRAME = { enter_fast, leave_fast }`. `jit_bind` (`shared::bind_site`)
  gives a site `[environment, function, caller site | flags, chunk]`; `SITE_FAST` is set for
  a callee whose entry builds nothing (no activation environment, no real `arguments` / rest
  object, no slot resets, not a class constructor; virtual arguments are fine).
  `enter_fast` does `enter_direct`'s work for such a callee from those words, constructs
  included (`construct_next`), and declines when the depth limit, a collector poll, a call
  trace or more arguments than virtual slots are due. `leave_fast` pops the frame, giving a
  construct its instance when the body returned a non-object. `jit_call_epoch` is
  `shared::CALL_EPOCH`, bumped when a second realm appears or `f.arguments` reflection turns
  on (`direct_closure` may then answer differently).

### Mechanisms of the deleted JS JIT: shared-JIT status

The deleted JS JIT (formerly `crates/lumen-js/src/bytecode/jit/`; the file names below are its
files, recoverable from git history) is the checklist: a mechanism it had comes back as
generic code in `lumen_vm::bytecode::jit` (a spec or hook the JS side fills). Ordered roughly
by v8-v7 payoff.

| # | Old JS JIT mechanism (where) | Shared JIT |
|---|---|---|
| 1 | Loop OSR at headers, whole-function code (`mod.rs`, `build.rs`) | yes |
| 2 | Unboxed `Num`/`Bool` locals behind entry guards; speculative arithmetic guards, deopt and widening | yes |
| 3 | Direct native-to-native calls on a frame stack (`call.rs`, shadow stack) | yes (slab frames, `ProtoJit::dentry`) |
| 4 | Cheap call bookkeeping inline: lazy `fn_frames` record (`CallRec`, `sync_frames`), depth / GC poll / engine flags at the site | partial: `FrameLeaves` (`enter_fast` from the site's bound words, no thread or frame walk); still an `FnFrame` and a `shared::Frame` per call |
| 5 | Return completed inline (result moved, slots dropped, record popped) | partial: fast return through `FrameLeaves::leave` (`leave_fast`), `h_leave` → `leave_direct` when it declines |
| 6 | Callee identity guard at the name load / call site; self-recursive calls of the code being compiled (`SELF_ID`) | yes: `CALL_WAYS` `CallCell`s per site (callee word → closure and bound words, `jit_call_epoch`); no self-call special case |
| 7 | General inlining of small callees with their frame kept (`inline_general.rs`) | no: callees that call, loop or allocate are called for real |
| 8 | Inlining of pure arithmetic callees with `Math` probes and captured reads (`inline.rs`) | partial: straight-line and forward-branching number bodies run in place (`translate/inline.rs`); no `Math` calls or captures |
| 9 | Inlining of `this` methods, getters and setters on one shape (`inline_this.rs`) | partial: method bodies of field / element / global reads, comparisons and one number store run in place, guarded by the site's bound callee and the callee's own caches; accessor properties are not |
| 10 | `new` through the constructor plan: one allocation helper plus plain stores (`new_plan.rs`) | partial: `new_leaf` instantiates the plan or enters the constructor through the frame leaves (a leaf, not inline stores) |
| 11 | Feedback-typed element / property reads feeding unboxed arithmetic (`want_num`, `quick_num`) | yes: `num_reader` lookahead, exit after the read and widening of read and reader on non-numbers |
| 12 | Dense-array element reads and number writes inline (`layout.rs` `elem_read` / `elem_write`) | yes (`JIT_ELEM`); non-number stores go through the helper |
| 13 | Shape-guarded property loads from the IC, prototype chains (`prop_read`, `chain_read`) | yes (`JIT_FIELD`, first cache cell) |
| 14 | Property stores inline, including appends along a transition (`prop_write`, `append_prop`) | yes: numbers and any other value over own fields, creations along a transition (`FieldSet::num`, `JIT_SLOT_FIELD`'s word-layout `set`, `FieldSet::create`; legacy `prop_set_num` / `prop_ref` / `prop_create`) |
| 15 | Property and local update ops (`x.p++`, `update_prop`, `update_local`) | yes: `UpdateProp` is `GetField` + marked `AddK` / `SubK` + `SetField`; `UpdateElem` / `UpdateNameCached` are generic ops |
| 16 | Binding reads (name / capture caches, name paths, region caches) | yes but name paths: reads of global-object names (`ExtRead::get`, `build::glob_entry_ir`), reads and stores of captures and of scope bindings of the environment or its parent (`ExtRead::slot` / `ExtJit::Store`, `build::cap_value_ir` / `name_value_ir` / `name_store_ir`); global-object stores, stores over a counted value and name paths through the op |
| 17 | Binding writes (`store_name_inline`, `store_cap`) | yes: `ExtJit::Store` inline over a binding (`binding_store`), else the name cache's write hit in a leaf (`ext::store_leaf`: global properties included), else the helper |
| 18 | `===` / `==` inline, string equality inline (`strict_cmp`, `str_eq_inline`) | partial: `ExtJit::Equal` by tag/payload, unboxed operands included; strings in the helper |
| 19 | `typeof x === "..."` and nullish tests inline (`typeof_is`, `nullish_inline`) | partial: `TypeofIs` is an `OP_LEAF` leaf call |
| 20 | Int32 bitwise and shift ops; int32 sums (`to_int32`, `int32_sum`) | yes: `ExtJit::Int32`, integers kept in registers (`JitSpec::num_ints`); no int32 element kind |
| 21 | Number `%` inline (`num_mod`) | partial: `arith_num` through `h_num` |
| 22 | `Math.*` intrinsics inline (`math_call`) | no |
| 23 | `String.fromCharCode` / static string calls and forwarding wrappers (`str_static`, `inline_fwd.rs`) | no |
| 24 | `.length` of arrays / strings / typed arrays inline | partial: arrays and strings (`IcFieldSpec::num`) |
| 25 | String-keyed element access (`elem_get_str`, `elem_set_str`) | no |
| 26 | Typed-array and `DataView` access, atomics, vector loops (`ta_access`, `dv_call`, `vector.rs`) | no |
| 27 | Array / collection method fast calls (`arr_call`, `colm_*`) | no |
| 28 | Destructuring, switch tables, template-literal caches inline | no (generic op) |
| 29 | `try` handlers inside native code | yes (one web per register) |
| 30 | `for…of` iterator steps inline (`iter_step`) | no (generic op) |
| 31 | Alias classes for loads and stores (`mem.rs`), loop versioning / guard hoisting, the `i < a.length` bounds fact | yes but the bounds fact: classes by address origin (`exec::mem_class`), registers as cells, loop versioning hoisting the emitters' `stable` loads (the array view: kind, storage pointers) and binding reads out of loops |
| 32 | Safepoint budget at backedges; background compiles; executable-memory eviction | yes |
| 33 | Cheap clones of non-number words read inline | yes (`store_word`): trivial tags, booleans and counted handles inline |
| 34 | Generators / async bodies | no (JS stack VM) |
| 35 | `f.apply(this, arguments)` over virtual arguments | yes: `APPLY_PREP` + a direct `Call` per argument count |
| 36 | `instanceof` cache hit; RegExp / closure / array / object literals | partial: `OP_LEAF` leaf calls |

### What stays of the JS stack VM

The stack-VM dispatch (`bytecode::drive_vm`, `run_vm_frames`, inline frames `InlineFrames` /
`push_inline` / `leave_inline`) still runs the chunks that do not translate, and its one-step
mode (`run_vm::<true>`) is the generic ext op of the shared loop. Both go once every chunk
translates and every op has a native mapping; the compiler and `Chunk` stay as the front end.

### Remaining work

- Generators, async functions and derived constructors (need `Yield` / resumable frames mapped
  to the shared coroutine support).
- Performance: the rows marked "no" or "partial" in the table above. In payoff order on
  v8-v7: the cost of a call that is not run in place (a
  thread frame, a slab frame, two leaf calls, an `FnFrame` and a `shared::Frame`: about 40 ns
  against the old JS JIT's 8, which linked a lazy `CallRec` instead), callees with calls, loops or
  allocations run in place with a kept frame (`inline_general.rs`), borrowed operands (the
  translator's `Move` of a boxed local into the call window costs a count up and a release
  check of the stale destination), an int32 element kind (elements are doubles: a bit
  operation on one converts it).

## Python on the shared loop

The only way Python runs: Python's own stack-VM dispatch loop and its JIT are gone. Code:
`crates/lumen-py/src/shared/{mod.rs,translate.rs,lang.rs,ext.rs,attr_ic.rs,jit_field.rs}`.
`LUMEN_PY_LOOP_DIS=1` prints each translation (Python ops, then shared code). The compiler
still emits Python's stack bytecode (`crate::bytecode::Op`), which the code calls "legacy ops"
(`legacy_pc`, `PyProto::pcmap`): the translator's input and the unit of line and `f_lasti`
positions.

- **Front end.** The Python compiler is unchanged. Each `Code` is translated to a
  `Proto<Interp>` on the first call of a function using it (`CodeSlot` on `Code`, the closure
  in `FnSlot` on `Function`, rebuilt after `__code__` is reassigned; earlier closures stay alive for calls still running them). Module code and class
  bodies run shared too (`run_ns`: a temporary closure whose last upvalue is the namespace
  dict; name ops are ext ops over it). Rejected: inconsistent stack depths (none in the
  corpus); running one raises `SystemError`. The compiler follows CPython's
  `STACK_USE_GUIDELINE` (30): longer list / tuple / set / dict displays and calls are built
  one item at a time (`LIST_APPEND`, `MAP_ADD`, `CALL_EX`), so the operand stack stays small.
  Functions with more locals than fit below register 250 keep the first ones (parameters
  included) low and the rest above the stack, in wide registers: `LoadFast` of a high local
  is `MoveFrom` into a stack register, `StoreFast` a `MoveTo`, `DeleteFast` both around
  `DEL_FAST`; `CHECK_BOUND` / `DEL_FAST` name the local in their `B` / `C` operands
  (`PyProto::local_reg` maps a local index to its register for frames and `f_locals`).
- **Generators, coroutines, async generators.** A generator object keeps a `Frame`
  shell, whose `sh` field holds a parked `Thread<Interp>` (`shared/gen.rs`, built with
  `Thread::prepare_closure`). `yield` / `await` are `ExtFlow::Suspend`; `yield from` / `await`
  delegation is the two-word ext `YIELD_FROM` that suspends with the sub-iterator's value and
  jumps to its exit when the sub-iterator returns. `send` / `throw` / `close`, PEP 479, the
  `StopIteration` value, `gi_frame` / `gi_running`, `athrow` / `aclose` go through the
  driver (`gen_send`, `gen_throw`, `resume_shared`, `gen_escape`); a throw into a body parked in a
  `yield from` throws into the sub-iterator first and, if it returns, continues at the exit
  (`Thread::set_parked_pc`).
- **Temporaries.** The translator records which stack registers die at each instruction
  (`PyProto::dead`); slow hooks and ext ops clear them after running, so an operand or call
  result that held the last reference is released (and `__del__` / weakref callbacks run)
  where CPython releases it.
- **Translation without copies.** The translator simulates the operand stack: an entry is a
  register (a local's own register, or its stack register) or a constant. `LoadFast` and
  `LoadConst` emit nothing; an op reads its operands where they are and writes its result into
  the next stack register, and a following `StoreFast` retargets that instruction's `A` onto
  the local instead of moving (`total += i * 2` is `MulK s, i, 2; Add total, total, s`).
  Entries are materialized only at block boundaries, before branches and handler setup, and
  for call windows; `Swap` / `Rot*` become a parallel move through one scratch register.
  Compare + `JumpIf*` fuse into compare-and-jumps. A definite-assignment pass emits
  `CHECK_BOUND` only for locals that may be unbound.
- **Registers.** Locals (`varnames`, in binding order, the low ones), then cells (cellvars, then
  freevars), then the operand stack, then one scratch register, then any high locals. An unbound local is `Value::Unbound`
  (tag 0, the VM's empty value). Constants: the code's constants, then names on demand.
  Closure upvalues: `[globals dict, free cells...]`.
- **Calls.** A Rust-side call of a Python function (`Interp::call`) goes to `call_shared`:
  arguments are bound with `Interp::bind_into`
  (`bind_into`, defaults / `*args` / `**kw` / keyword errors identical), then the closure runs
  on a pooled `Thread<Interp>`. Calls inside shared code stay in the loop (`Callee::Closure`,
  frames pushed by the loop); prototypes with keyword-only, `*args` or `**kw` parameters, or
  any call whose argument count differs, run `Lang::bind_args` (new, `Proto::bind`) first.
  Bound methods of shared functions are unwrapped in `call_other` (`CallOther::Retry`).
  `obj.m(args)` compiles to `LOAD_METHOD` / `CALL_METHOD`: `Interp::get_method`
  gives `(function, obj)` for a function or method descriptor found on the type and not
  shadowed by the instance dict, else `(no_self, attr)`; the shared `Method` op fills its two
  registers through `Lang::method_pair_fast` / `method_pair_slow` (new; the defaults keep
  method + receiver), and `call_other` drops the `no_self` marker (`Retry` with one argument
  less). No bound method is built.
- **Frames.** Every entry into the shared loop pushes a `Seg { thread }`; the frame
  walker (`py_frames`) lists the frames of all the segments in call order. `globals()`,
  `locals()`, zero-argument `super()`, `sys._getframe`, `f_back`, `_current_frames`, relative
  imports, `__module__` of new classes and the recursion limit all go through it. Frame objects
  of untraced shared frames are snapshots (`shared_snapshot`); frames running under a tracer
  have live frame objects (below).
- **Opcode mapping** (Python op → shared code):

  | Python ops | shared |
  | --- | --- |
  | `LoadFast LoadConst`, `StoreFast`, `Pop Dup DupTwo Swap Rot3 Rot4` | nothing / retargeted result / `Move`; `Pop` of a stack value: ext `DISCARD` (drops it and runs weakref callbacks, as CPython) |
  | `LoadDeref`, `StoreDeref`, `LoadClosure` | ext `LOAD_DEREF`, `SetCell`, the cell register |
  | `LoadGlobal`, `StoreGlobal` | `GetGlobal` / `SetGlobal` (globals dict, then builtins) |
  | `LoadAttr`, `StoreAttr` | `GetField` / `SetField` |
  | `LoadMethod`, `CallMethod` | `Method` (method + receiver, or the `no_self` marker + attribute), `Call` |
  | `Subscr`, `StoreSubscr` | `GetIndex` / `SetIndex` (exact list / tuple with int index inline) |
  | `Binary` / `Inplace` `+ - * / // % **` | core arithmetic (`…K` for small int / float constants); in-place pcs are marked in `PyProto::inplace`, so the slow path runs `inplace_op` and grows a uniquely held `str` in place |
  | other binary / in-place operators | ext `BIN_BASE + k` / `INPLACE_BASE + k` |
  | `Compare` `== != < <= > >=` (+ `JumpIf*`) | core compares or compare-and-jumps; `is`, `in`: ext `IS` / `IN` (`…_NOT`) |
  | `Unary` `not`, `-`; `+`, `~` | `Not`, `Neg`; ext `UNARY_POS` / `UNARY_INVERT` |
  | `Jump JumpIfFalse JumpIfTrue` | `Jump` / `JumpBack` / `JumpIfNot` / `JumpIf` |
  | `Call` | `Call` (window materialized); `CallKw`, `CallEx`: ext `CALL_KW` / `CALL_EX` |
  | `ReturnValue` | `Return` |
  | `SetupBlock`, `PopBlock` | `PushHandler` (exception in the handler's stack register), `PopHandler`; `PushExcInfo PopExcInfo CheckExc Reraise EndFinally WithExceptStart ...`: ext ops calling the runtime |
  | `GetIter`, `ForIter` | ext `GET_ITER`, `FOR_ITER` (absolute exit target in its aux word) |
  | `Build*`, `ListAppend SetAdd MapAdd ...`, `Unpack*`, `Format`, `MakeFunction`, `Import*`, `Raise`, pattern-matching ops, intrinsics | one ext op each, running the runtime routine of the op |
  | cells at entry | ext `ENTER` (makes cellvar cells, moves captured parameters in) |

- **`impl Lang for Interp`.** `HAS_INT` (exact `i64` add / sub / mul / floor-div / mod with
  overflow exits to big ints, true division exact up to 2^53), float arithmetic, int / float /
  exact-`str` (code-point order) / `None` compares, truthiness by tag, list / tuple indexing,
  globals lookups, and attribute caches (`shared/attr_ic.rs`): a `GetField` site caches the
  receiver type and its version tag for an attribute in the instance dict that the type does
  not define, and the entry's position in that dict (checked against the name, refreshed on a
  miss); a `SetField` site the same for a store over an existing instance-dict field or a new
  one (`SET_DICT`, `Lang::set_field_fast`); a `Method` site the function found on the type (types tag their bases first, as
  CPython's `assign_version_tag`, so `type_modified` reaches every tagged subclass). Slow hooks call `binary_op`, `inplace_op`, `compare_op`, `get_attr`,
  `getitem`, ... `throw_at` adds traceback entries (legacy line and `lasti` via the pc map),
  links `__context__`, and honours re-raise. `SAFEPOINTS` runs GIL hand-off and signal checks
  at due backedges. VM errors map to `RecursionError` etc.
- **JIT.** `JitSpec`: nil tag 0 (`Unbound`), int tag 5, float tag 6, tags 0..=6 trivial,
  objects (`Gc<Object>`) refcounted inline (`u32` strong count, sticky), IEEE `+ - *`;
  `jit_ext` gives the register writes of the common ext ops. Leaves (`shared/leaf.rs`):
  `FOR_ITER` is an `ExtJit::LeafBranch` (a leaf for an op that may branch): built-in list,
  tuple and range iterators with an item left step inline; every other iterator (generators,
  `map`, `filter`, `zip`, `enumerate`, user `__next__`) steps through `Interp::iter_step` from
  the leaf, which also takes the loop exit, so a loop over a generator resumes the body
  without `h_ext` / `Lang::ext` / `run_ext`. That step runs Python code on threads of its own,
  which leave the frame's registers alone (the leaf contract allows it, see `ExtLeaf`); the
  leaf saves the frame's pc first (stack walkers), and an error is parked in
  `State::leaf_err` for the helper, which native code calls next, to raise from the op. The
  bitwise operators on two `int`s run inline (`ExtJit::Leaf`). Generator resumes keep the
  body's frame in its box (no move per item), and `map` / `filter` call a Python function
  whose parameters the arguments fill exactly without the binder (`Interp::call_pos`). Generator bodies never
  compile (they park at every `yield`, which native code exits for). Compiled Python functions
  call each other directly (`CallSpec` on object values, `JIT_RESOLVE` asking `callee`; the
  direct path guards `Lang::BIND_ARGS` callees to an exact argument count and no `Proto::bind`).
  Callees with defaults take the direct path too: `Lang::DEFAULTS` / `Lang::fill_defaults`
  (a fast hook writing the missing parameters' values; Python copies the tail of
  `Function.defaults`) serve the interpreter's `enter` and native direct calls, which call it
  through the `h_defaults` leaf. `Lang::JIT_FRAME_VISIBLE` keeps the registers
  `Lang::jit_visible(p)` names live and written back at instructions that can run code,
  because `locals()` and `f_locals` read them: for Python the locals and cells
  (`cell_base + ncells`), not the operand stack. Calls and extension-op helpers write back only
  the registers they read (`Lang::jit_ext_reads`) plus the visible ones. `Pop` of a stack value
  (`DISCARD`) is `ExtJit::Clear` (new: nil over a trivial value or a counted handle with a
  reference left, inline; a `poll` leaf then sends deferred weakref callbacks and watcher
  events to the op's helper, as the interpreter drains them there); `is` / `is not` are
  `ExtJit::Equal` (`None` alike only itself; bool, int and object payloads compare as words).
  `GetGlobal` reads inline (`JIT_SLOT_GLOBAL`, `shared/global_ic.rs`): the site caches the
  globals dict, the PEP 509 version tags of the globals dict and (for a builtin) the builtins
  dict, and the address of the value in its entry; native code guards the closure's globals
  box and both tags (and that the dicts are not mutably borrowed) and copies the value, the
  interpreter's fast hook checks the same. `call_native` passes the arguments as a slice of the
  call window (nested Python code runs on pooled threads, so the window cannot move). A loop
  that leaves native code on every iteration (a `yield` no branch skips) gets no OSR entry
  (`analyze::exits_each_iteration`), so a resumed generator body stays interpreted instead of
  paying an entry and an exit per item. Generator bodies and other short functions called
  from native code run interpreted in their outermost frame (see the translation notes). An
  allocation that pushes generation 0 over its threshold raises `attn::POLL` on the running
  thread (`Thread::attention_ptr`, new), so a native loop collects at its next backedge as
  CPython's eval breaker does. Attribute reads and stores of instance-dict fields run inline
  (`JIT_SLOT_FIELD`, `shared/jit_field.rs`): guards on the object tag, its type (the cached
  type pointer), the type's version tag and the type-cache epoch (`watch::JIT_EPOCH`), the
  instance dict being an exact, unborrowed dict without a set table (stores: unwatched), the
  cached entry position being live and holding the very `str` object of the name; a store
  resets the dict's PEP 509 version. Field offsets of `Object` / `PyDict` / `RefCell`
  are measured once from live objects (`note_layout`). The other cached ops go through the
  fast-hook leaves (`JIT_FAST_HOOKS`), which write back only their operands. The JIT is on by
  default (`Lang::jit_mode`'s default, `LUMEN_VM_JIT=0` turns it off).
- **Tracing and debugging** (`shared/trace.rs`). Python's trap op is `Lang::DEBUG_TRAP`, and its
  twins are the generic debugging twins (`debug::twin`, `Lang::twin_data` remaps the pc map,
  in-place marks and dead-register table): one trap op and one twin per prototype whether
  `sys.settrace` / `sys.setprofile` / `sys.monitoring`, a `Debugger` (`lumen-dap`), or both
  are active. `Lang::debug_trap_at` adds a trap before every legacy op (instruction events) and
  at pc 0. While a tool listens, `callee`, `call_shared` and `run_ns` run the twin
  closure; a debugger's own frame switching (`entry_hook`, rebasing running frames through
  `Lang::new_closure_in`, which wraps the twin closure in an opaque object `callee` accepts)
  works as for the other languages. The trap delivers Python's events first (call at pc 0,
  line events with CPython's rules, a line whose first legacy ops translate to no instruction
  starting at the next trapped op, instruction events, return before `Return`), then calls
  `debug::trap_op`. Python's tracer is not a `Debugger`: it needs instruction events, per-tool
  `sys.monitoring` filters and `f_lineno` jumps (`ExtFlow::Jump`), which the generic events do
  not carry. `throw_at` reports raise / reraise, `Lang::frame_unwind` (`UNWIND_HOOK`, new)
  the unwind event, the generator driver resume / throw / yield, and `call_native` /
  `call_other` the call / C return / C raise events. Per-frame state (`f_trace`,
  `f_trace_lines`, `f_trace_opcodes`, line bookkeeping, the frame object) lives in a table
  keyed by (thread, frame index) and is reset at the call trap. Frame objects of traced frames
  are live (PEP 667): they read the frame's registers, write `f_locals` and the trace fields
  back, and `f_lineno` assignment from a line event jumps (`jump::plan`, CPython's rules: out
  of `for` / `with` / `try` / `except` blocks, into `try` bodies, never into a `for` body or
  an `except` block; the plan lists the stack slots to drop, the saved exception an `except`
  block restores, and the handler blocks to keep and push, applied with
  `Thread::reset_top_handlers`, new). The translator emits local and upvalue tables (`Builder::local`),
  so debuggers see Python locals; `lumen-cli dap --lang py` debugs Python through
  `lumen-dap`'s Python adapter (`crates/lumen-dap/src/python.rs`). Code is registered with an
  attached debugger (`debug::loaded`) on its first call (`shared::set_debugged`).

Indicative timings against the stack VM that was removed (`fast` profile, paired runs on two pinned cores, median of 5, seconds;
scripts kept outside the repository: attribute loads / stores, calls and
recursion, dict stores / loads, allocation of object trees, generators, int / float loops,
string building and methods, method calls on an instance and a list):

| bench | old stack VM | shared | shared / old | shared, JIT on / off |
| --- | --- | --- | --- | --- |
| attr | 0.741 | 0.244 | 0.33 | 0.27-0.34 |
| call | 0.737 | 0.377 | 0.51 | 0.89-1.25 |
| dict | 0.480 | 0.479 | 0.99-1.00 | 1.04-1.09 |
| gc | 2.066 | 1.347 | 0.65 | 1.01-1.06 |
| gen | 0.324 | 0.438 | 1.01-1.35 | 1.04-1.08 |
| loop | 1.058 | 0.644 | 0.61 | 0.74-0.79 |
| str | 0.367 | 0.381 | 0.98-1.04 | 1.05-1.15 |
| meth | 1.612 | 0.584 | 0.36 | 1.09-1.17 |

(The machine was loaded; ranges are over repeated paired runs.)

After narrow write-back, inline globals, defaults on the direct path, inline `DISCARD` and
`is`, argument slices for natives and the short-entry rule (sequential runs alternating JIT
off / on, median of 5-7, a loaded machine): attr 0.26-0.28, call 0.56-0.60, dict 0.93-0.97,
gc 0.94-1.00, gen 0.99-1.12 (single outliers higher), loop 0.67-0.76, meth 0.87-1.01, str
0.98-1.09. Micro-benchmarks: builtin global reads 0.39, discarded call results 0.64,
`len` 0.74-0.82, calls with defaults and keywords 0.57, `__init__` from a type call 0.99-1.00,
callbacks from natives (`map(f, ...)`) 0.97, a `for` over a generator or `map` 1.08-1.25. The
JIT wins where loops, arithmetic, attributes, globals and Python calls dominate. Those
`for` loops lost because `FOR_ITER` over iterators the leaf did not step went through
`h_ext` (about 25 ns more per item than the interpreter's dispatch of the op); the leaf now
steps every iterator, and the JIT is on by default.

Correctness gate: `cargo test -p lumen-py --test corpus` fails the same 17 platform-only
scripts on Windows with the shared loop and with `LUMEN_VM_JIT=eager`.

### Removed with the stack VM

`Interp::exec` (the stack-VM dispatch in `vm.rs`) and its per-op arms, `Interp::frames` and
the `Frame` operand and block stacks, `call_inline` and the inline-frame return path,
`bind_frame` / `run_frame` / `push_frame`, the legacy generator body loop (`resume_frame`,
`delegate_of`, the delegated `yield from` chain), the frame-object live view of stack frames
(`running_at`, `legacy_back`, `frame_object(depth)`), the `trace.rs` hooks that fired from the
loop (`instrument`, `jump_event`, `branch_event`, `return_event`, `exception_event`,
`call_inline_monitored`), `jump::set_lineno` (`jump::plan` stays: the shared tracer applies
its plan), the `LUMEN_PY_LOOP` / `LUMEN_PY_LOOP_LOG` switches, `shared::enabled`,
`log_fallback` and the `shared-loop` cargo feature of `lumen-py`. `Frame` keeps what generators
and frame objects use: code, globals, locals, cells, position, the trace fields and a
generator's parked thread.

### Remaining
- Windows-only corpus gaps are platform modules (`_socket`, `os.WNOHANG`, POSIX-only
  `osmods`).
## Phases

1. **Base (done).** Each module above is extracted from `crates/lumen-js` into `lumen-vm`, made generic,
   and JS switched to it through aliases.
2. **Shared bytecode.** `bytecode` module and loop; Luau compiles to it first (no legacy loop to
   match; done), then JS behind the performance gate (opt-in, in progress), then Python (the only loop it has; the JIT is opt-in).
3. **Ports.** Python heap, collector and `OrderedMap` for dict are on `lumen-vm` (done); its bytecode and
   JIT are not. JS drops whatever duplicates remain. Luau's runtime is built on `lumen-vm` from the start.
4. **Conformance.** Luau's own conformance scripts (`tests/conformance/*.luau` of the upstream
   repository) run unmodified; JS keeps test262, Python keeps its corpus and CPython tests.

## Working rules for the extraction

- Follow `CLAUDE.md` (reuse before writing, no copies, shared crates, safety rules).
- Behaviour and performance of JS must not change: the moved code is the same code, generic.
  Keep `#[inline]` attributes, layouts, and JIT offset constants; add `const` assertions where a
  layout became generic.
- Build and test with the `fast` profile or debug, never fat LTO; run tests under `timeout`.
