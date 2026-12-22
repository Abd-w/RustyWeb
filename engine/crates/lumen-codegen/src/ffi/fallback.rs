//! Precompiled thunks for hosts that cannot generate code at run time (iOS), and for any host when
//! `LUMEN_FFI_STATIC` is set: the same contracts as the generated thunks, built from Rust
//! `extern "C"` functions.
//!
//! Both directions rest on two properties of the 64-bit C conventions (System V, Win64, AAPCS64
//! and Apple arm64). A scalar argument's place (an integer register, a floating-point register or
//! a stack offset) depends only on the parameter types, and the backends' own `arg_locs` compute
//! it. And the caller cleans up, so a call may pass more registers and stack words than the callee
//! reads. One Rust function type per shape therefore covers every lowered signature:
//!
//! - A forward call fills a [`Frame`] (every argument register plus a stack image) from the
//!   argument slots and calls the target through a type that passes all of it. An `F32` rides in
//!   the low half of an `f64` register and an `I32` in the low half of a `u64` one, which is where
//!   the callee reads them; a float result is read as `f64` and an `F32` result is its low half.
//! - A callback is an entry of a fixed pool of functions that take every argument register (and,
//!   in the stack shapes, [`STACK_WORDS`] stack words). Each entry knows its pool and slot, and
//!   finds the signature, context word and dispatcher there.
//!
//! A [`CallThunk`](super::CallThunk) carries no signature, so forward entries are a pool too: one
//! slot per signature in use, at most [`FORWARD_SLOTS`]. On Win64 the argument registers are
//! positional (the second argument is RDX or XMM1), so the classes of the first four parameters
//! are part of the function type: forward calls switch over the 16 combinations and callbacks get
//! a pool per combination.
//!
//! Limits: forward calls pass at most [`STACK_WORDS`] words of stack arguments, and each callback
//! pool holds a fixed number of live callbacks (64; 8 for the Win64 combinations with a float in
//! the first four parameters). Dropping a [`Slot`] frees its entry for reuse, so calling a dropped
//! thunk is as undefined as calling freed generated code.

use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use super::{Dispatcher, MAX_CALLBACK_ARGS};
use crate::ir::{Signature, Type};
use crate::machinst::PReg;

/// Stack words a forward call can pass and a stack-shape callback entry reads.
const STACK_WORDS: usize = 16;
const STACK_BYTES: usize = STACK_WORDS * 8;
/// Signatures that can have a live forward thunk at once.
const FORWARD_SLOTS: usize = 256;
/// The capacity of the largest callback pool.
const POOL: usize = 64;
/// Win64: argument registers are shared by position across the two classes.
const POSITIONAL: bool = cfg!(all(target_arch = "x86_64", windows));
/// Callback pools: by (uses stack, float result), or on Win64 by (float mask of the first four
/// parameters, float result).
const FAMILIES: usize = if POSITIONAL { 32 } else { 4 };

/// Where one argument lives: an index into the integer or float argument registers (on Win64 the
/// position), or bytes of the stack image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Loc {
    Int(usize),
    Float(usize),
    Stack { offset: usize, size: usize },
}

fn reg_loc(r: PReg, ints: &[PReg], floats: &[PReg]) -> Result<Loc, String> {
    if let Some(i) = ints.iter().position(|&x| x == r) {
        return Ok(Loc::Int(i));
    }
    if let Some(i) = floats.iter().position(|&x| x == r) {
        return Ok(Loc::Float(i));
    }
    Err("an argument register outside the argument registers".into())
}

fn stack_loc(offset: usize, size: usize) -> Result<Loc, String> {
    if offset + size > STACK_BYTES {
        return Err(format!("native calls on this target pass at most {STACK_BYTES} bytes of stack arguments"));
    }
    Ok(Loc::Stack { offset, size })
}

#[cfg(target_arch = "x86_64")]
fn host_locs(params: &[Type]) -> Result<Vec<Loc>, String> {
    use crate::x64::lower::{arg_locs, ArgLoc};
    let abi = crate::x64::regs::host_abi();
    let (locs, _) = arg_locs(&abi, params);
    locs.iter()
        .zip(params)
        .map(|(loc, t)| match loc {
            ArgLoc::Reg(r) => reg_loc(*r, abi.int_args, abi.float_args),
            ArgLoc::Stack(off) => stack_loc(*off as usize - abi.shadow as usize, t.bits() as usize / 8),
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn host_locs(params: &[Type]) -> Result<Vec<Loc>, String> {
    use crate::aarch64::lower::{arg_locs, ArgLoc};
    let abi = crate::aarch64::regs::host_abi();
    let (locs, _) = arg_locs(&abi, params);
    locs.iter()
        .map(|loc| match loc {
            ArgLoc::Reg(r) => reg_loc(*r, abi.int_args(), abi.float_args()),
            ArgLoc::Stack(off, bytes) => stack_loc(*off as usize, *bytes as usize),
        })
        .collect()
}

/// A lowered signature with the place of every parameter.
struct Layout {
    params: Vec<Type>,
    locs: Vec<Loc>,
    result: Option<Type>,
}

impl Layout {
    fn new(sig: &Signature) -> Result<Layout, String> {
        Ok(Layout { params: sig.params.clone(), locs: host_locs(&sig.params)?, result: sig.results.first().copied() })
    }

    fn float_result(&self) -> bool {
        self.result.is_some_and(|t| t.is_float())
    }

    fn stack_words(&self) -> usize {
        self.locs
            .iter()
            .map(|l| match *l {
                Loc::Stack { offset, size } => (offset + size).div_ceil(8),
                _ => 0,
            })
            .max()
            .unwrap_or(0)
    }

    /// Win64: bit `i` set when parameter `i < 4` is passed in an XMM register.
    fn positional_mask(&self) -> usize {
        self.locs.iter().fold(0, |m, l| match *l {
            Loc::Float(i) if i < 4 => m | (1 << i),
            _ => m,
        })
    }

    fn family(&self) -> usize {
        let shape = if POSITIONAL { self.positional_mask() } else { usize::from(self.stack_words() > 0) };
        shape * 2 + usize::from(self.float_result())
    }
}

/// The low bits of `v` that carry a value of type `t`, zero-extended.
fn low_bits(t: Type, v: u64) -> u64 {
    match t {
        Type::I32 | Type::F32 => v as u32 as u64,
        _ => v,
    }
}

/// Every argument register and the stack argument area of one call.
struct Frame {
    ints: [u64; 8],
    floats: [u64; 8],
    stack: [u8; STACK_BYTES],
}

impl Frame {
    fn new() -> Frame {
        Frame { ints: [0; 8], floats: [0; 8], stack: [0; STACK_BYTES] }
    }

    fn put(&mut self, loc: Loc, v: u64) {
        match loc {
            Loc::Int(i) => self.ints[i] = v,
            Loc::Float(i) => self.floats[i] = v,
            Loc::Stack { offset, size } => self.stack[offset..offset + size].copy_from_slice(&v.to_le_bytes()[..size]),
        }
    }

    fn get(&self, loc: Loc) -> u64 {
        match loc {
            Loc::Int(i) => self.ints[i],
            Loc::Float(i) => self.floats[i],
            Loc::Stack { offset, size } => {
                let mut b = [0u8; 8];
                b[..size].copy_from_slice(&self.stack[offset..offset + size]);
                u64::from_le_bytes(b)
            }
        }
    }

    fn word(&self, k: usize) -> u64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.stack[k * 8..k * 8 + 8]);
        u64::from_le_bytes(b)
    }

    fn set_words(&mut self, words: &[u64]) {
        for (k, w) in words.iter().enumerate() {
            self.stack[k * 8..k * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
    }
}

macro_rules! word_ty {
    ($k:literal) => {
        u64
    };
}

#[cfg(all(target_arch = "x86_64", windows))]
macro_rules! reg_ty {
    (I) => {
        u64
    };
    (F) => {
        f64
    };
}

#[cfg(all(target_arch = "x86_64", windows))]
macro_rules! reg_val {
    (I, $fr:ident, $i:literal) => {
        $fr.ints[$i]
    };
    (F, $fr:ident, $i:literal) => {
        f64::from_bits($fr.floats[$i])
    };
}

/// Calls C function `$f` with every argument register of `$fr` and the stack words listed.
#[cfg(all(target_arch = "x86_64", not(windows)))]
macro_rules! native_call {
    ($f:expr, $fr:expr, $ret:ty, [$($k:literal)*]) => {{
        let fr: &Frame = $fr;
        // SAFETY: (the caller's) `$f` is a C function whose arguments are in `fr`.
        type G = unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, f64, f64, f64, f64, f64, f64, f64, f64 $(, word_ty!($k))*) -> $ret;
        let g = unsafe { std::mem::transmute::<usize, G>($f as usize) };
        let [i0, i1, i2, i3, i4, i5, ..] = fr.ints;
        let [f0, f1, f2, f3, f4, f5, f6, f7] = fr.floats.map(f64::from_bits);
        // SAFETY: as above.
        unsafe { g(i0, i1, i2, i3, i4, i5, f0, f1, f2, f3, f4, f5, f6, f7 $(, fr.word($k))*) }
    }};
}

#[cfg(target_arch = "aarch64")]
macro_rules! native_call {
    ($f:expr, $fr:expr, $ret:ty, [$($k:literal)*]) => {{
        let fr: &Frame = $fr;
        // SAFETY: (the caller's) `$f` is a C function whose arguments are in `fr`.
        type G = unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, u64, f64, f64, f64, f64, f64, f64, f64, f64 $(, word_ty!($k))*) -> $ret;
        let g = unsafe { std::mem::transmute::<usize, G>($f as usize) };
        let [i0, i1, i2, i3, i4, i5, i6, i7] = fr.ints;
        let [f0, f1, f2, f3, f4, f5, f6, f7] = fr.floats.map(f64::from_bits);
        // SAFETY: as above.
        unsafe { g(i0, i1, i2, i3, i4, i5, i6, i7, f0, f1, f2, f3, f4, f5, f6, f7 $(, fr.word($k))*) }
    }};
}

/// Win64: the first four arguments as `$a..$d` (`I` in RCX..R9, `F` in XMM0..3), then the stack
/// words listed.
#[cfg(all(target_arch = "x86_64", windows))]
macro_rules! native_call {
    ($f:expr, $fr:expr, $ret:ty, [$a:ident $b:ident $c:ident $d:ident], [$($k:literal)*]) => {{
        let fr: &Frame = $fr;
        // SAFETY: (the caller's) `$f` is a C function whose arguments are in `fr`.
        type G = unsafe extern "C" fn(reg_ty!($a), reg_ty!($b), reg_ty!($c), reg_ty!($d) $(, word_ty!($k))*) -> $ret;
        let g = unsafe { std::mem::transmute::<usize, G>($f as usize) };
        // SAFETY: as above.
        unsafe { g(reg_val!($a, fr, 0), reg_val!($b, fr, 1), reg_val!($c, fr, 2), reg_val!($d, fr, 3) $(, fr.word($k))*) }
    }};
}

/// Calls `f` with the arguments in `fr` (`words` of them on the stack) and returns the raw result
/// register: the integer one, or the float one's bits when `float_ret`.
///
/// # Safety
/// `f` must be a C function whose parameters are where `fr` puts them.
#[cfg(not(all(target_arch = "x86_64", windows)))]
unsafe fn invoke(f: u64, fr: &Frame, words: usize, _mask: usize, float_ret: bool) -> u64 {
    macro_rules! call {
        ($($k:literal)*) => {
            if float_ret {
                let r: f64 = native_call!(f, fr, f64, [$($k)*]);
                r.to_bits()
            } else {
                native_call!(f, fr, u64, [$($k)*])
            }
        };
    }
    match words {
        0 => call!(),
        1..=4 => call!(0 1 2 3),
        _ => call!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15),
    }
}

/// Calls `f` with the arguments in `fr` (`words` of them on the stack; bit `i` of `mask` set when
/// argument `i < 4` is a float) and returns the raw result register: RAX, or XMM0's bits when
/// `float_ret`.
///
/// # Safety
/// `f` must be a C function whose parameters are where `fr` puts them.
#[cfg(all(target_arch = "x86_64", windows))]
unsafe fn invoke(f: u64, fr: &Frame, words: usize, mask: usize, float_ret: bool) -> u64 {
    macro_rules! call {
        ($a:ident $b:ident $c:ident $d:ident) => {
            match (words, float_ret) {
                (0, false) => native_call!(f, fr, u64, [$a $b $c $d], []),
                (0, true) => {
                    let r: f64 = native_call!(f, fr, f64, [$a $b $c $d], []);
                    r.to_bits()
                }
                (1..=4, false) => native_call!(f, fr, u64, [$a $b $c $d], [0 1 2 3]),
                (1..=4, true) => {
                    let r: f64 = native_call!(f, fr, f64, [$a $b $c $d], [0 1 2 3]);
                    r.to_bits()
                }
                (_, false) => native_call!(f, fr, u64, [$a $b $c $d], [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]),
                (_, true) => {
                    let r: f64 = native_call!(f, fr, f64, [$a $b $c $d], [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]);
                    r.to_bits()
                }
            }
        };
    }
    match mask & 15 {
        0 => call!(I I I I),
        1 => call!(F I I I),
        2 => call!(I F I I),
        3 => call!(F F I I),
        4 => call!(I I F I),
        5 => call!(F I F I),
        6 => call!(I F F I),
        7 => call!(F F F I),
        8 => call!(I I I F),
        9 => call!(F I I F),
        10 => call!(I F I F),
        11 => call!(F F I F),
        12 => call!(I I F F),
        13 => call!(F I F F),
        14 => call!(I F F F),
        _ => call!(F F F F),
    }
}

// ---- forward calls ----------------------------------------------------------------------------

struct Interned {
    sig: Signature,
    slot: usize,
    refs: usize,
}

static FORWARD_LAYOUTS: [AtomicPtr<Layout>; FORWARD_SLOTS] = [const { AtomicPtr::new(ptr::null_mut()) }; FORWARD_SLOTS];
/// The signature of every used forward slot. Slots `0..len` are in use; a slot whose thunks are all
/// dropped keeps its signature until a new signature needs the slot.
static FORWARD_INDEX: Mutex<Vec<Interned>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The forward entry for `sig` and the slot that keeps it.
pub(super) fn call_thunk(sig: &Signature) -> Result<(u64, Slot), String> {
    let mut index = lock(&FORWARD_INDEX);
    if let Some(e) = index.iter_mut().find(|e| e.sig == *sig) {
        e.refs += 1;
        return Ok((forward_entries()[e.slot], Slot::Forward(e.slot)));
    }
    let layout = Layout::new(sig)?;
    let slot = if index.len() < FORWARD_SLOTS {
        index.len()
    } else {
        let k = index
            .iter()
            .position(|e| e.refs == 0)
            .ok_or_else(|| format!("more than {FORWARD_SLOTS} native call signatures are in use at once on a target without run-time code generation"))?;
        index.swap_remove(k).slot
    };
    let old = FORWARD_LAYOUTS[slot].swap(Box::into_raw(Box::new(layout)), Ordering::AcqRel);
    if !old.is_null() {
        // SAFETY: `old` came from `Box::into_raw`, and no thunk of its signature is alive.
        drop(unsafe { Box::from_raw(old) });
    }
    index.push(Interned { sig: sig.clone(), slot, refs: 1 });
    Ok((forward_entries()[slot], Slot::Forward(slot)))
}

fn release_forward(slot: usize) {
    if let Some(e) = lock(&FORWARD_INDEX).iter_mut().find(|e| e.slot == slot) {
        e.refs = e.refs.saturating_sub(1);
    }
}

/// The body of every forward entry (see [`CallThunk`](super::CallThunk)).
///
/// # Safety
/// `args` holds one slot per parameter of the slot's signature, `ret` is writable when it has a
/// result, and `target` is a C function of that signature.
unsafe fn forward(slot: usize, target: u64, args: *const u64, ret: *mut u64) {
    let p = FORWARD_LAYOUTS[slot].load(Ordering::Acquire);
    if p.is_null() {
        return;
    }
    // SAFETY: a used slot's layout stays allocated while any thunk of it is alive.
    let layout = unsafe { &*p };
    let mut fr = Frame::new();
    for (i, &loc) in layout.locs.iter().enumerate() {
        // SAFETY: the caller passes one slot per parameter.
        fr.put(loc, unsafe { args.add(i).read() });
    }
    // SAFETY: `fr` holds the arguments where the host ABI puts them for `target`.
    let r = unsafe { invoke(target, &fr, layout.stack_words(), layout.positional_mask(), layout.float_result()) };
    match layout.result {
        // SAFETY: the caller passes a writable result slot.
        Some(Type::I32 | Type::F32) => unsafe { ret.cast::<u32>().write_unaligned(r as u32) },
        Some(_) => unsafe { ret.write_unaligned(r) },
        None => {}
    }
}

/// Forward entry `HI * 16 + LO`.
unsafe extern "C" fn forward_entry<const HI: usize, const LO: usize>(target: u64, args: *const u64, ret: *mut u64) {
    // SAFETY: the caller keeps the `CallThunk` contract for this slot's signature.
    unsafe { forward(HI * 16 + LO, target, args, ret) }
}

macro_rules! slots16 {
    ($m:ident!($($a:tt)*)) => {
        $m!($($a)* [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15])
    };
}

macro_rules! forward_row {
    ($hi:literal [$($lo:literal)*]) => {
        [$(forward_entry::<$hi, $lo> as *const () as u64),*]
    };
}

fn forward_entries() -> &'static [u64] {
    static ENTRIES: OnceLock<Vec<u64>> = OnceLock::new();
    ENTRIES.get_or_init(|| {
        let rows = [
            slots16!(forward_row!(0)),
            slots16!(forward_row!(1)),
            slots16!(forward_row!(2)),
            slots16!(forward_row!(3)),
            slots16!(forward_row!(4)),
            slots16!(forward_row!(5)),
            slots16!(forward_row!(6)),
            slots16!(forward_row!(7)),
            slots16!(forward_row!(8)),
            slots16!(forward_row!(9)),
            slots16!(forward_row!(10)),
            slots16!(forward_row!(11)),
            slots16!(forward_row!(12)),
            slots16!(forward_row!(13)),
            slots16!(forward_row!(14)),
            slots16!(forward_row!(15)),
        ];
        let entries: Vec<u64> = rows.iter().flatten().copied().collect();
        debug_assert_eq!(entries.len(), FORWARD_SLOTS);
        entries
    })
}

// ---- callbacks --------------------------------------------------------------------------------

struct Callback {
    layout: Layout,
    ctx: u64,
    dispatch: Dispatcher,
}

static CALLBACKS: [[AtomicPtr<Callback>; POOL]; FAMILIES] = [const { [const { AtomicPtr::new(ptr::null_mut()) }; POOL] }; FAMILIES];

/// A callback entry for `sig` that calls `dispatch(ctx, ..)`, and the slot that keeps it.
pub(super) fn callback_thunk(sig: &Signature, ctx: u64, dispatch: Dispatcher) -> Result<(u64, Slot), String> {
    let layout = Layout::new(sig)?;
    let family = layout.family();
    let entries = &pools()[family];
    let cb = Box::into_raw(Box::new(Callback { layout, ctx, dispatch }));
    for (slot, &entry) in entries.iter().enumerate() {
        if CALLBACKS[family][slot].compare_exchange(ptr::null_mut(), cb, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            return Ok((entry, Slot::Callback { family, slot }));
        }
    }
    // SAFETY: `cb` came from `Box::into_raw` and was never published.
    drop(unsafe { Box::from_raw(cb) });
    Err(format!(
        "all {} native callbacks of this signature shape are in use; this target has no run-time code generation, so callbacks come from a fixed pool",
        entries.len()
    ))
}

fn release_callback(family: usize, slot: usize) {
    let p = CALLBACKS[family][slot].swap(ptr::null_mut(), Ordering::AcqRel);
    if !p.is_null() {
        // SAFETY: `p` came from `Box::into_raw`; the slot no longer publishes it.
        drop(unsafe { Box::from_raw(p) });
    }
}

/// The body of every callback entry: widens the arguments of the slot's signature out of `fr`,
/// calls the dispatcher and narrows its result. Kept out of line so that no entry can turn the
/// dispatcher call into a tail call that reuses the entry's incoming stack arguments.
#[inline(never)]
fn callback(family: usize, slot: usize, fr: &Frame) -> u64 {
    let p = CALLBACKS[family][slot].load(Ordering::Acquire);
    if p.is_null() {
        return 0;
    }
    // SAFETY: a slot holds a live callback until its thunk is dropped, and native code only calls
    // a callback while its thunk is alive.
    let cb = unsafe { &*p };
    let mut w = [0u64; MAX_CALLBACK_ARGS];
    for ((word, &t), &loc) in w.iter_mut().zip(&cb.layout.params).zip(&cb.layout.locs) {
        *word = low_bits(t, fr.get(loc));
    }
    // SAFETY: `dispatch` is the dispatcher the callback was made with.
    let r = unsafe { (cb.dispatch)(cb.ctx, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15]) };
    cb.layout.result.map_or(0, |t| low_bits(t, r))
}

/// A callback entry taking every argument register (integer ones `$i`) and the stack words `$s`.
#[cfg(not(all(target_arch = "x86_64", windows)))]
macro_rules! callback_entry {
    ($name:ident, [$($i:ident)*], [$($s:ident)*], $ret:ty, $conv:path) => {
        extern "C" fn $name<const FAMILY: usize, const SLOT: usize>(
            $($i: u64,)* f0: f64, f1: f64, f2: f64, f3: f64, f4: f64, f5: f64, f6: f64, f7: f64 $(, $s: u64)*
        ) -> $ret {
            let mut fr = Frame::new();
            let ints = [$($i),*];
            fr.ints[..ints.len()].copy_from_slice(&ints);
            fr.floats = [f0, f1, f2, f3, f4, f5, f6, f7].map(f64::to_bits);
            fr.set_words(&[$($s),*]);
            $conv(std::hint::black_box(callback(FAMILY, SLOT, &fr)))
        }
    };
}

#[cfg(all(target_arch = "x86_64", not(windows)))]
callback_entry!(regs_int, [i0 i1 i2 i3 i4 i5], [], u64, std::convert::identity);
#[cfg(all(target_arch = "x86_64", not(windows)))]
callback_entry!(regs_float, [i0 i1 i2 i3 i4 i5], [], f64, f64::from_bits);
#[cfg(all(target_arch = "x86_64", not(windows)))]
callback_entry!(stack_int, [i0 i1 i2 i3 i4 i5], [s0 s1 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 s12 s13 s14 s15], u64, std::convert::identity);
#[cfg(all(target_arch = "x86_64", not(windows)))]
callback_entry!(stack_float, [i0 i1 i2 i3 i4 i5], [s0 s1 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 s12 s13 s14 s15], f64, f64::from_bits);

#[cfg(target_arch = "aarch64")]
callback_entry!(regs_int, [i0 i1 i2 i3 i4 i5 i6 i7], [], u64, std::convert::identity);
#[cfg(target_arch = "aarch64")]
callback_entry!(regs_float, [i0 i1 i2 i3 i4 i5 i6 i7], [], f64, f64::from_bits);
#[cfg(target_arch = "aarch64")]
callback_entry!(stack_int, [i0 i1 i2 i3 i4 i5 i6 i7], [s0 s1 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 s12 s13 s14 s15], u64, std::convert::identity);
#[cfg(target_arch = "aarch64")]
callback_entry!(stack_float, [i0 i1 i2 i3 i4 i5 i6 i7], [s0 s1 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 s12 s13 s14 s15], f64, f64::from_bits);

#[cfg(all(target_arch = "x86_64", windows))]
trait RegBits {
    fn bits(self) -> u64;
}

#[cfg(all(target_arch = "x86_64", windows))]
impl RegBits for u64 {
    fn bits(self) -> u64 {
        self
    }
}

#[cfg(all(target_arch = "x86_64", windows))]
impl RegBits for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

/// A Win64 callback entry: the first four arguments typed `$a..$d` (`I` or `F`), then
/// [`STACK_WORDS`] stack words. A register value goes to both register files of its position;
/// the layout reads the one its type uses.
#[cfg(all(target_arch = "x86_64", windows))]
macro_rules! win64_entry {
    ($name:ident, $a:ident $b:ident $c:ident $d:ident, $ret:ty, $conv:path) => {
        pub(super) extern "C" fn $name<const FAMILY: usize, const SLOT: usize>(
            r0: reg_ty!($a),
            r1: reg_ty!($b),
            r2: reg_ty!($c),
            r3: reg_ty!($d),
            s0: u64,
            s1: u64,
            s2: u64,
            s3: u64,
            s4: u64,
            s5: u64,
            s6: u64,
            s7: u64,
            s8: u64,
            s9: u64,
            s10: u64,
            s11: u64,
            s12: u64,
            s13: u64,
            s14: u64,
            s15: u64,
        ) -> $ret {
            let regs = [r0.bits(), r1.bits(), r2.bits(), r3.bits()];
            let mut fr = Frame::new();
            fr.ints[..4].copy_from_slice(&regs);
            fr.floats[..4].copy_from_slice(&regs);
            fr.set_words(&[s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15]);
            $conv(std::hint::black_box(callback(FAMILY, SLOT, &fr)))
        }
    };
}

#[cfg(all(target_arch = "x86_64", windows))]
mod win64 {
    use super::{callback, Frame, RegBits};

    win64_entry!(w0i, I I I I, u64, std::convert::identity);
    win64_entry!(w0f, I I I I, f64, f64::from_bits);
    win64_entry!(w1i, F I I I, u64, std::convert::identity);
    win64_entry!(w1f, F I I I, f64, f64::from_bits);
    win64_entry!(w2i, I F I I, u64, std::convert::identity);
    win64_entry!(w2f, I F I I, f64, f64::from_bits);
    win64_entry!(w3i, F F I I, u64, std::convert::identity);
    win64_entry!(w3f, F F I I, f64, f64::from_bits);
    win64_entry!(w4i, I I F I, u64, std::convert::identity);
    win64_entry!(w4f, I I F I, f64, f64::from_bits);
    win64_entry!(w5i, F I F I, u64, std::convert::identity);
    win64_entry!(w5f, F I F I, f64, f64::from_bits);
    win64_entry!(w6i, I F F I, u64, std::convert::identity);
    win64_entry!(w6f, I F F I, f64, f64::from_bits);
    win64_entry!(w7i, F F F I, u64, std::convert::identity);
    win64_entry!(w7f, F F F I, f64, f64::from_bits);
    win64_entry!(w8i, I I I F, u64, std::convert::identity);
    win64_entry!(w8f, I I I F, f64, f64::from_bits);
    win64_entry!(w9i, F I I F, u64, std::convert::identity);
    win64_entry!(w9f, F I I F, f64, f64::from_bits);
    win64_entry!(w10i, I F I F, u64, std::convert::identity);
    win64_entry!(w10f, I F I F, f64, f64::from_bits);
    win64_entry!(w11i, F F I F, u64, std::convert::identity);
    win64_entry!(w11f, F F I F, f64, f64::from_bits);
    win64_entry!(w12i, I I F F, u64, std::convert::identity);
    win64_entry!(w12f, I I F F, f64, f64::from_bits);
    win64_entry!(w13i, F I F F, u64, std::convert::identity);
    win64_entry!(w13f, F I F F, f64, f64::from_bits);
    win64_entry!(w14i, I F F F, u64, std::convert::identity);
    win64_entry!(w14f, I F F F, f64, f64::from_bits);
    win64_entry!(w15i, F F F F, u64, std::convert::identity);
    win64_entry!(w15f, F F F F, f64, f64::from_bits);
}

macro_rules! slots64 {
    ($m:ident!($($a:tt)*)) => {
        $m!($($a)* [
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
            32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63
        ])
    };
}

#[cfg(all(target_arch = "x86_64", windows))]
macro_rules! slots8 {
    ($m:ident!($($a:tt)*)) => {
        $m!($($a)* [0 1 2 3 4 5 6 7])
    };
}

/// The addresses of the entries of callback pool `$fam`, made from entry function `$f`.
macro_rules! pool {
    ($f:ident, $fam:literal [$($n:literal)*]) => {
        vec![$($f::<$fam, $n> as *const () as u64),*]
    };
}

#[cfg(not(all(target_arch = "x86_64", windows)))]
fn build_pools() -> Vec<Vec<u64>> {
    vec![
        slots64!(pool!(regs_int, 0)),
        slots64!(pool!(regs_float, 1)),
        slots64!(pool!(stack_int, 2)),
        slots64!(pool!(stack_float, 3)),
    ]
}

#[cfg(all(target_arch = "x86_64", windows))]
fn build_pools() -> Vec<Vec<u64>> {
    use win64::*;
    vec![
        slots64!(pool!(w0i, 0)),
        slots64!(pool!(w0f, 1)),
        slots8!(pool!(w1i, 2)),
        slots8!(pool!(w1f, 3)),
        slots8!(pool!(w2i, 4)),
        slots8!(pool!(w2f, 5)),
        slots8!(pool!(w3i, 6)),
        slots8!(pool!(w3f, 7)),
        slots8!(pool!(w4i, 8)),
        slots8!(pool!(w4f, 9)),
        slots8!(pool!(w5i, 10)),
        slots8!(pool!(w5f, 11)),
        slots8!(pool!(w6i, 12)),
        slots8!(pool!(w6f, 13)),
        slots8!(pool!(w7i, 14)),
        slots8!(pool!(w7f, 15)),
        slots8!(pool!(w8i, 16)),
        slots8!(pool!(w8f, 17)),
        slots8!(pool!(w9i, 18)),
        slots8!(pool!(w9f, 19)),
        slots8!(pool!(w10i, 20)),
        slots8!(pool!(w10f, 21)),
        slots8!(pool!(w11i, 22)),
        slots8!(pool!(w11f, 23)),
        slots8!(pool!(w12i, 24)),
        slots8!(pool!(w12f, 25)),
        slots8!(pool!(w13i, 26)),
        slots8!(pool!(w13f, 27)),
        slots8!(pool!(w14i, 28)),
        slots8!(pool!(w14f, 29)),
        slots8!(pool!(w15i, 30)),
        slots8!(pool!(w15f, 31)),
    ]
}

/// The entry addresses of every callback pool, by family.
fn pools() -> &'static [Vec<u64>] {
    static POOLS: OnceLock<Vec<Vec<u64>>> = OnceLock::new();
    POOLS.get_or_init(|| {
        let pools = build_pools();
        debug_assert!(pools.len() == FAMILIES && pools.iter().all(|p| p.len() <= POOL));
        pools
    })
}

/// A pool entry held by a thunk; dropping it frees the entry.
pub(super) enum Slot {
    Forward(usize),
    Callback { family: usize, slot: usize },
}

impl Drop for Slot {
    fn drop(&mut self) {
        match *self {
            Slot::Forward(slot) => release_forward(slot),
            Slot::Callback { family, slot } => release_callback(family, slot),
        }
    }
}

#[cfg(test)]
pub(super) fn pool_len(sig: &Signature) -> usize {
    Layout::new(sig).map_or(0, |l| pools()[l.family()].len())
}
