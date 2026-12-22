//! A growable array whose pointer, length and capacity sit at fixed offsets, so native code can
//! read and push it inline (the thread's frame, handler and register stacks; see `jit`). It is a
//! `Vec` taken apart: growth and drop go through `Vec`.

use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};

#[repr(C)]
pub(crate) struct Stack<T> {
    pub(crate) ptr: *mut T,
    pub(crate) len: usize,
    pub(crate) cap: usize,
}

impl<T> Stack<T> {
    pub(crate) fn new() -> Self {
        Self::from_vec(Vec::new())
    }

    pub(crate) fn from_vec(v: Vec<T>) -> Self {
        let mut v = ManuallyDrop::new(v);
        Stack {
            ptr: v.as_mut_ptr(),
            len: v.len(),
            cap: v.capacity(),
        }
    }

    pub(crate) fn into_vec(self) -> Vec<T> {
        let s = ManuallyDrop::new(self);
        // SAFETY: the parts came from a `Vec` and track its state.
        unsafe { Vec::from_raw_parts(s.ptr, s.len, s.cap) }
    }

    /// Run `f` on the `Vec` these parts make.
    #[inline]
    fn with_vec<R>(&mut self, f: impl FnOnce(&mut Vec<T>) -> R) -> R {
        // SAFETY: as `into_vec`; the parts are written back before anything else sees them.
        let mut v = ManuallyDrop::new(unsafe { Vec::from_raw_parts(self.ptr, self.len, self.cap) });
        let r = f(&mut v);
        self.ptr = v.as_mut_ptr();
        self.len = v.len();
        self.cap = v.capacity();
        r
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, t: T) {
        if self.len == self.cap {
            self.grow_one();
        }
        // SAFETY: `len < cap`.
        unsafe { self.ptr.add(self.len).write(t) };
        self.len += 1;
    }

    #[cold]
    #[inline(never)]
    fn grow_one(&mut self) {
        self.with_vec(|v| v.reserve(1));
    }

    #[inline(always)]
    pub(crate) fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: the element at the old `len - 1` is initialized and no longer counted.
        Some(unsafe { self.ptr.add(self.len).read() })
    }

    pub(crate) fn truncate(&mut self, n: usize) {
        if n < self.len {
            self.with_vec(|v| v.truncate(n));
        }
    }

    pub(crate) fn clear(&mut self) {
        self.truncate(0);
    }

    pub(crate) fn resize_with(&mut self, n: usize, f: impl FnMut() -> T) {
        self.with_vec(|v| v.resize_with(n, f));
    }
}

impl<T> Default for Stack<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Drop for Stack<T> {
    fn drop(&mut self) {
        // SAFETY: as `into_vec`.
        drop(unsafe { Vec::from_raw_parts(self.ptr, self.len, self.cap) });
    }
}

impl<T> Deref for Stack<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: `ptr` is valid for `len` initialized elements (dangling and aligned when 0).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T> DerefMut for Stack<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as `deref`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
