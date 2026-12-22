//! The entry vector: a 16-byte thin vector (pointer, `u32` length, `u32` capacity) that can
//! also *share* a read-only block with other vectors. JS property maps keep their values in one
//! (`EntryVec<Property>`).
//!
//! Shared mode (`cap == 0 && len > 0`): `ptr` points into a refcounted block whose entries are
//! never mutated in place; the first mutable access copies them out into an owned allocation
//! (copy-on-write). JS closures use it: every instance of one function shares its template's
//! `length`/`name` entries, so the ordinary closure allocates no entry storage at all. Owned
//! mode is a plain vector.
//!
//! Inline mode (`cap & INLINE_FLAG`): `ptr` points at slots trailing the owning object's own
//! heap box (an inline slot class), so a small object's entries need no allocation. The storage
//! belongs to the box, not to this vector: an inline `EntryVec` (and whatever holds it) must stay
//! inside that object. Only object construction installs it, and nothing may move it out of a
//! live object (it is replaced by assignment, which drops the old one in place). Growing past the
//! inline slots moves the entries to an ordinary heap buffer. A JIT only needs `cap != 0`
//! ("owned, writable in place"), which inline mode satisfies.
use std::alloc::{Layout, alloc, dealloc, handle_alloc_error, realloc};
use std::cell::Cell;
use std::ptr::NonNull;

/// Header of a shared block; the entries follow it (its size keeps them 16-byte aligned).
#[repr(C, align(16))]
struct SharedHeader {
    strong: Cell<usize>,
    len: usize,
}

const HEADER: usize = std::mem::size_of::<SharedHeader>();

pub struct EntryVec<T> {
    ptr: NonNull<T>,
    len: u32,
    cap: u32,
}

/// `cap` bit marking inline storage (see the module docs); the low bits are the slot count.
pub const INLINE_FLAG: u32 = 1 << 31;
/// Largest distance from an inline `EntryVec` to its storage: both live in one heap box.
const INLINE_REACH: usize = 256;

/// Field offsets for JIT inline reads (the same for every `T`).
pub const ENTRY_VEC_PTR: usize = std::mem::offset_of!(EntryVec<u8>, ptr);
pub const ENTRY_VEC_LEN: usize = std::mem::offset_of!(EntryVec<u8>, len);
pub const ENTRY_VEC_CAP: usize = std::mem::offset_of!(EntryVec<u8>, cap);

impl<T> EntryVec<T> {
    pub const fn new() -> Self {
        EntryVec {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        let mut v = EntryVec::new();
        if cap != 0 {
            v.grow_to(cap);
        }
        v
    }

    fn owned_layout(cap: usize) -> Layout {
        Layout::array::<T>(cap).expect("entry vector too large")
    }

    fn shared_layout(len: usize) -> Layout {
        const { assert!(std::mem::align_of::<T>() <= std::mem::align_of::<SharedHeader>()) };
        Layout::from_size_align(HEADER + len * std::mem::size_of::<T>(), 16).expect("entry block too large")
    }

    #[inline]
    pub fn is_shared(&self) -> bool {
        self.cap == 0 && self.len != 0
    }

    pub fn is_inline_storage(&self) -> bool {
        self.is_inline()
    }

    #[inline(always)]
    fn is_inline(&self) -> bool {
        self.cap & INLINE_FLAG != 0
    }

    /// Slot count of the owned or inline buffer.
    #[inline(always)]
    fn cap_slots(&self) -> usize {
        (self.cap & !INLINE_FLAG) as usize
    }

    /// Guard against the one misuse inline mode cannot survive: this vector having been moved
    /// out of the object whose box holds its storage.
    #[inline(always)]
    fn check_inline_home(&self) {
        let d = (self.ptr.as_ptr() as usize).wrapping_sub(self as *const Self as usize);
        assert!(
            d < INLINE_REACH,
            "inline entry storage moved out of its object"
        );
    }

    /// An inline-mode vector over `cap` slots at `buf` whose first `len` are already
    /// initialized, built by value for a box under construction (the fast allocation paths
    /// write it straight into the new box, so no home check runs here).
    ///
    /// # Safety
    /// `buf` must be the inline area of the heap box that will contain the value, valid for
    /// `cap` properties for as long as that box's object lives; the value must be written into
    /// that box before anything reads it.
    #[inline(always)]
    pub const unsafe fn inline_raw(
        buf: *mut T,
        len: usize,
        cap: usize,
    ) -> Self {
        EntryVec {
            ptr: NonNull::new_unchecked(buf),
            len: len as u32,
            cap: cap as u32 | INLINE_FLAG,
        }
    }

    /// Move an owned buffer of at most `n` entries (or nothing at all) into `buf`, making it this
    /// vector's inline storage. Shared and larger vectors are left alone.
    ///
    /// # Safety
    /// `buf` must be the inline area of the heap box that contains `self`, valid for `n`
    /// properties for as long as that box's object lives.
    pub unsafe fn move_to_inline(&mut self, buf: *mut T, n: usize) {
        if self.is_shared() || self.is_inline() || self.len as usize > n {
            return;
        }
        let len = self.len as usize;
        if self.cap != 0 {
            std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), buf, len);
            dealloc(
                self.ptr.as_ptr().cast(),
                Self::owned_layout(self.cap as usize),
            );
        }
        self.ptr = NonNull::new_unchecked(buf);
        self.cap = n as u32 | INLINE_FLAG;
        self.check_inline_home();
    }

    #[inline]
    fn shared_header(&self) -> &SharedHeader {
        debug_assert!(self.is_shared());
        unsafe { &*((self.ptr.as_ptr() as *const u8).sub(HEADER) as *const SharedHeader) }
    }

    /// Two vectors sharing the same block.
    pub fn shares_with(&self, other: &Self) -> bool {
        self.is_shared() && other.is_shared() && self.ptr == other.ptr
    }

    /// Move this vector's entries into a shared block, so clones share instead of copying.
    /// No-op when already shared.
    pub fn make_shared(&mut self) {
        if self.is_shared() || self.len == 0 {
            return;
        }
        let len = self.len as usize;
        let layout = Self::shared_layout(len);
        let _mem = lumen_common::memcat::enter_if_generic(lumen_common::memcat::CategoryTag::PROPS);
        let block = unsafe { alloc(layout) };
        if block.is_null() {
            handle_alloc_error(layout);
        }
        unsafe {
            block.cast::<SharedHeader>().write(SharedHeader {
                strong: Cell::new(1),
                len,
            });
            let entries = block.add(HEADER).cast::<T>();
            std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), entries, len);
            if !self.is_inline() {
                dealloc(
                    self.ptr.as_ptr().cast(),
                    Self::owned_layout(self.cap as usize),
                );
            }
            self.ptr = NonNull::new_unchecked(entries);
        }
        self.cap = 0;
    }

    /// Give back the unused tail of an owned heap buffer holding at least `min_slack` spare
    /// slots. Inline, shared and empty vectors are left alone.
    pub fn trim_slack(&mut self, min_slack: usize) {
        if self.cap != 0 && !self.is_inline() && self.len != 0 {
            let len = self.len as usize;
            if self.cap as usize >= len + min_slack {
                self.grow_to(len);
            }
        }
    }

    /// Shrink an owned heap buffer to its length (freeing it when empty). Inline and shared
    /// vectors are left alone. Returns the bytes given back.
    pub fn release_slack(&mut self) -> usize {
        if self.cap == 0 || self.is_inline() || self.cap == self.len {
            return 0;
        }
        let slack = (self.cap - self.len) as usize * std::mem::size_of::<T>();
        if self.len == 0 {
            unsafe {
                dealloc(
                    self.ptr.as_ptr().cast(),
                    Self::owned_layout(self.cap as usize),
                )
            };
            self.ptr = NonNull::dangling();
            self.cap = 0;
        } else {
            self.grow_to(self.len as usize);
        }
        slack
    }

    /// Reallocate the owned buffer to exactly `cap` entries (`cap >= len`).
    fn grow_to(&mut self, cap: usize) {
        debug_assert!(!self.is_shared());
        debug_assert!(cap >= self.len as usize);
        let cap_u32: u32 = cap.try_into().expect("entry vector exceeds u32 capacity");
        let _mem = lumen_common::memcat::enter_if_generic(lumen_common::memcat::CategoryTag::PROPS);
        let new_layout = Self::owned_layout(cap);
        if self.is_inline() {
            // Outgrew the object's inline slots: move to a heap buffer.
            self.check_inline_home();
            let p = unsafe { alloc(new_layout) };
            if p.is_null() {
                handle_alloc_error(new_layout);
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.ptr.as_ptr(),
                    p.cast::<T>(),
                    self.len as usize,
                )
            };
            self.ptr = unsafe { NonNull::new_unchecked(p.cast()) };
            self.cap = cap_u32;
            return;
        }
        let p = unsafe {
            if self.cap == 0 {
                alloc(new_layout)
            } else {
                realloc(
                    self.ptr.as_ptr().cast(),
                    Self::owned_layout(self.cap as usize),
                    new_layout.size(),
                )
            }
        };
        if p.is_null() {
            handle_alloc_error(new_layout);
        }
        self.ptr = unsafe { NonNull::new_unchecked(p.cast()) };
        self.cap = cap_u32;
    }

    unsafe fn release_shared(header: *const SharedHeader, entries: NonNull<T>) {
        let h = &*header;
        let strong = h.strong.get() - 1;
        h.strong.set(strong);
        if strong == 0 {
            let len = h.len;
            for i in 0..len {
                std::ptr::drop_in_place(entries.as_ptr().add(i));
            }
            dealloc(header as *mut u8, Self::shared_layout(len));
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Owned capacity (zero while shared; the slot count in inline mode).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap_slots()
    }

    /// Drop an inline vector's entries in place, for a dying object's fast teardown (see
    /// `Object::drop_in_box`). Returns `false`, doing nothing, for owned or shared storage.
    #[inline(always)]
    pub fn drop_inline_entries(&mut self) -> bool {
        if !self.is_inline() {
            return false;
        }
        let len = self.len as usize;
        self.len = 0;
        for i in 0..len {
            unsafe { std::ptr::drop_in_place(self.ptr.as_ptr().add(i)) };
        }
        true
    }

    pub fn clear(&mut self) {
        if self.is_shared() {
            unsafe { Self::release_shared(self.shared_header(), self.ptr) };
            self.ptr = NonNull::dangling();
            self.len = 0;
            return;
        }
        let len = self.len as usize;
        self.len = 0;
        for i in 0..len {
            unsafe { std::ptr::drop_in_place(self.ptr.as_ptr().add(i)) };
        }
    }

    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        (index < self.len as usize).then(|| unsafe { &*self.ptr.as_ptr().add(index) })
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.as_slice().iter()
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len as usize) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        debug_assert!(!self.is_shared());
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len as usize) }
    }
}

impl<T: Clone> EntryVec<T> {
    /// Copy shared entries into an owned buffer with room for `extra` more.
    #[inline(always)]
    fn unshare(&mut self, extra: usize) {
        if self.is_shared() {
            self.unshare_slow(extra);
        }
    }

    #[cold]
    #[inline(never)]
    fn unshare_slow(&mut self, extra: usize) {
        let len = self.len as usize;
        let src = self.ptr;
        let header = self.shared_header() as *const SharedHeader;
        let mut owned = Self::with_capacity(len + extra);
        for i in 0..len {
            unsafe {
                owned
                    .ptr
                    .as_ptr()
                    .add(i)
                    .write((*src.as_ptr().add(i)).clone())
            };
        }
        owned.len = self.len;
        unsafe { Self::release_shared(header, src) };
        self.ptr = owned.ptr;
        self.cap = owned.cap;
        std::mem::forget(owned);
    }

    #[inline]
    pub fn reserve_exact(&mut self, additional: usize) {
        if self.is_shared() {
            self.unshare(additional);
            return;
        }
        let need = self.len as usize + additional;
        if need > self.cap_slots() {
            self.grow_to(need);
        }
    }

    /// Append every property of an exact-size iterator after one capacity check.
    #[inline]
    pub fn extend_exact<I>(&mut self, props: I)
    where
        I: ExactSizeIterator<Item = T>,
    {
        let n = props.len();
        self.reserve_exact(n);
        let base = self.ptr.as_ptr();
        for p in props.take(n) {
            unsafe { base.add(self.len as usize).write(p) };
            self.len += 1;
        }
    }

    #[inline]
    pub fn push(&mut self, prop: T) {
        if self.is_shared() {
            self.unshare(1);
        } else if self.len as usize == self.cap_slots() {
            let cap = self.cap_slots();
            self.grow_to(match cap {
                0..2 => cap + 1,
                2..8 => cap * 2,
                _ => cap + cap / 2,
            });
        }
        unsafe { self.ptr.as_ptr().add(self.len as usize).write(prop) };
        self.len += 1;
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.unshare(0);
        self.len -= 1;
        Some(unsafe { self.ptr.as_ptr().add(self.len as usize).read() })
    }

    pub fn remove(&mut self, index: usize) -> T {
        let len = self.len as usize;
        assert!(index < len, "entry index out of bounds");
        self.unshare(0);
        unsafe {
            let p = self.ptr.as_ptr().add(index);
            let out = p.read();
            std::ptr::copy(p.add(1), p, len - index - 1);
            self.len -= 1;
            out
        }
    }

    pub fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        self.unshare(0);
        let len = self.len as usize;
        let base = self.ptr.as_ptr();
        let mut out = 0usize;
        for i in 0..len {
            unsafe {
                let p = base.add(i);
                if keep(&*p) {
                    if out != i {
                        std::ptr::copy_nonoverlapping(p, base.add(out), 1);
                    }
                    out += 1;
                } else {
                    std::ptr::drop_in_place(p);
                }
            }
        }
        self.len = out as u32;
    }

    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        if index >= self.len as usize {
            return None;
        }
        self.unshare(0);
        Some(unsafe { &mut *self.ptr.as_ptr().add(index) })
    }
}

impl<T> std::ops::Deref for EntryVec<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Clone> std::ops::DerefMut for EntryVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.unshare(0);
        self.as_mut_slice()
    }
}

impl<T: Clone> Clone for EntryVec<T> {
    fn clone(&self) -> Self {
        if self.is_shared() {
            let h = self.shared_header();
            h.strong.set(h.strong.get() + 1);
            return EntryVec {
                ptr: self.ptr,
                len: self.len,
                cap: 0,
            };
        }
        let mut v = EntryVec::with_capacity(self.len as usize);
        for p in self.iter() {
            v.push(p.clone());
        }
        v
    }
}

impl<T> Drop for EntryVec<T> {
    fn drop(&mut self) {
        self.clear();
        if self.is_inline() {
            self.check_inline_home();
        } else if self.cap != 0 {
            unsafe {
                dealloc(
                    self.ptr.as_ptr().cast(),
                    Self::owned_layout(self.cap as usize),
                )
            };
        }
    }
}

impl<T, I: std::slice::SliceIndex<[T]>> std::ops::Index<I> for EntryVec<T> {
    type Output = I::Output;
    #[inline]
    fn index(&self, index: I) -> &I::Output {
        &self.as_slice()[index]
    }
}

impl<T: Clone, I: std::slice::SliceIndex<[T]>> std::ops::IndexMut<I> for EntryVec<T> {
    #[inline]
    fn index_mut(&mut self, index: I) -> &mut I::Output {
        self.unshare(0);
        &mut self.as_mut_slice()[index]
    }
}

impl<T: Clone> FromIterator<T> for EntryVec<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let mut v = EntryVec::with_capacity(iter.size_hint().0);
        for p in iter {
            v.push(p);
        }
        v
    }
}


impl<T> Default for EntryVec<T> {
    fn default() -> Self {
        EntryVec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[derive(Clone)]
    enum Item {
        Num(f64),
        Str(#[allow(dead_code)] Rc<str>),
    }

    fn num(f: f64) -> Item {
        Item::Num(f)
    }

    fn as_num(p: &Item) -> f64 {
        match p {
            Item::Num(f) => *f,
            Item::Str(_) => f64::NAN,
        }
    }

    fn nums(v: &EntryVec<Item>) -> Vec<f64> {
        v.iter().map(as_num).collect()
    }

    #[test]
    fn layout_is_sixteen_bytes() {
        // 12 bytes with 4-byte pointers (32-bit ARM).
        let expected = if cfg!(target_pointer_width = "64") { 16 } else { 12 };
        assert_eq!(std::mem::size_of::<EntryVec<Item>>(), expected);
        assert_eq!(std::mem::size_of::<EntryVec<u64>>(), expected);
    }

    #[test]
    fn owned_push_pop_remove_retain() {
        let mut v = EntryVec::new();
        for i in 0..5 {
            v.push(num(i as f64));
        }
        assert_eq!(nums(&v), [0., 1., 2., 3., 4.]);
        assert_eq!(as_num(&v.remove(1)), 1.0);
        assert_eq!(nums(&v), [0., 2., 3., 4.]);
        v.retain(|p| !matches!(p, Item::Num(f) if *f == 3.0));
        assert_eq!(nums(&v), [0., 2., 4.]);
        assert_eq!(v.pop().as_ref().map(as_num), Some(4.0));
        assert_eq!(v.len(), 2);
        v.clear();
        assert!(v.is_empty());
    }

    #[test]
    fn shared_clone_copies_on_write() {
        let s: Rc<str> = Rc::from("a");
        let mut template = EntryVec::new();
        template.push(Item::Str(s.clone()));
        template.push(num(2.0));
        template.make_shared();
        assert!(template.is_shared());
        let a = template.clone();
        let mut b = template.clone();
        assert!(a.shares_with(&template) && b.shares_with(&template));
        assert_eq!(template.shared_header().strong.get(), 3);
        assert_eq!(Rc::strong_count(&s), 2);
        assert_eq!(a.capacity(), 0);
        b.push(num(3.0));
        assert!(!b.is_shared());
        assert_eq!(b.len(), 3);
        assert_eq!(template.len(), 2);
        assert_eq!(template.shared_header().strong.get(), 2);
        assert_eq!(Rc::strong_count(&s), 3);
        b[0] = num(9.0);
        assert!(matches!(a[0], Item::Str(_)));
        drop(a);
        drop(template);
        assert_eq!(Rc::strong_count(&s), 1);
        assert_eq!(b.len(), 3);
        let mut c = EntryVec::new();
        c.push(num(1.0));
        c.make_shared();
        let mut d = c.clone();
        assert_eq!(as_num(&d.remove(0)), 1.0);
        assert!(d.is_empty());
        assert_eq!(c.len(), 1);
        d.clear();
        c.clear();
        assert!(c.is_empty() && !c.is_shared());
    }
}
