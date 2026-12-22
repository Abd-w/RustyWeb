//! The JS slot classes of the object slab ([`lumen_vm::heap`]): plain boxes, boxes followed by
//! two, four, six or eight property slots that a small ordinary object uses as its entry storage
//! (see `EntryVec`'s inline mode), so `new C()` / `{x, y}` / `{}` allocate one block, not two,
//! and array boxes: one property slot (`length`), the element sidecar (see `DenseStorage`) and
//! up to four element slots, so `[a, b]` is one block too. The slab itself (chunks, free lists,
//! trimming) is language-neutral; this module only describes the tails ([`SLOT_SIZES`], handed
//! to it through `GcPayload for Object`) and where they start in a box.

use super::props::DenseBuffers;
use super::{GcBox, PackedValue, Property};

/// Property slots trailing a [`SlotClass::Inline2`] box.
pub(crate) const INLINE_PROPS_NARROW: usize = 2;
/// Property slots trailing a [`SlotClass::Inline`] box.
pub(crate) const INLINE_PROPS: usize = 4;
/// Property slots trailing a [`SlotClass::Inline6`] box.
pub(crate) const INLINE_PROPS_MID: usize = 6;
/// Property slots trailing a [`SlotClass::Inline8`] box.
pub(crate) const INLINE_PROPS_WIDE: usize = 8;
/// Named-property slots of an array box: its `length` (more named keys spill to the heap).
pub(crate) const ARRAY_NAMED: usize = 1;
/// The most element slots an array box carries ([`SlotClass::Array4`]).
pub(crate) const ARRAY_SLOTS_MAX: usize = 4;
/// Number of slot classes.
pub(crate) const CLASSES: usize = 8;
/// Slot class names, by index (the `LUMEN_MEM_STATS` report).
pub(crate) const CLASS_NAMES: [&str; CLASSES] = [
    "plain", "inline2", "inline4", "inline8", "array0", "array2", "array4", "inline6",
];

const fn round_up(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}
const fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}
/// Offset of the inline property area from the start of its box. Sizes and alignments differ
/// by pointer width (on wasm32 / armv7 `Property` can be more aligned than `GcBox`'s size), so
/// both the offset and the slot size are rounded rather than assumed.
const INLINE_OFF: usize = round_up(
    std::mem::size_of::<GcBox>(),
    std::mem::align_of::<Property>(),
);
/// Alignment every inline-property slot start must satisfy.
const SLOT_ALIGN: usize = max(
    std::mem::align_of::<GcBox>(),
    std::mem::align_of::<Property>(),
);

/// Offset of an array box's element sidecar: after its named property slot.
const DENSE_OFF: usize = round_up(
    INLINE_OFF + ARRAY_NAMED * std::mem::size_of::<Property>(),
    std::mem::align_of::<DenseBuffers>(),
);
/// Alignment every slot start must satisfy (`GcPayload::SLOT_ALIGN`).
pub(super) const SLOT_ALIGN_ALL: usize = max(SLOT_ALIGN, std::mem::align_of::<DenseBuffers>());

const fn inline_size(n: usize) -> usize {
    round_up(INLINE_OFF + n * std::mem::size_of::<Property>(), SLOT_ALIGN)
}
/// An array box: the sidecar, then `k` element slots (see `DenseStorage::write_in_box`).
const fn array_size(k: usize) -> usize {
    round_up(
        DENSE_OFF + std::mem::size_of::<DenseBuffers>() + k * std::mem::size_of::<PackedValue>(),
        SLOT_ALIGN_ALL,
    )
}

/// The box sizes; the discriminant is the slab's class index.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SlotClass {
    /// A bare [`GcBox`]: functions and every object built around an existing map.
    Plain = 0,
    /// A [`GcBox`] followed by [`INLINE_PROPS_NARROW`] property slots: objects known to get
    /// one or two properties (a literal or constructor template that size).
    Inline2 = 1,
    /// A [`GcBox`] followed by [`INLINE_PROPS`] uninitialized [`Property`] slots.
    Inline = 2,
    /// A [`GcBox`] followed by [`INLINE_PROPS_WIDE`] property slots: objects of seven or
    /// eight properties (a literal or constructor template that size) in one block.
    Inline8 = 3,
    /// An array: a [`GcBox`], [`ARRAY_NAMED`] property slot and the element sidecar
    /// ([`DenseBuffers`]), whose packed elements live in a heap buffer.
    Array0 = 4,
    /// An [`Array0`](SlotClass::Array0) box followed by two element slots its packed elements
    /// start out in: a small array is one block.
    Array2 = 5,
    /// As [`Array2`](SlotClass::Array2) with [`ARRAY_SLOTS_MAX`] element slots.
    Array4 = 6,
    /// A [`GcBox`] followed by [`INLINE_PROPS_MID`] property slots: objects of five or six
    /// properties (a six-field value class such as a matrix) without the two spare slots of
    /// [`Inline8`](SlotClass::Inline8).
    Inline6 = 7,
}

/// Bytes per slot of each class, by class index (`GcPayload::SLOT_SIZES`).
pub(super) const SLOT_SIZES: [usize; CLASSES] = [
    SlotClass::Plain.size(),
    SlotClass::Inline2.size(),
    SlotClass::Inline.size(),
    SlotClass::Inline8.size(),
    SlotClass::Array0.size(),
    SlotClass::Array2.size(),
    SlotClass::Array4.size(),
    SlotClass::Inline6.size(),
];

impl SlotClass {
    pub(super) const fn size(self) -> usize {
        match self {
            SlotClass::Plain => std::mem::size_of::<GcBox>(),
            SlotClass::Inline2 => inline_size(INLINE_PROPS_NARROW),
            SlotClass::Inline => inline_size(INLINE_PROPS),
            SlotClass::Inline8 => inline_size(INLINE_PROPS_WIDE),
            SlotClass::Inline6 => inline_size(INLINE_PROPS_MID),
            SlotClass::Array0 | SlotClass::Array2 | SlotClass::Array4 => {
                array_size(self.array_slots())
            }
        }
    }
    /// Property slots trailing a box of this class (see [`inline_props`]).
    #[inline(always)]
    pub(super) const fn inline_cap(self) -> usize {
        match self {
            SlotClass::Plain => 0,
            SlotClass::Inline2 => INLINE_PROPS_NARROW,
            SlotClass::Inline => INLINE_PROPS,
            SlotClass::Inline8 => INLINE_PROPS_WIDE,
            SlotClass::Inline6 => INLINE_PROPS_MID,
            SlotClass::Array0 | SlotClass::Array2 | SlotClass::Array4 => ARRAY_NAMED,
        }
    }
    /// Element slots following an array box's sidecar.
    #[inline(always)]
    pub(super) const fn array_slots(self) -> usize {
        match self {
            SlotClass::Array2 => 2,
            SlotClass::Array4 => ARRAY_SLOTS_MAX,
            _ => 0,
        }
    }
    /// The inline class for an object expected to get `n` named properties (at most
    /// [`INLINE_PROPS_WIDE`]). Zero means unknown: room for a few properties added one by one.
    #[inline(always)]
    pub(super) const fn inline_for(n: usize) -> SlotClass {
        if n == 0 {
            SlotClass::Inline
        } else if n <= INLINE_PROPS_NARROW {
            SlotClass::Inline2
        } else if n <= INLINE_PROPS {
            SlotClass::Inline
        } else if n <= INLINE_PROPS_MID {
            SlotClass::Inline6
        } else {
            SlotClass::Inline8
        }
    }
    /// The array class for `n` initial elements: the smallest whose slots hold them, and room
    /// for a few pushes for an empty array. Longer arrays keep their elements on the heap.
    #[inline(always)]
    pub(super) const fn array_for(n: usize) -> SlotClass {
        if n == 0 {
            SlotClass::Array4
        } else if n <= 2 {
            SlotClass::Array2
        } else if n <= ARRAY_SLOTS_MAX {
            SlotClass::Array4
        } else {
            SlotClass::Array0
        }
    }
}

/// The inline property area of a box of any class but [`SlotClass::Plain`].
#[inline(always)]
pub(super) fn inline_props(b: *mut GcBox) -> *mut Property {
    unsafe { b.cast::<u8>().add(INLINE_OFF).cast::<Property>() }
}

/// The element sidecar area of an array class box.
#[inline(always)]
pub(super) fn inline_dense(b: *mut GcBox) -> *mut DenseBuffers {
    unsafe { b.cast::<u8>().add(DENSE_OFF).cast::<DenseBuffers>() }
}

const _: () = assert!(CLASSES <= lumen_vm::heap::MAX_CLASSES);
const _: () = assert!(lumen_vm::heap::SLOTS_OFF.is_multiple_of(SLOT_ALIGN_ALL));
const _: () = assert!(SlotClass::Inline6 as usize + 1 == CLASSES);
// Inline storage must stay within `EntryVec`'s reach check (see `props::entries`).
const _: () = assert!(INLINE_OFF <= 224);
