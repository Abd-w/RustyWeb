//! Alias classes of the JS emitters' memory accesses (see [`super::layout`] and the binding
//! reads of [`super`]), so the optimizer can keep loads across stores and calls that cannot
//! touch them.
//!
//! Object memory is the codegen's `HEAP`; the emitters mark their accesses with its parts, so
//! that writing a property's value does not invalidate what is known of the object's structure:
//!
//! | class     | memory                                                                      |
//! |-----------|-----------------------------------------------------------------------------|
//! | [`OBJ`]   | an object's box (borrow state, `Object` and `Props` header fields), its     |
//! |           | `Shape`, property descriptor (meta) words and accessor pairs                |
//! | [`VAL`]   | value words: properties' NaN-boxed words, packed elements, the numeric       |
//! |           | mirror's `f64`s                                                             |
//! | [`DENSE`] | element storage bookkeeping: the `DenseBuffers` / classic storage headers,  |
//! |           | the classic slot map, mirror flags                                          |
//! | [`STR`]   | string headers and bytes                                                    |
//! | [`ICS`]   | the chunks' inline cache cells and the prototype epoch                      |
//! | [`SCOPE`] | environments: `Env` words, scopes' borrow flags, generations, parent links  |
//! |           | and bindings                                                                |
//!
//! Reference counts of boxes are [`RC`]. Unmarked object accesses stay `HEAP`, which overlaps
//! every part.

use lumen_codegen::ir::{AliasClass, MemFlags};

/// Strong and weak counts of reference-counted boxes.
pub(super) const RC: AliasClass = AliasClass(6);

/// Object structure (see the module docs).
pub(super) const OBJ: AliasClass = AliasClass(16);
/// Property and element value words.
pub(super) const VAL: AliasClass = AliasClass(17);
/// Element storage bookkeeping.
pub(super) const DENSE: AliasClass = AliasClass(18);
/// Strings.
pub(super) const STR: AliasClass = AliasClass(19);
/// Inline cache cells and the prototype epoch.
pub(super) const ICS: AliasClass = AliasClass(20);
/// Environments.
pub(super) const SCOPE: AliasClass = AliasClass(21);
/// Entries of the typed-array element window (`builtins::typedarray`).
pub(super) const TAW: AliasClass = AliasClass(22);
/// Header fields of a typed array's byte store.
pub(super) const TST: AliasClass = AliasClass(23);
/// The bytes of typed arrays; outside `HEAP`, nothing else lives there.
pub(super) const TAB: AliasClass = AliasClass(24);

const _: () = {
    assert!(
        *AliasClass::HEAP_PARTS.start() <= OBJ.0 && SCOPE.0 <= *AliasClass::HEAP_PARTS.end()
    );
};

pub(super) fn obj() -> MemFlags {
    MemFlags::new(OBJ)
}

pub(super) fn val() -> MemFlags {
    MemFlags::new(VAL)
}

pub(super) fn dense() -> MemFlags {
    MemFlags::new(DENSE)
}

pub(super) fn str() -> MemFlags {
    MemFlags::new(STR)
}

pub(super) fn ics() -> MemFlags {
    MemFlags::new(ICS)
}

pub(super) fn scope() -> MemFlags {
    MemFlags::new(SCOPE)
}

pub(super) fn rc() -> MemFlags {
    MemFlags::new(RC)
}

pub(super) fn taw() -> MemFlags {
    MemFlags::new(TAW)
}

pub(super) fn tst() -> MemFlags {
    MemFlags::new(TST)
}

pub(super) fn tab() -> MemFlags {
    MemFlags::new(TAB)
}
