//! Bounded polymorphic dispatch shared by call sites with the same selector.
//! The selector chooses a set, never a target. Every hit checks both the
//! original selector and the receiver's full dispatch identity.

use super::{IcPages, IcSlot};

#[derive(Clone, Copy)]
struct Way<R, T>(Option<(u32, R, T)>);

impl<R: Copy, T: Copy> IcSlot for Way<R, T> {
    const EMPTY: Self = Self(None);
    type Front = ();
    const NO_FRONT: () = ();
    fn front(&self) {}
}

/// A runtime-owned cache of successful virtual method lookups. `R` is a shape
/// or type identity, `T` a stable method handle plus any argument adjustments.
/// Include the method-table version in `R` or call [Self::clear] before changing
/// dispatch rules. Cache handles, not borrowed pointers into movable tables.
///
/// No storage is allocated until the first insertion. Colliding selectors and
/// polymorphic receivers share the ways of their set, newest insertion first.
pub struct VirtualCache<R: Copy, T: Copy, const SETS: usize = 64, const WAYS: usize = 4> {
    pages: Option<IcPages<Way<R, T>, WAYS>>,
}

impl<R: Copy, T: Copy, const SETS: usize, const WAYS: usize> Default for VirtualCache<R, T, SETS, WAYS> {
    fn default() -> Self {
        const { assert!(SETS > 0 && WAYS > 0 && SETS <= usize::MAX / WAYS) }
        Self { pages: None }
    }
}

impl<R: Copy + Eq, T: Copy, const SETS: usize, const WAYS: usize> VirtualCache<R, T, SETS, WAYS> {
    #[inline]
    pub fn get(&self, selector: u32, receiver: R) -> Option<T> {
        let pages = self.pages.as_ref()?;
        let base = selector as usize % SETS * WAYS;
        for i in base..base + WAYS {
            let (s, r, target) = pages.peek(i)?.0?;
            if s == selector && r == receiver {
                return Some(target);
            }
        }
        None
    }

    pub fn insert(&mut self, selector: u32, receiver: R, target: T) {
        let pages = self.pages.get_or_insert_with(|| IcPages::new(SETS * WAYS));
        let base = selector as usize % SETS * WAYS;
        let mut next = Way(Some((selector, receiver, target)));
        for i in base..base + WAYS {
            next = pages.at(i).replace(next);
            let Some((s, r, _)) = next.0 else { break };
            if s == selector && r == receiver {
                break;
            }
        }
    }

    pub fn clear(&mut self) {
        self.pages = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_shape_version_and_selector_even_on_collisions() {
        let mut cache = VirtualCache::<(u32, u32), u32, 2, 3>::default();
        assert_eq!(cache.get(0, (0, 0)), None);
        assert!(cache.pages.is_none());
        cache.insert(0, (0, 0), 0);
        cache.insert(0, (1, 0), 1);
        cache.insert(2, (0, 0), 2);
        assert_eq!(cache.get(0, (0, 0)), Some(0));
        assert_eq!(cache.get(0, (1, 1)), None);
        assert_eq!(cache.get(2, (1, 0)), None);
        cache.insert(0, (1, 0), 3);
        assert_eq!(cache.get(0, (1, 0)), Some(3));
        assert_eq!(cache.get(2, (0, 0)), Some(2));
        assert_eq!(cache.get(0, (0, 0)), Some(0));
        cache.insert(0, (1, 1), 4);
        assert_eq!(cache.get(0, (0, 0)), None);
        assert_eq!(cache.get(0, (1, 1)), Some(4));
        cache.clear();
        assert_eq!(cache.get(0, (1, 1)), None);
    }
}
