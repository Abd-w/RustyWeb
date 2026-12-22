//! The call-depth guard over `lumen_common::stack`.
//!
//! An engine counts its recursion `depth` against two ceilings: a fixed `max` (the realm's
//! configured limit) and a cheaper `limit` derived from the native stack's headroom, below which
//! calls skip the byte check (JIT direct calls never check bytes at all). Passing `limit`
//! re-derives it from the headroom; an exhausted stack is a stack overflow.

use lumen_common::stack;

/// The depth ceiling for paths without a byte check, from the current native-stack headroom;
/// `None` when the native stack is nearly exhausted.
#[inline]
pub fn depth_ceiling(depth: u32, max: u32) -> Option<u32> {
    stack::headroom().map(|room| stack::depth_cap(depth, room, max))
}

/// Whether a call at `depth` (already counted) overflows: past `max`, or at `limit` with the
/// native stack exhausted. Passing `limit` refreshes it.
#[inline(always)]
pub fn over_depth(depth: u32, max: u32, limit: &mut u32) -> bool {
    depth > max
        || (depth >= *limit
            && match depth_ceiling(depth, max) {
                Some(l) => {
                    *limit = l;
                    false
                }
                None => true,
            })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_is_refreshed_and_max_is_hard() {
        let mut limit = 0;
        assert!(!over_depth(1, 100, &mut limit));
        assert!(limit > 1 && limit <= 100);
        assert!(over_depth(101, 100, &mut limit));
    }
}
