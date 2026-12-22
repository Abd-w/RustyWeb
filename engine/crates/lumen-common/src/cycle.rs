//! The generational schedule of a CPython-style cycle collector over reference-counted objects:
//! allocation counts, thresholds and the long-lived-object heuristic that decide when to collect
//! and which generations. The collection itself is `lumen_vm::collect` (its `generations` layer
//! keeps the lists and drives this schedule). No OS calls and no allocation, so the module can
//! become `no_std`.

/// Number of generations (CPython's `NUM_GENERATIONS`).
pub const GENERATIONS: usize = 3;

/// What a collection of one generation found, kept per generation (`gc.get_stats()`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenStats {
    pub collections: usize,
    pub collected: usize,
    pub uncollectable: usize,
}

/// CPython's generational schedule: allocation counts, thresholds and the long-lived-object
/// heuristic that keeps full collections from going quadratic.
#[derive(Clone, Debug)]
pub struct Generations {
    /// Generation 0: allocations minus deallocations since its last collection; the older ones:
    /// collections of the generation below since their own last collection.
    pub count: [usize; GENERATIONS],
    pub threshold: [usize; GENERATIONS],
    pub stats: [GenStats; GENERATIONS],
    long_lived_pending: usize,
    long_lived_total: usize,
}

impl Default for Generations {
    fn default() -> Self {
        Generations::new()
    }
}

impl Generations {
    pub const fn new() -> Generations {
        Generations {
            count: [0; GENERATIONS],
            threshold: [700, 10, 10],
            stats: [GenStats { collections: 0, collected: 0, uncollectable: 0 }; GENERATIONS],
            long_lived_pending: 0,
            long_lived_total: 0,
        }
    }

    /// A container was allocated; true when generation 0 is over its threshold.
    #[inline]
    pub fn allocated(&mut self) -> bool {
        self.count[0] += 1;
        self.count[0] > self.threshold[0]
    }

    /// A container was freed.
    #[inline]
    pub fn freed(&mut self) {
        if self.count[0] > 0 {
            self.count[0] -= 1;
        }
    }

    /// The oldest generation whose count passed its threshold: that generation and every
    /// younger one are collected together. The oldest is skipped until enough long-lived objects
    /// accumulated since the last full collection.
    pub fn due(&self) -> Option<usize> {
        for i in (0..GENERATIONS).rev() {
            if self.count[i] > self.threshold[i] {
                if i == GENERATIONS - 1 && self.long_lived_pending < self.long_lived_total / 4 {
                    continue;
                }
                return Some(i);
            }
        }
        None
    }

    /// Counter bookkeeping at the start of collecting generation `g`.
    pub fn begin(&mut self, g: usize) {
        if g + 1 < GENERATIONS {
            self.count[g + 1] += 1;
        }
        for c in self.count.iter_mut().take(g + 1) {
            *c = 0;
        }
    }

    /// Bookkeeping at the end of collecting `g`: `survivors` objects stay tracked.
    pub fn end(&mut self, g: usize, survivors: usize, collected: usize, uncollectable: usize) {
        if g == GENERATIONS - 2 {
            self.long_lived_pending += survivors;
        } else if g == GENERATIONS - 1 {
            self.long_lived_pending = 0;
            self.long_lived_total = survivors;
        }
        let s = &mut self.stats[g];
        s.collections += 1;
        s.collected += collected;
        s.uncollectable += uncollectable;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_follows_thresholds() {
        let mut g = Generations::new();
        g.count = [701, 0, 0];
        assert_eq!(g.due(), Some(0));
        g.begin(0);
        assert_eq!(g.count, [0, 1, 0]);
        g.count = [0, 11, 0];
        assert_eq!(g.due(), Some(1));
    }
}
