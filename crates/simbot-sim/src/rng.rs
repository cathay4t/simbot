//! Deterministic pseudo-random generator for seeded simulation runs.

/// A small, deterministic SplitMix64 generator.
///
/// M1 stores the simulation seed and uses this generator for reproducible
/// setup such as future scrambles. MuJoCo itself is deterministic for a fixed
/// model and sequence of controls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    /// Create a generator from `seed`.
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x6a09_e667_f3bc_c909,
        }
    }

    /// Return the next raw 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    /// Return a uniform value in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_produces_the_same_sequence() {
        let mut first = DeterministicRng::new(42);
        let mut second = DeterministicRng::new(42);
        let mut other = DeterministicRng::new(43);

        for _ in 0..16 {
            assert_eq!(first.next_u64(), second.next_u64());
        }
        assert_ne!(first.next_u64(), other.next_u64());
    }

    #[test]
    fn floats_stay_in_unit_interval() {
        let mut rng = DeterministicRng::new(1);
        for _ in 0..1000 {
            let value = rng.next_f64();
            assert!((0.0..1.0).contains(&value), "out of range: {value}");
        }
    }
}
