// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Miscellaneous utilities. Partial port of Stockfish `misc.h`.

/// xorshift64star pseudo-random number generator (C++ `PRNG`).
///
/// Its output must match the C++ bit-for-bit: magic numbers are found by
/// searching this sequence from fixed seeds.
pub struct Prng {
    s: u64,
}

impl Prng {
    pub fn new(seed: u64) -> Prng {
        assert!(seed != 0, "PRNG seed must be non-zero");
        Prng { s: seed }
    }

    pub fn rand(&mut self) -> u64 {
        let (next, out) = prng_step(self.s);
        self.s = next;
        out
    }

    /// Output with only ~1/8th of the bits set on average; used to find magics fast.
    pub fn sparse_rand(&mut self) -> u64 {
        self.rand() & self.rand() & self.rand()
    }
}

/// One step of [`Prng::rand`] usable in `const` contexts: returns
/// `(next state, output)`.
pub const fn prng_step(mut s: u64) -> (u64, u64) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    (s, s.wrapping_mul(2685821657736338717))
}

/// Fixed-capacity list stored inline (C++ `ValueList`). Dereferences to `[T]`.
#[derive(Clone, Copy)]
pub struct ValueList<T: Copy + Default, const N: usize> {
    values: [T; N],
    len: usize,
}

impl<T: Copy + Default, const N: usize> ValueList<T, N> {
    pub fn new() -> Self {
        ValueList {
            values: [T::default(); N],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, value: T) {
        debug_assert!(self.len < N, "ValueList capacity {N} exceeded");
        self.values[self.len] = value;
        self.len += 1;
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }
}

impl<T: Copy + Default + PartialOrd, const N: usize> ValueList<T, N> {
    /// Pushes `value` only if `value < max` (C++ `push_back_if_lt`).
    #[inline(always)]
    pub fn push_if_lt(&mut self, value: T, max: T) {
        if value < max {
            self.push(value);
        }
    }
}

impl<T: Copy + Default, const N: usize> Default for ValueList<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default, const N: usize> std::ops::Deref for ValueList<T, N> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        &self.values[..self.len]
    }
}

impl<T: Copy + Default + std::fmt::Debug, const N: usize> std::fmt::Debug for ValueList<T, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_sparse() {
        let mut a = Prng::new(728);
        let mut b = Prng::new(728);
        for _ in 0..100 {
            assert_eq!(a.rand(), b.rand());
        }
        let ones: u32 = (0..1000).map(|_| a.sparse_rand().count_ones()).sum();
        assert!(ones / 1000 < 16, "sparse_rand should average ~8 set bits");
    }
}
