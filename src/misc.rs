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
        self.s ^= self.s >> 12;
        self.s ^= self.s << 25;
        self.s ^= self.s >> 27;
        self.s.wrapping_mul(2685821657736338717)
    }

    /// Output with only ~1/8th of the bits set on average; used to find magics fast.
    pub fn sparse_rand(&mut self) -> u64 {
        self.rand() & self.rand() & self.rand()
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
