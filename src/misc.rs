// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Miscellaneous utilities. Partial port of Stockfish `misc.h`.

/// xorshift64star pseudo-random number generator (C++ `PRNG`).
///
/// Its output must match the C++ bit-for-bit: magic numbers are found by
/// searching this sequence from fixed seeds.
use std::mem::MaybeUninit;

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
/// The storage starts uninitialized, like the C++ array: these lists live on hot
/// paths, where zero-filling the whole capacity costs more than the pushes.
#[derive(Clone, Copy)]
pub struct ValueList<T: Copy + Default, const N: usize> {
    /// Invariant: `values[..len]` are initialized.
    values: [MaybeUninit<T>; N],
    len: usize,
}

impl<T: Copy + Default, const N: usize> ValueList<T, N> {
    #[inline(always)]
    pub fn new() -> Self {
        ValueList {
            values: [const { MaybeUninit::uninit() }; N],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, value: T) {
        debug_assert!(self.len < N, "ValueList capacity {N} exceeded");
        self.values[self.len] = MaybeUninit::new(value);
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
        // SAFETY: the first `len` values are initialized (see `push`), and
        // `MaybeUninit<T>` has the layout of `T`.
        unsafe { std::slice::from_raw_parts(self.values.as_ptr().cast::<T>(), self.len) }
    }
}

impl<T: Copy + Default + std::fmt::Debug, const N: usize> std::fmt::Debug for ValueList<T, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// Formats `x` like a default C++ `ostream`: `%g` with 6 significant digits,
/// trailing zeros removed, exponent form for very large or small magnitudes, and
/// `inf`/`nan`.
pub fn format_double(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    let trim = |s: String| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    // The exponent after rounding to 6 significant digits decides the form.
    let sci = format!("{x:.5e}");
    let (mantissa, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if !(-4..6).contains(&exp) {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa.to_string()), exp.abs())
    } else {
        trim(format!("{:.*}", (5 - exp) as usize, x))
    }
}

// ---------------------------------------------------------------------------
// Debug statistics (C++ `dbg_*`)
// ---------------------------------------------------------------------------

/// Number of independent counters of each kind.
pub const MAX_DEBUG_SLOTS: usize = 32;

/// Statistics a developer can collect anywhere in the engine; they are printed (to
/// stderr) after `bench` and `speedtest`, and about every second during a search.
/// Like C++, nothing in the engine records any by default.
mod dbg {
    use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

    use super::MAX_DEBUG_SLOTS;

    pub(super) struct Slots<const N: usize>(pub [[AtomicI64; N]; MAX_DEBUG_SLOTS]);

    impl<const N: usize> Slots<N> {
        pub const fn new() -> Self {
            Slots([const { [const { AtomicI64::new(0) }; N] }; MAX_DEBUG_SLOTS])
        }

        pub fn get(&self, slot: usize, i: usize) -> i64 {
            self.0[slot][i].load(Relaxed)
        }

        pub fn add(&self, slot: usize, i: usize, v: i64) {
            self.0[slot][i].fetch_add(v, Relaxed);
        }

        pub fn clear(&self) {
            self.0.iter().flatten().for_each(|a| a.store(0, Relaxed));
        }
    }

    pub(super) static HIT: Slots<2> = Slots::new();
    pub(super) static MEAN: Slots<2> = Slots::new();
    pub(super) static STDEV: Slots<3> = Slots::new();
    pub(super) static CORREL: Slots<6> = Slots::new();
    /// `[count, max, min]`, starting at `i64::MIN` / `i64::MAX`.
    pub(super) static EXTREMES: Slots<3> = Slots(
        [const {
            [
                AtomicI64::new(0),
                AtomicI64::new(i64::MIN),
                AtomicI64::new(i64::MAX),
            ]
        }; MAX_DEBUG_SLOTS],
    );
}

/// Counts how often `cond` holds, in `slot`.
pub fn dbg_hit_on(cond: bool, slot: usize) {
    dbg::HIT.add(slot, 0, 1);
    if cond {
        dbg::HIT.add(slot, 1, 1);
    }
}

/// Averages `value`, in `slot`.
pub fn dbg_mean_of(value: i64, slot: usize) {
    dbg::MEAN.add(slot, 0, 1);
    dbg::MEAN.add(slot, 1, value);
}

/// Standard deviation of `value`, in `slot`.
pub fn dbg_stdev_of(value: i64, slot: usize) {
    dbg::STDEV.add(slot, 0, 1);
    dbg::STDEV.add(slot, 1, value);
    dbg::STDEV.add(slot, 2, value.wrapping_mul(value));
}

/// Minimum and maximum of `value`, in `slot`.
pub fn dbg_extremes_of(value: i64, slot: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    dbg::EXTREMES.add(slot, 0, 1);
    dbg::EXTREMES.0[slot][1].fetch_max(value, Relaxed);
    dbg::EXTREMES.0[slot][2].fetch_min(value, Relaxed);
}

/// Correlation of `value1` and `value2`, in `slot`.
pub fn dbg_correl_of(value1: i64, value2: i64, slot: usize) {
    dbg::CORREL.add(slot, 0, 1);
    dbg::CORREL.add(slot, 1, value1);
    dbg::CORREL.add(slot, 2, value1.wrapping_mul(value1));
    dbg::CORREL.add(slot, 3, value2);
    dbg::CORREL.add(slot, 4, value2.wrapping_mul(value2));
    dbg::CORREL.add(slot, 5, value1.wrapping_mul(value2));
}

/// The statistics collected so far, one line per used slot (C++ `dbg_print`'s text).
pub fn dbg_report() -> String {
    let mut out = String::new();
    let f = format_double;
    let sqr = |x: f64| x * x;

    for i in 0..MAX_DEBUG_SLOTS {
        let n = dbg::HIT.get(i, 0);
        if n != 0 {
            let e = |x: i64| x as f64 / n as f64;
            let hits = dbg::HIT.get(i, 1);
            out += &format!(
                "Hit #{i}: Total {n} Hits {hits} Hit Rate (%) {}\n",
                f(100.0 * e(hits))
            );
        }
    }
    for i in 0..MAX_DEBUG_SLOTS {
        let n = dbg::MEAN.get(i, 0);
        if n != 0 {
            let e = |x: i64| x as f64 / n as f64;
            out += &format!("Mean #{i}: Total {n} Mean {}\n", f(e(dbg::MEAN.get(i, 1))));
        }
    }
    for i in 0..MAX_DEBUG_SLOTS {
        let n = dbg::STDEV.get(i, 0);
        if n != 0 {
            let e = |x: i64| x as f64 / n as f64;
            let r = (e(dbg::STDEV.get(i, 2)) - sqr(e(dbg::STDEV.get(i, 1)))).sqrt();
            out += &format!("Stdev #{i}: Total {n} Stdev {}\n", f(r));
        }
    }
    for i in 0..MAX_DEBUG_SLOTS {
        let n = dbg::EXTREMES.get(i, 0);
        if n != 0 {
            out += &format!(
                "Extremity #{i}: Total {n} Min {} Max {}\n",
                dbg::EXTREMES.get(i, 2),
                dbg::EXTREMES.get(i, 1)
            );
        }
    }
    for i in 0..MAX_DEBUG_SLOTS {
        let n = dbg::CORREL.get(i, 0);
        if n != 0 {
            let e = |k: usize| dbg::CORREL.get(i, k) as f64 / n as f64;
            let r = (e(5) - e(1) * e(3)) / ((e(2) - sqr(e(1))).sqrt() * (e(4) - sqr(e(3))).sqrt());
            out += &format!("Correl. #{i}: Total {n} Coefficient {}\n", f(r));
        }
    }
    out
}

/// Prints the statistics to stderr (C++ `dbg_print`).
pub fn dbg_print() {
    eprint!("{}", dbg_report());
}

/// Resets all statistics (C++ `dbg_clear`).
pub fn dbg_clear() {
    dbg::HIT.clear();
    dbg::MEAN.clear();
    dbg::STDEV.clear();
    dbg::CORREL.clear();
    dbg::EXTREMES.clear();
    for slot in &dbg::EXTREMES.0 {
        slot[1].store(i64::MIN, std::sync::atomic::Ordering::Relaxed);
        slot[2].store(i64::MAX, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_double_matches_c_printf_g() {
        // Reference values from C printf("%g").
        let cases: &[(f64, &str)] = &[
            (0.0, "0"),
            (-0.0, "-0"),
            (1.0, "1"),
            (33.3333333, "33.3333"),
            (-2.5, "-2.5"),
            (123456.0, "123456"),
            (999999.4, "999999"),
            (999999.5, "1e+06"),
            (1234567.0, "1.23457e+06"),
            (0.0001, "0.0001"),
            (0.00001234, "1.234e-05"),
            (-1e-10, "-1e-10"),
            (1e100, "1e+100"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
            (f64::NAN, "nan"),
            (0.1, "0.1"),
            (100.0, "100"),
            (1e5, "100000"),
            (12345.678, "12345.7"),
            (2.844, "2.844"),
        ];
        for &(x, want) in cases {
            assert_eq!(format_double(x), want, "{x}");
        }
    }

    #[test]
    fn debug_statistics_report() {
        // Shared global state: this is the only test that records statistics.
        dbg_clear();
        assert_eq!(dbg_report(), "");
        for v in 1..=3 {
            dbg_hit_on(v == 2, 4);
            dbg_mean_of(v, 0);
            dbg_stdev_of(v * 2, 1);
            dbg_extremes_of(-v, 2);
            dbg_correl_of(v, 10 - 2 * v, 3);
        }
        assert_eq!(
            dbg_report(),
            "Hit #4: Total 3 Hits 1 Hit Rate (%) 33.3333\n\
             Mean #0: Total 3 Mean 2\n\
             Stdev #1: Total 3 Stdev 1.63299\n\
             Extremity #2: Total 3 Min -3 Max -1\n\
             Correl. #3: Total 3 Coefficient -1\n"
        );
        dbg_clear();
        assert_eq!(dbg_report(), "");
    }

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
