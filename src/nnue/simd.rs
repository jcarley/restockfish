// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Hand-written SIMD kernels for the network (from Stockfish `nnue/simd.h` and the
//! NEON paths of `nnue/layers/*.h`). Each kernel has a portable equivalent and gives
//! bit-identical results: everything is exact integer arithmetic.
//!
//! Kernels are chosen at run time from the CPU's features, so release binaries stay
//! portable. Only AArch64 (NEON, with or without the dot-product instructions) is
//! implemented; other architectures use the portable code.

#[cfg(target_arch = "aarch64")]
pub mod aarch64 {
    use std::arch::aarch64::*;

    use crate::nnue::feature_transformer::HALF_DIMENSIONS;
    use crate::nnue::layers::NonZeroChunks;

    /// One perspective's half of the feature transform (C++ `transform` with
    /// NEON): `out[j] = clamp(a[j], 0, 255) * clamp(a[j + 512], 0, 255) / 512`, and
    /// appends the indices (from `base_chunk`) of the nonzero 4-byte output chunks to
    /// `nnz`, in order. The product is at most 255² < 2¹⁶, so u16 arithmetic is
    /// exact.
    ///
    /// # Safety
    /// None beyond NEON, which AArch64 always has.
    #[target_feature(enable = "neon")]
    pub unsafe fn transform_half(
        a: &[i16; HALF_DIMENSIONS],
        out: &mut [u8; HALF_DIMENSIONS / 2],
        base_chunk: u16,
        nnz: &mut NonZeroChunks,
    ) {
        const HALF: usize = HALF_DIMENSIONS / 2;
        unsafe {
            let zero = vdupq_n_s16(0);
            let max = vdupq_n_s16(255);
            let lane_bits: uint32x4_t = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let clamp = |p: *const i16| {
                vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(p), zero), max))
            };
            for j in (0..HALF).step_by(16) {
                let lo = vshrq_n_u16::<9>(vmulq_u16(
                    clamp(a.as_ptr().add(j)),
                    clamp(a.as_ptr().add(HALF + j)),
                ));
                let hi = vshrq_n_u16::<9>(vmulq_u16(
                    clamp(a.as_ptr().add(j + 8)),
                    clamp(a.as_ptr().add(HALF + j + 8)),
                ));
                let bytes = vcombine_u8(vmovn_u16(lo), vmovn_u16(hi));
                vst1q_u8(out.as_mut_ptr().add(j), bytes);

                // The nonzero chunks among these four, as a 4-bit mask.
                let words = vreinterpretq_u32_u8(bytes);
                let mask = vaddvq_u32(vandq_u32(vtstq_u32(words, words), lane_bits));
                nnz.push_masked(base_chunk + (j / 4) as u16, mask);
            }
        }
    }

    /// Whether the CPU has the `sdot` dot-product instructions (Armv8.2 `dotprod`;
    /// all Apple silicon does). Cached by the standard library.
    #[inline(always)]
    pub fn has_dotprod() -> bool {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }

    /// The four input bytes of chunk `c`, broadcast to all lanes.
    #[inline(always)]
    unsafe fn broadcast_chunk(input: &[u8], c: usize) -> int8x16_t {
        let x = u32::from_ne_bytes(input[4 * c..4 * c + 4].try_into().unwrap());
        unsafe { vreinterpretq_s8_u32(vdupq_n_u32(x)) }
    }

    /// Sparse 32-output affine layer with `sdot` (C++ `AffineTransformSparseInput`
    /// with `USE_NEON_DOTPROD`): `out = biases + sum over the nonzero input chunks
    /// of column(chunk) . chunk`. `columns` holds the weights as `[chunk][32][4]`;
    /// inputs are at most 127, so they are exact as signed bytes. Three chunks are
    /// processed per step in separate accumulators to hide the instruction latency.
    ///
    /// # Safety
    /// The CPU must support `dotprod`; `columns` must hold 128 bytes per chunk and
    /// every index in `nnz` must be a chunk of `input`.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn sparse_affine_32_dotprod(
        biases: &[i32; 32],
        columns: &[i8],
        input: &[u8],
        nnz: &[u16],
        out: &mut [i32; 32],
    ) {
        unsafe {
            let zero = vdupq_n_s32(0);
            let mut acc0 = [zero; 8];
            let mut acc1 = [zero; 8];
            let mut acc2 = [zero; 8];
            for (k, a) in acc0.iter_mut().enumerate() {
                *a = vld1q_s32(biases.as_ptr().add(4 * k));
            }
            // Every chunk index is checked against `input` (in `broadcast_chunk`)
            // before its column is read, so this makes the column reads in bounds.
            assert!(columns.len() >= input.len() / 4 * 128);
            let column = |c: u16| columns.as_ptr().add(usize::from(c) * 128);

            let (steps, rest) = nnz.as_chunks::<3>();
            for &[c0, c1, c2] in steps {
                let (in0, in1, in2) = (
                    broadcast_chunk(input, usize::from(c0)),
                    broadcast_chunk(input, usize::from(c1)),
                    broadcast_chunk(input, usize::from(c2)),
                );
                let (w0, w1, w2) = (column(c0), column(c1), column(c2));
                for k in 0..8 {
                    acc0[k] = vdotq_s32(acc0[k], in0, vld1q_s8(w0.add(16 * k)));
                    acc1[k] = vdotq_s32(acc1[k], in1, vld1q_s8(w1.add(16 * k)));
                    acc2[k] = vdotq_s32(acc2[k], in2, vld1q_s8(w2.add(16 * k)));
                }
            }
            for &c in rest {
                let input_chunk = broadcast_chunk(input, usize::from(c));
                let w = column(c);
                for (k, a) in acc0.iter_mut().enumerate() {
                    *a = vdotq_s32(*a, input_chunk, vld1q_s8(w.add(16 * k)));
                }
            }

            for k in 0..8 {
                let sum = vaddq_s32(vaddq_s32(acc0[k], acc1[k]), acc2[k]);
                vst1q_s32(out.as_mut_ptr().add(4 * k), sum);
            }
        }
    }

    /// One `sdot` emulated with plain NEON (C++ `neon_m128_add_dpbusd_epi32`): the
    /// i8 products fit i16 and so do sums of two (inputs are at most 127).
    #[inline(always)]
    unsafe fn dot_add(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        unsafe {
            let p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
            let p1 = vmull_high_s8(a, b);
            vpadalq_s16(acc, vpaddq_s16(p0, p1))
        }
    }

    /// [`sparse_affine_32_dotprod`] for CPUs without `dotprod` (C++ `USE_NEON`).
    ///
    /// # Safety
    /// As for [`sparse_affine_32_dotprod`], except that only NEON (always present on
    /// AArch64) is required.
    #[target_feature(enable = "neon")]
    pub unsafe fn sparse_affine_32_neon(
        biases: &[i32; 32],
        columns: &[i8],
        input: &[u8],
        nnz: &[u16],
        out: &mut [i32; 32],
    ) {
        unsafe {
            let mut acc = [vdupq_n_s32(0); 8];
            for (k, a) in acc.iter_mut().enumerate() {
                *a = vld1q_s32(biases.as_ptr().add(4 * k));
            }
            // As in the dotprod kernel: chunks are checked against `input` first.
            assert!(columns.len() >= input.len() / 4 * 128);
            for &c in nnz {
                let input_chunk = broadcast_chunk(input, usize::from(c));
                let w = columns.as_ptr().add(usize::from(c) * 128);
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = dot_add(*a, input_chunk, vld1q_s8(w.add(16 * k)));
                }
            }
            for (k, a) in acc.iter().enumerate() {
                vst1q_s32(out.as_mut_ptr().add(4 * k), *a);
            }
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::aarch64::*;
    use crate::misc::Prng;
    use crate::nnue::feature_transformer::HALF_DIMENSIONS;
    use crate::nnue::layers::NonZeroChunks;

    /// Scalar reference: `biases + columns . input` over all chunks.
    fn reference(biases: &[i32; 32], columns: &[i8], input: &[u8]) -> [i32; 32] {
        let mut out = *biases;
        for c in 0..input.len() / 4 {
            for (j, o) in out.iter_mut().enumerate() {
                for k in 0..4 {
                    *o += i32::from(columns[(c * 32 + j) * 4 + k]) * i32::from(input[4 * c + k]);
                }
            }
        }
        out
    }

    #[test]
    fn sparse_kernels_match_the_scalar_sum() {
        let mut rng = Prng::new(2024);
        for round in 0..200 {
            let mut input = [0u8; 1024];
            // Inputs 0..=127, with whole chunks zeroed at various densities.
            for chunk in input.as_chunks_mut::<4>().0 {
                if rng.rand() % 100 < round % 100 {
                    for b in chunk.iter_mut() {
                        *b = (rng.rand() % 128) as u8;
                    }
                }
            }
            let columns: Vec<i8> = (0..1024 * 32).map(|_| rng.rand() as i8).collect();
            let biases: [i32; 32] = std::array::from_fn(|_| (rng.rand() % 20000) as i32 - 10000);
            let nnz = NonZeroChunks::scan(&input);
            let want = reference(&biases, &columns, &input);

            let mut out = [0; 32];
            // SAFETY: Apple silicon has dotprod; the layout matches the input.
            unsafe { sparse_affine_32_neon(&biases, &columns, &input, nnz.as_slice(), &mut out) };
            assert_eq!(out, want, "neon, round {round}");
            if has_dotprod() {
                let mut out = [0; 32];
                unsafe {
                    sparse_affine_32_dotprod(&biases, &columns, &input, nnz.as_slice(), &mut out)
                };
                assert_eq!(out, want, "dotprod, round {round}");
            }
        }
    }

    #[test]
    fn transform_matches_the_scalar_formula() {
        let mut rng = Prng::new(77);
        for round in 0..200 {
            // Accumulations straddling the clamp range [0, 255], extremes included.
            let a: [i16; HALF_DIMENSIONS] = std::array::from_fn(|i| match (i + round) % 7 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => 0,
                _ => (rng.rand() % 700) as i16 - 200,
            });
            let mut out = [0u8; HALF_DIMENSIONS / 2];
            let mut nnz = NonZeroChunks::new();
            unsafe { transform_half(&a, &mut out, 128, &mut nnz) };

            let want: Vec<u8> = (0..HALF_DIMENSIONS / 2)
                .map(|j| {
                    let s0 = i32::from(a[j]).clamp(0, 255);
                    let s1 = i32::from(a[j + HALF_DIMENSIONS / 2]).clamp(0, 255);
                    ((s0 * s1) as u32 / 512) as u8
                })
                .collect();
            assert_eq!(out.as_slice(), want.as_slice(), "round {round}");
            let expected: Vec<u16> = NonZeroChunks::scan(&out)
                .as_slice()
                .iter()
                .map(|c| c + 128)
                .collect();
            assert_eq!(nnz.as_slice(), expected.as_slice(), "round {round}");
        }
    }
}
