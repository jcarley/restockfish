// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Hidden layers of the NNUE layer stack. Port of Stockfish `nnue/layers/*.h`.
//!
//! Weights are kept in the file's natural row-major (output-major) order: the C++
//! only scrambles them for SIMD kernels, and its scalar path uses this order.

use super::common::{MAX_SIMD_WIDTH, Reader, Writer, ceil_to_multiple};

/// Fully connected layer: i8 weights, i32 biases, u8 inputs, i32 outputs
/// (C++ `AffineTransform` and `AffineTransformSparseInput`, which share a format).
#[derive(Clone)]
pub struct AffineTransform<const IN: usize, const OUT: usize> {
    pub biases: [i32; OUT],
    /// `OUT` rows of `PADDED_IN` weights.
    pub weights: Box<[i8]>,
}

impl<const IN: usize, const OUT: usize> AffineTransform<IN, OUT> {
    pub const PADDED_IN: usize = ceil_to_multiple(IN, MAX_SIMD_WIDTH);

    pub fn zeroed() -> Self {
        AffineTransform {
            biases: [0; OUT],
            weights: vec![0; OUT * Self::PADDED_IN].into(),
        }
    }

    pub const fn hash_value(prev_hash: u32) -> u32 {
        let mut h = 0xCC03_DAE4u32.wrapping_add(OUT as u32);
        h ^= prev_hash >> 1;
        h ^= prev_hash << 31;
        h
    }

    pub fn read_parameters(&mut self, r: &mut Reader) -> Option<()> {
        r.i32_slice(&mut self.biases)?;
        r.i8_slice(&mut self.weights)
    }

    pub fn write_parameters(&self, w: &mut Writer) {
        w.i32_slice(&self.biases);
        w.i8_slice(&self.weights);
    }

    /// `output = biases + weights * input`. Exact integer arithmetic, so the result is
    /// independent of summation order (the C++ scalar path sums in transpose order).
    #[inline]
    pub fn propagate(&self, input: &[u8], output: &mut [i32; OUT]) {
        debug_assert!(input.len() >= IN);
        debug_assert!(input[..IN].iter().all(|&x| x <= 127));
        for (j, out) in output.iter_mut().enumerate() {
            let row = &self.weights[j * Self::PADDED_IN..j * Self::PADDED_IN + IN];
            let dot: i32 = row
                .iter()
                .zip(&input[..IN])
                // Inputs are at most 127, so reading them as i8 is exact, and an
                // i8 · i8 product compiles to signed dot-product instructions.
                .map(|(&w, &x)| i32::from(w) * i32::from(x as i8))
                .sum();
            *out = self.biases[j] + dot;
        }
    }
}

/// Clipped ReLU: `clamp(x >> shift, 0, 127)`.
#[inline]
pub fn clipped_relu(input: &[i32], output: &mut [u8], shift: u32) {
    for (o, &x) in output.iter_mut().zip(input) {
        *o = (x >> shift).clamp(0, 127) as u8;
    }
}

/// Squared clipped ReLU: `min(127, x² >> (2 * shift + 7))`. The C++ comment: really
/// this should divide by 127, but shifting by 7 more bits is faster.
#[inline]
pub fn sqr_clipped_relu(input: &[i32], output: &mut [u8], shift: u32) {
    for (o, &x) in output.iter_mut().zip(input) {
        *o = ((i64::from(x) * i64::from(x)) >> (2 * shift + 7)).min(127) as u8;
    }
}

/// Clipped ReLU (`clamp(x >> SHIFT, 0, 127)`). Has no parameters; contributes only
/// to the architecture hash.
pub struct ClippedRelu;

impl ClippedRelu {
    pub const fn hash_value(prev_hash: u32) -> u32 {
        0x538D_24C7u32.wrapping_add(prev_hash)
    }
}
