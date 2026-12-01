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
    /// The same weights by 4-input chunk, `[PADDED_IN / 4][OUT][4]` (the C++
    /// scrambled layout), for [`AffineTransform::propagate_sparse`]. Derived from
    /// `weights`.
    columns: Box<[i8]>,
}

impl<const IN: usize, const OUT: usize> AffineTransform<IN, OUT> {
    pub const PADDED_IN: usize = ceil_to_multiple(IN, MAX_SIMD_WIDTH);

    pub fn zeroed() -> Self {
        AffineTransform {
            biases: [0; OUT],
            weights: vec![0; OUT * Self::PADDED_IN].into(),
            columns: vec![0; OUT * Self::PADDED_IN].into(),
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
        r.i8_slice(&mut self.weights)?;
        self.build_columns();
        Some(())
    }

    /// C++ `get_weight_index_scrambled`: row-major weights to chunk columns.
    fn build_columns(&mut self) {
        for c in 0..Self::PADDED_IN / 4 {
            for j in 0..OUT {
                for k in 0..4 {
                    self.columns[(c * OUT + j) * 4 + k] =
                        self.weights[j * Self::PADDED_IN + c * 4 + k];
                }
            }
        }
    }

    /// [`AffineTransform::propagate`] for mostly-zero inputs (C++
    /// `AffineTransformSparseInput`): only the 4-input chunks listed in `nnz` (the
    /// nonzero ones) contribute. Uses NEON kernels on AArch64; the same exact result
    /// everywhere.
    #[inline]
    pub fn propagate_sparse(&self, input: &[u8; IN], nnz: &NonZeroChunks, output: &mut [i32; OUT]) {
        // Every nonzero chunk must be listed (listing zero chunks too is harmless).
        debug_assert!(
            NonZeroChunks::scan(input)
                .as_slice()
                .iter()
                .all(|c| nnz.as_slice().contains(c))
        );
        #[cfg(target_arch = "aarch64")]
        if let (Ok(biases), Ok(out)) = (
            <&[i32; 32]>::try_from(&self.biases[..]),
            <&mut [i32; 32]>::try_from(&mut output[..]),
        ) && IN.is_multiple_of(4)
        {
            use super::simd::aarch64;
            // SAFETY: the column layout has 128 bytes per chunk of `input` (asserted
            // in the kernels), and the dotprod kernel runs only on CPUs that have it.
            unsafe {
                if aarch64::has_dotprod() {
                    aarch64::sparse_affine_32_dotprod(
                        biases,
                        &self.columns,
                        input,
                        nnz.as_slice(),
                        out,
                    );
                } else {
                    aarch64::sparse_affine_32_neon(
                        biases,
                        &self.columns,
                        input,
                        nnz.as_slice(),
                        out,
                    );
                }
            }
            return;
        }
        self.propagate(input, output);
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

/// The nonzero 4-byte chunks of the feature transformer's output, in increasing
/// order (C++ `NNZInfo`): the sparse first layer skips the others.
pub struct NonZeroChunks {
    idx: [u16; Self::CAPACITY],
    count: usize,
}

impl NonZeroChunks {
    /// Chunks in the transformed features (1024 bytes).
    pub const CAPACITY: usize = 256;

    pub fn new() -> Self {
        NonZeroChunks {
            idx: [0; Self::CAPACITY],
            count: 0,
        }
    }

    /// Appends chunk `c`.
    #[inline(always)]
    pub fn push(&mut self, c: u16) {
        self.idx[self.count] = c;
        self.count += 1;
    }

    /// Appends those of chunks `first..first + 4` whose bit is set in `mask`,
    /// without branching on the data (which would mispredict often).
    #[inline(always)]
    pub fn push_masked(&mut self, first: u16, mask: u32) {
        let mut count = self.count;
        for lane in 0..4 {
            // A chunk's slot is never past its own index, so this stays in bounds.
            self.idx[count & (Self::CAPACITY - 1)] = first + lane;
            count += ((mask >> lane) & 1) as usize;
        }
        self.count = count;
    }

    /// The nonzero chunks of `input` (the portable way).
    pub fn scan(input: &[u8]) -> Self {
        let mut nnz = Self::new();
        for (c, chunk) in input.as_chunks::<4>().0.iter().enumerate() {
            if u32::from_ne_bytes(*chunk) != 0 {
                nnz.push(c as u16);
            }
        }
        nnz
    }

    pub fn as_slice(&self) -> &[u16] {
        &self.idx[..self.count]
    }
}

impl Default for NonZeroChunks {
    fn default() -> Self {
        Self::new()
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
        // Exact in u32: |x| >= 46340 already saturates (the shifts here are at least
        // 19), and 46340² < 2³¹. Unlike the i64 form, this vectorizes.
        debug_assert!(2 * shift + 7 >= 19);
        let a = x.unsigned_abs().min(46340);
        *o = ((a * a) >> (2 * shift + 7)).min(127) as u8;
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
