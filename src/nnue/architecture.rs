// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! One layer stack: 1024 transformed features -> 32 -> 32 -> 1, with squared and plain
//! clipped ReLUs concatenated between layers. Port of Stockfish
//! `nnue/nnue_architecture.h`.

use super::common::{HIDDEN_ONE_VAL, OUTPUT_SCALE, Reader, WEIGHT_SCALE_BITS, Writer};
use super::feature_transformer::HALF_DIMENSIONS;
use super::layers::{AffineTransform, ClippedRelu, NonZeroChunks, clipped_relu, sqr_clipped_relu};

/// Hidden layer sizes (C++ `L2`, `L3`).
pub const FC_0_OUTPUTS: usize = 32;
pub const FC_1_OUTPUTS: usize = 32;

/// Number of layer stacks (and PSQT buckets), selected by piece count.
pub const LAYER_STACKS: usize = 8;

pub type Fc0 = AffineTransform<HALF_DIMENSIONS, FC_0_OUTPUTS>;
pub type Fc1 = AffineTransform<{ FC_0_OUTPUTS * 2 }, FC_1_OUTPUTS>;
pub type Fc2 = AffineTransform<{ FC_0_OUTPUTS * 2 + FC_1_OUTPUTS * 2 }, 1>;

#[derive(Clone)]
pub struct NetworkArchitecture {
    pub fc_0: Fc0,
    pub fc_1: Fc1,
    pub fc_2: Fc2,
}

impl NetworkArchitecture {
    pub fn zeroed() -> Self {
        NetworkArchitecture {
            fc_0: Fc0::zeroed(),
            fc_1: Fc1::zeroed(),
            fc_2: Fc2::zeroed(),
        }
    }

    /// Hash value embedded in the network file. The squared clipped ReLUs are
    /// deliberately left out, as in the C++ (the trainer doesn't write them).
    pub const fn hash_value() -> u32 {
        let mut h = 0xEC42_E90Du32 ^ (HALF_DIMENSIONS as u32 * 2);
        h = Fc0::hash_value(h);
        h = ClippedRelu::hash_value(h);
        h = Fc1::hash_value(h);
        h = ClippedRelu::hash_value(h);
        Fc2::hash_value(h)
    }

    /// Activation layers have no parameters, so only the affine layers are serialized.
    pub fn read_parameters(&mut self, r: &mut Reader) -> Option<()> {
        self.fc_0.read_parameters(r)?;
        self.fc_1.read_parameters(r)?;
        self.fc_2.read_parameters(r)
    }

    pub fn write_parameters(&self, w: &mut Writer) {
        self.fc_0.write_parameters(w);
        self.fc_1.write_parameters(w);
        self.fc_2.write_parameters(w);
    }

    /// Runs the layer stack on the transformed features. Returns the positional
    /// output scaled so that 1.0 is `600 * OUTPUT_SCALE`.
    /// `nnz` lists the nonzero 4-byte chunks of `transformed`.
    pub fn propagate(&self, transformed: &[u8; HALF_DIMENSIONS], nnz: &NonZeroChunks) -> i32 {
        const C0: usize = FC_0_OUTPUTS;
        const C1: usize = FC_1_OUTPUTS;
        let mut fc_0_out = [0i32; C0];
        let mut fc_1_out = [0i32; C1];
        let mut fc_2_out = [0i32; 1];
        // [sqr(fc_0), clip(fc_0), sqr(fc_1), clip(fc_1)]
        let mut concat = [0u8; C0 * 2 + C1 * 2];

        self.fc_0.propagate_sparse(transformed, nnz, &mut fc_0_out);
        sqr_clipped_relu(&fc_0_out, &mut concat[..C0], WEIGHT_SCALE_BITS + 1);
        clipped_relu(&fc_0_out, &mut concat[C0..C0 * 2], WEIGHT_SCALE_BITS + 1);
        self.fc_1.propagate(&concat[..C0 * 2], &mut fc_1_out);
        sqr_clipped_relu(
            &fc_1_out,
            &mut concat[C0 * 2..C0 * 2 + C1],
            WEIGHT_SCALE_BITS,
        );
        clipped_relu(&fc_1_out, &mut concat[C0 * 2 + C1..], WEIGHT_SCALE_BITS);
        self.fc_2.propagate(&concat, &mut fc_2_out);

        // Skip connection from the last two fc_0 outputs.
        let fwd_out = fc_2_out[0] + (fc_0_out[C0 - 2] - fc_0_out[C0 - 1]);

        // fwd_out has 1.0 == HIDDEN_ONE_VAL * 2^WEIGHT_SCALE_BITS * 2; rescale so that
        // 1.0 == 600 * OUTPUT_SCALE, in i64 to rule out overflow.
        let multiplier = 600 * i64::from(OUTPUT_SCALE);
        let denominator = i64::from(HIDDEN_ONE_VAL) * (1 << WEIGHT_SCALE_BITS) * 2;
        (i64::from(fwd_out) * multiplier / denominator) as i32
    }
}
