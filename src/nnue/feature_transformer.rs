// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Input feature transformer: the first, huge layer that turns active features into
//! the 1024-wide accumulator per perspective. Port of Stockfish
//! `nnue/nnue_feature_transformer.h` (parameters; the transform comes with evaluation).

use super::common::{Reader, Writer};
use super::features::{full_threats, half_ka_v2_hm, pp_3wide};

/// Accumulator width per perspective (C++ `L1`).
pub const HALF_DIMENSIONS: usize = 1024;
pub const PSQT_BUCKETS: usize = 8;

pub const PSQ_DIMENSIONS: usize = half_ka_v2_hm::DIMENSIONS as usize;
pub const THREAT_DIMENSIONS: usize = full_threats::DIMENSIONS as usize;
pub const PAIR_DIMENSIONS: usize = pp_3wide::DIMENSIONS as usize;
pub const THREAT_AND_PP_DIMENSIONS: usize = THREAT_DIMENSIONS + PAIR_DIMENSIONS;
pub const INPUT_DIMENSIONS: usize = PSQ_DIMENSIONS + THREAT_AND_PP_DIMENSIONS;

pub struct FeatureTransformer {
    pub biases: Box<[i16]>,
    /// Piece-square weights, `[feature][HALF_DIMENSIONS]`.
    pub weights: Box<[i16]>,
    /// Piece-square PSQT weights, `[feature][PSQT_BUCKETS]`.
    pub psqt_weights: Box<[i32]>,
    /// Threat then pawn-pair weights, `[feature][HALF_DIMENSIONS]`.
    pub threat_and_pp_weights: Box<[i8]>,
    /// Threat then pawn-pair PSQT weights, `[feature][PSQT_BUCKETS]`.
    pub threat_and_pp_psqt_weights: Box<[i32]>,
}

impl FeatureTransformer {
    pub fn zeroed() -> Self {
        FeatureTransformer {
            biases: vec![0; HALF_DIMENSIONS].into(),
            weights: vec![0; PSQ_DIMENSIONS * HALF_DIMENSIONS].into(),
            psqt_weights: vec![0; PSQ_DIMENSIONS * PSQT_BUCKETS].into(),
            threat_and_pp_weights: vec![0; THREAT_AND_PP_DIMENSIONS * HALF_DIMENSIONS].into(),
            threat_and_pp_psqt_weights: vec![0; THREAT_AND_PP_DIMENSIONS * PSQT_BUCKETS].into(),
        }
    }

    /// Rotate-left-by-one-and-xor combination of the feature-set hashes.
    const fn combine_hash(hashes: &[u32]) -> u32 {
        let mut hash = 0u32;
        let mut i = 0;
        while i < hashes.len() {
            hash = hash.rotate_left(1) ^ hashes[i];
            i += 1;
        }
        hash
    }

    /// Hash value embedded in the network file.
    pub const fn hash_value() -> u32 {
        Self::combine_hash(&[
            full_threats::HASH_VALUE,
            pp_3wide::HASH_VALUE,
            half_ka_v2_hm::HASH_VALUE,
        ]) ^ (HALF_DIMENSIONS as u32 * 2)
    }

    /// Reads the parameters in file order: biases, threat weights (raw i8), threat
    /// PSQT, pawn-pair weights (raw i8), pawn-pair PSQT, piece-square weights and PSQT.
    pub fn read_parameters(&mut self, r: &mut Reader) -> Option<()> {
        let (threat_w, pair_w) = self
            .threat_and_pp_weights
            .split_at_mut(THREAT_DIMENSIONS * HALF_DIMENSIONS);
        let (threat_psqt, pair_psqt) = self
            .threat_and_pp_psqt_weights
            .split_at_mut(THREAT_DIMENSIONS * PSQT_BUCKETS);

        r.leb128(&mut self.biases)?;
        r.i8_slice(threat_w)?;
        r.leb128(threat_psqt)?;
        r.i8_slice(pair_w)?;
        r.leb128(pair_psqt)?;
        r.leb128(&mut self.weights)?;
        r.leb128(&mut self.psqt_weights)
    }

    pub fn write_parameters(&self, w: &mut Writer) {
        let (threat_w, pair_w) = self
            .threat_and_pp_weights
            .split_at(THREAT_DIMENSIONS * HALF_DIMENSIONS);
        let (threat_psqt, pair_psqt) = self
            .threat_and_pp_psqt_weights
            .split_at(THREAT_DIMENSIONS * PSQT_BUCKETS);

        w.leb128(&self.biases);
        w.i8_slice(threat_w);
        w.leb128(threat_psqt);
        w.i8_slice(pair_w);
        w.leb128(pair_psqt);
        w.leb128(&self.weights);
        w.leb128(&self.psqt_weights);
    }
}
