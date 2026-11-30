// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Input feature transformer: the first, huge layer that turns active features into
//! the 1024-wide accumulator per perspective. Port of Stockfish
//! `nnue/nnue_feature_transformer.h` (parameters; the transform comes with evaluation).

use super::common::{FT_MAX_VAL, Reader, Writer};
use super::features::{full_threats, half_ka_v2_hm, pp_3wide};
use crate::misc::ValueList;
use crate::position::Position;
use crate::types::Color;

/// Accumulator width per perspective (C++ `L1`).
pub const HALF_DIMENSIONS: usize = 1024;
pub const PSQT_BUCKETS: usize = 8;

pub const PSQ_DIMENSIONS: usize = half_ka_v2_hm::DIMENSIONS as usize;
pub const THREAT_DIMENSIONS: usize = full_threats::DIMENSIONS as usize;
pub const PAIR_DIMENSIONS: usize = pp_3wide::DIMENSIONS as usize;
pub const THREAT_AND_PP_DIMENSIONS: usize = THREAT_DIMENSIONS + PAIR_DIMENSIONS;
pub const INPUT_DIMENSIONS: usize = PSQ_DIMENSIONS + THREAT_AND_PP_DIMENSIONS;

/// The first-layer sums for both perspectives (C++ `Accumulator`): i16 accumulation
/// (wrapping, as the C++ vector adds do) and i32 PSQT sums per bucket.
#[derive(Clone)]
pub struct Accumulator {
    pub accumulation: [[i16; HALF_DIMENSIONS]; Color::NB],
    pub psqt_accumulation: [[i32; PSQT_BUCKETS]; Color::NB],
}

impl Accumulator {
    pub fn new_boxed() -> Box<Accumulator> {
        Box::new(Accumulator {
            accumulation: [[0; HALF_DIMENSIONS]; Color::NB],
            psqt_accumulation: [[0; PSQT_BUCKETS]; Color::NB],
        })
    }
}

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

    /// Adds (or subtracts) one piece-square feature's weights.
    #[inline]
    pub fn apply_psq(
        &self,
        acc: &mut [i16; HALF_DIMENSIONS],
        psqt: &mut [i32; PSQT_BUCKETS],
        index: usize,
        add: bool,
    ) {
        let w = &self.weights[index * HALF_DIMENSIONS..(index + 1) * HALF_DIMENSIONS];
        let p = &self.psqt_weights[index * PSQT_BUCKETS..(index + 1) * PSQT_BUCKETS];
        if add {
            acc.iter_mut()
                .zip(w)
                .for_each(|(a, &w)| *a = a.wrapping_add(w));
            psqt.iter_mut()
                .zip(p)
                .for_each(|(a, &w)| *a = a.wrapping_add(w));
        } else {
            acc.iter_mut()
                .zip(w)
                .for_each(|(a, &w)| *a = a.wrapping_sub(w));
            psqt.iter_mut()
                .zip(p)
                .for_each(|(a, &w)| *a = a.wrapping_sub(w));
        }
    }

    /// Adds (or subtracts) one threat or pawn-pair feature's weights (i8, widened).
    #[inline]
    pub fn apply_threat(
        &self,
        acc: &mut [i16; HALF_DIMENSIONS],
        psqt: &mut [i32; PSQT_BUCKETS],
        index: usize,
        add: bool,
    ) {
        let w = &self.threat_and_pp_weights[index * HALF_DIMENSIONS..(index + 1) * HALF_DIMENSIONS];
        let p = &self.threat_and_pp_psqt_weights[index * PSQT_BUCKETS..(index + 1) * PSQT_BUCKETS];
        if add {
            acc.iter_mut()
                .zip(w)
                .for_each(|(a, &w)| *a = a.wrapping_add(i16::from(w)));
            psqt.iter_mut()
                .zip(p)
                .for_each(|(a, &w)| *a = a.wrapping_add(w));
        } else {
            acc.iter_mut()
                .zip(w)
                .for_each(|(a, &w)| *a = a.wrapping_sub(i16::from(w)));
            psqt.iter_mut()
                .zip(p)
                .for_each(|(a, &w)| *a = a.wrapping_sub(w));
        }
    }

    /// Computes `perspective`'s accumulator from scratch: biases plus the weights of
    /// every active feature. The reference for all incremental update paths.
    pub fn refresh(&self, pos: &Position, perspective: Color, acc: &mut Accumulator) {
        let p = perspective.index();
        let (a, psqt) = (&mut acc.accumulation[p], &mut acc.psqt_accumulation[p]);
        a.copy_from_slice(&self.biases);
        *psqt = [0; PSQT_BUCKETS];

        let mut psq = ValueList::new();
        half_ka_v2_hm::append_active_indices(perspective, pos, &mut psq);
        for &i in psq.iter() {
            self.apply_psq(a, psqt, usize::from(i), true);
        }

        let mut threats = full_threats::IndexList::new();
        full_threats::append_active_indices(perspective, pos, &mut threats);
        pp_3wide::append_active_indices(perspective, pos, &mut threats);
        for &i in threats.iter() {
            self.apply_threat(a, psqt, usize::from(i), true);
        }
    }

    /// Converts the accumulator into the u8 input of the layer stack, side to move
    /// first: per perspective, `clamp(a, 0, 255) * clamp(b, 0, 255) / 512` over the
    /// two halves of its accumulation. Returns the PSQT output for `bucket`.
    pub fn transform(
        &self,
        acc: &Accumulator,
        stm: Color,
        output: &mut [u8; HALF_DIMENSIONS],
        bucket: usize,
    ) -> i32 {
        let perspectives = [stm, !stm];
        let psqt = (acc.psqt_accumulation[perspectives[0].index()][bucket]
            - acc.psqt_accumulation[perspectives[1].index()][bucket])
            / 2;

        const HALF: usize = HALF_DIMENSIONS / 2;
        for (p, &c) in perspectives.iter().enumerate() {
            let a = &acc.accumulation[c.index()];
            let out = &mut output[HALF * p..HALF * (p + 1)];
            for j in 0..HALF {
                let s0 = i32::from(a[j]).clamp(0, FT_MAX_VAL);
                let s1 = i32::from(a[j + HALF]).clamp(0, FT_MAX_VAL);
                out[j] = ((s0 * s1) as u32 / 512) as u8;
            }
        }
        psqt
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
