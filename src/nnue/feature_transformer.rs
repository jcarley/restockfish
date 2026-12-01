// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Input feature transformer: the first, huge layer that turns active features into
//! the 1024-wide accumulator per perspective. Port of Stockfish
//! `nnue/nnue_feature_transformer.h` (parameters; the transform comes with evaluation).

use super::common::{Reader, Writer};
use super::features::{full_threats, half_ka_v2_hm, pp_3wide};
use super::layers::NonZeroChunks;
#[cfg(target_arch = "aarch64")]
use super::simd;
use crate::misc::ValueList;
use crate::position::Position;
use crate::types::Color;

/// Accumulator width per perspective (C++ `L1`).
pub const HALF_DIMENSIONS: usize = 1024;
pub const PSQT_BUCKETS: usize = 8;

/// Accumulator lanes updated per pass in [`FeatureTransformer::apply_changes`]
/// (8 NEON / 4 AVX2 registers of i16).
const TILE: usize = 64;

/// Feature indices to remove and add for one perspective.
#[derive(Clone, Copy)]
pub struct FeatureChanges<'a> {
    pub psq_removed: &'a [u16],
    pub psq_added: &'a [u16],
    /// Threat and pawn-pair features (both index the threat/pawn-pair weights).
    pub threat_removed: &'a [u16],
    pub threat_added: &'a [u16],
}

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

/// One perspective's half of [`FeatureTransformer::transform`], appending the
/// nonzero output chunks (numbered from `base_chunk`) to `nnz`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn transform_half(
    a: &[i16; HALF_DIMENSIONS],
    out: &mut [u8; HALF_DIMENSIONS / 2],
    base_chunk: u16,
    nnz: &mut NonZeroChunks,
) {
    // SAFETY: NEON is always available on AArch64.
    unsafe { simd::aarch64::transform_half(a, out, base_chunk, nnz) }
}

/// One perspective's half of [`FeatureTransformer::transform`], appending the
/// nonzero output chunks (numbered from `base_chunk`) to `nnz`.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn transform_half(
    a: &[i16; HALF_DIMENSIONS],
    out: &mut [u8; HALF_DIMENSIONS / 2],
    base_chunk: u16,
    nnz: &mut NonZeroChunks,
) {
    use super::common::FT_MAX_VAL;
    const HALF: usize = HALF_DIMENSIONS / 2;
    for j in 0..HALF {
        let s0 = i32::from(a[j]).clamp(0, FT_MAX_VAL);
        let s1 = i32::from(a[j + HALF]).clamp(0, FT_MAX_VAL);
        out[j] = ((s0 * s1) as u32 / 512) as u8;
    }
    for (c, chunk) in out.as_chunks::<4>().0.iter().enumerate() {
        if u32::from_ne_bytes(*chunk) != 0 {
            nnz.push(base_chunk + c as u16);
        }
    }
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

    /// Applies a set of feature changes to `acc`/`psqt` in place: subtracts the
    /// weights of the removed features and adds those of the added ones. Works on
    /// register-sized tiles (each tile is loaded and stored once for all features,
    /// like the C++ SIMD path). Wrapping sums are order-independent, so the result is
    /// the same as applying the features one by one.
    pub fn apply_changes(
        &self,
        acc: &mut [i16; HALF_DIMENSIONS],
        psqt: &mut [i32; PSQT_BUCKETS],
        changes: &FeatureChanges,
    ) {
        for (t, chunk) in acc.as_chunks_mut::<TILE>().0.iter_mut().enumerate() {
            *chunk = self.update_tile(*chunk, t * TILE, changes);
        }
        self.update_psqt(psqt, changes);
    }

    /// [`FeatureTransformer::apply_changes`] starting from `from_acc`/`from_psqt`
    /// instead of `acc`/`psqt`: each tile is read from the source and written,
    /// updated, to the destination, saving a separate copy pass.
    pub fn apply_changes_from(
        &self,
        from_acc: &[i16; HALF_DIMENSIONS],
        from_psqt: &[i32; PSQT_BUCKETS],
        acc: &mut [i16; HALF_DIMENSIONS],
        psqt: &mut [i32; PSQT_BUCKETS],
        changes: &FeatureChanges,
    ) {
        let sources = from_acc.as_chunks::<TILE>().0;
        for (t, (dst, src)) in acc
            .as_chunks_mut::<TILE>()
            .0
            .iter_mut()
            .zip(sources)
            .enumerate()
        {
            *dst = self.update_tile(*src, t * TILE, changes);
        }
        *psqt = *from_psqt;
        self.update_psqt(psqt, changes);
    }

    /// One tile (lanes `base..base + TILE`) with all the changes applied.
    #[inline(always)]
    fn update_tile(
        &self,
        mut tile: [i16; TILE],
        base: usize,
        changes: &FeatureChanges,
    ) -> [i16; TILE] {
        for &i in changes.psq_removed {
            let w = self.psq_tile(i, base);
            for k in 0..TILE {
                tile[k] = tile[k].wrapping_sub(w[k]);
            }
        }
        for &i in changes.psq_added {
            let w = self.psq_tile(i, base);
            for k in 0..TILE {
                tile[k] = tile[k].wrapping_add(w[k]);
            }
        }
        for &i in changes.threat_removed {
            let w = self.threat_tile(i, base);
            for k in 0..TILE {
                tile[k] = tile[k].wrapping_sub(i16::from(w[k]));
            }
        }
        for &i in changes.threat_added {
            let w = self.threat_tile(i, base);
            for k in 0..TILE {
                tile[k] = tile[k].wrapping_add(i16::from(w[k]));
            }
        }
        tile
    }

    /// The PSQT part of the changes.
    fn update_psqt(&self, psqt: &mut [i32; PSQT_BUCKETS], changes: &FeatureChanges) {
        let rows = [
            (changes.psq_removed, &self.psqt_weights, false),
            (changes.psq_added, &self.psqt_weights, true),
            (
                changes.threat_removed,
                &self.threat_and_pp_psqt_weights,
                false,
            ),
            (changes.threat_added, &self.threat_and_pp_psqt_weights, true),
        ];
        for (features, table, add) in rows {
            for &i in features {
                let p = self.psqt_row(table, i);
                for (a, &w) in psqt.iter_mut().zip(p) {
                    *a = if add {
                        a.wrapping_add(w)
                    } else {
                        a.wrapping_sub(w)
                    };
                }
            }
        }
    }

    #[inline(always)]
    fn psq_tile(&self, feature: u16, base: usize) -> &[i16; TILE] {
        let start = usize::from(feature) * HALF_DIMENSIONS + base;
        self.weights[start..start + TILE].try_into().unwrap()
    }

    #[inline(always)]
    fn threat_tile(&self, feature: u16, base: usize) -> &[i8; TILE] {
        let start = usize::from(feature) * HALF_DIMENSIONS + base;
        self.threat_and_pp_weights[start..start + TILE]
            .try_into()
            .unwrap()
    }

    #[inline(always)]
    fn psqt_row<'w>(&self, table: &'w [i32], feature: u16) -> &'w [i32; PSQT_BUCKETS] {
        let start = usize::from(feature) * PSQT_BUCKETS;
        table[start..start + PSQT_BUCKETS].try_into().unwrap()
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
    /// two halves of its accumulation. Also lists the output's nonzero 4-byte chunks
    /// in `nnz` (empty on entry). Returns the PSQT output for `bucket`.
    pub fn transform(
        &self,
        acc: &Accumulator,
        stm: Color,
        output: &mut [u8; HALF_DIMENSIONS],
        bucket: usize,
        nnz: &mut NonZeroChunks,
    ) -> i32 {
        let perspectives = [stm, !stm];
        let psqt = (acc.psqt_accumulation[perspectives[0].index()][bucket]
            - acc.psqt_accumulation[perspectives[1].index()][bucket])
            / 2;

        const HALF: usize = HALF_DIMENSIONS / 2;
        for (p, &c) in perspectives.iter().enumerate() {
            let out: &mut [u8; HALF] = (&mut output[HALF * p..HALF * (p + 1)]).try_into().unwrap();
            transform_half(
                &acc.accumulation[c.index()],
                out,
                (p * HALF / 4) as u16,
                nnz,
            );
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
