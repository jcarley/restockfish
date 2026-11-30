// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! NNUE input feature sets. Port of Stockfish `nnue/features/`.
//!
//! The network's inputs are the concatenation of three sets: piece-square features
//! ([`half_ka_v2_hm`]) feeding the i16 weights, and threat ([`full_threats`]) plus
//! pawn-pair ([`pp_3wide`]) features sharing the i8 weights, pawn pairs indexed after
//! the threats.

pub mod full_threats;
pub mod half_ka_v2_hm;
pub mod pp_3wide;

#[cfg(test)]
mod tests;
