// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! NNUE evaluation. Port of Stockfish `nnue/`.

pub mod accumulator;
pub mod architecture;
pub mod common;
pub mod feature_transformer;
pub mod features;
pub mod layers;
pub mod network;
pub mod simd;
