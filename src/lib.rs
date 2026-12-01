// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Restockfish: a Rust port of the Stockfish chess engine.

pub mod attacks;
pub mod benchmark;
pub mod bitboard;
pub mod engine;
pub mod evaluate;
pub mod history;
pub mod misc;
pub mod movegen;
#[cfg(test)]
mod movegen_crosscheck;
pub mod movepick;
pub mod nnue;
pub mod notation;
pub mod numa;
pub mod perft;
pub mod position;
pub mod score;
pub mod search;
pub mod syzygy;
pub mod timeman;
pub mod tt;
pub mod types;
pub mod uci;
pub mod ucioption;
