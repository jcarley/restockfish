// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Static evaluation. Port of Stockfish `evaluate.h/.cpp` and the `eval` trace from
//! `nnue/nnue_misc.cpp`.

use std::fmt::Write as _;

use crate::nnue::accumulator::{AccumulatorCaches, AccumulatorStack};
use crate::nnue::architecture::LAYER_STACKS;
use crate::nnue::network::Network;
use crate::position::Position;
use crate::score::to_cp;
use crate::types::{Color, PieceType, VALUE_TB_LOSS_IN_MAX_PLY, VALUE_TB_WIN_IN_MAX_PLY, Value};

/// Blends the network's `(psqt, positional)` outputs into the final evaluation from
/// the side to move's point of view: complexity-scaled optimism, material scaling,
/// 50-move-rule damping, and clamping below the tablebase range.
pub fn blend(pos: &Position, psqt: Value, positional: Value, optimism: i32) -> Value {
    let mut nnue = psqt + positional;

    // Blend optimism and eval with NNUE complexity.
    let complexity = i64::from((psqt - positional).abs());
    let optimism = optimism + (i64::from(optimism) * complexity / 476) as i32;
    nnue -= (i64::from(nnue) * complexity / 18236) as i32;

    let material = 534 * pos.count_both(PieceType::PAWN) + pos.non_pawn_material_both();
    let mut v = nnue
        + ((i64::from(nnue) * i64::from(material) + i64::from(optimism) * 7675) / 91000) as i32;

    // Damp the evaluation linearly when shuffling.
    v -= v * pos.rule50_count() / 199;

    // Never reach the tablebase range.
    v.clamp(VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1)
}

/// Static evaluation of a position not in check, from the side to move's point of view.
/// `stack`'s latest state must correspond to `pos`.
pub fn evaluate(
    network: &Network,
    pos: &Position,
    stack: &mut AccumulatorStack,
    caches: &mut AccumulatorCaches,
    optimism: i32,
) -> Value {
    debug_assert!(pos.checkers().is_empty());
    let (psqt, positional) = network.evaluate(pos, stack, caches);
    blend(pos, psqt, positional, optimism)
}

/// `+  0.23`: sign of `v`, then `|cp| / 100` in a width-6 field with 2 decimals.
fn format_cp_aligned_dot(v: Value, pos: &Position) -> String {
    let pawns = (0.01 * f64::from(to_cp(v, pos))).abs();
    let sign = if v < 0 {
        '-'
    } else if v > 0 {
        '+'
    } else {
        ' '
    };
    format!("{sign}{pawns:6.2}")
}

/// Pawns with an explicit sign and 2 decimals (C++ `showpos fixed setprecision(2)`).
fn signed_pawns(cp: i32) -> String {
    format!("{:+.2}", 0.01 * f64::from(cp))
}

/// The per-bucket table of network contributions (C++ `NNUE::trace`).
fn nnue_trace(pos: &Position, network: &Network, caches: &mut AccumulatorCaches) -> String {
    let mut stack = AccumulatorStack::new();
    let t = network.trace_evaluate(pos, &mut stack, caches);
    let side = if pos.side_to_move() == Color::WHITE {
        "White to move)"
    } else {
        "Black to move)"
    };
    let sep = "+------------+------------+------------+------------+\n";

    let mut s = format!("NNUE network contributions (Normalized, {side}\n");
    s += sep;
    s += "|   Bucket   |  Material  | Positional |   Total    |\n";
    s += "|            |   (PSQT)   |  (Layers)  |            |\n";
    s += sep;
    for bucket in 0..LAYER_STACKS {
        let _ = write!(
            s,
            "|  {bucket}         |  {}   |  {}   |  {}   |",
            format_cp_aligned_dot(t.psqt[bucket], pos),
            format_cp_aligned_dot(t.positional[bucket], pos),
            format_cp_aligned_dot(t.psqt[bucket] + t.positional[bucket], pos),
        );
        if bucket == t.correct_bucket {
            s += " <-- this bucket is used";
        }
        s.push('\n');
    }
    s += sep;
    s
}

/// Detailed evaluation for the `eval` command (C++ `Eval::trace`). Scores are from
/// white's point of view.
pub fn trace(pos: &Position, network: &Network) -> String {
    if pos.checkers().any() {
        return "Final evaluation: none (in check)".to_string();
    }

    // Fresh accumulators and caches, as in C++.
    let mut caches = AccumulatorCaches::new(&network.feature_transformer);
    let mut s = format!("\n{}\n", nnue_trace(pos, network, &mut caches));

    let white = |v: Value| {
        if pos.side_to_move() == Color::WHITE {
            v
        } else {
            -v
        }
    };
    let mut stack = AccumulatorStack::new();
    let (psqt, positional) = network.evaluate(pos, &mut stack, &mut caches);
    let v = psqt + positional;
    let _ = writeln!(
        s,
        "NNUE evaluation          {v:+} (side to move, internal units)"
    );
    let _ = writeln!(
        s,
        "NNUE evaluation        {} (white side)",
        signed_pawns(to_cp(white(v), pos))
    );

    let v = white(blend(pos, psqt, positional, 0));
    let _ = writeln!(
        s,
        "Final evaluation      {} (white side) [with scaled NNUE, ...]",
        signed_pawns(to_cp(v, pos))
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nnue::network::EVAL_FILE_DEFAULT_NAME;
    use std::sync::OnceLock;

    /// The real network, if present in the repo root (it's gitignored).
    fn network() -> Option<&'static Network> {
        static NET: OnceLock<Option<Network>> = OnceLock::new();
        NET.get_or_init(|| {
            let path =
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(EVAL_FILE_DEFAULT_NAME);
            let bytes = std::fs::read(&path).ok();
            if bytes.is_none() {
                eprintln!(
                    "skipping: {} not found (see CLAUDE.md to download it)",
                    path.display()
                );
            }
            bytes.and_then(|b| Network::from_bytes(&b)).map(|(n, _)| n)
        })
        .as_ref()
    }

    /// (FEN, raw NNUE output for the side to move, final evaluation from white's
    /// point of view) as printed by the C++ engine's `eval` command, for a spread of
    /// Stockfish bench positions.
    const GOLDEN: &[(&str, Value, &str)] = &[
        (
            "1r2q1k1/1R1n2p1/3rpp1p/1p6/1P2P3/5N1P/Q4PP1/R5K1 w - - 7 44",
            80,
            "+0.30",
        ),
        (
            "1r5r/3bk1pp/4pp2/1N6/1nP1PP2/8/3RB1PP/4R1K1 b - - 0 25",
            -177,
            "+0.65",
        ),
        (
            "2r1r1k1/1p1b1ppp/pq3p2/2pp4/1b1PPP2/PP1P1NN1/5QPP/R4RK1 b - - 0 18",
            117,
            "-0.48",
        ),
        (
            "2rr2k1/1p3ppp/p2P1p2/2Q5/5P2/P1bb1NN1/R5PP/2R4K b - - 0 26",
            -688,
            "+2.26",
        ),
        (
            "3k4/8/2b3Rp/2P1p3/4P3/1K1B2P1/7r/8 b - - 5 58",
            -301,
            "+0.94",
        ),
        (
            "3r2k1/1R3ppp/p2R1p2/b7/5P2/P4N2/6PP/7K b - - 0 32",
            -673,
            "+2.23",
        ),
        (
            "4r1k1/5rb1/pq4p1/2p1P1B1/3pRPP1/1P4R1/4Q3/6K1 b - - 1 32",
            -214,
            "+0.81",
        ),
        (
            "5rk1/3R2b1/6p1/p1p1P1B1/2r2PP1/8/8/3RK3 b - - 1 41",
            -221,
            "+0.77",
        ),
        (
            "6k1/5p2/p1r2pp1/7p/5P1P/P1bR1NP1/6K1/8 b - - 5 38",
            508,
            "-1.65",
        ),
        (
            "8/1b2k3/1r2p2R/6P1/2nN4/1P2p3/2P5/2K5 w - - 0 36",
            -224,
            "-0.72",
        ),
        (
            "8/2kr2pp/2b5/R1P1p3/4P3/4K1P1/4B2P/8 b - - 2 36",
            -159,
            "+0.52",
        ),
        (
            "8/3k4/r3p2R/2P2NP1/8/2P1p3/6b1/2K5 w - - 3 40",
            369,
            "+1.15",
        ),
        ("8/6k1/2R2pp1/p6P/7P/b6K/r1N5/8 b - - 0 49", 227, "-0.73"),
        ("8/8/5pk1/7p/R6P/p7/4KN1r/2b5 b - - 9 60", 1654, "-4.71"),
        (
            "r1b1k2r/4bppp/2n1p3/1p6/2p1PB2/1PP2N2/4BPPP/3RR1K1 b - - 0 17",
            -89,
            "+0.34",
        ),
        (
            "r2n1rk1/pppq1pb1/6p1/3pP2p/P2P1N2/R6P/1P3PP1/2BQR1K1 b - - 2 17",
            -357,
            "+1.44",
        ),
        (
            "r2qkb1r/1pp2ppp/p4p2/3p1b2/3P1P2/1P1PPN2/P5PP/RN1QK2R b KQkq - 0 9",
            407,
            "-1.66",
        ),
        (
            "r3kb1r/2Bb2pp/4pn2/8/4p3/7P/1PP2PP1/1K1R1BNR w k - 0 16",
            274,
            "+1.03",
        ),
        (
            "r4rk1/1q2bppp/p1p1pn2/1b6/1nBPPB2/1PN2N1P/3Q1PP1/R3R1K1 w - - 1 17",
            197,
            "+0.84",
        ),
        (
            "r6r/2Bbk1pp/4pn2/2b5/3Np3/7P/1PP2PP1/1K1R1B1R w - - 4 18",
            245,
            "+0.90",
        ),
        (
            "rr2qbk1/3n2p1/3Ppp1p/1p6/p3P3/1P1QBN1P/5PP1/R2R2K1 w - - 1 33",
            110,
            "+0.44",
        ),
    ];

    #[test]
    fn evaluations_match_cpp_engine() {
        let Some(net) = network() else { return };
        for &(fen, nnue, final_white) in GOLDEN {
            let pos = Position::from_fen(fen, false).unwrap();
            let mut stack = AccumulatorStack::new();
            let mut caches = AccumulatorCaches::new(&net.feature_transformer);
            let (psqt, positional) = net.evaluate(&pos, &mut stack, &mut caches);
            assert_eq!(psqt + positional, nnue, "raw NNUE for {fen}");

            let v = evaluate(net, &pos, &mut stack, &mut caches, 0);
            let v = if pos.side_to_move() == Color::WHITE {
                v
            } else {
                -v
            };
            assert_eq!(
                signed_pawns(to_cp(v, &pos)),
                final_white,
                "final eval for {fen}"
            );
        }
    }

    #[test]
    fn trace_matches_cpp_engine_exactly() {
        let Some(net) = network() else { return };
        let pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            false,
        )
        .unwrap();
        // The engine prints "\n" + trace; the golden file holds that output.
        let expected = include_str!("../tests/data/kiwipete_eval_trace.txt");
        assert_eq!(
            format!("\n{}", trace(&pos, net)).trim_end(),
            expected.trim_end()
        );
    }

    #[test]
    fn blend_formula() {
        let pos = Position::startpos();
        // No complexity, no optimism, no rule50: v = nnue + nnue * material / 91000.
        let material = 534 * 16 + pos.non_pawn_material_both();
        assert_eq!(blend(&pos, 100, 100, 0), 200 + 200 * material / 91000);
        // Clamped below the tablebase range.
        assert_eq!(blend(&pos, 30000, 30000, 0), VALUE_TB_WIN_IN_MAX_PLY - 1);
    }
}
