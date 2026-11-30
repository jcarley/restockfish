// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Oracle tests for the feature sets and `Position`'s dirty tracking: for every move,
//! the features active after it must equal those active before it, minus the
//! reported removals, plus the reported additions — for both perspectives and all
//! three feature sets, with indices from the from-scratch `append_active_indices`.

use super::full_threats::{self, IndexList};
use super::{half_ka_v2_hm, pp_3wide};
use crate::misc::{Prng, ValueList};
use crate::movegen::{GenType, MoveList};
use crate::position::Position;
use crate::types::{Color, Dirties, Move, Square};

/// Positions covering castling (incl. Chess960), en passant, promotions with and
/// without capture, pins, x-rays and queen-vs-queen threats.
const POSITIONS: &[(&str, bool)] = &[
    (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        false,
    ),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        false,
    ),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", false),
    (
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        false,
    ),
    (
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        false,
    ),
    (
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        false,
    ),
    ("1k1r4/1q6/8/3B4/2Q5/3R4/8/3K4 w - - 0 1", false),
    ("8/1P4P1/8/3q4/4Q3/k7/1p4p1/4K3 w - - 0 1", false),
    (
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        true,
    ),
    (
        "2nnrbkr/p1qppppp/8/1ppb4/6PP/3PP3/PPP2P2/BQNNRBKR w HEhe - 1 9",
        true,
    ),
];

fn sorted(v: &[u16]) -> Vec<u16> {
    let mut v = v.to_vec();
    v.sort_unstable();
    v
}

fn threats_and_pairs(perspective: Color, ksq: Square, pos: &Position) -> IndexList {
    let mut list = IndexList::new();
    full_threats::append_active_indices_for(perspective, ksq, pos, &mut list);
    pp_3wide::append_active_indices_for(perspective, ksq, pos, &mut list);
    list
}

fn psq(perspective: Color, ksq: Square, pos: &Position) -> half_ka_v2_hm::IndexList {
    let mut list = ValueList::new();
    half_ka_v2_hm::append_active_indices_for(perspective, ksq, pos, &mut list);
    list
}

/// `before + added == after + removed` as multisets, and `after` has no duplicates
/// or out-of-range indices.
fn check_delta(
    what: &str,
    before: &[u16],
    removed: &[u16],
    added: &[u16],
    after: &[u16],
    max: u32,
) {
    let mut lhs = before.to_vec();
    lhs.extend_from_slice(added);
    let mut rhs = after.to_vec();
    rhs.extend_from_slice(removed);
    assert_eq!(
        sorted(&lhs),
        sorted(&rhs),
        "{what}: before + added != after + removed"
    );

    let after = sorted(after);
    assert!(
        after.windows(2).all(|w| w[0] != w[1]),
        "{what}: duplicate active feature"
    );
    assert!(
        after.iter().all(|&i| u32::from(i) < max),
        "{what}: index out of range"
    );
}

/// Checks one move: dirty tracking against from-scratch features on both sides.
fn check_move(pos: &mut Position, m: Move) {
    let fen = pos.fen();
    let mut dirties = Dirties::default();
    pos.do_move_dirty(m, pos.gives_check(m), &mut dirties);
    let ksq = [pos.king_square(Color::WHITE), pos.king_square(Color::BLACK)];
    let after: Vec<(IndexList, half_ka_v2_hm::IndexList)> = [Color::WHITE, Color::BLACK]
        .map(|c| {
            (
                threats_and_pairs(c, ksq[c.index()], pos),
                psq(c, ksq[c.index()], pos),
            )
        })
        .to_vec();
    pos.undo_move(m);

    let what = |set: &str, c: Color| format!("{set} {c:?} after {m:?} in {fen}");
    let threat_max = full_threats::DIMENSIONS + pp_3wide::DIMENSIONS;

    // Both-perspective variants must agree with the single-perspective ones.
    let (mut both_wr, mut both_wa, mut both_br, mut both_ba) = (
        IndexList::new(),
        IndexList::new(),
        IndexList::new(),
        IndexList::new(),
    );
    full_threats::append_changed_indices_both(
        ksq[0],
        ksq[1],
        &dirties.dirty_threats,
        &mut both_wr,
        &mut both_wa,
        &mut both_br,
        &mut both_ba,
    );
    pp_3wide::append_changed_indices_both(
        ksq[0],
        ksq[1],
        &dirties.dirty_pawn_pairs,
        &mut both_wr,
        &mut both_wa,
        &mut both_br,
        &mut both_ba,
    );

    for c in [Color::WHITE, Color::BLACK] {
        let k = ksq[c.index()];

        // Threats and pawn pairs, oriented by the king square after the move.
        let before = threats_and_pairs(c, k, pos);
        let (mut removed, mut added) = (IndexList::new(), IndexList::new());
        full_threats::append_changed_indices(
            c,
            k,
            &dirties.dirty_threats,
            &mut removed,
            &mut added,
        );
        pp_3wide::append_changed_indices(c, k, &dirties.dirty_pawn_pairs, &mut removed, &mut added);
        check_delta(
            &what("threats+pairs", c),
            &before,
            &removed,
            &added,
            &after[c.index()].0,
            threat_max,
        );

        let (br, ba) = if c == Color::WHITE {
            (&both_wr, &both_wa)
        } else {
            (&both_br, &both_ba)
        };
        assert_eq!(sorted(&removed), sorted(br), "{}", what("both-removed", c));
        assert_eq!(sorted(&added), sorted(ba), "{}", what("both-added", c));

        // Piece-square features; a move of the perspective's own king forces a refresh.
        if !half_ka_v2_hm::requires_refresh(&dirties.dirty_piece, c) {
            let before = psq(c, k, pos);
            let (mut removed, mut added) = (ValueList::new(), ValueList::new());
            half_ka_v2_hm::append_changed_indices(
                c,
                k,
                &dirties.dirty_piece,
                &mut removed,
                &mut added,
            );
            let after = &after[c.index()].1;
            check_delta(
                &what("psq", c),
                &before,
                &removed,
                &added,
                after,
                half_ka_v2_hm::DIMENSIONS,
            );
        }
    }
}

fn walk(pos: &mut Position, depth: u32) {
    for &m in &MoveList::new(pos, GenType::Legal) {
        check_move(pos, m);
        if depth > 1 {
            pos.do_move(m);
            walk(pos, depth - 1);
            pos.undo_move(m);
        }
    }
}

/// Random games from each position, checking every move, to reach endgames,
/// promotions and long move sequences that a shallow tree walk misses.
fn random_games(games: u32, plies: u32) {
    let mut rng = Prng::new(20261130);
    for &(fen, chess960) in POSITIONS {
        for _ in 0..games {
            let mut pos = Position::from_fen(fen, chess960).unwrap();
            for _ in 0..plies {
                let moves = MoveList::new(&pos, GenType::Legal);
                if moves.is_empty() {
                    break;
                }
                for &m in &moves {
                    check_move(&mut pos, m);
                }
                let m = moves[(rng.rand() % moves.len() as u64) as usize];
                pos.do_move(m);
            }
        }
    }
}

#[test]
fn dimensions_match_cpp() {
    assert_eq!(full_threats::COMPUTED_DIMENSIONS, full_threats::DIMENSIONS);
    assert_eq!(full_threats::DIMENSIONS, 59808);
    assert_eq!(pp_3wide::DIMENSIONS, 4560);
    assert_eq!(half_ka_v2_hm::DIMENSIONS, 22528);
}

#[test]
fn startpos_active_features() {
    let pos = Position::startpos();
    for c in [Color::WHITE, Color::BLACK] {
        let ksq = pos.king_square(c);
        // 32 pieces. Pawn pairs: 7 white-white and 7 black-black neighbours, plus each
        // white pawn with the black pawns on its own and adjacent files (2+3*6+2 = 22).
        assert_eq!(psq(c, ksq, &pos).len(), 32);
        let mut pairs = IndexList::new();
        pp_3wide::append_active_indices(c, &pos, &mut pairs);
        assert_eq!(pairs.len(), 36);
        // Threats: knights and bishops defend/attack own pieces on the back rank etc.
        let mut threats = IndexList::new();
        full_threats::append_active_indices(c, &pos, &mut threats);
        assert!(
            threats
                .iter()
                .all(|&i| u32::from(i) < full_threats::DIMENSIONS)
        );
    }
}

#[test]
fn color_flip_symmetry() {
    // Flipping colors and the board maps each perspective's features to the other's.
    for &(fen, chess960) in POSITIONS {
        let pos = Position::from_fen(fen, chess960).unwrap();
        let flipped = pos.flip().unwrap();
        for c in [Color::WHITE, Color::BLACK] {
            let (a, b) = (c, !c);
            let k = |p: &Position, c: Color| p.king_square(c);
            assert_eq!(
                sorted(&threats_and_pairs(a, k(&pos, a), &pos)),
                sorted(&threats_and_pairs(b, k(&flipped, b), &flipped)),
                "threats {fen}"
            );
            assert_eq!(
                sorted(&psq(a, k(&pos, a), &pos)),
                sorted(&psq(b, k(&flipped, b), &flipped)),
                "psq {fen}"
            );
        }
    }
}

#[test]
fn dirty_tracking_matches_scratch_shallow() {
    for &(fen, chess960) in POSITIONS {
        walk(&mut Position::from_fen(fen, chess960).unwrap(), 2);
    }
    random_games(2, 60);
}

#[test]
#[ignore = "slow; run with --release -- --ignored"]
fn dirty_tracking_matches_scratch_deep() {
    for &(fen, chess960) in POSITIONS {
        walk(&mut Position::from_fen(fen, chess960).unwrap(), 3);
    }
    random_games(20, 200);
}
