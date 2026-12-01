// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Test-only: cross-checks `GenType::Legal` against a slow, independent brute-force generator at
//! every node of a tree walk. The brute force only uses attack tables and raw piece
//! placement on a cloned board: a move is legal iff the mover's king isn't attacked
//! afterwards, and castling follows the plain Chess960 rules. Castling rights and the en passant
//! square are tracked from the moves played, not read from `Position`.
//!
//! Lives inside the crate (not `tests/`) because it needs `Position`'s private raw
//! piece-placement methods.

use crate::attacks::{attacks, between_bb, pawn_attacks};
use crate::movegen::{GenType, MoveList};
use crate::notation::uci_move;
use crate::position::Position;
use crate::types::{CastlingRights, Color, Move, MoveType, Piece, PieceType, Rank, Square};

/// State tracked independently of `Position`: castling rights as (color, rook square)
/// pairs, and the square a pawn just skipped over with a double push.
#[derive(Clone)]
struct Tracked {
    rights: Vec<(Color, Square)>,
    double_push_skipped: Option<Square>,
}

impl Tracked {
    fn from_position(pos: &Position) -> Tracked {
        let mut rights = Vec::new();
        for c in [Color::WHITE, Color::BLACK] {
            for side in [CastlingRights::KING_SIDE, CastlingRights::QUEEN_SIDE] {
                let cr = side.for_color(c);
                if pos.can_castle(cr) {
                    rights.push((c, pos.castling_rook_square(cr)));
                }
            }
        }
        Tracked {
            rights,
            double_push_skipped: None,
        }
    }

    /// State after `m` is played in `pos` (before the move is made).
    fn after(&self, pos: &Position, m: Move) -> Tracked {
        let us = pos.side_to_move();
        let (from, to) = (m.from_sq(), m.to_sq());
        let pc = pos.piece_on(from);
        let mut rights = self.rights.clone();
        // A king move (including castling) loses both rights; a rook leaving or being
        // captured on its home square loses that right.
        if pc.type_of() == PieceType::KING {
            rights.retain(|&(c, _)| c != us);
        }
        rights.retain(|&(_, rsq)| rsq != from && rsq != to);

        let double_push = pc.type_of() == PieceType::PAWN && (from.0 ^ to.0) == 16;
        Tracked {
            rights,
            double_push_skipped: double_push.then(|| to - us.pawn_push()),
        }
    }

    fn can_castle(&self, c: Color, rsq: Square) -> bool {
        self.rights.contains(&(c, rsq))
    }
}

fn brute_force_legal(pos: &Position, tracked: &Tracked) -> Vec<Move> {
    let us = pos.side_to_move();
    let them = !us;
    let own = pos.by_color(us);
    let enemy = pos.by_color(them);
    let occupied = pos.pieces();
    let mut candidates = Vec::new();

    for from in own {
        let pt = pos.piece_on(from).type_of();
        if pt == PieceType::PAWN {
            let push = us.pawn_push();
            let mut targets = Vec::new();
            let one = from + push;
            if !occupied.contains(one) {
                targets.push(one);
                let two = one + push;
                if from.relative_rank(us) == Rank::R2 && !occupied.contains(two) {
                    targets.push(two);
                }
            }
            for to in pawn_attacks(us, from) & enemy {
                targets.push(to);
            }
            for to in targets {
                if to.relative_rank(us) == Rank::R8 {
                    for promo in [
                        PieceType::QUEEN,
                        PieceType::ROOK,
                        PieceType::BISHOP,
                        PieceType::KNIGHT,
                    ] {
                        candidates.push(Move::make_promotion(from, to, promo));
                    }
                } else {
                    candidates.push(Move::new(from, to));
                }
            }
            if let Some(ep) = tracked.double_push_skipped
                && pawn_attacks(us, from).contains(ep)
            {
                candidates.push(Move::make(MoveType::EnPassant, from, ep));
            }
        } else {
            for to in attacks(pt, from, occupied) & !own {
                candidates.push(Move::new(from, to));
            }
        }
    }

    // Castling (Chess960 rules, which include standard chess).
    let kfrom = pos.king_square(us);
    for side in [CastlingRights::KING_SIDE, CastlingRights::QUEEN_SIDE] {
        let king_side = side == CastlingRights::KING_SIDE;
        // The castling rook is on the back rank on the king's side of interest.
        let Some(&(_, rfrom)) = tracked
            .rights
            .iter()
            .find(|&&(c, rsq)| c == us && (rsq > kfrom) == king_side)
        else {
            continue;
        };
        if !tracked.can_castle(us, rfrom) || pos.checkers().any() {
            continue;
        }
        let kto = if king_side { Square::G1 } else { Square::C1 }.relative(us);
        let rto = if king_side { Square::F1 } else { Square::D1 }.relative(us);

        // Every square the king or rook passes over or lands on must be empty, apart
        // from the castling king and rook themselves.
        let travel = between_bb(kfrom, kto) | between_bb(rfrom, rto) | kto | rto;
        if (travel & occupied & !(kfrom | rfrom)).any() {
            continue;
        }
        // The king may not pass through or land on an attacked square.
        let king_path = between_bb(kfrom, kto) | kto;
        if king_path
            .into_iter()
            .any(|s| pos.attackers_to_exist(s, occupied, them))
        {
            continue;
        }
        candidates.push(Move::make(MoveType::Castling, kfrom, rfrom));
    }

    // Keep moves that don't leave our own king attacked.
    candidates
        .into_iter()
        .filter(|&m| {
            let after = board_after(pos, m);
            !after.attackers_to_exist(after.king_square(us), after.pieces(), them)
        })
        .collect()
}

/// The board after `m`, built with raw piece placement rather than `do_move` (which
/// requires legal moves). Only the pieces are meaningful in the result.
fn board_after(pos: &Position, m: Move) -> Position {
    let mut after = pos.clone();
    let us = pos.side_to_move();
    let (from, to) = (m.from_sq(), m.to_sq());
    let pc = pos.piece_on(from);

    match m.type_of() {
        MoveType::Castling => {
            let king_side = to > from;
            let kto = if king_side { Square::G1 } else { Square::C1 }.relative(us);
            let rto = if king_side { Square::F1 } else { Square::D1 }.relative(us);
            let rook = pos.piece_on(to);
            after.remove_piece(from);
            after.remove_piece(to);
            after.put_piece(pc, kto);
            after.put_piece(rook, rto);
        }
        MoveType::EnPassant => {
            after.remove_piece(to - us.pawn_push());
            after.remove_piece(from);
            after.put_piece(pc, to);
        }
        MoveType::Normal | MoveType::Promotion => {
            if !pos.empty(to) {
                after.remove_piece(to);
            }
            after.remove_piece(from);
            let placed = if m.type_of() == MoveType::Promotion {
                Piece::new(us, m.promotion_type())
            } else {
                pc
            };
            after.put_piece(placed, to);
        }
    }
    after
}

fn sorted(mut v: Vec<Move>) -> Vec<u16> {
    v.sort_by_key(|m| m.raw());
    v.into_iter().map(|m| m.raw()).collect()
}

fn crosscheck(pos: &mut Position, tracked: &Tracked, depth: i32, line: &mut Vec<String>) {
    let generated: Vec<Move> = MoveList::new(pos, GenType::Legal).to_vec();
    let expected = brute_force_legal(pos, tracked);
    if sorted(generated.clone()) != sorted(expected.clone()) {
        let fmt = |v: &[Move]| -> Vec<String> {
            let mut s: Vec<String> = v
                .iter()
                .map(|&m| uci_move(m, pos.is_chess960()).to_string())
                .collect();
            s.sort();
            s
        };
        let (g, e) = (fmt(&generated), fmt(&expected));
        let missing: Vec<_> = e.iter().filter(|m| !g.contains(m)).collect();
        let extra: Vec<_> = g.iter().filter(|m| !e.contains(m)).collect();
        panic!(
            "movegen mismatch at {}\nafter: {}\nmissing: {missing:?}\nextra: {extra:?}",
            pos.fen(),
            line.join(" ")
        );
    }
    if depth == 0 {
        return;
    }
    for m in generated {
        line.push(uci_move(m, pos.is_chess960()).to_string());
        let next = tracked.after(pos, m);
        pos.do_move(m);
        crosscheck(pos, &next, depth - 1, line);
        pos.undo_move(m);
        line.pop();
    }
}

fn run(fen: &str, chess960: bool, depth: i32) {
    let mut pos = Position::from_fen(fen, chess960).unwrap();
    let mut tracked = Tracked::from_position(&pos);
    tracked.double_push_skipped = (pos.ep_square() != Square::NONE).then(|| pos.ep_square());
    crosscheck(&mut pos, &tracked, depth, &mut Vec::new());
}

#[test]
fn crosscheck_shallow() {
    run(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        false,
        2,
    );
    run(
        "2nnrbkr/p1qppppp/8/1ppb4/6PP/3PP3/PPP2P2/BQNNRBKR w HEhe - 1 9",
        true,
        2,
    );
}

#[test]
#[ignore = "slow; run with --release -- --ignored"]
fn crosscheck_deep() {
    run(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        false,
        3,
    );
    run(
        "2nnrbkr/p1qppppp/8/1ppb4/6PP/3PP3/PPP2P2/BQNNRBKR w HEhe - 1 9",
        true,
        4,
    );
    run(
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        true,
        3,
    );
    run(
        "b1q1rrkb/pppppppp/3nn3/8/P7/1PPP4/4PPPP/BQNNRKRB w GE - 1 9",
        true,
        3,
    );
}
