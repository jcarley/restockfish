// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Move generation. Port of Stockfish `movegen.h` / `movegen.cpp` (portable path;
//! the AVX-512 move-splatting variant is not ported). `ExtMove` (a move plus ordering
//! score) is deferred to the move-picker port.
//!
//! The C++ `<Color, GenType>` templates become const generics here, so every
//! combination is monomorphized like the original.

use std::ops::Deref;

use crate::attacks::{attacks, between_bb, king_attacks, pawn_attacks};
use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{
    CastlingRights, Color, Direction, MAX_MOVES, Move, MoveType, PieceType, Square,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GenType {
    /// Pseudo-legal captures plus queen promotions.
    Captures,
    /// Pseudo-legal non-captures plus underpromotions.
    Quiets,
    /// Pseudo-legal check evasions. Only valid when in check.
    Evasions,
    /// Pseudo-legal captures and non-captures. Only valid when not in check.
    NonEvasions,
    /// Legal moves.
    Legal,
}

// GenType as const-generic parameters (enum const generics aren't stable).
const CAPTURES: u8 = 0;
const QUIETS: u8 = 1;
const EVASIONS: u8 = 2;
const NON_EVASIONS: u8 = 3;

const WHITE: u8 = Color::WHITE.0;
const BLACK: u8 = Color::BLACK.0;

/// A fixed-capacity list of moves, filled by [`generate`]. Dereferences to `[Move]`.
#[derive(Clone)]
pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl MoveList {
    pub const fn empty() -> MoveList {
        MoveList {
            moves: [Move::NONE; MAX_MOVES],
            len: 0,
        }
    }

    /// All moves of the given kind in `pos` (C++ `MoveList<T>(pos)`).
    pub fn new(pos: &Position, gen_type: GenType) -> MoveList {
        let mut list = MoveList::empty();
        generate(pos, gen_type, &mut list);
        list
    }

    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        debug_assert!(self.len < MAX_MOVES);
        self.moves[self.len] = m;
        self.len += 1;
    }

    pub fn contains(&self, m: Move) -> bool {
        self.deref().contains(&m)
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }
}

impl Default for MoveList {
    fn default() -> Self {
        MoveList::empty()
    }
}

impl Deref for MoveList {
    type Target = [Move];

    #[inline]
    fn deref(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

impl<'a> IntoIterator for &'a MoveList {
    type Item = &'a Move;
    type IntoIter = std::slice::Iter<'a, Move>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl std::fmt::Debug for MoveList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// Appends the moves of kind `gen_type` in `pos` to `list`.
pub fn generate(pos: &Position, gen_type: GenType, list: &mut MoveList) {
    debug_assert!(
        gen_type == GenType::Legal || (gen_type == GenType::Evasions) == pos.checkers().any()
    );

    let white = pos.side_to_move() == Color::WHITE;
    match (gen_type, white) {
        (GenType::Captures, true) => generate_all::<WHITE, CAPTURES>(pos, list),
        (GenType::Captures, false) => generate_all::<BLACK, CAPTURES>(pos, list),
        (GenType::Quiets, true) => generate_all::<WHITE, QUIETS>(pos, list),
        (GenType::Quiets, false) => generate_all::<BLACK, QUIETS>(pos, list),
        (GenType::Evasions, true) => generate_all::<WHITE, EVASIONS>(pos, list),
        (GenType::Evasions, false) => generate_all::<BLACK, EVASIONS>(pos, list),
        (GenType::NonEvasions, true) => generate_all::<WHITE, NON_EVASIONS>(pos, list),
        (GenType::NonEvasions, false) => generate_all::<BLACK, NON_EVASIONS>(pos, list),
        (GenType::Legal, _) => generate_legal(pos, list),
    }
}

/// Generates pseudo-legal moves, then drops the illegal ones. Only moves by pinned
/// pieces, king moves and en passant captures can be illegal, so only those are checked.
fn generate_legal(pos: &Position, list: &mut MoveList) {
    let us = pos.side_to_move();
    let pinned = pos.blockers_for_king(us) & pos.by_color(us);
    let ksq = pos.king_square(us);

    let start = list.len;
    let gen_type = if pos.checkers().any() {
        GenType::Evasions
    } else {
        GenType::NonEvasions
    };
    generate(pos, gen_type, list);

    let mut i = start;
    while i < list.len {
        let m = list.moves[i];
        if (pinned.contains(m.from_sq())
            || m.from_sq() == ksq
            || m.type_of() == MoveType::EnPassant)
            && !pos.legal(m)
        {
            list.len -= 1;
            list.moves[i] = list.moves[list.len];
        } else {
            i += 1;
        }
    }
}

#[inline(always)]
fn splat_pawn_moves(list: &mut MoveList, offset: Direction, to_bb: Bitboard) {
    for to in to_bb {
        list.push(Move::new(to - offset, to));
    }
}

#[inline(always)]
fn splat_moves(list: &mut MoveList, from: Square, to_bb: Bitboard) {
    for to in to_bb {
        list.push(Move::new(from, to));
    }
}

#[inline(always)]
fn make_promotions<const T: u8, const ENEMY: bool>(list: &mut MoveList, d: Direction, to: Square) {
    let all = T == EVASIONS || T == NON_EVASIONS;
    let from = to - d;

    if T == CAPTURES || all {
        list.push(Move::make_promotion(from, to, PieceType::QUEEN));
    }

    if (T == CAPTURES && ENEMY) || (T == QUIETS && !ENEMY) || all {
        list.push(Move::make_promotion(from, to, PieceType::ROOK));
        list.push(Move::make_promotion(from, to, PieceType::BISHOP));
        list.push(Move::make_promotion(from, to, PieceType::KNIGHT));
    }
}

#[inline(always)]
fn generate_pawn_moves<const US: u8, const T: u8>(
    pos: &Position,
    list: &mut MoveList,
    target: Bitboard,
) {
    let us = Color(US);
    let them = !us;
    let white = US == WHITE;
    let rank7 = if white {
        Bitboard::RANK_7
    } else {
        Bitboard::RANK_2
    };
    let rank3 = if white {
        Bitboard::RANK_3
    } else {
        Bitboard::RANK_6
    };
    let up = us.pawn_push();
    let up_right = if white {
        Direction::NORTH_EAST
    } else {
        Direction::SOUTH_WEST
    };
    let up_left = if white {
        Direction::NORTH_WEST
    } else {
        Direction::SOUTH_EAST
    };

    let empty_squares = !pos.pieces();
    let enemies = if T == EVASIONS {
        pos.checkers()
    } else {
        pos.by_color(them)
    };

    let pawns = pos.by_color_type(us, PieceType::PAWN);
    let pawns_on_7 = pawns & rank7;
    let pawns_not_on_7 = pawns & !rank7;

    // Single and double pushes, no promotions.
    if T != CAPTURES {
        let mut b1 = pawns_not_on_7.shift(up) & empty_squares;
        let mut b2 = (b1 & rank3).shift(up) & empty_squares;

        if T == EVASIONS {
            // Only blocking squares.
            b1 &= target;
            b2 &= target;
        }

        splat_pawn_moves(list, up, b1);
        splat_pawn_moves(list, up + up, b2);
    }

    // Promotions and underpromotions.
    if pawns_on_7.any() {
        let b1 = pawns_on_7.shift(up_right) & enemies;
        let b2 = pawns_on_7.shift(up_left) & enemies;
        let mut b3 = pawns_on_7.shift(up) & empty_squares;

        if T == EVASIONS {
            b3 &= target;
        }

        for to in b1 {
            make_promotions::<T, true>(list, up_right, to);
        }
        for to in b2 {
            make_promotions::<T, true>(list, up_left, to);
        }
        for to in b3 {
            make_promotions::<T, false>(list, up, to);
        }
    }

    // Standard and en passant captures.
    if T == CAPTURES || T == EVASIONS || T == NON_EVASIONS {
        let b1 = pawns_not_on_7.shift(up_right) & enemies;
        let b2 = pawns_not_on_7.shift(up_left) & enemies;

        splat_pawn_moves(list, up_right, b1);
        splat_pawn_moves(list, up_left, b2);

        let ep = pos.ep_square();
        if ep != Square::NONE {
            debug_assert_eq!(ep.rank(), crate::types::Rank::R6.relative(us));

            // An en passant capture can't resolve a discovered check.
            if T == EVASIONS && target.contains(ep + up) {
                return;
            }

            let capturers = pawns_not_on_7 & pawn_attacks(them, ep);
            debug_assert!(capturers.any());

            for from in capturers {
                list.push(Move::make(MoveType::EnPassant, from, ep));
            }
        }
    }
}

#[inline(always)]
fn generate_moves(pos: &Position, list: &mut MoveList, us: Color, pt: PieceType, target: Bitboard) {
    debug_assert!(pt != PieceType::KING && pt != PieceType::PAWN);
    for from in pos.by_color_type(us, pt) {
        let b = attacks(pt, from, pos.pieces()) & target;
        splat_moves(list, from, b);
    }
}

fn generate_all<const US: u8, const T: u8>(pos: &Position, list: &mut MoveList) {
    let us = Color(US);
    let ksq = pos.king_square(us);
    let checkers = pos.checkers();

    // In double check only king moves are possible.
    let mut target = Bitboard::EMPTY;
    if T != EVASIONS || !checkers.more_than_one() {
        target = match T {
            EVASIONS => between_bb(ksq, checkers.lsb()),
            NON_EVASIONS => !pos.by_color(us),
            CAPTURES => pos.by_color(!us),
            _ => !pos.pieces(), // QUIETS
        };

        generate_pawn_moves::<US, T>(pos, list, target);
        for pt in [
            PieceType::KNIGHT,
            PieceType::BISHOP,
            PieceType::ROOK,
            PieceType::QUEEN,
        ] {
            generate_moves(pos, list, us, pt, target);
        }
    }

    let king_target = if T == EVASIONS {
        !pos.by_color(us)
    } else {
        target
    };
    splat_moves(list, ksq, king_attacks(ksq) & king_target);

    if (T == QUIETS || T == NON_EVASIONS) && pos.can_castle(CastlingRights::ANY.for_color(us)) {
        for side in [CastlingRights::KING_SIDE, CastlingRights::QUEEN_SIDE] {
            let cr = side.for_color(us);
            if !pos.castling_impeded(cr) && pos.can_castle(cr) {
                list.push(Move::make(
                    MoveType::Castling,
                    ksq,
                    pos.castling_rook_square(cr),
                ));
            }
        }
    }
}
