// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Feature set FullThreats: "piece A on square X attacks piece B on square Y", oriented
//! to the perspective's king half. Port of Stockfish `nnue/features/full_threats.h/.cpp`.
//!
//! Which threats count: pawns threaten only knights and rooks (pawn-pawn relations
//! are the PP_3Wide features); bishops and rooks threaten pawns and minor pieces and
//! rooks; knights and queens threaten every non-king piece; kings neither threaten
//! nor are threatened. For two pieces of the same type only one direction is kept.

use crate::attacks::{PAWN_ATTACKS_TABLE, PSEUDO_ATTACKS_TABLE, attacks};
use crate::misc::ValueList;
use crate::position::Position;
use crate::types::{Color, Direction, DirtyThreatList, Piece, PieceType, Square};

/// Hash value embedded in the network file.
pub const HASH_VALUE: u32 = 0x2e6b_9d04;

/// Number of feature dimensions.
pub const DIMENSIONS: u32 = 59808;

/// Index list shared by the threat and pawn-pair feature sets.
pub type IndexList = ValueList<u16, 256>;

/// Number of attacked piece kinds (both colors) each attacker can threaten.
const NUM_VALID_TARGETS: [u32; Piece::NB] = [0, 4, 10, 8, 8, 10, 0, 0, 0, 4, 10, 8, 8, 10, 0, 0];

/// Index of the attacked piece type among an attacker type's targets, or -1 if it
/// can't be threatened (`[attacker type - 1][attacked type - 1]`).
#[rustfmt::skip]
const MAP: [[i32; 6]; 6] = [
    [-1,  0, -1,  1, -1, -1],
    [ 0,  1,  2,  3,  4, -1],
    [ 0,  1,  2,  3, -1, -1],
    [ 0,  1,  2,  3, -1, -1],
    [ 0,  1,  2,  3,  4, -1],
    [-1, -1, -1, -1, -1, -1],
];

/// Orientation: mirror files when the king is on files e-h (the opposite of HalfKAv2_hm).
const ORIENT_TBL: [u32; Square::NB] = {
    let mut t = [0; Square::NB];
    let mut s = 0;
    while s < Square::NB {
        t[s] = if s % 8 < 4 {
            Square::A1.0 as u32
        } else {
            Square::H1.0 as u32
        };
        s += 1;
    }
    t
};

/// Square xor mask that orients squares for `perspective` with its king on `ksq`.
#[inline(always)]
pub(crate) fn orientation(perspective: Color, ksq: Square) -> u32 {
    ORIENT_TBL[ksq.index()] ^ (56 * u32::from(perspective.0))
}

const ALL_PIECES: [Piece; 12] = [
    Piece::W_PAWN,
    Piece::W_KNIGHT,
    Piece::W_BISHOP,
    Piece::W_ROOK,
    Piece::W_QUEEN,
    Piece::W_KING,
    Piece::B_PAWN,
    Piece::B_KNIGHT,
    Piece::B_BISHOP,
    Piece::B_ROOK,
    Piece::B_QUEEN,
    Piece::B_KING,
];

/// Empty-board attacks of `pc` from square `from`, as a raw bitboard.
const fn piece_attacks(pc: Piece, from: usize) -> u64 {
    if pc.0 & 7 == PieceType::PAWN.0 {
        PAWN_ATTACKS_TABLE[(pc.0 >> 3) as usize][from].0
    } else {
        PSEUDO_ATTACKS_TABLE[(pc.0 & 7) as usize][from].0
    }
}

/// `[attacker][from][to]`: rank of `to` among the squares `attacker` attacks from `from`.
static INDEX_LUT2: [[[u8; Square::NB]; Square::NB]; Piece::NB] = {
    let mut t = [[[0u8; Square::NB]; Square::NB]; Piece::NB];
    let mut p = 0;
    while p < ALL_PIECES.len() {
        let pc = ALL_PIECES[p];
        let mut from = 0;
        while from < Square::NB {
            let attacks = piece_attacks(pc, from);
            let mut to = 0;
            while to < Square::NB {
                t[pc.0 as usize][from][to] = (((1u64 << to) - 1) & attacks).count_ones() as u8;
                to += 1;
            }
            from += 1;
        }
        p += 1;
    }
    t
};

/// Per attacker: (number of attacker squares x attack targets, start of its block).
#[derive(Clone, Copy)]
struct HelperOffsets {
    cumulative_piece_offset: u32,
    cumulative_offset: u32,
}

/// `(helper offsets per piece, [attacker][from] offsets, total dimensions)`.
const THREAT_OFFSETS: (
    [HelperOffsets; Piece::NB],
    [[u32; Square::NB]; Piece::NB],
    u32,
) = {
    let mut helpers = [HelperOffsets {
        cumulative_piece_offset: 0,
        cumulative_offset: 0,
    }; Piece::NB];
    let mut offsets = [[0u32; Square::NB]; Piece::NB];
    let mut cumulative_offset = 0;
    let mut p = 0;
    while p < ALL_PIECES.len() {
        let pc = ALL_PIECES[p];
        let idx = pc.0 as usize;
        let mut cumulative_piece_offset = 0;
        let mut from = 0;
        while from < Square::NB {
            offsets[idx][from] = cumulative_piece_offset;
            let is_pawn = pc.0 & 7 == PieceType::PAWN.0;
            // Pawns can only stand on ranks 2-7.
            if !is_pawn || (from >= Square::A2.0 as usize && from <= Square::H7.0 as usize) {
                cumulative_piece_offset += piece_attacks(pc, from).count_ones();
            }
            from += 1;
        }
        helpers[idx] = HelperOffsets {
            cumulative_piece_offset,
            cumulative_offset,
        };
        cumulative_offset += NUM_VALID_TARGETS[idx] * cumulative_piece_offset;
        p += 1;
    }
    (helpers, offsets, cumulative_offset)
};

static OFFSETS: [[u32; Square::NB]; Piece::NB] = THREAT_OFFSETS.1;

/// `[attacker][attacked][from < to]`: base index of the (attacker, attacked) block, or
/// `DIMENSIONS` if excluded. Same-type pairs keep only the `from > to` direction.
static INDEX_LUT1: [[[u32; 2]; Piece::NB]; Piece::NB] = {
    let helpers = THREAT_OFFSETS.0;
    let mut t = [[[0u32; 2]; Piece::NB]; Piece::NB];
    let mut a = 0;
    while a < ALL_PIECES.len() {
        let attacker = ALL_PIECES[a];
        let mut d = 0;
        while d < ALL_PIECES.len() {
            let attacked = ALL_PIECES[d];
            let enemy = (attacker.0 ^ attacked.0) == 8;
            let attacker_type = attacker.0 & 7;
            let attacked_type = attacked.0 & 7;
            let map = MAP[attacker_type as usize - 1][attacked_type as usize - 1];
            let semi_excluded =
                attacker_type == attacked_type && (enemy || attacker_type != PieceType::PAWN.0);
            let excluded = map < 0;

            let h = helpers[attacker.0 as usize];
            let feature = if excluded {
                DIMENSIONS
            } else {
                let color = (attacked.0 >> 3) as u32;
                h.cumulative_offset
                    + (color * (NUM_VALID_TARGETS[attacker.0 as usize] / 2) + map as u32)
                        * h.cumulative_piece_offset
            };
            t[attacker.0 as usize][attacked.0 as usize][0] = feature;
            t[attacker.0 as usize][attacked.0 as usize][1] = if excluded || semi_excluded {
                DIMENSIONS
            } else {
                feature
            };
            d += 1;
        }
        a += 1;
    }
    t
};

/// Index of the feature "`attacker` on `from` attacks `attacked` on `to`" for
/// `perspective`, whose king is on `ksq`. Excluded threats yield `>= DIMENSIONS`.
#[inline(always)]
pub fn make_index(
    perspective: Color,
    attacker: Piece,
    from: Square,
    to: Square,
    attacked: Piece,
    ksq: Square,
) -> u32 {
    let orientation = orientation(perspective, ksq);
    let from_oriented = (u32::from(from.0) ^ orientation) as usize & 63;
    let to_oriented = (u32::from(to.0) ^ orientation) as usize & 63;
    let swap = 8 * perspective.0;
    let attacker_oriented = ((attacker.0 ^ swap) & 15) as usize;
    let attacked_oriented = ((attacked.0 ^ swap) & 15) as usize;

    INDEX_LUT1[attacker_oriented][attacked_oriented][usize::from(from_oriented < to_oriented)]
        + OFFSETS[attacker_oriented][from_oriented]
        + u32::from(INDEX_LUT2[attacker_oriented][from_oriented][to_oriented])
}

#[inline(always)]
fn push_if_valid(list: &mut IndexList, index: u32) {
    if index < DIMENSIONS {
        list.push(index as u16);
    }
}

/// Appends the indices of all active threat features.
pub fn append_active_indices(perspective: Color, pos: &Position, active: &mut IndexList) {
    append_active_indices_for(perspective, pos.king_square(perspective), pos, active);
}

/// [`append_active_indices`] with an explicit king square for the orientation.
pub(crate) fn append_active_indices_for(
    perspective: Color,
    ksq: Square,
    pos: &Position,
    active: &mut IndexList,
) {
    let occupied = pos.pieces();
    let pawn_targets = pos.by_types(PieceType::KNIGHT, PieceType::ROOK);
    let minor_slider_targets = pos.by_types(PieceType::PAWN, PieceType::KNIGHT)
        | pos.by_types(PieceType::BISHOP, PieceType::ROOK);
    let queen_targets = minor_slider_targets | pos.by_type(PieceType::QUEEN);

    let mut process_pawn_attacks = |c: Color, dir: Direction| {
        let attacker = Piece::new(c, PieceType::PAWN);
        for to in pos.by_color_type(c, PieceType::PAWN).shift(dir) & pawn_targets {
            let from = to - dir;
            let index = make_index(perspective, attacker, from, to, pos.piece_on(to), ksq);
            push_if_valid(active, index);
        }
    };
    process_pawn_attacks(Color::WHITE, Direction::NORTH_EAST);
    process_pawn_attacks(Color::WHITE, Direction::NORTH_WEST);
    process_pawn_attacks(Color::BLACK, Direction::SOUTH_WEST);
    process_pawn_attacks(Color::BLACK, Direction::SOUTH_EAST);

    for c in [Color::WHITE, Color::BLACK] {
        for pt in [
            PieceType::KNIGHT,
            PieceType::BISHOP,
            PieceType::ROOK,
            PieceType::QUEEN,
        ] {
            let attacker = Piece::new(c, pt);
            let targets = if pt == PieceType::KNIGHT || pt == PieceType::QUEEN {
                queen_targets
            } else {
                minor_slider_targets
            };
            for from in pos.by_color_type(c, pt) {
                for to in attacks(pt, from, occupied) & targets {
                    let index = make_index(perspective, attacker, from, to, pos.piece_on(to), ksq);
                    push_if_valid(active, index);
                }
            }
        }
    }
}

/// Appends the threat features a move removed and added.
pub fn append_changed_indices(
    perspective: Color,
    ksq: Square,
    diff: &DirtyThreatList,
    removed: &mut IndexList,
    added: &mut IndexList,
) {
    for dirty in diff.iter() {
        let index = make_index(
            perspective,
            dirty.pc(),
            dirty.pc_sq(),
            dirty.threatened_sq(),
            dirty.threatened_pc(),
            ksq,
        );
        push_if_valid(
            if dirty.add() {
                &mut *added
            } else {
                &mut *removed
            },
            index,
        );
    }
}

/// [`append_changed_indices`] for both perspectives at once.
pub fn append_changed_indices_both(
    white_ksq: Square,
    black_ksq: Square,
    diff: &DirtyThreatList,
    white_removed: &mut IndexList,
    white_added: &mut IndexList,
    black_removed: &mut IndexList,
    black_added: &mut IndexList,
) {
    for dirty in diff.iter() {
        let (attacker, attacked) = (dirty.pc(), dirty.threatened_pc());
        let (from, to) = (dirty.pc_sq(), dirty.threatened_sq());
        let white_index = make_index(Color::WHITE, attacker, from, to, attacked, white_ksq);
        let black_index = make_index(Color::BLACK, attacker, from, to, attacked, black_ksq);
        if dirty.add() {
            push_if_valid(white_added, white_index);
            push_if_valid(black_added, black_index);
        } else {
            push_if_valid(white_removed, white_index);
            push_if_valid(black_removed, black_index);
        }
    }
}

/// Total dimensions implied by the offset tables; must equal [`DIMENSIONS`].
#[cfg(test)]
pub(crate) const COMPUTED_DIMENSIONS: u32 = THREAT_OFFSETS.2;
