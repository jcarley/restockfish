// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Feature set HalfKAv2_hm: the position of each piece relative to the perspective's
//! own king, mirrored so the king is always on files e-h. Port of Stockfish
//! `nnue/features/half_ka_v2_hm.h/.cpp`.

use crate::misc::ValueList;
use crate::position::Position;
use crate::types::{Color, DirtyPiece, Piece, PieceType, Square};

/// Hash value embedded in the network file.
pub const HASH_VALUE: u32 = 0x7f23_4cb8;

// Feature planes: "W" is us and "B" them, from the perspective's point of view.
const PS_NONE: u16 = 0;
const PS_W_PAWN: u16 = 0;
const PS_B_PAWN: u16 = 64;
const PS_W_KNIGHT: u16 = 2 * 64;
const PS_B_KNIGHT: u16 = 3 * 64;
const PS_W_BISHOP: u16 = 4 * 64;
const PS_B_BISHOP: u16 = 5 * 64;
const PS_W_ROOK: u16 = 6 * 64;
const PS_B_ROOK: u16 = 7 * 64;
const PS_W_QUEEN: u16 = 8 * 64;
const PS_B_QUEEN: u16 = 9 * 64;
const PS_KING: u16 = 10 * 64;
const PS_NB: u32 = 11 * 64;

/// Number of feature dimensions: 32 king buckets x 704 piece-square planes.
pub const DIMENSIONS: u32 = 64 * PS_NB / 2;

/// Maximum number of simultaneously active features.
pub const MAX_ACTIVE_DIMENSIONS: usize = 32;

pub type IndexList = ValueList<u16, MAX_ACTIVE_DIMENSIONS>;

#[rustfmt::skip]
const PIECE_SQUARE_INDEX: [[u16; Piece::NB]; Color::NB] = [
    [PS_NONE, PS_W_PAWN, PS_W_KNIGHT, PS_W_BISHOP, PS_W_ROOK, PS_W_QUEEN, PS_KING, PS_NONE,
     PS_NONE, PS_B_PAWN, PS_B_KNIGHT, PS_B_BISHOP, PS_B_ROOK, PS_B_QUEEN, PS_KING, PS_NONE],
    [PS_NONE, PS_B_PAWN, PS_B_KNIGHT, PS_B_BISHOP, PS_B_ROOK, PS_B_QUEEN, PS_KING, PS_NONE,
     PS_NONE, PS_W_PAWN, PS_W_KNIGHT, PS_W_BISHOP, PS_W_ROOK, PS_W_QUEEN, PS_KING, PS_NONE],
];

const fn b(v: u32) -> u32 {
    v * PS_NB
}

#[rustfmt::skip]
const KING_BUCKETS: [u32; Square::NB] = [
    b(28), b(29), b(30), b(31), b(31), b(30), b(29), b(28),
    b(24), b(25), b(26), b(27), b(27), b(26), b(25), b(24),
    b(20), b(21), b(22), b(23), b(23), b(22), b(21), b(20),
    b(16), b(17), b(18), b(19), b(19), b(18), b(17), b(16),
    b(12), b(13), b(14), b(15), b(15), b(14), b(13), b(12),
    b( 8), b( 9), b(10), b(11), b(11), b(10), b( 9), b( 8),
    b( 4), b( 5), b( 6), b( 7), b( 7), b( 6), b( 5), b( 4),
    b( 0), b( 1), b( 2), b( 3), b( 3), b( 2), b( 1), b( 0),
];

/// Orientation: mirror files when the king is on files a-d (xor with H1 = 7).
const ORIENT_TBL: [u32; Square::NB] = {
    let mut t = [0; Square::NB];
    let mut s = 0;
    while s < Square::NB {
        t[s] = if s % 8 < 4 {
            Square::H1.0 as u32
        } else {
            Square::A1.0 as u32
        };
        s += 1;
    }
    t
};

/// Index of the feature "piece `pc` on `s`" for `perspective`, whose king is on `ksq`.
#[inline(always)]
pub fn make_index(perspective: Color, s: Square, pc: Piece, ksq: Square) -> u32 {
    let flip = 56 * u32::from(perspective.0);
    ((u32::from(s.0) ^ ORIENT_TBL[ksq.index()] ^ flip)
        + u32::from(PIECE_SQUARE_INDEX[perspective.index()][pc.index()]))
        + KING_BUCKETS[(u32::from(ksq.0) ^ flip) as usize]
}

/// Appends the indices of all active features (every piece on the board).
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
    for s in pos.pieces() {
        active.push(make_index(perspective, s, pos.piece_on(s), ksq) as u16);
    }
}

/// Appends the features a move removed and added.
pub fn append_changed_indices(
    perspective: Color,
    ksq: Square,
    diff: &DirtyPiece,
    removed: &mut IndexList,
    added: &mut IndexList,
) {
    removed.push(make_index(perspective, diff.from, diff.pc, ksq) as u16);
    if diff.to != Square::NONE {
        added.push(make_index(perspective, diff.to, diff.pc, ksq) as u16);
    }
    if diff.remove_sq != Square::NONE {
        removed.push(make_index(perspective, diff.remove_sq, diff.remove_pc, ksq) as u16);
    }
    if diff.add_sq != Square::NONE {
        added.push(make_index(perspective, diff.add_sq, diff.add_pc, ksq) as u16);
    }
}

/// Whether the change requires a full accumulator refresh for `perspective`: its own
/// king moved, changing every feature's king bucket.
pub fn requires_refresh(diff: &DirtyPiece, perspective: Color) -> bool {
    diff.pc == Piece::new(perspective, PieceType::KING)
}
