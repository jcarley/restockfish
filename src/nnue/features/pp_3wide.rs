// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Feature set PP_3Wide: pairs of pawns (of either color) on the same or adjacent files.
//! Port of Stockfish `nnue/features/pp_3wide.h/.cpp`.

use super::full_threats::{self, IndexList};
use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{Color, DirtyPawnPairs, PieceType, Square};

/// Hash value embedded in the network file.
pub const HASH_VALUE: u32 = 0x86f2_b1dd;

/// Pawns can stand on 48 squares (ranks 2-7) per color.
pub const PAWN_IDS: u32 = Color::NB as u32 * 48;

/// Number of feature dimensions: unordered pairs of pawn ids.
pub const DIMENSIONS: u32 = PAWN_IDS * (PAWN_IDS - 1) / 2;

/// Pawn-pair indices follow the threat indices in the shared i8 weight block.
pub const INDEX_BASE: u32 = full_threats::DIMENSIONS;

#[inline(always)]
fn make_pawn_id(color: Color, square: u32) -> u32 {
    debug_assert!((Square::A2.0 as u32..=Square::H7.0 as u32).contains(&square));
    48 * u32::from(color.0) + square - Square::A2.0 as u32
}

/// Index of the feature "pawn of `color` on `from` paired with a pawn of
/// `paired_color` on `to`" for `perspective`, whose king is on `ksq`.
#[inline(always)]
pub fn make_index(
    perspective: Color,
    color: Color,
    from: Square,
    to: Square,
    paired_color: Color,
    ksq: Square,
) -> u32 {
    let orientation = full_threats::orientation(perspective, ksq);
    let from_oriented = u32::from(from.0) ^ orientation;
    let to_oriented = u32::from(to.0) ^ orientation;
    let id_a = make_pawn_id(Color(color.0 ^ perspective.0), from_oriented);
    let id_b = make_pawn_id(Color(paired_color.0 ^ perspective.0), to_oriented);
    let (hi, lo) = (id_a.max(id_b), id_a.min(id_b));
    hi * (hi - 1) / 2 + lo + INDEX_BASE
}

/// Appends the indices of all active pawn pairs, each pair once.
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
    let white = pos.by_color_type(Color::WHITE, PieceType::PAWN);
    let black = pos.by_color_type(Color::BLACK, PieceType::PAWN);

    let mut bb = white;
    while bb.any() {
        let from = bb.pop_lsb();
        let band = from.pawn_pair_bb();
        for to in band & bb {
            active.push(make_index(perspective, Color::WHITE, from, to, Color::WHITE, ksq) as u16);
        }
        for to in band & black {
            active.push(make_index(perspective, Color::WHITE, from, to, Color::BLACK, ksq) as u16);
        }
    }

    let mut bb = black;
    while bb.any() {
        let from = bb.pop_lsb();
        for to in from.pawn_pair_bb() & bb {
            active.push(make_index(perspective, Color::BLACK, from, to, Color::BLACK, ksq) as u16);
        }
    }
}

/// Calls `push(color, from, to, paired_color)` for every pair involving at least one
/// updated pawn, counting pairs of two updated pawns once.
#[inline(always)]
fn for_each_changed_pair(
    updated_w: Bitboard,
    updated_b: Bitboard,
    pawns_w: Bitboard,
    pawns_b: Bitboard,
    mut push: impl FnMut(Color, Square, Square, Color),
) {
    let unchanged = (pawns_w | pawns_b) & !(updated_w | updated_b);
    let mut updated = updated_w | updated_b;
    while updated.any() {
        let from = updated.pop_lsb();
        let mask = from.pawn_pair_bb() & (unchanged | updated);
        let color = if pawns_b.contains(from) {
            Color::BLACK
        } else {
            Color::WHITE
        };
        for to in pawns_b & mask {
            push(color, from, to, Color::BLACK);
        }
        for to in pawns_w & mask {
            push(color, from, to, Color::WHITE);
        }
    }
}

/// Appends the pawn-pair features a move removed and added.
pub fn append_changed_indices(
    perspective: Color,
    ksq: Square,
    diff: &DirtyPawnPairs,
    removed: &mut IndexList,
    added: &mut IndexList,
) {
    let (w, b) = (Color::WHITE.index(), Color::BLACK.index());
    let (wb, bb, wa, ba) = (diff.before[w], diff.before[b], diff.after[w], diff.after[b]);
    if wb == wa && bb == ba {
        return;
    }
    for_each_changed_pair(wa & !wb, ba & !bb, wa, ba, |c, from, to, pc| {
        added.push(make_index(perspective, c, from, to, pc, ksq) as u16);
    });
    for_each_changed_pair(wb & !wa, bb & !ba, wb, bb, |c, from, to, pc| {
        removed.push(make_index(perspective, c, from, to, pc, ksq) as u16);
    });
}

/// [`append_changed_indices`] for both perspectives at once.
pub fn append_changed_indices_both(
    white_ksq: Square,
    black_ksq: Square,
    diff: &DirtyPawnPairs,
    white_removed: &mut IndexList,
    white_added: &mut IndexList,
    black_removed: &mut IndexList,
    black_added: &mut IndexList,
) {
    append_changed_indices(Color::WHITE, white_ksq, diff, white_removed, white_added);
    append_changed_indices(Color::BLACK, black_ksq, diff, black_removed, black_added);
}
