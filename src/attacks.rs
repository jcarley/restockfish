// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Attack tables. Port of Stockfish `attacks.h` / `attacks.cpp`.
//!
//! - Empty-board ("pseudo") attacks are `const` tables computed at compile time.
//! - Sliding attacks use magic bitboards (the portable C++ path; the ARM hyperbola
//!   and AVX2 variants are not ported). The magic tables and the line/between/ray
//!   tables are built lazily on first use; call [`init`] to build them up front.

use std::sync::LazyLock;

use crate::bitboard::Bitboard;
use crate::misc::Prng;
use crate::types::{Color, Piece, PieceType, Square};

// ---------------------------------------------------------------------------
// Compile-time helpers (raw u64 arithmetic: trait operators aren't const)
// ---------------------------------------------------------------------------

const ROOK_DIRECTIONS: [i32; 4] = [8, -8, 1, -1];
const BISHOP_DIRECTIONS: [i32; 4] = [9, -7, -9, 7];

/// Bitboard of the square `step` away from `s`, or empty if that lands off the
/// board or wraps around a board edge.
const fn safe_destination(s: i32, step: i32) -> u64 {
    let to = s + step;
    if to >= 0 && to < 64 && ((s & 7) - (to & 7)).abs() <= 2 {
        1 << to
    } else {
        0
    }
}

/// Slow reference implementation of rook/bishop attacks given blockers.
const fn sliding_attack(pt: PieceType, sq: Square, occupied: u64) -> u64 {
    let dirs = if pt.0 == PieceType::ROOK.0 {
        ROOK_DIRECTIONS
    } else {
        BISHOP_DIRECTIONS
    };
    let mut attacks = 0;
    let mut i = 0;
    while i < 4 {
        let d = dirs[i];
        let mut s = sq.0 as i32;
        loop {
            let dest = safe_destination(s, d);
            if dest == 0 {
                break;
            }
            attacks |= dest;
            if occupied & dest != 0 {
                break;
            }
            s += d;
        }
        i += 1;
    }
    attacks
}

const fn step_attack(sq: Square, steps: [i32; 8]) -> u64 {
    let mut b = 0;
    let mut i = 0;
    while i < 8 {
        b |= safe_destination(sq.0 as i32, steps[i]);
        i += 1;
    }
    b
}

const KNIGHT_STEPS: [i32; 8] = [-17, -15, -10, -6, 6, 10, 15, 17];
const KING_STEPS: [i32; 8] = [-9, -8, -7, -1, 1, 7, 8, 9];

// Tables are built in `const` initializers and stored in `static`s: indexing a `const`
// array with a runtime index can copy the whole array at each use site.

/// Compile-time copy of the empty-board attack table, for other modules' `const`
/// table builders (runtime code should use [`PSEUDO_ATTACKS`] / the lookup functions).
pub(crate) const PSEUDO_ATTACKS_TABLE: [[Bitboard; Square::NB]; PieceType::NB] = {
    let mut t = [[Bitboard::EMPTY; Square::NB]; PieceType::NB];
    let mut s = 0;
    while s < Square::NB {
        let sq = Square(s as u8);
        let bishop = sliding_attack(PieceType::BISHOP, sq, 0);
        let rook = sliding_attack(PieceType::ROOK, sq, 0);
        t[PieceType::KNIGHT.index()][s] = Bitboard(step_attack(sq, KNIGHT_STEPS));
        t[PieceType::KING.index()][s] = Bitboard(step_attack(sq, KING_STEPS));
        t[PieceType::BISHOP.index()][s] = Bitboard(bishop);
        t[PieceType::ROOK.index()][s] = Bitboard(rook);
        t[PieceType::QUEEN.index()][s] = Bitboard(bishop | rook);
        s += 1;
    }
    t
};

/// Empty-board attacks for non-pawn pieces, indexed `[piece type][square]`.
static PSEUDO_ATTACKS: [[Bitboard; Square::NB]; PieceType::NB] = PSEUDO_ATTACKS_TABLE;

pub(crate) const PAWN_ATTACKS_TABLE: [[Bitboard; Square::NB]; Color::NB] = {
    let mut t = [[Bitboard::EMPTY; Square::NB]; Color::NB];
    let mut s = 0;
    while s < Square::NB {
        let b = Square(s as u8).bb();
        t[Color::WHITE.index()][s] = b.pawn_attacks(Color::WHITE);
        t[Color::BLACK.index()][s] = b.pawn_attacks(Color::BLACK);
        s += 1;
    }
    t
};

/// Pawn attacks indexed `[color][square]`. (C++ stores these in rows 0/1 of
/// `PseudoAttacks`; they get their own table here.)
static PAWN_ATTACKS: [[Bitboard; Square::NB]; Color::NB] = PAWN_ATTACKS_TABLE;

/// Single pushes plus attacks, indexed `[color][square]`.
static PAWN_PUSH_OR_ATTACKS: [[Bitboard; Square::NB]; Color::NB] = {
    let mut t = [[Bitboard::EMPTY; Square::NB]; Color::NB];
    let mut c = 0;
    while c < Color::NB {
        let color = Color(c as u8);
        let mut s = 0;
        while s < Square::NB {
            let push = Square(s as u8).bb().pawn_single_push(color);
            t[c][s] = Bitboard(push.0 | PAWN_ATTACKS_TABLE[c][s].0);
            s += 1;
        }
        c += 1;
    }
    t
};

/// Square index for table lookups. The `& 63` lets the compiler drop bounds checks
/// on 64-entry arrays; off-board squares are caught by the debug assertion.
#[inline(always)]
pub(crate) fn sq_index(s: Square) -> usize {
    debug_assert!(s.is_ok());
    s.index() & 63
}

// ---------------------------------------------------------------------------
// Magic bitboards (built at runtime)
// ---------------------------------------------------------------------------

/// Magic-bitboard data for one slider on one square.
#[derive(Clone, Copy, Default)]
struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    /// Start of this square's slice within the slider's attack table.
    offset: usize,
}

impl Magic {
    #[inline(always)]
    fn index(&self, occupied: u64) -> usize {
        self.offset + ((occupied & self.mask).wrapping_mul(self.magic) >> self.shift) as usize
    }
}

/// Magics and attack table for one slider type (bishop or rook).
struct Slider {
    magics: [Magic; Square::NB],
    attacks: Box<[Bitboard]>,
}

impl Slider {
    #[inline(always)]
    fn attacks(&self, s: Square, occupied: Bitboard) -> Bitboard {
        self.attacks[self.magics[sq_index(s)].index(occupied.0)]
    }
}

type SquareTable = Box<[[Bitboard; Square::NB]; Square::NB]>;

struct Tables {
    bishop: Slider,
    rook: Slider,
    line: SquareTable,
    between: SquareTable,
    ray_pass: SquareTable,
}

static TABLES: LazyLock<Tables> = LazyLock::new(build_tables);

/// Finds magics for every square for `pt` (bishop or rook) and fills its attack table.
/// Mirrors C++ `init_magics`, including seeds, so the same magics are found.
fn init_magics(pt: PieceType) -> Slider {
    // Seeds for the 64-bit build, indexed by rank.
    const SEEDS: [u64; 8] = [728, 10316, 55013, 32803, 12281, 15100, 16645, 255];

    let mut magics = [Magic::default(); Square::NB];
    let mut table = Vec::new();
    let mut occupancy = [0u64; 4096];
    let mut reference = [0u64; 4096];
    // Avoids clearing the attack slice between failed magic attempts.
    let mut epoch = [0u32; 4096];
    let mut cnt = 0u32;

    for sq in Square::iter() {
        let edges = ((Bitboard::RANK_1 | Bitboard::RANK_8) & !sq.rank_bb())
            | ((Bitboard::FILE_A | Bitboard::FILE_H) & !sq.file_bb());
        let mask = sliding_attack(pt, sq, 0) & !edges.0;
        let shift = 64 - mask.count_ones();

        // Carry-Rippler enumeration of every subset of `mask`.
        let mut size = 0;
        let mut b = 0u64;
        loop {
            occupancy[size] = b;
            reference[size] = sliding_attack(pt, sq, b);
            size += 1;
            b = b.wrapping_sub(mask) & mask;
            if b == 0 {
                break;
            }
        }

        let offset = table.len();
        table.resize(offset + size, Bitboard::EMPTY);
        let attacks = &mut table[offset..];

        let mut rng = Prng::new(SEEDS[sq.rank().index()]);
        let mut magic;
        'search: loop {
            loop {
                magic = rng.sparse_rand();
                if (magic.wrapping_mul(mask) >> 56).count_ones() >= 6 {
                    break;
                }
            }

            cnt += 1;
            for i in 0..size {
                let idx = ((occupancy[i] & mask).wrapping_mul(magic) >> shift) as usize;
                if epoch[idx] < cnt {
                    epoch[idx] = cnt;
                    attacks[idx] = Bitboard(reference[i]);
                } else if attacks[idx].0 != reference[i] {
                    continue 'search;
                }
            }
            break;
        }

        magics[sq.index()] = Magic {
            mask,
            magic,
            shift,
            offset,
        };
    }

    Slider {
        magics,
        attacks: table.into_boxed_slice(),
    }
}

fn empty_square_table() -> SquareTable {
    vec![[Bitboard::EMPTY; Square::NB]; Square::NB]
        .into_boxed_slice()
        .try_into()
        .expect("64 rows")
}

fn build_tables() -> Tables {
    let bishop = init_magics(PieceType::BISHOP);
    let rook = init_magics(PieceType::ROOK);

    let (mut line, mut between, mut ray_pass) = (
        empty_square_table(),
        empty_square_table(),
        empty_square_table(),
    );

    // Uses the local sliders directly: calling the public lookups here would
    // re-enter this LazyLock initializer.
    for s1 in Square::iter() {
        for (pt, slider) in [(PieceType::BISHOP, &bishop), (PieceType::ROOK, &rook)] {
            let empty1 = PSEUDO_ATTACKS[pt.index()][s1.index()];
            for s2 in Square::iter() {
                let (i1, i2) = (s1.index(), s2.index());
                if empty1.contains(s2) {
                    let empty2 = PSEUDO_ATTACKS[pt.index()][i2];
                    line[i1][i2] = (empty1 & empty2) | s1 | s2;
                    between[i1][i2] = slider.attacks(s1, s2.bb()) & slider.attacks(s2, s1.bb());
                    ray_pass[i1][i2] = empty1 & (slider.attacks(s2, s1.bb()) | s2);
                }
                // Outside the `if`: every pair, aligned or not, includes s2.
                between[i1][i2] |= s2;
            }
        }
    }

    Tables {
        bishop,
        rook,
        line,
        between,
        ray_pass,
    }
}

#[inline(always)]
fn tables() -> &'static Tables {
    &TABLES
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Builds the runtime tables now instead of on first use.
pub fn init() {
    LazyLock::force(&TABLES);
}

/// Empty-board attacks of a non-pawn piece type (C++ `attacks_bb<Pt>(s)`).
#[inline]
pub fn pseudo_attacks(pt: PieceType, s: Square) -> Bitboard {
    debug_assert!(pt != PieceType::PAWN);
    PSEUDO_ATTACKS[pt.index()][sq_index(s)]
}

#[inline]
pub fn knight_attacks(s: Square) -> Bitboard {
    PSEUDO_ATTACKS[PieceType::KNIGHT.index()][sq_index(s)]
}

#[inline]
pub fn king_attacks(s: Square) -> Bitboard {
    PSEUDO_ATTACKS[PieceType::KING.index()][sq_index(s)]
}

/// Squares attacked by a pawn of color `c` on `s` (C++ `attacks_bb<PAWN>(s, c)`).
#[inline]
pub fn pawn_attacks(c: Color, s: Square) -> Bitboard {
    PAWN_ATTACKS[c.index()][sq_index(s)]
}

/// Single-push square plus attacked squares of a pawn of color `c` on `s`.
#[inline]
pub fn pawn_push_or_attacks(c: Color, s: Square) -> Bitboard {
    PAWN_PUSH_OR_ATTACKS[c.index()][sq_index(s)]
}

#[inline]
pub fn bishop_attacks(s: Square, occupied: Bitboard) -> Bitboard {
    tables().bishop.attacks(s, occupied)
}

#[inline]
pub fn rook_attacks(s: Square, occupied: Bitboard) -> Bitboard {
    tables().rook.attacks(s, occupied)
}

#[inline]
pub fn queen_attacks(s: Square, occupied: Bitboard) -> Bitboard {
    let (bishop, rook) = bishop_rook_attacks(s, occupied);
    bishop | rook
}

/// `(bishop, rook)` attacks from `s` (C++ `both_attacks_bb`).
#[inline]
pub fn bishop_rook_attacks(s: Square, occupied: Bitboard) -> (Bitboard, Bitboard) {
    let t = tables();
    (t.bishop.attacks(s, occupied), t.rook.attacks(s, occupied))
}

/// Attacks of a non-pawn piece type given blockers (C++ `attacks_bb(pt, s, occ)`).
/// Sliders stop at (and include) the first occupied square in each direction.
#[inline]
pub fn attacks(pt: PieceType, s: Square, occupied: Bitboard) -> Bitboard {
    debug_assert!(pt != PieceType::PAWN);
    match pt {
        PieceType::BISHOP => bishop_attacks(s, occupied),
        PieceType::ROOK => rook_attacks(s, occupied),
        PieceType::QUEEN => queen_attacks(s, occupied),
        _ => pseudo_attacks(pt, s),
    }
}

/// Attacks of a piece (pawns included) given blockers (C++ `attacks_bb(pc, s, occ)`).
#[inline]
pub fn piece_attacks(pc: Piece, s: Square, occupied: Bitboard) -> Bitboard {
    if pc.type_of() == PieceType::PAWN {
        pawn_attacks(pc.color(), s)
    } else {
        attacks(pc.type_of(), s, occupied)
    }
}

/// Full board line through `s1` and `s2` (both included), or empty if they are
/// not on a common rank, file or diagonal.
#[inline]
pub fn line_bb(s1: Square, s2: Square) -> Bitboard {
    tables().line[sq_index(s1)][sq_index(s2)]
}

/// Squares strictly between `s1` and `s2`, plus `s2`. If the squares are not
/// aligned, just `s2`. Handy for check evasions: block or capture the checker.
#[inline]
pub fn between_bb(s1: Square, s2: Square) -> Bitboard {
    tables().between[sq_index(s1)][sq_index(s2)]
}

/// Empty-board ray starting next to `s1`, passing through `s2` and continuing to
/// the board edge (`s1` excluded), or empty if not aligned.
#[inline]
pub fn ray_pass_bb(s1: Square, s2: Square) -> Bitboard {
    tables().ray_pass[sq_index(s1)][sq_index(s2)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magic_lookup_matches_reference_exhaustively() {
        let t = tables();
        for (pt, slider) in [(PieceType::BISHOP, &t.bishop), (PieceType::ROOK, &t.rook)] {
            for sq in Square::iter() {
                let mask = slider.magics[sq.index()].mask;
                let mut b = 0u64;
                loop {
                    // Blockers outside the mask must not affect the result.
                    let noisy = Bitboard(b | !mask & 0x8100_0000_0000_0081);
                    assert_eq!(
                        attacks(pt, sq, noisy).0,
                        sliding_attack(pt, sq, b),
                        "{pt:?} on {sq:?} with blockers {b:#x}"
                    );
                    b = b.wrapping_sub(mask) & mask;
                    if b == 0 {
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn table_sizes_match_cpp() {
        let t = tables();
        assert_eq!(t.bishop.attacks.len(), 0x1480);
        assert_eq!(t.rook.attacks.len(), 0x19000);
    }

    #[test]
    fn pseudo_attack_counts() {
        assert_eq!(knight_attacks(Square::E4).count(), 8);
        assert_eq!(
            king_attacks(Square::A1),
            Square::A2 | Square::B1 | Square::B2
        );
        assert_eq!(
            pseudo_attacks(PieceType::KNIGHT, Square::A1),
            Square::B3 | Square::C2
        );
        assert_eq!(pseudo_attacks(PieceType::KNIGHT, Square::E4).count(), 8);
        assert_eq!(pseudo_attacks(PieceType::KING, Square::H8).count(), 3);
        assert_eq!(pseudo_attacks(PieceType::BISHOP, Square::D4).count(), 13);
        assert_eq!(pseudo_attacks(PieceType::QUEEN, Square::D4).count(), 27);
        for sq in Square::iter() {
            assert_eq!(pseudo_attacks(PieceType::ROOK, sq).count(), 14);
        }
    }

    #[test]
    fn pawn_tables() {
        assert_eq!(
            pawn_attacks(Color::WHITE, Square::E4),
            Square::D5 | Square::F5
        );
        assert_eq!(pawn_attacks(Color::BLACK, Square::A5), Square::B4.bb());
        assert_eq!(
            pawn_push_or_attacks(Color::WHITE, Square::E4),
            Square::D5 | Square::E5 | Square::F5
        );
        assert_eq!(
            piece_attacks(Piece::B_PAWN, Square::H7, Bitboard::ALL),
            Square::G6.bb()
        );
    }

    #[test]
    fn blocked_sliders() {
        let occ = Square::D6 | Square::F4;
        let r = rook_attacks(Square::D4, occ);
        assert!(r.contains(Square::D6) && !r.contains(Square::D7));
        assert!(r.contains(Square::F4) && !r.contains(Square::G4));
        assert_eq!(r.count(), 2 + 3 + 3 + 2);
        assert_eq!(
            piece_attacks(Piece::W_QUEEN, Square::D4, occ),
            queen_attacks(Square::D4, occ)
        );
    }

    #[test]
    fn line_between_ray() {
        // Diagonal
        assert_eq!(line_bb(Square::A1, Square::H8).count(), 8);
        assert_eq!(
            line_bb(Square::C3, Square::F6),
            line_bb(Square::A1, Square::H8)
        );
        assert_eq!(
            between_bb(Square::A1, Square::D4),
            Square::B2 | Square::C3 | Square::D4
        );
        assert_eq!(
            ray_pass_bb(Square::A1, Square::C3),
            Square::B2
                | Square::C3
                | Square::D4
                | Square::E5
                | Square::F6
                | Square::G7
                | Square::H8
        );
        // Adjacent squares: between is just the destination.
        assert_eq!(between_bb(Square::E1, Square::E2), Square::E2.bb());

        // Not aligned.
        assert_eq!(line_bb(Square::A1, Square::B3), Bitboard::EMPTY);
        assert_eq!(between_bb(Square::A1, Square::B3), Square::B3.bb());
        assert_eq!(ray_pass_bb(Square::A1, Square::B3), Bitboard::EMPTY);

        for s1 in Square::iter() {
            for s2 in Square::iter() {
                assert_eq!(line_bb(s1, s2), line_bb(s2, s1));
                if line_bb(s1, s2).any() {
                    let b = between_bb(s1, s2);
                    assert_eq!(b & !line_bb(s1, s2), Bitboard::EMPTY);
                    assert!(b.contains(s2) && (s1 == s2 || !b.contains(s1)));
                }
            }
        }
    }
}
