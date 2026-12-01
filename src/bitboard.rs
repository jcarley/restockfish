// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! 64-bit board sets. Port of Stockfish `bitboard.h` / `bitboard.cpp`.
//!
//! Bit `n` corresponds to `Square(n)` (A1 = bit 0, H8 = bit 63).

use std::fmt::Write as _;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::types::{Color, Direction, File, Rank, Square};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(transparent)]
pub struct Bitboard(pub u64);

impl Bitboard {
    pub const EMPTY: Bitboard = Bitboard(0);
    pub const ALL: Bitboard = Bitboard(!0);

    pub const FILE_A: Bitboard = Bitboard(0x0101010101010101);
    pub const FILE_B: Bitboard = Bitboard(Self::FILE_A.0 << 1);
    pub const FILE_C: Bitboard = Bitboard(Self::FILE_A.0 << 2);
    pub const FILE_D: Bitboard = Bitboard(Self::FILE_A.0 << 3);
    pub const FILE_E: Bitboard = Bitboard(Self::FILE_A.0 << 4);
    pub const FILE_F: Bitboard = Bitboard(Self::FILE_A.0 << 5);
    pub const FILE_G: Bitboard = Bitboard(Self::FILE_A.0 << 6);
    pub const FILE_H: Bitboard = Bitboard(Self::FILE_A.0 << 7);

    pub const RANK_1: Bitboard = Bitboard(0xFF);
    pub const RANK_2: Bitboard = Bitboard(Self::RANK_1.0 << 8);
    pub const RANK_3: Bitboard = Bitboard(Self::RANK_1.0 << (8 * 2));
    pub const RANK_4: Bitboard = Bitboard(Self::RANK_1.0 << (8 * 3));
    pub const RANK_5: Bitboard = Bitboard(Self::RANK_1.0 << (8 * 4));
    pub const RANK_6: Bitboard = Bitboard(Self::RANK_1.0 << (8 * 5));
    pub const RANK_7: Bitboard = Bitboard(Self::RANK_1.0 << (8 * 6));
    pub const RANK_8: Bitboard = Bitboard(Self::RANK_1.0 << (8 * 7));

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn any(self) -> bool {
        self.0 != 0
    }

    pub const fn contains(self, s: Square) -> bool {
        self.0 & s.bb().0 != 0
    }

    pub const fn more_than_one(self) -> bool {
        self.0 & self.0.wrapping_sub(1) != 0
    }

    /// Number of set bits (C++ `popcount`).
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    /// Least significant square of a non-empty bitboard.
    pub const fn lsb(self) -> Square {
        debug_assert!(self.0 != 0);
        Square(self.0.trailing_zeros() as u8)
    }

    /// Most significant square of a non-empty bitboard.
    pub const fn msb(self) -> Square {
        debug_assert!(self.0 != 0);
        Square(63 ^ self.0.leading_zeros() as u8)
    }

    /// Equivalent to `self.lsb().bb()`.
    pub const fn least_significant_square_bb(self) -> Bitboard {
        debug_assert!(self.0 != 0);
        Bitboard(self.0 & self.0.wrapping_neg())
    }

    /// Finds and clears the least significant square of a non-empty bitboard.
    pub const fn pop_lsb(&mut self) -> Square {
        let s = self.lsb();
        self.0 &= self.0 - 1;
        s
    }

    /// Moves every square one or two steps in direction `d`, dropping squares that
    /// would wrap around a board edge. Directions other than the eight compass steps
    /// and the double pawn pushes yield an empty bitboard.
    #[inline(always)]
    pub const fn shift(self, d: Direction) -> Bitboard {
        let b = self.0;
        let not_a = !Self::FILE_A.0;
        let not_h = !Self::FILE_H.0;
        Bitboard(match d.0 {
            8 => b << 8,
            -8 => b >> 8,
            16 => b << 16,
            -16 => b >> 16,
            1 => (b & not_h) << 1,
            -1 => (b & not_a) >> 1,
            9 => (b & not_h) << 9,
            7 => (b & not_a) << 7,
            -7 => (b & not_h) >> 7,
            -9 => (b & not_a) >> 9,
            _ => 0,
        })
    }

    /// Squares attacked by pawns of color `c` standing on the squares of `self`.
    pub const fn pawn_attacks(self, c: Color) -> Bitboard {
        if c.0 == Color::WHITE.0 {
            Bitboard(self.shift(Direction::NORTH_WEST).0 | self.shift(Direction::NORTH_EAST).0)
        } else {
            Bitboard(self.shift(Direction::SOUTH_WEST).0 | self.shift(Direction::SOUTH_EAST).0)
        }
    }

    /// Squares reached by a single push of pawns of color `c` (ignoring blockers).
    pub const fn pawn_single_push(self, c: Color) -> Bitboard {
        self.shift(c.pawn_push())
    }
}

impl Square {
    /// Bitboard with only this square set (C++ `square_bb`).
    pub const fn bb(self) -> Bitboard {
        debug_assert!(self.is_ok());
        Bitboard(1 << self.0)
    }

    pub const fn file_bb(self) -> Bitboard {
        self.file().bb()
    }

    pub const fn rank_bb(self) -> Bitboard {
        self.rank().bb()
    }

    /// Squares that can host a pawn forming a "pawn pair" with a pawn on this square:
    /// own and adjacent files, ranks 2-7, excluding this square. Color-independent.
    pub const fn pawn_pair_bb(self) -> Bitboard {
        PAWN_PAIR_BB[self.index()]
    }
}

impl File {
    pub const fn bb(self) -> Bitboard {
        Bitboard(Bitboard::FILE_A.0 << self.0)
    }

    /// Distance to the nearest edge file (0 for A/H, 3 for D/E).
    pub const fn edge_distance(self) -> u8 {
        let mirrored = File::H.0 - self.0;
        if self.0 < mirrored { self.0 } else { mirrored }
    }
}

impl Rank {
    pub const fn bb(self) -> Bitboard {
        Bitboard(Bitboard::RANK_1.0 << (8 * self.0))
    }
}

const PAWN_PAIR_BB: [Bitboard; Square::NB] = {
    let mut result = [Bitboard::EMPTY; Square::NB];
    let mut s = 0;
    while s < Square::NB {
        let sq = Square(s as u8);
        let file = sq.file_bb();
        let files = file.0 | file.shift(Direction::EAST).0 | file.shift(Direction::WEST).0;
        result[s] = Bitboard(files & !(Bitboard::RANK_1.0 | Bitboard::RANK_8.0) & !sq.bb().0);
        s += 1;
    }
    result
};

/// ASCII diagram of a bitboard, for debugging.
pub fn pretty(b: Bitboard) -> String {
    const SEP: &str = "+---+---+---+---+---+---+---+---+\n";
    let mut s = String::from(SEP);
    for r in Rank::iter().rev() {
        for f in File::iter() {
            s += if b.contains(Square::new(f, r)) {
                "| X "
            } else {
                "|   "
            };
        }
        let _ = write!(s, "| {}\n{SEP}", r.0 + 1);
    }
    s += "  a   b   c   d   e   f   g   h\n";
    s
}

// ---- operators ------------------------------------------------------------

crate::types::bit_ops!(Bitboard:
    BitAnd bitand BitAndAssign bitand_assign &;
    BitOr bitor BitOrAssign bitor_assign |;
    BitXor bitxor BitXorAssign bitxor_assign ^;
);

/// The same operators between a bitboard and a square (as a one-square bitboard),
/// in either order.
macro_rules! square_bit_ops {
    ($($Trait:ident $method:ident $AssignTrait:ident $assign:ident $op:tt;)*) => {$(
        impl $Trait<Square> for Bitboard {
            type Output = Bitboard;
            fn $method(self, rhs: Square) -> Bitboard { Bitboard(self.0 $op rhs.bb().0) }
        }
        impl $Trait<Bitboard> for Square {
            type Output = Bitboard;
            fn $method(self, rhs: Bitboard) -> Bitboard { Bitboard(self.bb().0 $op rhs.0) }
        }
        impl $AssignTrait<Square> for Bitboard {
            fn $assign(&mut self, rhs: Square) { self.0 = self.0 $op rhs.bb().0; }
        }
    )*};
}

square_bit_ops! {
    BitAnd bitand BitAndAssign bitand_assign &;
    BitOr bitor BitOrAssign bitor_assign |;
    BitXor bitxor BitXorAssign bitxor_assign ^;
}

impl BitOr for Square {
    type Output = Bitboard;
    fn bitor(self, rhs: Square) -> Bitboard {
        self.bb() | rhs
    }
}

impl Not for Bitboard {
    type Output = Bitboard;
    fn not(self) -> Bitboard {
        Bitboard(!self.0)
    }
}

// ---- iteration ------------------------------------------------------------

/// Iterates the squares of a bitboard from A1 towards H8.
pub struct BitboardIter(Bitboard);

impl Iterator for BitboardIter {
    type Item = Square;

    fn next(&mut self) -> Option<Square> {
        if self.0.is_empty() {
            None
        } else {
            Some(self.0.pop_lsb())
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.0.count() as usize;
        (n, Some(n))
    }
}

impl ExactSizeIterator for BitboardIter {}

impl std::iter::FusedIterator for BitboardIter {}

impl IntoIterator for Bitboard {
    type Item = Square;
    type IntoIter = BitboardIter;

    fn into_iter(self) -> BitboardIter {
        BitboardIter(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_and_rank_masks() {
        assert_eq!(File::H.bb(), Bitboard::FILE_H);
        assert_eq!(Rank::R8.bb(), Bitboard::RANK_8);
        assert_eq!(Square::E4.file_bb() & Square::E4.rank_bb(), Square::E4.bb());
        assert_eq!(File::A.edge_distance(), 0);
        assert_eq!(File::E.edge_distance(), 3);
    }

    #[test]
    fn bit_scans() {
        let mut b = Square::C3 | Square::F7;
        assert_eq!(b.count(), 2);
        assert!(b.more_than_one());
        assert_eq!(b.lsb(), Square::C3);
        assert_eq!(b.msb(), Square::F7);
        assert_eq!(b.least_significant_square_bb(), Square::C3.bb());
        assert_eq!(b.pop_lsb(), Square::C3);
        assert_eq!(b, Square::F7.bb());
        assert!(!b.more_than_one());
        assert!(!Bitboard::EMPTY.more_than_one()); // must not overflow
        assert_eq!(Bitboard::ALL.msb(), Square::H8);
    }

    #[test]
    fn shifts_do_not_wrap() {
        assert_eq!(Bitboard::FILE_H.shift(Direction::EAST), Bitboard::EMPTY);
        assert_eq!(Bitboard::FILE_A.shift(Direction::WEST), Bitboard::EMPTY);
        assert_eq!(Bitboard::RANK_8.shift(Direction::NORTH), Bitboard::EMPTY);
        assert_eq!(Square::E2.bb().shift(Direction(16)), Square::E4.bb());
        assert_eq!(
            Square::D4.bb().shift(Direction::SOUTH_WEST),
            Square::C3.bb()
        );
        assert_eq!(Square::D4.bb().shift(Direction(3)), Bitboard::EMPTY);
    }

    #[test]
    fn pawns() {
        assert_eq!(Square::A2.bb().pawn_attacks(Color::WHITE), Square::B3.bb());
        assert_eq!(
            Square::E7.bb().pawn_attacks(Color::BLACK),
            Square::D6 | Square::F6
        );
        assert_eq!(
            Square::E2.bb().pawn_single_push(Color::WHITE),
            Square::E3.bb()
        );
        assert_eq!(Square::A2.pawn_pair_bb().count(), 11);
        assert_eq!(Square::E4.pawn_pair_bb().count(), 17);
        assert!(!Square::E4.pawn_pair_bb().contains(Square::E4));
    }

    #[test]
    fn iteration() {
        let squares: Vec<Square> = (Square::H1 | Square::A1 | Square::H8).into_iter().collect();
        assert_eq!(squares, vec![Square::A1, Square::H1, Square::H8]);
    }

    #[test]
    fn pretty_layout() {
        let p = pretty(Square::A8.bb());
        let lines: Vec<&str> = p.lines().collect();
        assert_eq!(lines.len(), 18);
        assert_eq!(lines[1], "| X |   |   |   |   |   |   |   | 8");
        assert_eq!(lines[17], "  a   b   c   d   e   f   g   h");
    }
}
