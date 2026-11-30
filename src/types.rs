// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Core chess types. Port of Stockfish `types.h` (minus the NNUE `Dirty*` structs).
//!
//! The C++ enums with arithmetic are modeled as `#[repr(transparent)]` newtypes with
//! associated constants, e.g. `Square::E4`, `PieceType::KNIGHT`.

use std::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, Mul, Neg, Not, Sub, SubAssign,
};

pub type Key = u64;

pub const MAX_MOVES: usize = 256;
pub const MAX_PLY: i32 = 246;

/// Based on a congruential pseudo-random number generator.
pub const fn make_key(seed: u64) -> Key {
    seed.wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407)
}

// ---------------------------------------------------------------------------
// Color
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[repr(transparent)]
pub struct Color(pub u8);

impl Color {
    pub const WHITE: Color = Color(0);
    pub const BLACK: Color = Color(1);
    pub const NB: usize = 2;

    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Toggle color (C++ `operator~`).
    pub const fn flip(self) -> Color {
        Color(self.0 ^ 1)
    }

    /// Direction a pawn of this color pushes.
    pub const fn pawn_push(self) -> Direction {
        if self.0 == Color::WHITE.0 {
            Direction::NORTH
        } else {
            Direction::SOUTH
        }
    }
}

impl Not for Color {
    type Output = Color;
    fn not(self) -> Color {
        self.flip()
    }
}

// ---------------------------------------------------------------------------
// CastlingRights
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(transparent)]
pub struct CastlingRights(pub u8);

impl CastlingRights {
    pub const NONE: CastlingRights = CastlingRights(0);
    pub const WHITE_OO: CastlingRights = CastlingRights(1);
    pub const WHITE_OOO: CastlingRights = CastlingRights(1 << 1);
    pub const BLACK_OO: CastlingRights = CastlingRights(1 << 2);
    pub const BLACK_OOO: CastlingRights = CastlingRights(1 << 3);

    pub const KING_SIDE: CastlingRights = CastlingRights(Self::WHITE_OO.0 | Self::BLACK_OO.0);
    pub const QUEEN_SIDE: CastlingRights = CastlingRights(Self::WHITE_OOO.0 | Self::BLACK_OOO.0);
    pub const WHITE_CASTLING: CastlingRights = CastlingRights(Self::WHITE_OO.0 | Self::WHITE_OOO.0);
    pub const BLACK_CASTLING: CastlingRights = CastlingRights(Self::BLACK_OO.0 | Self::BLACK_OOO.0);
    pub const ANY: CastlingRights = CastlingRights(Self::WHITE_CASTLING.0 | Self::BLACK_CASTLING.0);

    pub const NB: usize = 16;

    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The subset of these rights belonging to color `c` (C++ `Color & CastlingRights`).
    pub const fn for_color(self, c: Color) -> CastlingRights {
        let side = if c.0 == Color::WHITE.0 {
            Self::WHITE_CASTLING
        } else {
            Self::BLACK_CASTLING
        };
        CastlingRights(side.0 & self.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitAnd for CastlingRights {
    type Output = CastlingRights;
    fn bitand(self, rhs: CastlingRights) -> CastlingRights {
        CastlingRights(self.0 & rhs.0)
    }
}

impl BitOr for CastlingRights {
    type Output = CastlingRights;
    fn bitor(self, rhs: CastlingRights) -> CastlingRights {
        CastlingRights(self.0 | rhs.0)
    }
}

impl BitAndAssign for CastlingRights {
    fn bitand_assign(&mut self, rhs: CastlingRights) {
        self.0 &= rhs.0;
    }
}

impl BitOrAssign for CastlingRights {
    fn bitor_assign(&mut self, rhs: CastlingRights) {
        self.0 |= rhs.0;
    }
}

impl Not for CastlingRights {
    type Output = CastlingRights;
    fn not(self) -> CastlingRights {
        CastlingRights(!self.0 & Self::ANY.0)
    }
}

// ---------------------------------------------------------------------------
// Bound
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(transparent)]
pub struct Bound(pub u8);

impl Bound {
    pub const NONE: Bound = Bound(0);
    pub const UPPER: Bound = Bound(1);
    pub const LOWER: Bound = Bound(2);
    pub const EXACT: Bound = Bound(Self::UPPER.0 | Self::LOWER.0);
}

// ---------------------------------------------------------------------------
// Value
// ---------------------------------------------------------------------------

/// A search value. Always expected to be in the range `(-VALUE_NONE, VALUE_NONE]`.
pub type Value = i32;

pub const VALUE_ZERO: Value = 0;
pub const VALUE_DRAW: Value = 0;
pub const VALUE_NONE: Value = 32002;
pub const VALUE_INFINITE: Value = 32001;

pub const VALUE_MATE: Value = 32000;
pub const VALUE_MATE_IN_MAX_PLY: Value = VALUE_MATE - MAX_PLY;
pub const VALUE_MATED_IN_MAX_PLY: Value = -VALUE_MATE_IN_MAX_PLY;

pub const VALUE_TB: Value = VALUE_MATE_IN_MAX_PLY - 1;
pub const VALUE_TB_WIN_IN_MAX_PLY: Value = VALUE_TB - MAX_PLY;
pub const VALUE_TB_LOSS_IN_MAX_PLY: Value = -VALUE_TB_WIN_IN_MAX_PLY;

pub const fn is_valid(value: Value) -> bool {
    value != VALUE_NONE
}

pub const fn is_win(value: Value) -> bool {
    debug_assert!(is_valid(value));
    value >= VALUE_TB_WIN_IN_MAX_PLY
}

pub const fn is_loss(value: Value) -> bool {
    debug_assert!(is_valid(value));
    value <= VALUE_TB_LOSS_IN_MAX_PLY
}

pub const fn is_decisive(value: Value) -> bool {
    is_win(value) || is_loss(value)
}

pub const fn is_mate(value: Value) -> bool {
    debug_assert!(is_valid(value));
    value >= VALUE_MATE_IN_MAX_PLY
}

pub const fn is_mated(value: Value) -> bool {
    debug_assert!(is_valid(value));
    value <= VALUE_MATED_IN_MAX_PLY
}

pub const fn is_mate_or_mated(value: Value) -> bool {
    is_mate(value) || is_mated(value)
}

pub const fn mate_in(ply: i32) -> Value {
    VALUE_MATE - ply
}

pub const fn mated_in(ply: i32) -> Value {
    -VALUE_MATE + ply
}

// These values are chosen so that non_pawn_material() uniquely identifies the material.
pub const PAWN_VALUE: Value = 208;
pub const KNIGHT_VALUE: Value = 781;
pub const BISHOP_VALUE: Value = 825;
pub const ROOK_VALUE: Value = 1276;
pub const QUEEN_VALUE: Value = 2538;

/// Material value indexed by `Piece::index()`.
pub const PIECE_VALUE: [Value; Piece::NB] = [
    VALUE_ZERO,
    PAWN_VALUE,
    KNIGHT_VALUE,
    BISHOP_VALUE,
    ROOK_VALUE,
    QUEEN_VALUE,
    VALUE_ZERO,
    VALUE_ZERO,
    VALUE_ZERO,
    PAWN_VALUE,
    KNIGHT_VALUE,
    BISHOP_VALUE,
    ROOK_VALUE,
    QUEEN_VALUE,
    VALUE_ZERO,
    VALUE_ZERO,
];

// ---------------------------------------------------------------------------
// Depth
// ---------------------------------------------------------------------------

pub type Depth = i32;

/// Quiescence-search TT entries store the qsearch stage, which compares lower than any
/// regular search depth.
pub const DEPTH_QS: Depth = 0;
/// TT entries where no searching at all was done.
pub const DEPTH_UNSEARCHED: Depth = -2;
/// Used for the TT entry occupancy check; must be lower than `DEPTH_UNSEARCHED`.
pub const DEPTH_NONE: Depth = -3;

// ---------------------------------------------------------------------------
// PieceType / Piece
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[repr(transparent)]
pub struct PieceType(pub u8);

impl PieceType {
    pub const NONE: PieceType = PieceType(0);
    pub const PAWN: PieceType = PieceType(1);
    pub const KNIGHT: PieceType = PieceType(2);
    pub const BISHOP: PieceType = PieceType(3);
    pub const ROOK: PieceType = PieceType(4);
    pub const QUEEN: PieceType = PieceType(5);
    pub const KING: PieceType = PieceType(6);
    pub const ALL: PieceType = PieceType(0);
    pub const NB: usize = 8;

    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[repr(transparent)]
pub struct Piece(pub u8);

impl Piece {
    pub const NONE: Piece = Piece(0);
    pub const W_PAWN: Piece = Piece(1);
    pub const W_KNIGHT: Piece = Piece(2);
    pub const W_BISHOP: Piece = Piece(3);
    pub const W_ROOK: Piece = Piece(4);
    pub const W_QUEEN: Piece = Piece(5);
    pub const W_KING: Piece = Piece(6);
    pub const B_PAWN: Piece = Piece(9);
    pub const B_KNIGHT: Piece = Piece(10);
    pub const B_BISHOP: Piece = Piece(11);
    pub const B_ROOK: Piece = Piece(12);
    pub const B_QUEEN: Piece = Piece(13);
    pub const B_KING: Piece = Piece(14);
    pub const NB: usize = 16;

    pub const fn new(c: Color, pt: PieceType) -> Piece {
        Piece((c.0 << 3) + pt.0)
    }

    pub const fn index(self) -> usize {
        self.0 as usize
    }

    pub const fn type_of(self) -> PieceType {
        PieceType(self.0 & 7)
    }

    pub const fn color(self) -> Color {
        debug_assert!(self.0 != Piece::NONE.0);
        Color(self.0 >> 3)
    }

    /// Swap color of piece, e.g. `B_KNIGHT <-> W_KNIGHT` (C++ `operator~`).
    pub const fn flip(self) -> Piece {
        Piece(self.0 ^ 8)
    }
}

impl Not for Piece {
    type Output = Piece;
    fn not(self) -> Piece {
        self.flip()
    }
}

// ---------------------------------------------------------------------------
// Direction
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(transparent)]
pub struct Direction(pub i8);

impl Direction {
    pub const NORTH: Direction = Direction(8);
    pub const EAST: Direction = Direction(1);
    pub const SOUTH: Direction = Direction(-8);
    pub const WEST: Direction = Direction(-1);

    pub const NORTH_EAST: Direction = Direction(8 + 1);
    pub const SOUTH_EAST: Direction = Direction(-8 + 1);
    pub const SOUTH_WEST: Direction = Direction(-8 - 1);
    pub const NORTH_WEST: Direction = Direction(8 - 1);
}

impl Add for Direction {
    type Output = Direction;
    fn add(self, rhs: Direction) -> Direction {
        Direction(self.0 + rhs.0)
    }
}

impl Neg for Direction {
    type Output = Direction;
    fn neg(self) -> Direction {
        Direction(-self.0)
    }
}

impl Mul<Direction> for i8 {
    type Output = Direction;
    fn mul(self, d: Direction) -> Direction {
        Direction(self * d.0)
    }
}

// ---------------------------------------------------------------------------
// File / Rank
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[repr(transparent)]
pub struct File(pub u8);

impl File {
    pub const A: File = File(0);
    pub const B: File = File(1);
    pub const C: File = File(2);
    pub const D: File = File(3);
    pub const E: File = File(4);
    pub const F: File = File(5);
    pub const G: File = File(6);
    pub const H: File = File(7);
    pub const NB: usize = 8;

    pub const fn index(self) -> usize {
        self.0 as usize
    }

    pub fn iter() -> impl DoubleEndedIterator<Item = File> {
        (0..File::NB as u8).map(File)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[repr(transparent)]
pub struct Rank(pub u8);

impl Rank {
    pub const R1: Rank = Rank(0);
    pub const R2: Rank = Rank(1);
    pub const R3: Rank = Rank(2);
    pub const R4: Rank = Rank(3);
    pub const R5: Rank = Rank(4);
    pub const R6: Rank = Rank(5);
    pub const R7: Rank = Rank(6);
    pub const R8: Rank = Rank(7);
    pub const NB: usize = 8;

    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// This rank from `c`'s point of view (RANK_1 for white is RANK_8 for black).
    pub const fn relative(self, c: Color) -> Rank {
        Rank(self.0 ^ (c.0 * 7))
    }

    pub fn iter() -> impl DoubleEndedIterator<Item = Rank> {
        (0..Rank::NB as u8).map(Rank)
    }
}

// ---------------------------------------------------------------------------
// Square
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[repr(transparent)]
pub struct Square(pub u8);

/// Generates `Square::A1 = 0`, `Square::B1 = 1`, ... in order.
macro_rules! square_consts {
    ($($name:ident),* $(,)?) => { square_consts!(@acc 0u8; $($name),*); };
    (@acc $n:expr; $head:ident $(, $tail:ident)*) => {
        pub const $head: Square = Square($n);
        square_consts!(@acc $n + 1; $($tail),*);
    };
    (@acc $n:expr;) => {};
}

impl Square {
    #[rustfmt::skip]
    square_consts!(
        A1, B1, C1, D1, E1, F1, G1, H1,
        A2, B2, C2, D2, E2, F2, G2, H2,
        A3, B3, C3, D3, E3, F3, G3, H3,
        A4, B4, C4, D4, E4, F4, G4, H4,
        A5, B5, C5, D5, E5, F5, G5, H5,
        A6, B6, C6, D6, E6, F6, G6, H6,
        A7, B7, C7, D7, E7, F7, G7, H7,
        A8, B8, C8, D8, E8, F8, G8, H8,
    );
    pub const NONE: Square = Square(64);
    pub const ZERO: Square = Square(0);
    pub const NB: usize = 64;

    pub const fn new(f: File, r: Rank) -> Square {
        Square((r.0 << 3) + f.0)
    }

    pub const fn index(self) -> usize {
        self.0 as usize
    }

    pub const fn is_ok(self) -> bool {
        self.0 <= Square::H8.0
    }

    pub const fn file(self) -> File {
        File(self.0 & 7)
    }

    pub const fn rank(self) -> Rank {
        Rank(self.0 >> 3)
    }

    /// Swap A1 <-> A8.
    pub const fn flip_rank(self) -> Square {
        Square(self.0 ^ Square::A8.0)
    }

    /// Swap A1 <-> H1.
    pub const fn flip_file(self) -> Square {
        Square(self.0 ^ Square::H1.0)
    }

    /// This square from `c`'s point of view (vertically mirrored for black).
    pub const fn relative(self, c: Color) -> Square {
        Square(self.0 ^ (c.0 * 56))
    }

    pub const fn relative_rank(self, c: Color) -> Rank {
        self.rank().relative(c)
    }

    /// All 64 board squares, A1 to H8.
    pub fn iter() -> impl DoubleEndedIterator<Item = Square> {
        (0..Square::NB as u8).map(Square)
    }
}

// Like C++ (u8 arithmetic), stepping off the board yields a square that fails `is_ok`.
impl Add<Direction> for Square {
    type Output = Square;
    fn add(self, d: Direction) -> Square {
        Square(self.0.wrapping_add_signed(d.0))
    }
}

impl Sub<Direction> for Square {
    type Output = Square;
    fn sub(self, d: Direction) -> Square {
        self + -d
    }
}

impl AddAssign<Direction> for Square {
    fn add_assign(&mut self, d: Direction) {
        *self = *self + d;
    }
}

impl SubAssign<Direction> for Square {
    fn sub_assign(&mut self, d: Direction) {
        *self = *self - d;
    }
}

// ---------------------------------------------------------------------------
// Move
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u16)]
pub enum MoveType {
    Normal = 0,
    Promotion = 1 << 14,
    EnPassant = 2 << 14,
    Castling = 3 << 14,
}

/// A move packed into 16 bits:
///
/// - bit  0- 5: destination square (0 to 63)
/// - bit  6-11: origin square (0 to 63)
/// - bit 12-13: promotion piece type - 2 (KNIGHT-2 to QUEEN-2)
/// - bit 14-15: special move flag: promotion (1), en passant (2), castling (3)
///
/// The en passant flag is set only when a pawn can be captured.
///
/// `Move::NONE` and `Move::NULL` have identical origin and destination squares,
/// which no real move has.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(transparent)]
pub struct Move(u16);

impl Move {
    pub const FROM_SQ_SHIFT: u32 = 6;
    pub const TO_SQ_SHIFT: u32 = 0;
    const PROMOTION_SHIFT: u32 = 12;

    pub const NONE: Move = Move(0);
    pub const NULL: Move = Move(65);

    pub const fn from_raw(data: u16) -> Move {
        Move(data)
    }

    /// A normal move.
    pub const fn new(from: Square, to: Square) -> Move {
        Move(((from.0 as u16) << Self::FROM_SQ_SHIFT) + ((to.0 as u16) << Self::TO_SQ_SHIFT))
    }

    /// A special move (castling, en passant) without a promotion piece.
    pub const fn make(mt: MoveType, from: Square, to: Square) -> Move {
        Move(mt as u16 + Move::new(from, to).0)
    }

    pub const fn make_promotion(from: Square, to: Square, pt: PieceType) -> Move {
        debug_assert!(pt.0 >= PieceType::KNIGHT.0 && pt.0 <= PieceType::QUEEN.0);
        Move(
            MoveType::Promotion as u16
                + (((pt.0 - PieceType::KNIGHT.0) as u16) << Self::PROMOTION_SHIFT)
                + Move::new(from, to).0,
        )
    }

    pub const fn from_sq(self) -> Square {
        debug_assert!(self.is_ok());
        Square(((self.0 >> Self::FROM_SQ_SHIFT) & 0x3F) as u8)
    }

    pub const fn to_sq(self) -> Square {
        debug_assert!(self.is_ok());
        Square(((self.0 >> Self::TO_SQ_SHIFT) & 0x3F) as u8)
    }

    pub const fn type_of(self) -> MoveType {
        match self.0 >> 14 {
            0 => MoveType::Normal,
            1 => MoveType::Promotion,
            2 => MoveType::EnPassant,
            _ => MoveType::Castling,
        }
    }

    pub const fn promotion_type(self) -> PieceType {
        PieceType(((self.0 >> Self::PROMOTION_SHIFT) & 3) as u8 + PieceType::KNIGHT.0)
    }

    /// True for every move except `NONE` and `NULL`.
    pub const fn is_ok(self) -> bool {
        self.0 != Move::NONE.0 && self.0 != Move::NULL.0
    }

    /// C++ `operator bool`: false only for `Move::NONE`.
    pub const fn is_some(self) -> bool {
        self.0 != 0
    }

    pub const fn raw(self) -> u16 {
        self.0
    }
}

// ---------------------------------------------------------------------------
// Dirty-state tracking for NNUE incremental updates
// ---------------------------------------------------------------------------

/// What a move changed on the board, for NNUE piece-square features.
///
/// `remove_pc`/`add_pc` are meaningful only when the matching square isn't
/// `Square::NONE`. For castling, `remove`/`add` describe the rook.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyPiece {
    /// The moving piece; never `Piece::NONE`.
    pub pc: Piece,
    pub from: Square,
    /// `Square::NONE` for promotions (the pawn disappears; `add_*` holds the new piece).
    pub to: Square,
    pub remove_sq: Square,
    pub add_sq: Square,
    pub remove_pc: Piece,
    pub add_pc: Piece,
}

impl Default for DirtyPiece {
    fn default() -> Self {
        DirtyPiece {
            pc: Piece::NONE,
            from: Square::NONE,
            to: Square::NONE,
            remove_sq: Square::NONE,
            add_sq: Square::NONE,
            remove_pc: Piece::NONE,
            add_pc: Piece::NONE,
        }
    }
}

/// A threat (attacker on `pc_sq` attacking `threatened_pc` on `threatened_sq`) that a
/// move added or removed, packed into 32 bits like the C++:
/// `add << 31 | pc << 20 | threatened_pc << 16 | threatened_sq << 8 | pc_sq`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct DirtyThreat(u32);

impl DirtyThreat {
    pub const PC_SQ_OFFSET: u32 = 0;
    pub const THREATENED_SQ_OFFSET: u32 = 8;
    pub const THREATENED_PC_OFFSET: u32 = 16;
    pub const PC_OFFSET: u32 = 20;

    #[inline(always)]
    pub fn new(
        pc: Piece,
        threatened_pc: Piece,
        pc_sq: Square,
        threatened_sq: Square,
        add: bool,
    ) -> Self {
        DirtyThreat(
            (u32::from(add) << 31)
                | (u32::from(pc.0) << Self::PC_OFFSET)
                | (u32::from(threatened_pc.0) << Self::THREATENED_PC_OFFSET)
                | (u32::from(threatened_sq.0) << Self::THREATENED_SQ_OFFSET)
                | (u32::from(pc_sq.0) << Self::PC_SQ_OFFSET),
        )
    }

    pub fn pc(self) -> Piece {
        Piece(((self.0 >> Self::PC_OFFSET) & 0xf) as u8)
    }

    pub fn threatened_pc(self) -> Piece {
        Piece(((self.0 >> Self::THREATENED_PC_OFFSET) & 0xf) as u8)
    }

    pub fn threatened_sq(self) -> Square {
        Square(((self.0 >> Self::THREATENED_SQ_OFFSET) & 0xff) as u8)
    }

    pub fn pc_sq(self) -> Square {
        Square(((self.0 >> Self::PC_SQ_OFFSET) & 0xff) as u8)
    }

    pub fn add(self) -> bool {
        self.0 >> 31 != 0
    }

    pub fn raw(self) -> u32 {
        self.0
    }
}

/// Threats changed by one move. A non-castling move changes at most 80 threat
/// features and castling at most 36; the C++ reserves 16 more for SIMD stores.
pub type DirtyThreatList = crate::misc::ValueList<DirtyThreat, 96>;

/// Pawn bitboards before and after a move, for the pawn-pair features.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirtyPawnPairs {
    pub before: [crate::bitboard::Bitboard; Color::NB],
    pub after: [crate::bitboard::Bitboard; Color::NB],
}

/// Everything NNUE needs to know about what a move changed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Dirties {
    pub dirty_piece: DirtyPiece,
    pub dirty_threats: DirtyThreatList,
    pub dirty_pawn_pairs: DirtyPawnPairs,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_geometry() {
        assert_eq!(Square::H8.0, 63);
        assert_eq!(Square::new(File::E, Rank::R4), Square::E4);
        assert_eq!(Square::E4.file(), File::E);
        assert_eq!(Square::E4.rank(), Rank::R4);
        assert_eq!(Square::A1.flip_rank(), Square::A8);
        assert_eq!(Square::A1.flip_file(), Square::H1);
        assert_eq!(Square::E2.relative(Color::BLACK), Square::E7);
        assert_eq!(Square::E2.relative_rank(Color::BLACK), Rank::R7);
        assert_eq!(Square::E4 + Direction::NORTH_EAST, Square::F5);
        assert!(!(Square::A1 + Direction::SOUTH).is_ok());
        assert!(!(Square::H8 + Direction::NORTH).is_ok());
        assert_eq!(Square::iter().count(), 64);
    }

    #[test]
    fn pieces_and_colors() {
        assert_eq!(!Color::WHITE, Color::BLACK);
        assert_eq!(Piece::new(Color::BLACK, PieceType::KNIGHT), Piece::B_KNIGHT);
        assert_eq!(Piece::B_QUEEN.type_of(), PieceType::QUEEN);
        assert_eq!(Piece::B_QUEEN.color(), Color::BLACK);
        assert_eq!(!Piece::W_ROOK, Piece::B_ROOK);
        assert_eq!(PIECE_VALUE[Piece::B_ROOK.index()], ROOK_VALUE);
    }

    #[test]
    fn castling_rights() {
        let all = CastlingRights::ANY;
        assert_eq!(all.for_color(Color::WHITE), CastlingRights::WHITE_CASTLING);
        assert_eq!(all.for_color(Color::BLACK), CastlingRights::BLACK_CASTLING);
        assert_eq!(!CastlingRights::KING_SIDE, CastlingRights::QUEEN_SIDE);
    }

    #[test]
    fn values() {
        assert!(is_mate(mate_in(5)));
        assert!(is_mated(mated_in(5)));
        assert!(is_win(VALUE_TB_WIN_IN_MAX_PLY));
        assert!(is_loss(VALUE_TB_LOSS_IN_MAX_PLY));
        assert!(!is_decisive(VALUE_ZERO));
    }

    #[test]
    fn moves() {
        let m = Move::new(Square::E2, Square::E4);
        assert_eq!(m.from_sq(), Square::E2);
        assert_eq!(m.to_sq(), Square::E4);
        assert_eq!(m.type_of(), MoveType::Normal);

        let p = Move::make_promotion(Square::A7, Square::B8, PieceType::QUEEN);
        assert_eq!(p.type_of(), MoveType::Promotion);
        assert_eq!(p.promotion_type(), PieceType::QUEEN);
        assert_eq!(p.from_sq(), Square::A7);
        assert_eq!(p.to_sq(), Square::B8);

        let c = Move::make(MoveType::Castling, Square::E1, Square::H1);
        assert_eq!(c.type_of(), MoveType::Castling);
        // Highest from square must not overflow the 6-bit field.
        assert_eq!(Move::new(Square::H8, Square::A1).from_sq(), Square::H8);

        assert!(!Move::NONE.is_ok() && !Move::NULL.is_ok());
        assert!(!Move::NONE.is_some() && Move::NULL.is_some());
    }

    #[test]
    fn dirty_threat_packing() {
        let t = DirtyThreat::new(Piece::B_QUEEN, Piece::W_ROOK, Square::H8, Square::A1, true);
        assert_eq!(t.pc(), Piece::B_QUEEN);
        assert_eq!(t.threatened_pc(), Piece::W_ROOK);
        assert_eq!(t.pc_sq(), Square::H8);
        assert_eq!(t.threatened_sq(), Square::A1);
        assert!(t.add());
        assert!(
            !DirtyThreat::new(
                Piece::W_PAWN,
                Piece::B_KNIGHT,
                Square::E4,
                Square::D5,
                false
            )
            .add()
        );
    }

    #[test]
    fn keys_wrap() {
        assert_eq!(make_key(0), 1442695040888963407);
        let _ = make_key(u64::MAX); // must not panic in debug
    }
}
