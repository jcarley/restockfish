// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! UCI coordinate notation for squares and moves. From Stockfish `uci.cpp`
//! (`UCIEngine::square`, `move`, `to_move`); a leaf module so that `position`,
//! `engine` and `uci` can all use it without depending on each other.

use std::fmt;

use crate::movegen::{GenType, MoveList};
use crate::position::Position;
use crate::types::{File, Move, MoveType, Square};

/// A square in coordinate notation, e.g. `e4` (formats with `Display`).
#[derive(Clone, Copy, Debug)]
pub struct UciSquare(pub Square);

/// `s` in coordinate notation.
pub fn square(s: Square) -> UciSquare {
    UciSquare(s)
}

impl fmt::Display for UciSquare {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let file = (b'a' + self.0.file().0) as char;
        let rank = (b'1' + self.0.rank().0) as char;
        write!(f, "{file}{rank}")
    }
}

/// A move in UCI long algebraic notation, e.g. `e2e4`, `e7e8q` (formats with
/// `Display`). `Move::NONE` is `(none)` and `Move::NULL` is `0000`.
///
/// Castling is encoded internally as "king captures own rook"; in standard chess it is
/// printed as the king's two-square move (`e1g1`), in Chess960 as king-to-rook (`e1h1`).
#[derive(Clone, Copy, Debug)]
pub struct UciMove {
    pub mv: Move,
    pub chess960: bool,
}

/// `m` in UCI notation, for a position with the given Chess960 flag.
pub fn uci_move(m: Move, chess960: bool) -> UciMove {
    UciMove { mv: m, chess960 }
}

impl fmt::Display for UciMove {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let m = self.mv;
        if m == Move::NONE {
            return f.write_str("(none)");
        }
        if m == Move::NULL {
            return f.write_str("0000");
        }

        let from = m.from_sq();
        let mut to = m.to_sq();
        if m.type_of() == MoveType::Castling && !self.chess960 {
            let file = if to > from { File::G } else { File::C };
            to = Square::new(file, from.rank());
        }

        write!(f, "{}{}", square(from), square(to))?;
        if m.type_of() == MoveType::Promotion {
            let piece = b" pnbrqk"[m.promotion_type().index()] as char;
            write!(f, "{piece}")?;
        }
        Ok(())
    }
}

/// The legal move written as `s` in UCI notation (case-insensitive), or `Move::NONE`.
pub fn to_move(pos: &Position, s: &str) -> Move {
    let s = s.to_ascii_lowercase();
    MoveList::new(pos, GenType::Legal)
        .iter()
        .copied()
        .find(|&m| uci_move(m, pos.is_chess960()).to_string() == s)
        .unwrap_or(Move::NONE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::PieceType;

    #[test]
    fn formatting() {
        assert_eq!(square(Square::A1).to_string(), "a1");
        assert_eq!(square(Square::H8).to_string(), "h8");
        assert_eq!(
            uci_move(Move::new(Square::E2, Square::E4), false).to_string(),
            "e2e4"
        );
        assert_eq!(
            uci_move(
                Move::make_promotion(Square::E7, Square::E8, PieceType::KNIGHT),
                false
            )
            .to_string(),
            "e7e8n"
        );
        let oo = Move::make(MoveType::Castling, Square::E1, Square::H1);
        assert_eq!(uci_move(oo, false).to_string(), "e1g1");
        assert_eq!(uci_move(oo, true).to_string(), "e1h1");
        let ooo = Move::make(MoveType::Castling, Square::E8, Square::A8);
        assert_eq!(uci_move(ooo, false).to_string(), "e8c8");
        assert_eq!(uci_move(Move::NONE, false).to_string(), "(none)");
        assert_eq!(uci_move(Move::NULL, false).to_string(), "0000");
    }

    #[test]
    fn to_move_is_case_insensitive_and_rejects_illegal() {
        let pos = Position::from_fen("8/P6k/8/8/8/8/8/K7 w - - 0 1", false).unwrap();
        assert_eq!(uci_move(to_move(&pos, "A7A8Q"), false).to_string(), "a7a8q");
        assert_eq!(
            to_move(&pos, "a7a8"),
            Move::NONE,
            "promotion piece required"
        );
        assert_eq!(to_move(&pos, "a1a3"), Move::NONE);
    }
}
