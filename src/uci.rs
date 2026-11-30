// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! UCI text formatting. Partial port of Stockfish `uci.cpp` (`UCIEngine::square`,
//! `UCIEngine::move`); the UCI protocol loop itself is not ported yet.

use crate::types::{File, Move, MoveType, Square};

/// Square in coordinate notation, e.g. `"e4"`.
pub fn square(s: Square) -> String {
    let f = (b'a' + s.file().0) as char;
    let r = (b'1' + s.rank().0) as char;
    format!("{f}{r}")
}

/// Move in UCI long algebraic notation, e.g. `"e2e4"`, `"e7e8q"`.
///
/// Castling is encoded internally as "king captures own rook"; in standard chess it is
/// printed as the king's two-square move (`e1g1`), in Chess960 as king-to-rook (`e1h1`).
pub fn format_move(m: Move, chess960: bool) -> String {
    if m == Move::NONE {
        return "(none)".to_string();
    }
    if m == Move::NULL {
        return "0000".to_string();
    }

    let from = m.from_sq();
    let mut to = m.to_sq();

    if m.type_of() == MoveType::Castling && !chess960 {
        let file = if to > from { File::G } else { File::C };
        to = Square::new(file, from.rank());
    }

    let mut s = square(from) + &square(to);
    if m.type_of() == MoveType::Promotion {
        s.push(b" pnbrqk"[m.promotion_type().index()] as char);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::PieceType;

    #[test]
    fn formatting() {
        assert_eq!(square(Square::A1), "a1");
        assert_eq!(square(Square::H8), "h8");
        assert_eq!(
            format_move(Move::new(Square::E2, Square::E4), false),
            "e2e4"
        );
        assert_eq!(
            format_move(
                Move::make_promotion(Square::E7, Square::E8, PieceType::KNIGHT),
                false
            ),
            "e7e8n"
        );
        let oo = Move::make(MoveType::Castling, Square::E1, Square::H1);
        assert_eq!(format_move(oo, false), "e1g1");
        assert_eq!(format_move(oo, true), "e1h1");
        let ooo = Move::make(MoveType::Castling, Square::E8, Square::A8);
        assert_eq!(format_move(ooo, false), "e8c8");
        assert_eq!(format_move(Move::NONE, false), "(none)");
        assert_eq!(format_move(Move::NULL, false), "0000");
    }
}
