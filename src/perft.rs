// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Move-generation verification by counting leaf nodes. Port of Stockfish `perft.h`.

use crate::movegen::{GenType, MoveList};
use crate::position::Position;
use crate::types::{Depth, Move};

/// Number of leaf nodes `depth` plies below `pos`.
pub fn perft(pos: &mut Position, depth: Depth) -> u64 {
    if depth <= 0 {
        return 1;
    }

    let moves = MoveList::new(pos, GenType::Legal);
    if depth == 1 {
        return moves.len() as u64;
    }

    let mut nodes = 0;
    for &m in &moves {
        pos.do_move(m);
        nodes += perft(pos, depth - 1);
        pos.undo_move(m);
    }
    nodes
}

/// Leaf-node count below each legal root move (the per-move breakdown printed by
/// `go perft`). The counts sum to `perft(pos, depth)` for `depth >= 1`.
pub fn divide(pos: &mut Position, depth: Depth) -> Vec<(Move, u64)> {
    MoveList::new(pos, GenType::Legal)
        .iter()
        .map(|&m| {
            pos.do_move(m);
            let n = perft(pos, depth - 1);
            pos.undo_move(m);
            (m, n)
        })
        .collect()
}
