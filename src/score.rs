// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Converting internal values to centipawns and win/draw/loss figures, using
//! Stockfish's material-dependent win-rate model. Port of `win_rate_params`,
//! `win_rate_model`, `UCIEngine::to_cp` and `UCIEngine::wdl` from `uci.cpp`.

use crate::position::Position;
use crate::types::{PieceType, Value};

/// Parameters `(a, b)` of the win-rate model `1 / (1 + exp((a - eval) / b))`, fitted
/// to fishtest LTC statistics (see github.com/official-stockfish/WDL_model).
fn win_rate_params(pos: &Position) -> (f64, f64) {
    let count = |pt| pos.count_both(pt);
    let material = count(PieceType::PAWN)
        + 3 * count(PieceType::KNIGHT)
        + 3 * count(PieceType::BISHOP)
        + 5 * count(PieceType::ROOK)
        + 9 * count(PieceType::QUEEN);

    // The model is fitted for material in [17, 78] and anchored at 58.
    let m = f64::from(material.clamp(17, 78)) / 58.0;

    const AS: [f64; 4] = [-142.72052667, 372.35176398, -340.71073572, 415.23490212];
    const BS: [f64; 4] = [5.93832785, 15.61267078, -30.57816876, 69.63866711];

    let a = (((AS[0] * m + AS[1]) * m + AS[2]) * m) + AS[3];
    let b = (((BS[0] * m + BS[1]) * m + BS[2]) * m) + BS[3];
    (a, b)
}

/// Win rate in per mille, rounded.
fn win_rate_model(v: Value, pos: &Position) -> i32 {
    let (a, b) = win_rate_params(pos);
    (0.5 + 1000.0 / (1.0 + ((a - f64::from(v)) / b).exp())) as i32
}

/// A value in centipawns, without special treatment of mate scores. By the model,
/// 100 centipawns is a 50% win rate.
pub fn to_cp(v: Value, pos: &Position) -> i32 {
    let (a, _) = win_rate_params(pos);
    (f64::from(100 * v) / a).round() as i32
}

/// `"<win> <draw> <loss>"` in per mille, for the UCI `wdl` info field.
pub fn wdl(v: Value, pos: &Position) -> String {
    let w = win_rate_model(v, pos);
    let l = win_rate_model(-v, pos);
    format!("{w} {} {l}", 1000 - w - l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centipawns_and_wdl() {
        let pos = Position::startpos(); // material 78 -> m clamped to 78/58
        assert_eq!(to_cp(0, &pos), 0);
        let (a, _) = win_rate_params(&pos);
        // By construction, a value of `a` is +1.00 and a 50% win rate.
        assert_eq!(to_cp(a.round() as i32, &pos), 100);
        assert_eq!(to_cp(-(a.round() as i32), &pos), -100);
        // A value of exactly `a` is a 50% win rate; the integer nearest to it is within 1.
        assert!((499..=501).contains(&win_rate_model(a.round() as i32, &pos)));
        let w = wdl(0, &pos);
        let parts: Vec<i32> = w.split(' ').map(|x| x.parse().unwrap()).collect();
        assert_eq!(parts.iter().sum::<i32>(), 1000);
        assert_eq!(parts[0], parts[2], "symmetric at 0: {w}");
    }
}
