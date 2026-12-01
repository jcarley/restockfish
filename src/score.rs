// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Converting internal values to centipawns and win/draw/loss figures, using
//! Stockfish's material-dependent win-rate model. Port of `win_rate_params`,
//! `win_rate_model`, `UCIEngine::to_cp` and `UCIEngine::wdl` from `uci.cpp`.

use crate::position::Position;
use crate::types::{PieceType, VALUE_INFINITE, VALUE_MATE, VALUE_TB, Value, is_decisive};

/// A search value as reported to the GUI (C++ `Score`): mate in N plies, a
/// tablebase win/loss N plies from the tablebase position, or centipawns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Score {
    /// Plies to mate; negative when getting mated.
    Mate(i32),
    /// Plies from the tablebase position; negative for losses.
    Tablebase { plies: i32, win: bool },
    /// Centipawns, via the win-rate model.
    InternalUnits(i32),
}

impl Score {
    pub fn new(v: Value, pos: &Position) -> Score {
        debug_assert!(-VALUE_INFINITE < v && v < VALUE_INFINITE);
        if !is_decisive(v) {
            Score::InternalUnits(to_cp(v, pos))
        } else if v.abs() <= VALUE_TB {
            let distance = VALUE_TB - v.abs();
            if v > 0 {
                Score::Tablebase {
                    plies: distance,
                    win: true,
                }
            } else {
                Score::Tablebase {
                    plies: -distance,
                    win: false,
                }
            }
        } else {
            let distance = VALUE_MATE - v.abs();
            Score::Mate(if v > 0 { distance } else { -distance })
        }
    }

    /// The UCI `score` field (C++ `UCIEngine::format_score`): `mate <moves>` or
    /// `cp <centipawns>`, with tablebase results shown as +-20000 cp minus the distance.
    pub fn uci(&self) -> String {
        const TB_CP: i32 = 20000;
        match *self {
            Score::Mate(plies) => {
                let moves = (if plies > 0 { plies + 1 } else { plies }) / 2;
                format!("mate {moves}")
            }
            Score::Tablebase { plies, win } => {
                format!("cp {}", (if win { TB_CP } else { -TB_CP }) - plies)
            }
            Score::InternalUnits(cp) => format!("cp {cp}"),
        }
    }
}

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
    fn score_variants_and_uci_format() {
        use crate::types::{mate_in, mated_in};
        let pos = Position::startpos();
        // Mate in 1 ply = mate in 1 move; mated in 2 plies = mated in 1 move.
        assert_eq!(Score::new(mate_in(1), &pos), Score::Mate(1));
        assert_eq!(Score::new(mate_in(1), &pos).uci(), "mate 1");
        assert_eq!(Score::new(mate_in(4), &pos).uci(), "mate 2");
        assert_eq!(Score::new(mated_in(2), &pos).uci(), "mate -1");
        assert_eq!(Score::new(mated_in(0), &pos).uci(), "mate 0");
        // Tablebase wins/losses.
        assert_eq!(
            Score::new(VALUE_TB - 3, &pos),
            Score::Tablebase {
                plies: 3,
                win: true
            }
        );
        assert_eq!(Score::new(VALUE_TB - 3, &pos).uci(), "cp 19997");
        assert_eq!(Score::new(-(VALUE_TB - 3), &pos).uci(), "cp -19997");
        // Ordinary values in centipawns.
        assert_eq!(Score::new(0, &pos).uci(), "cp 0");
    }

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
