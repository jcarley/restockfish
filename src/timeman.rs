// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Time management: how long to think about the current move. Port of Stockfish
//! `timeman.h/.cpp`. Times are in milliseconds, or in nodes in "nodes as time" mode
//! (`nodestime` option), where a search's node count stands in for elapsed time.

use crate::engine::Settings;
use crate::search::Limits;
use crate::types::Color;

/// "No limit" for the optimum and maximum times.
pub const NO_BOUND: i64 = i64::MAX / 2;

#[derive(Clone, Debug)]
pub struct TimeManagement {
    start_time: std::time::Instant,
    optimum_time: i64,
    maximum_time: i64,
    /// Remaining node budget in nodes-as-time mode; -1 until the first move of a game.
    available_nodes: i64,
    use_nodes_time: bool,
}

impl Default for TimeManagement {
    fn default() -> Self {
        TimeManagement {
            start_time: std::time::Instant::now(),
            optimum_time: NO_BOUND,
            maximum_time: NO_BOUND,
            available_nodes: -1,
            use_nodes_time: false,
        }
    }
}

impl TimeManagement {
    pub fn optimum(&self) -> i64 {
        self.optimum_time
    }

    pub fn maximum(&self) -> i64 {
        self.maximum_time
    }

    /// Time used so far: `nodes()` in nodes-as-time mode, else wall-clock milliseconds.
    pub fn elapsed(&self, nodes: impl FnOnce() -> u64) -> i64 {
        if self.use_nodes_time {
            nodes() as i64
        } else {
            self.elapsed_time()
        }
    }

    /// Wall-clock milliseconds since the `go` command was received.
    pub fn elapsed_time(&self) -> i64 {
        self.start_time.elapsed().as_millis() as i64
    }

    /// Forgets the nodes-as-time budget (new game).
    pub fn clear(&mut self) {
        self.available_nodes = -1;
    }

    /// Spends `nodes` from the nodes-as-time budget at the end of a search.
    pub fn advance_nodes_time(&mut self, nodes: i64) {
        debug_assert!(self.use_nodes_time);
        self.available_nodes = (self.available_nodes - nodes).max(0);
    }

    /// Computes the optimum and maximum time for this move, for `us` at game `ply`.
    /// Supports "x base time (+ z increment)" and "x moves in y time (+ z increment)".
    /// In nodes-as-time mode, converts `limits`' times to nodes (as the C++ does).
    /// `original_time_adjust` persists across the moves of a game (negative = unset).
    pub fn init(
        &mut self,
        limits: &mut Limits,
        us: Color,
        ply: i32,
        settings: &Settings,
        original_time_adjust: &mut f64,
    ) {
        let npmsec = i64::from(settings.nodestime);
        let u = us.index();

        // Without a clock, only the start time and nodes-as-time flag matter (for
        // movetime and elapsed()).
        self.start_time = limits.start_time;
        self.use_nodes_time = npmsec != 0;
        if self.use_nodes_time {
            limits.movetime *= npmsec;
        }
        if limits.time[u] == 0 {
            self.optimum_time = NO_BOUND;
            self.maximum_time = NO_BOUND;
            return;
        }

        let mut move_overhead = i64::from(settings.move_overhead);

        // In nodes-as-time mode, convert from milliseconds to nodes. The given npmsec
        // must be well below the real engine speed to avoid time losses.
        if self.use_nodes_time {
            if self.available_nodes == -1 {
                // Only once, at the start of the game.
                self.available_nodes = npmsec * limits.time[u];
            }
            limits.time[u] = self.available_nodes;
            limits.inc[u] *= npmsec;
            limits.npmsec = npmsec;
            move_overhead *= npmsec;
        }

        let time = limits.time[u];
        let scale_factor = if self.use_nodes_time { npmsec } else { 1 };
        let scaled_time = (time / scale_factor).max(1);

        // Maximum move horizon; with less than a second left (and no fixed number of
        // moves to go), shrink it gradually.
        let mut mtg = if limits.movestogo != 0 {
            limits.movestogo.min(50)
        } else {
            50
        };
        if scaled_time < 1000 && limits.movestogo == 0 {
            mtg = (scaled_time as f64 * 0.05) as i32;
        }

        // Kept positive since it's used as a divisor.
        let mtg64 = i64::from(mtg);
        let time_left = (time + limits.inc[u] * (mtg64 - 1) - move_overhead * (2 + mtg64)).max(1);

        // optScale: fraction of the time left to use; maxScale: multiplier on the optimum.
        let (opt_scale, max_scale);
        if limits.movestogo == 0 {
            // A healthy increment can make time_left exceed the time actually
            // available, so the optimum is also capped by the clock.
            if *original_time_adjust < 0.0 {
                *original_time_adjust = 0.3272 * (time_left as f64).log10() - 0.4141;
            }
            let log_time_in_sec = (scaled_time as f64 / 1000.0).log10();
            let opt_constant = (0.0029869 + 0.00033554 * log_time_in_sec).min(0.004905);
            let max_constant = (3.3744 + 3.0608 * log_time_in_sec).max(3.1441);

            opt_scale = (0.012112 + (f64::from(ply) + 3.22713).powf(0.46866) * opt_constant)
                .min(0.19404 * time as f64 / time_left as f64)
                * *original_time_adjust;
            max_scale = 6.873_f64.min(max_constant + f64::from(ply) / 12.352);
        } else {
            opt_scale = ((0.88 + f64::from(ply) / 116.4) / f64::from(mtg))
                .min(0.88 * time as f64 / time_left as f64);
            max_scale = 1.3 + 0.11 * f64::from(mtg);
        }

        self.optimum_time = (opt_scale * time_left as f64).max(1.0) as i64;
        self.maximum_time = (self.optimum_time as f64).max(
            (0.8097 * time as f64 - move_overhead as f64).min(max_scale * self.optimum_time as f64),
        ) as i64;

        if settings.ponder {
            self.optimum_time += self.optimum_time / 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Engine;

    fn settings(ponder: bool, nodestime: i32) -> Settings {
        let mut s = Engine::new().settings().clone();
        s.ponder = ponder;
        s.nodestime = nodestime;
        s
    }

    fn limits(time: i64, inc: i64, movestogo: i32) -> Limits {
        Limits {
            time: [time, 0],
            inc: [inc, 0],
            movestogo,
            ..Limits::default()
        }
    }

    /// Expected values come from an independent Python transcription of the C++.
    #[test]
    fn allocations_match_cpp_formulas() {
        let cases = [
            // (time, inc, movestogo, ply, ponder, optimum, maximum, original_time_adjust)
            (60000, 1000, 0, 20, false, 3714, 25526, 1.2334664141583214),
            (60000, 1000, 0, 20, true, 4642, 25526, 1.2334664141583214),
            (300, 0, 0, 40, false, 1, 6, 0.277582264874797),
            (120000, 0, 20, 10, false, 5784, 20244, -1.0),
        ];
        for (time, inc, mtg, ply, ponder, opt, max, ota) in cases {
            let mut tm = TimeManagement::default();
            let mut adjust = -1.0;
            tm.init(
                &mut limits(time, inc, mtg),
                Color::WHITE,
                ply,
                &settings(ponder, 0),
                &mut adjust,
            );
            assert_eq!(
                (tm.optimum(), tm.maximum()),
                (opt, max),
                "time {time} inc {inc} mtg {mtg} ply {ply}"
            );
            assert!((adjust - ota).abs() < 1e-12, "adjust {adjust} vs {ota}");
        }
    }

    #[test]
    fn nodes_as_time() {
        let mut tm = TimeManagement::default();
        let mut adjust = -1.0;
        let mut l = limits(10000, 100, 0);
        tm.init(&mut l, Color::WHITE, 6, &settings(false, 1000), &mut adjust);
        assert_eq!((tm.optimum(), tm.maximum()), (596758, 4101517));
        assert_eq!((l.time[0], l.inc[0], l.npmsec), (10_000_000, 100_000, 1000));
        assert_eq!(tm.elapsed(|| 1234), 1234, "elapsed counts nodes");

        // The budget carries over between moves until cleared.
        tm.advance_nodes_time(4_000_000);
        let mut l = limits(1, 0, 0); // clock value is ignored once the budget exists
        tm.init(&mut l, Color::WHITE, 8, &settings(false, 1000), &mut adjust);
        assert_eq!(l.time[0], 6_000_000);

        // Without a clock: no bounds, and movetime is converted to nodes.
        let mut l = Limits {
            movetime: 500,
            ..Limits::default()
        };
        tm.init(&mut l, Color::WHITE, 0, &settings(false, 50), &mut adjust);
        assert_eq!(
            (tm.optimum(), tm.maximum(), l.movetime),
            (NO_BOUND, NO_BOUND, 25000)
        );
    }
}
