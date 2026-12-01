// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Search. Port of Stockfish `search.h/.cpp`, in progress: so far the search limits,
//! the listener for search output, the stop/ponder control shared with the UCI
//! thread, and a placeholder search that plays the first root move.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::notation::format_move;
use crate::position::Position;
use crate::tt::TranspositionTable;
use crate::types::{Color, Move};

/// Search limits from a UCI `go` command (C++ `Search::LimitsType`). Times are in
/// milliseconds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Restrict the search to these moves (UCI strings, lowercased).
    pub searchmoves: Vec<String>,
    pub time: [i64; Color::NB],
    pub inc: [i64; Color::NB],
    /// Nodes per millisecond in "nodes as time" mode (C++ `npmsec`), set from the
    /// `nodestime` option by time management.
    pub npmsec: i64,
    pub movetime: i64,
    /// When the `go` command was received: the search clock starts as early as possible.
    pub start_time: Instant,
    pub movestogo: i32,
    pub depth: i32,
    pub mate: i32,
    pub perft: i32,
    pub infinite: bool,
    pub nodes: u64,
    pub ponder_mode: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            searchmoves: Vec::new(),
            time: [0; Color::NB],
            inc: [0; Color::NB],
            npmsec: 0,
            movetime: 0,
            start_time: Instant::now(),
            movestogo: 0,
            depth: 0,
            mate: 0,
            perft: 0,
            infinite: false,
            nodes: 0,
            ponder_mode: false,
        }
    }
}

impl Limits {
    pub fn use_time_management(&self) -> bool {
        self.time[Color::WHITE.index()] != 0 || self.time[Color::BLACK.index()] != 0
    }
}

/// Receives the search's output (C++ `UpdateContext`). Called from the search thread.
pub trait SearchListener: Send + Sync {
    /// The search is finished; `ponder` is empty if there is no ponder move.
    fn on_bestmove(&self, bestmove: &str, ponder: &str);
}

/// Flags shared between the UCI thread and the search (C++ `ThreadPool::stop`,
/// `increaseDepth` and `SearchManager::ponder`).
#[derive(Default)]
pub struct SearchControl {
    stop: AtomicBool,
    ponder: AtomicBool,
    increase_depth: AtomicBool,
    /// Wakes the search when it waits for `stop`/`ponderhit` before reporting its
    /// best move (C++ busy-waits there).
    lock: Mutex<()>,
    wakeup: Condvar,
}

impl SearchControl {
    /// Prepares for a new search (part of C++ `start_thinking`).
    pub fn start(&self, ponder: bool) {
        self.stop.store(false, Ordering::Relaxed);
        self.ponder.store(ponder, Ordering::Relaxed);
        self.increase_depth.store(true, Ordering::Relaxed);
    }

    /// Asks the search to stop as soon as possible.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        self.notify();
    }

    /// The opponent played the expected move: switch from pondering to a normal search.
    pub fn ponderhit(&self) {
        self.ponder.store(false, Ordering::Relaxed);
        self.notify();
    }

    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    pub fn pondering(&self) -> bool {
        self.ponder.load(Ordering::Relaxed)
    }

    pub fn increase_depth(&self) -> bool {
        self.increase_depth.load(Ordering::Relaxed)
    }

    pub fn set_increase_depth(&self, v: bool) {
        self.increase_depth.store(v, Ordering::Relaxed);
    }

    fn notify(&self) {
        // Taking the lock orders this wakeup after a waiter's condition check.
        let _guard = self.lock.lock().unwrap();
        self.wakeup.notify_all();
    }

    /// Blocks until `stop`, unless neither pondering nor in an infinite search: the
    /// UCI protocol forbids reporting the best move before the GUI says so.
    pub fn wait_while_pondering_or_infinite(&self, infinite: bool) {
        let mut guard = self.lock.lock().unwrap();
        while !self.stopped() && (self.pondering() || infinite) {
            guard = self.wakeup.wait(guard).unwrap();
        }
    }
}

/// Everything a search needs, handed to the search thread (C++ `start_thinking`
/// copies these into each worker).
pub struct SearchJob {
    pub pos: Position,
    pub limits: Limits,
    pub root_moves: Vec<Move>,
    pub tt: Arc<TranspositionTable>,
    pub control: Arc<SearchControl>,
    pub listener: Arc<dyn SearchListener>,
}

/// Runs a search on the current thread (C++ `Worker::start_searching` for the main
/// thread). Placeholder until the search is ported: the "best move" is the first
/// root move.
pub fn start_searching(job: SearchJob) {
    let SearchJob {
        pos,
        limits,
        root_moves,
        tt,
        control,
        listener,
    } = job;
    tt.new_search();

    let Some(&best) = root_moves.first() else {
        // No legal moves (checkmate or stalemate).
        listener.on_bestmove(&format_move(Move::NONE, pos.is_chess960()), "");
        return;
    };

    // Wait for `stop` or `ponderhit` if pondering or in an infinite search.
    control.wait_while_pondering_or_infinite(limits.infinite);
    control.stop();

    listener.on_bestmove(&format_move(best, pos.is_chess960()), "");
}
