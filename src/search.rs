// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! The search. Port of Stockfish `search.h/.cpp` (tablebases not yet ported; one
//! search thread for now, with the shared state laid out for more).
//!
//! Differences in shape from the C++:
//! - The search stack holds indices into the history tables instead of pointers, and
//!   PV buffers live in a per-ply table (`pv_table[i + 1]` plays the role of the PV
//!   local to the frame at stack index `i`).
//! - The search runs on a [`Searcher`], which holds shared references to the
//!   histories, transposition table and network alongside its mutable state; all
//!   history entries are relaxed atomics, updatable through those references.
//! - `MovePicker::next_move` takes the position as an argument.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::Instant;

use crate::engine::Settings;
use crate::evaluate;
use crate::history::{
    CORRECTION_HISTORY_LIMIT, LOW_PLY_HISTORY_SIZE, PieceToCorrectionHistory, PieceToHistory,
    SharedHistories, ThreadHistories, UINT_16_HISTORY_SIZE,
};
use crate::misc::{Prng, ValueList};
use crate::movegen::{GenType, MoveList};
use crate::movepick::MovePicker;
use crate::nnue::accumulator::{AccumulatorCaches, AccumulatorStack};
use crate::nnue::network::Network;
use crate::notation::uci_move;
use crate::position::Position;
use crate::score::{Score, wdl};
use crate::syzygy::{Config as TbConfig, ProbeState, Tablebases};
use crate::timeman::TimeManagement;
use crate::tt::TranspositionTable;
use crate::types::*;

// ---------------------------------------------------------------------------
// Limits, output and control
// ---------------------------------------------------------------------------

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

/// Search output for a position without legal moves (C++ `InfoShort`).
pub struct InfoShort {
    pub depth: i32,
    pub score: Score,
}

/// One PV line (C++ `InfoFull`).
pub struct InfoFull {
    pub depth: i32,
    pub sel_depth: i32,
    pub multi_pv: usize,
    pub score: Score,
    /// Present when `UCI_ShowWDL` is on.
    pub wdl: Option<String>,
    /// `"lowerbound"`, `"upperbound"` or empty.
    pub bound: &'static str,
    pub time_ms: i64,
    pub nodes: u64,
    pub nps: u64,
    pub tb_hits: u64,
    pub pv: String,
    pub hashfull: i32,
}

/// The root move being searched (C++ `InfoIteration`).
pub struct InfoIteration {
    pub depth: i32,
    pub currmove: String,
    pub currmovenumber: usize,
}

/// Receives the search's output (C++ `UpdateContext`). Called from the search thread.
pub trait SearchListener: Send + Sync {
    /// The search starts (after time management and TT aging are set up).
    fn on_start(&self) {}
    fn on_update_no_moves(&self, _info: &InfoShort) {}
    fn on_update_full(&self, _info: &InfoFull) {}
    fn on_iter(&self, _info: &InfoIteration) {}
    /// An `info string` message from the search (C++ prints these directly).
    fn on_info_string(&self, _message: &str) {}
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

    #[inline(always)]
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

// ---------------------------------------------------------------------------
// Persistent per-thread state
// ---------------------------------------------------------------------------

/// What a search thread keeps between searches (the persistent part of the C++
/// `Search::Worker`).
pub struct Worker {
    pub histories: ThreadHistories,
    acc_stack: Box<AccumulatorStack>,
    caches: Box<AccumulatorCaches>,
    /// `reductions[i] = 2872/128 * ln(i)`: the late-move-reduction base table.
    reductions: Box<[i32; MAX_MOVES]>,
}

impl Worker {
    pub fn new(network: &Network) -> Worker {
        let mut reductions = Box::new([0; MAX_MOVES]);
        for (i, r) in reductions.iter_mut().enumerate().skip(1) {
            *r = (2872.0 / 128.0 * (i as f64).ln()) as i32;
        }
        Worker {
            histories: ThreadHistories::default(),
            acc_stack: Box::new(AccumulatorStack::new()),
            caches: Box::new(AccumulatorCaches::new(&network.feature_transformer)),
            reductions,
        }
    }

    /// Resets this thread's histories and caches for a new game (C++
    /// `Worker::clear`; the shared histories are cleared once, by [`SearchThreads`]).
    pub fn clear(&mut self, network: &Network) {
        self.histories.clear();
        self.caches.clear(&network.feature_transformer);
    }
}

/// When the debug statistics were last printed (C++ `check_time`'s static
/// `lastInfoTime`), in milliseconds on the [`millis_since_start`] clock. Starts at
/// the first time it's needed, like the C++ static's initialization.
static LAST_INFO_TIME: LazyLock<AtomicI64> =
    LazyLock::new(|| AtomicI64::new(millis_since_start(Instant::now())));

/// Milliseconds from the process's first use of this clock to `t` (the C++
/// `TimePoint` clock, for comparing instants across searches).
fn millis_since_start(t: Instant) -> i64 {
    static BASE: LazyLock<Instant> = LazyLock::new(Instant::now);
    let base = *BASE;
    if t >= base {
        t.duration_since(base).as_millis() as i64
    } else {
        -(base.duration_since(t).as_millis() as i64)
    }
}

/// Stack size for search threads; the search recurses up to `MAX_PLY` deep.
pub const SEARCH_STACK_SIZE: usize = 64 * 1024 * 1024;

/// The persistent state of all search threads (C++ `ThreadPool` data): one
/// [`Worker`] per thread (index 0 is the main thread), the main thread's
/// [`SearchManager`], and the histories the threads share.
pub struct SearchThreads {
    pub workers: Vec<Worker>,
    pub manager: SearchManager,
    pub shared: SharedHistories,
}

impl SearchThreads {
    /// `threads` workers, cleared for a new game (C++ `ThreadPool::set` + `clear`).
    /// Shared histories are sized for the next power of two of the thread count.
    pub fn new(threads: usize, network: &Network) -> SearchThreads {
        let threads = threads.max(1);
        let mut workers: Vec<Worker> = (0..threads).map(|_| Worker::new(network)).collect();
        let shared = SharedHistories::new(threads.next_power_of_two());
        for w in &mut workers {
            w.clear(network);
        }
        shared.clear();
        SearchThreads {
            workers,
            manager: SearchManager::default(),
            shared,
        }
    }
}

/// Counters of one search thread that the main thread reads while searching (C++
/// `RelaxedAtomic` members of `Worker`).
#[derive(Default)]
struct ThreadCounters {
    nodes: AtomicU64,
    tb_hits: AtomicU64,
    best_move_changes: AtomicU64,
}

/// State of the main search thread that persists between searches (C++
/// `SearchManager`).
pub struct SearchManager {
    pub tm: TimeManagement,
    pub original_time_adjust: f64,
    calls_cnt: i32,
    iter_value: [Value; 4],
    previous_time_reduction: f64,
    best_previous_score: Value,
    best_previous_average_score: Value,
    stop_on_ponderhit: bool,
}

impl Default for SearchManager {
    fn default() -> Self {
        let mut m = SearchManager {
            tm: TimeManagement::default(),
            original_time_adjust: -1.0,
            calls_cnt: 0,
            iter_value: [VALUE_ZERO; 4],
            previous_time_reduction: 0.85,
            best_previous_score: VALUE_INFINITE,
            best_previous_average_score: VALUE_INFINITE,
            stop_on_ponderhit: false,
        };
        m.clear();
        m
    }
}

impl SearchManager {
    /// New game (the C++ `ThreadPool::clear` part for the main thread).
    pub fn clear(&mut self) {
        self.best_previous_average_score = VALUE_INFINITE;
        self.previous_time_reduction = 0.85;
        self.calls_cnt = 0;
        self.best_previous_score = VALUE_INFINITE;
        self.original_time_adjust = -1.0;
        self.tm.clear();
    }

    /// Prepares for a search (part of C++ `start_thinking`).
    pub fn start(&mut self) {
        self.stop_on_ponderhit = false;
    }
}

/// Everything a search needs, handed to the search thread (C++ `start_thinking`
/// copies these into each worker).
pub struct SearchJob {
    pub pos: Position,
    pub limits: Limits,
    pub root_moves: Vec<Move>,
    pub tt: Arc<TranspositionTable>,
    pub tablebases: Arc<Tablebases>,
    pub network: Arc<crate::nnue::network::LoadedNetwork>,
    pub settings: Settings,
    pub control: Arc<SearchControl>,
    pub listener: Arc<dyn SearchListener>,
}

// ---------------------------------------------------------------------------
// Search data structures
// ---------------------------------------------------------------------------

const NON_PV: u8 = 0;
const PV: u8 = 1;
const ROOT: u8 = 2;

/// Above this many nodes, intermediate output (fail high/low PVs, current move) is
/// sent; below it, GUIs could be flooded.
const NODES_LIMIT_OUTPUT: u64 = 10_000_000;

const SEARCHEDLIST_CAPACITY: usize = 32;
type SearchedList = ValueList<Move, SEARCHEDLIST_CAPACITY>;

/// LMR history divisor by depth.
const LMR_DIVISOR: [i32; 16] = [
    3637, 2787, 2761, 2939, 3171, 3347, 3147, 2762, 2772, 3106, 3107, 3060, 3112, 2991, 3090, 3542,
];

/// Stack entries below the root used as sentinels (the search reads up to 7 back).
const STACK_OFFSET: usize = 7;
const STACK_SIZE: usize = MAX_PLY as usize + 10;

/// A principal variation (C++ `PVMoves`).
#[derive(Clone)]
struct PvMoves {
    moves: [Move; MAX_PLY as usize + 1],
    len: usize,
}

impl PvMoves {
    fn new() -> PvMoves {
        PvMoves {
            moves: [Move::NONE; MAX_PLY as usize + 1],
            len: 0,
        }
    }

    fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    /// `move` followed by `child`'s moves.
    fn update(&mut self, mv: Move, child: &PvMoves) {
        let n = child.len;
        self.moves[1..=n].copy_from_slice(&child.moves[..n]);
        self.moves[0] = mv;
        self.len = n + 1;
    }

    fn assign(&mut self, moves: &[Move]) {
        let n = moves.len().min(MAX_PLY as usize);
        self.moves[..n].copy_from_slice(&moves[..n]);
        self.len = n;
    }
}

/// Which continuation history a stack entry points to: `[in check][capture][piece][to]`.
/// The default is the C++ sentinel `continuationHistory[0][0][NO_PIECE][0]`.
#[derive(Clone, Copy, Default)]
struct ContIdx {
    in_check: bool,
    capture: bool,
    pc: Piece,
    to: Square,
}

/// Which continuation-correction history a stack entry points to: `[piece][to]`.
#[derive(Clone, Copy, Default)]
struct CorrIdx {
    pc: Piece,
    to: Square,
}

/// Per-ply search state (C++ `Stack`). Zero/default-initialized like the C++ array.
#[derive(Clone, Copy, Default)]
struct Stack {
    continuation_history: ContIdx,
    continuation_correction_history: CorrIdx,
    ply: i32,
    current_move: Move,
    excluded_move: Move,
    static_eval: Value,
    stat_score: i32,
    move_count: i32,
    in_check: bool,
    tt_pv: bool,
    tt_hit: bool,
    follow_pv: bool,
    cutoff_cnt: i32,
    reduction: i32,
}

/// A move at the root, with its score history and PV (C++ `RootMove`). The
/// tablebase ranking sets `tb_rank` and `tb_score`.
#[derive(Clone)]
pub(crate) struct RootMove {
    effort: u64,
    score: Value,
    previous_score: Value,
    average_score: Value,
    mean_squared_score: Value,
    uci_score: Value,
    /// Root scores are exact unless flagged as a one-sided bound.
    inexact_lower: bool,
    inexact_upper: bool,
    previous_score_exact: bool,
    sel_depth: i32,
    pub(crate) tb_rank: i32,
    /// The score shown when the root is in the tablebases (C++ leaves it unset
    /// otherwise).
    pub(crate) tb_score: Value,
    pub(crate) pv: Vec<Move>,
    previous_pv: Vec<Move>,
}

impl RootMove {
    pub(crate) fn new(m: Move) -> RootMove {
        RootMove {
            effort: 0,
            score: -VALUE_INFINITE,
            previous_score: -VALUE_INFINITE,
            average_score: -VALUE_INFINITE,
            mean_squared_score: -VALUE_INFINITE * VALUE_INFINITE,
            uci_score: -VALUE_INFINITE,
            inexact_lower: false,
            inexact_upper: false,
            previous_score_exact: false,
            sel_depth: 0,
            tb_rank: 0,
            tb_score: 0,
            pv: vec![m],
            previous_pv: Vec::new(),
        }
    }

    fn is_inexact(&self) -> bool {
        self.inexact_lower || self.inexact_upper
    }

    fn is_exact_loss(&self) -> bool {
        self.score != -VALUE_INFINITE && is_loss(self.score) && !self.is_inexact()
    }

    fn unset_inexact(&mut self) {
        self.inexact_lower = false;
        self.inexact_upper = false;
    }

    /// Whether `self` sorts before `other`: descending score, then previous score
    /// (C++ `operator<`).
    fn less(&self, other: &RootMove) -> bool {
        if other.score != self.score {
            other.score < self.score
        } else {
            other.previous_score < self.previous_score
        }
    }

    /// Tries to find a ponder move in the TT when the PV has only the best move.
    fn extract_ponder_from_tt(&mut self, tt: &TranspositionTable, pos: &mut Position) -> bool {
        debug_assert!(self.pv.len() == 1 && self.pv[0] != Move::NONE);
        pos.do_move(self.pv[0]);
        if !pos.is_draw(1) {
            let (hit, data, _) = tt.probe(pos.key());
            if hit && MoveList::new(pos, GenType::Legal).contains(data.mv) {
                self.pv.push(data.mv);
            }
        }
        pos.undo_move(self.pv[0]);
        self.pv.len() > 1
    }
}

/// Stable sort of root moves in the C++ order (descending score, then previous score).
fn sort_root_moves(moves: &mut [RootMove]) {
    moves.sort_by(|a, b| {
        if a.less(b) {
            std::cmp::Ordering::Less
        } else if b.less(a) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
}

/// Strength limiting via a weaker move choice (C++ `Skill`). A `UCI_Elo` is mapped to
/// a level, anchored to the Stash engine.
struct Skill {
    level: f64,
    best: Move,
}

impl Skill {
    const LOWEST_ELO: i32 = 1320;
    const HIGHEST_ELO: i32 = 3190;

    fn new(skill_level: i32, uci_elo: i32) -> Skill {
        let level = if uci_elo != 0 {
            let e = f64::from(uci_elo - Self::LOWEST_ELO)
                / f64::from(Self::HIGHEST_ELO - Self::LOWEST_ELO);
            (((37.2473 * e - 40.8525) * e + 22.2943) * e - 0.311438).clamp(0.0, 19.0)
        } else {
            f64::from(skill_level)
        };
        Skill {
            level,
            best: Move::NONE,
        }
    }

    fn enabled(&self) -> bool {
        self.level < 20.0
    }

    fn time_to_pick(&self, depth: Depth) -> bool {
        depth == 1 + self.level as i32
    }

    /// Picks among the first `multi_pv` root moves with a level-dependent random
    /// penalty (idea by Heinz van Saanen).
    fn pick_best(&mut self, root_moves: &[RootMove], multi_pv: usize) -> Move {
        // Non-deterministic sequence, like the C++ (seeded once from the clock).
        static RNG: Mutex<Option<Prng>> = Mutex::new(None);
        let mut rng = RNG.lock().unwrap();
        let rng = rng.get_or_insert_with(|| {
            let millis = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(1, |d| d.as_millis() as u64);
            Prng::new(millis.max(1))
        });

        let mut top_score = root_moves[0].score;
        let mut min_score = root_moves[0].score;
        for rm in &root_moves[1..multi_pv] {
            top_score = top_score.max(rm.score);
            min_score = min_score.min(rm.score);
        }
        let delta = (top_score - min_score).min(PAWN_VALUE);
        let mut max_score = -VALUE_INFINITE;
        let weakness = 120.0 - 2.0 * self.level;

        // Add a deterministic term, bigger for weaker levels, and a random one.
        for rm in &root_moves[..multi_pv] {
            let random = (rng.rand() as u32) % (weakness as i32) as u32;
            let push = ((weakness * f64::from(top_score - rm.score)
                + f64::from(delta) * f64::from(random)) as i32)
                / 128;
            if rm.score + push >= max_score {
                max_score = rm.score + push;
                self.best = rm.pv[0];
            }
        }
        self.best
    }
}

// ---------------------------------------------------------------------------
// Value helpers
// ---------------------------------------------------------------------------

/// A draw score with a small random component, to avoid 3-fold blindness.
fn value_draw(nodes: u64) -> Value {
    VALUE_DRAW - 1 + (nodes & 0x2) as Value
}

/// Mate/TB scores as plies from the current position, for storing in the TT.
fn value_to_tt(v: Value, ply: i32) -> Value {
    if is_win(v) {
        v + ply
    } else if is_loss(v) {
        v - ply
    } else {
        v
    }
}

/// Inverse of [`value_to_tt`]. Mate/TB scores that the 50-move rule could invalidate
/// are downgraded to the highest non-TB score.
fn value_from_tt(v: Value, ply: i32, r50c: i32) -> Value {
    if !is_valid(v) {
        return VALUE_NONE;
    }
    if is_win(v) {
        if is_mate(v) && VALUE_MATE - v > 100 - r50c {
            return VALUE_TB_WIN_IN_MAX_PLY - 1;
        }
        if VALUE_TB - v > 100 - r50c {
            return VALUE_TB_WIN_IN_MAX_PLY - 1;
        }
        return v - ply;
    }
    if is_loss(v) {
        if is_mated(v) && VALUE_MATE + v > 100 - r50c {
            return VALUE_TB_LOSS_IN_MAX_PLY + 1;
        }
        if VALUE_TB + v > 100 - r50c {
            return VALUE_TB_LOSS_IN_MAX_PLY + 1;
        }
        return v + ply;
    }
    v
}

/// Adds the correction-history value to a raw static eval, staying out of TB range.
fn to_corrected_static_eval(v: Value, cv: i32) -> Value {
    (v + cv / 131072).clamp(VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1)
}

#[inline(always)]
fn has(b: Bound, mask: Bound) -> bool {
    b.0 & mask.0 != 0
}

/// Linear interpolation (C++ `interpolate`).
fn interpolate(x: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

/// [`interpolate`] with integer x values (the C++ instance with `i64`).
fn interpolate_i64(x: i64, x0: i64, x1: i64, y0: f64, y1: f64) -> f64 {
    y0 + (y1 - y0) * (x - x0) as f64 / (x1 - x0) as f64
}

// ---------------------------------------------------------------------------
// The searcher
// ---------------------------------------------------------------------------

struct Searcher<'a> {
    // Shared and long-lived.
    hist: &'a ThreadHistories,
    shared: &'a SharedHistories,
    tt: &'a TranspositionTable,
    tb: &'a Tablebases,
    /// How this search uses the tablebases, decided at the root.
    tb_config: TbConfig,
    network: &'a Network,
    control: &'a SearchControl,
    settings: &'a Settings,
    listener: &'a dyn SearchListener,
    reductions: &'a [i32; MAX_MOVES],
    acc_stack: &'a mut AccumulatorStack,
    caches: &'a mut AccumulatorCaches,
    /// The main thread's manager; `None` in helper threads.
    manager: Option<&'a mut SearchManager>,
    /// This thread's index (0 = main thread) and every thread's counters.
    thread_idx: usize,
    threads: &'a [ThreadCounters],

    // Per search.
    limits: Limits,
    root_moves: Vec<RootMove>,
    /// This thread's node count (published to `threads[thread_idx].nodes`).
    nodes: u64,
    sel_depth: i32,
    nmp_min_ply: i32,
    optimism: [Value; Color::NB],
    root_depth: Depth,
    root_delta: Value,
    pv_idx: usize,
    pv_last: usize,
    last_iteration_idx_pv: PvMoves,
    stack: Vec<Stack>,
    pv_table: Vec<PvMoves>,
}

impl<'a> Searcher<'a> {
    #[inline(always)]
    fn cont_hist(&self, idx: ContIdx) -> &'a PieceToHistory {
        &self.shared.continuation_history(idx.in_check, idx.capture)[idx.pc.index()][idx.to.index()]
    }

    #[inline(always)]
    fn cont_corr(&self, idx: CorrIdx) -> &'a PieceToCorrectionHistory {
        &self.hist.continuation_correction[idx.pc.index()][idx.to.index()]
    }

    fn evaluate(&mut self, pos: &Position) -> Value {
        let optimism = self.optimism[pos.side_to_move().index()];
        evaluate::evaluate(self.network, pos, self.acc_stack, self.caches, optimism)
    }

    fn is_main(&self) -> bool {
        self.thread_idx == 0
    }

    fn mgr(&self) -> &SearchManager {
        self.manager.as_deref().expect("main thread")
    }

    fn mgr_mut(&mut self) -> &mut SearchManager {
        self.manager.as_deref_mut().expect("main thread")
    }

    /// Nodes searched by all threads (C++ `ThreadPool::nodes_searched`).
    fn nodes_searched(&self) -> u64 {
        self.threads
            .iter()
            .map(|t| t.nodes.load(Ordering::Relaxed))
            .sum()
    }

    fn tb_hits(&self) -> u64 {
        self.threads
            .iter()
            .map(|t| t.tb_hits.load(Ordering::Relaxed))
            .sum()
    }

    /// Time used so far (main thread): wall clock, or all threads' nodes in
    /// nodes-as-time mode.
    fn elapsed(&self) -> i64 {
        self.mgr().tm.elapsed(|| self.nodes_searched())
    }

    fn reduction(&self, improving: bool, d: Depth, mn: i32, delta: i32) -> i32 {
        let reduction_scale = self.reductions[d as usize] * self.reductions[mn as usize];
        reduction_scale - delta * 577 / self.root_delta
            + i32::from(!improving) * reduction_scale * 197 / 512
            + 982
    }

    fn correction_value(&self, pos: &Position, ss: usize) -> i32 {
        let us = pos.side_to_move().index();
        let m = self.stack[ss - 1].current_move;
        let shared = self.shared;
        let pcv = shared.pawn_correction_entry(pos)[us].pawn.get();
        let micv = shared.minor_piece_correction_entry(pos)[us].minor.get();
        let wnpcv = shared.non_pawn_correction_entry(Color::WHITE, pos)[us]
            .non_pawn_white
            .get();
        let bnpcv = shared.non_pawn_correction_entry(Color::BLACK, pos)[us]
            .non_pawn_black
            .get();
        let cntcv = if m.is_ok() {
            let (pc, to) = (pos.piece_on(m.to_sq()).index(), m.to_sq().index());
            8761 * (self.cont_corr(self.stack[ss - 2].continuation_correction_history)[pc][to]
                .get()
                + self.cont_corr(self.stack[ss - 4].continuation_correction_history)[pc][to].get())
        } else {
            64049
        };
        15341 * pcv + 10569 * micv + 12906 * (wnpcv + bnpcv) + cntcv
    }

    fn update_correction_history(&self, pos: &Position, ss: usize, bonus: i32) {
        let m = self.stack[ss - 1].current_move;
        let us = pos.side_to_move().index();
        const NON_PAWN_WEIGHT: i32 = 186;
        let shared = self.shared;
        shared.pawn_correction_entry(pos)[us].pawn.update(bonus);
        shared.minor_piece_correction_entry(pos)[us]
            .minor
            .update(bonus * 150 / 128);
        shared.non_pawn_correction_entry(Color::WHITE, pos)[us]
            .non_pawn_white
            .update(bonus * NON_PAWN_WEIGHT / 128);
        shared.non_pawn_correction_entry(Color::BLACK, pos)[us]
            .non_pawn_black
            .update(bonus * NON_PAWN_WEIGHT / 128);

        if m.is_ok() {
            let to = m.to_sq();
            let pc = pos.piece_on(to);
            self.cont_corr(self.stack[ss - 2].continuation_correction_history)[pc.index()]
                [to.index()]
            .update(bonus * 130 / 128);
            self.cont_corr(self.stack[ss - 4].continuation_correction_history)[pc.index()]
                [to.index()]
            .update(bonus * 70 / 128);
        }
    }

    /// Detects shuffling moves, to limit search explosions (C++ #6447; untuned).
    fn is_shuffling(&self, mv: Move, ss: usize, pos: &Position) -> bool {
        if pos.capture_stage(mv) || pos.rule50_count() < 10 {
            return false;
        }
        if pos.st().plies_from_null < 6 || self.stack[ss].ply < 20 {
            return false;
        }
        mv.from_sq() == self.stack[ss - 2].current_move.to_sq()
            && self.stack[ss - 2].current_move.from_sq() == self.stack[ss - 4].current_move.to_sq()
    }

    /// Updates the continuation histories of the move pairs formed by the current move
    /// and the moves of previous plies.
    fn update_continuation_histories(&self, ss: usize, pc: Piece, to: Square, bonus: i32) {
        const BONUSES: [(usize, i32); 6] =
            [(1, 520), (2, 390), (3, 145), (4, 251), (5, 66), (6, 209)];
        // Multipliers for positive history consistency.
        const CMHC_MULTIPLIERS: [i32; 7] = [94, 103, 110, 106, 119, 126, 121];
        let mut positive_count = 0;

        for (i, weight) in BONUSES {
            // Only the first 2 when in check.
            if self.stack[ss].in_check && i > 2 {
                break;
            }
            if self.stack[ss - i].current_move.is_ok() {
                let entry = &self.cont_hist(self.stack[ss - i].continuation_history)[pc.index()]
                    [to.index()];
                if entry.get() > 0 {
                    positive_count += 1;
                }
                let multiplier = CMHC_MULTIPLIERS[positive_count];
                entry.update(bonus * weight * multiplier / 65536 + 73 * i32::from(i < 2));
            }
        }
    }

    fn update_quiet_histories(&self, pos: &Position, ss: usize, mv: Move, bonus: i32) {
        let us = pos.side_to_move().index();
        let raw = usize::from(mv.raw());
        self.hist.main[us][raw].update(bonus);

        let ply = self.stack[ss].ply;
        if (ply as usize) < LOW_PLY_HISTORY_SIZE {
            self.hist.low_ply[ply as usize][raw].update(bonus * 712 / 1024);
        }

        let pc = pos.moved_piece(mv);
        self.update_continuation_histories(ss, pc, mv.to_sq(), bonus * 750 / 1024);
        self.shared.pawn_entry(pos)[pc.index()][mv.to_sq().index()]
            .update(bonus * (if bonus > -4 { 1104 } else { 459 }) / 1024);
    }

    /// Updates stats at the end of `search` when a best move was found.
    #[allow(clippy::too_many_arguments)]
    fn update_all_stats(
        &self,
        pos: &Position,
        ss: usize,
        best_move: Move,
        prev_sq: Square,
        quiets_searched: &SearchedList,
        captures_searched: &SearchedList,
        depth: Depth,
        tt_move: Move,
        pv_node: bool,
    ) {
        let capture_history = &self.hist.capture;
        let moved_piece = pos.moved_piece(best_move);

        let mut bonus = (133 * depth - 81).min(1487)
            + 364 * i32::from(best_move == tt_move)
            + self.stack[ss - 1].stat_score / 28;
        let malus = (968 * depth - 235).min(2244);

        if !pv_node {
            // Unsigned in C++ (`bonus * u64(n) / 256`): a negative bonus wraps around,
            // which makes this a floor division.
            let n = (quiets_searched.len() + captures_searched.len()) as u64;
            bonus += ((bonus as u64).wrapping_mul(n) / 256) as i32;
        }

        if !pos.capture_stage(best_move) {
            self.update_quiet_histories(pos, ss, best_move, bonus * 899 / 1024);

            // Decrease stats for all non-best quiet moves.
            let mut actual_malus = malus * 1159 / 1024;
            for &mv in quiets_searched.iter() {
                actual_malus = actual_malus * 921 / 1024;
                self.update_quiet_histories(pos, ss, mv, -actual_malus);
            }
        } else {
            // Increase stats for the best move in case it was a capture.
            let captured = pos.piece_on(best_move.to_sq()).type_of();
            capture_history[moved_piece.index()][best_move.to_sq().index()][captured.index()]
                .update(bonus * 1427 / 1024);
        }

        // Extra penalty for a refuted quiet early move of the previous ply that wasn't
        // its TT move.
        let prev = &self.stack[ss - 1];
        if prev_sq != Square::NONE
            && prev.move_count == 1 + i32::from(prev.tt_hit)
            && pos.captured_piece() == Piece::NONE
        {
            self.update_continuation_histories(
                ss - 1,
                pos.piece_on(prev_sq),
                prev_sq,
                -malus * 713 / 1024,
            );
        }

        // Decrease stats for all non-best captures.
        for &mv in captures_searched.iter() {
            let pc = pos.moved_piece(mv);
            let captured = pos.piece_on(mv.to_sq()).type_of();
            capture_history[pc.index()][mv.to_sq().index()][captured.index()]
                .update(-malus * 1489 / 1024);
        }
    }

    // ---- making moves --------------------------------------------------------

    fn do_move(&mut self, pos: &mut Position, mv: Move, gives_check: bool, ss: usize) {
        let capture = pos.capture_stage(mv);
        self.nodes += 1;
        self.threads[self.thread_idx]
            .nodes
            .store(self.nodes, Ordering::Relaxed);
        let dirties = self.acc_stack.push();
        pos.do_move_dirty(mv, gives_check, dirties);
        let pc = dirties.dirty_piece.pc;

        let st = &mut self.stack[ss];
        st.current_move = mv;
        st.continuation_history = ContIdx {
            in_check: st.in_check,
            capture,
            pc,
            to: mv.to_sq(),
        };
        st.continuation_correction_history = CorrIdx { pc, to: mv.to_sq() };
    }

    fn do_null_move(&mut self, pos: &mut Position, ss: usize) {
        pos.do_null_move();
        let st = &mut self.stack[ss];
        st.current_move = Move::NULL;
        st.continuation_history = ContIdx::default();
        st.continuation_correction_history = CorrIdx::default();
    }

    fn undo_move(&mut self, pos: &mut Position, mv: Move) {
        pos.undo_move(mv);
        self.acc_stack.pop();
    }

    // ---- time ----------------------------------------------------------------

    /// Stops the search when out of time or nodes (C++ `SearchManager::check_time`).
    fn check_time(&mut self) {
        self.mgr_mut().calls_cnt -= 1;
        if self.mgr_mut().calls_cnt > 0 {
            return;
        }
        // With a node limit, check at least every 0.1% of the nodes.
        self.mgr_mut().calls_cnt = if self.limits.nodes != 0 {
            512.min((self.limits.nodes / 1024) as i32)
        } else {
            512
        };

        let elapsed = self.elapsed();

        // Print the debug statistics about once per second of search time.
        let tick = millis_since_start(self.limits.start_time) + elapsed;
        let last = LAST_INFO_TIME.load(Ordering::Relaxed);
        if tick - last >= 1000 {
            LAST_INFO_TIME.store(tick, Ordering::Relaxed);
            crate::misc::dbg_print();
        }

        // Don't stop pondering until the GUI says so.
        if self.control.pondering() {
            return;
        }

        if (self.limits.use_time_management()
            && (elapsed > self.mgr().tm.maximum() || self.mgr().stop_on_ponderhit))
            || (self.limits.movetime != 0 && elapsed >= self.limits.movetime)
            || (self.limits.nodes != 0 && self.nodes_searched() >= self.limits.nodes)
        {
            self.control.stop();
        }
    }

    // ---- output --------------------------------------------------------------

    /// Sends the PV lines of `root_moves` (the main thread's, or the best thread's at
    /// the end), with the node and TB-hit counts of all threads. With the root in
    /// the tablebases, shows TB scores and extends decisive PVs to the outcome,
    /// which may shorten or lengthen `root_moves`' PVs.
    fn output_pv(&self, pos: &mut Position, root_moves: &mut [RootMove], depth: Depth) {
        let nodes = self.nodes_searched();
        let multi_pv = (self.settings.multi_pv as usize).min(root_moves.len());
        let root_in_tb = self.tb_config.root_in_tb;
        let tb_hits = self.tb_hits()
            + if root_in_tb {
                root_moves.len() as u64
            } else {
                0
            };

        for (i, rm) in root_moves.iter_mut().enumerate().take(multi_pv) {
            let use_previous_score = rm.score == -VALUE_INFINITE;
            if depth == 1 && use_previous_score && i > 0 {
                continue;
            }

            let d = if use_previous_score {
                (depth - 1).max(1)
            } else {
                depth
            };
            let mut v = if use_previous_score {
                rm.previous_score
            } else {
                rm.uci_score
            };
            if v == -VALUE_INFINITE {
                v = VALUE_ZERO;
            }

            let is_tb_score = root_in_tb && !is_mate_or_mated(v);
            if is_tb_score {
                v = rm.tb_score;
            }

            // Possibly correct and extend the PV, and in exceptional cases v.
            // Previous PVs were already extended. Inexact flags mean an unreliable PV.
            if is_decisive(v)
                && !is_mate_or_mated(v)
                && !use_previous_score
                && (!rm.is_inexact() || is_tb_score)
            {
                v = self.syzygy_extend_pv(pos, rm, v, multi_pv);
            }

            let line = if use_previous_score {
                &rm.previous_pv
            } else {
                &rm.pv
            };
            let mut pv = String::new();
            for (k, &m) in line.iter().enumerate() {
                let sep = if k == 0 { "" } else { " " };
                write!(pv, "{sep}{}", uci_move(m, pos.is_chess960())).unwrap();
            }

            debug_assert!(!(rm.inexact_lower && rm.inexact_upper));
            // TB and previous scores are exact, even though their flags may say
            // otherwise.
            let bound = if is_tb_score || use_previous_score {
                ""
            } else if rm.inexact_lower {
                "lowerbound"
            } else if rm.inexact_upper {
                "upperbound"
            } else {
                ""
            };

            let time = self.mgr().tm.elapsed_time().max(1);
            self.listener.on_update_full(&InfoFull {
                depth: d,
                sel_depth: rm.sel_depth,
                multi_pv: i + 1,
                score: Score::new(v, pos),
                wdl: self.settings.show_wdl.then(|| wdl(v, pos)),
                bound,
                time_ms: time,
                nodes,
                nps: nodes * 1000 / time as u64,
                tb_hits,
                pv,
                hashfull: self.tt.hashfull(0),
            });
        }
    }

    /// Corrects and extends the PV of a move with a TB (not mate) score (C++
    /// `syzygy_extend_pv`): keeps the search PV as long as it is verified to keep
    /// the game outcome, truncates it after that, then extends it to mate with the
    /// top-ranked moves (a possible continuation, not a proven mating line).
    /// Returns the score, which is a draw in the exceptional case that the line
    /// reaches a 50-move draw.
    fn syzygy_extend_pv(
        &self,
        pos: &mut Position,
        root_move: &mut RootMove,
        mut v: Value,
        multi_pv: usize,
    ) -> Value {
        let start = Instant::now();
        let move_overhead = f64::from(self.settings.move_overhead);
        let rule50 = self.settings.syzygy.rule50;
        let limits = &self.limits;

        // Use at most move_overhead / 2 ms when time management is active (with
        // nodestime, the moves cost no time).
        let time_abort = || {
            limits.npmsec == 0
                && limits.use_time_management()
                && 2.0 * multi_pv as f64 * start.elapsed().as_secs_f64() * 1000.0 >= move_overhead
        };

        if time_abort() {
            return v;
        }

        let legal_root_moves = |pos: &Position| -> Vec<RootMove> {
            MoveList::new(pos, GenType::Legal)
                .iter()
                .map(|&m| RootMove::new(m))
                .collect()
        };

        // Step 0: make the root move; no correction allowed, as needed for MultiPV.
        pos.do_move(root_move.pv[0]);
        let mut ply = 1;

        // Step 1: walk the PV to the last position in the TB with the correct
        // decisive score.
        while ply < root_move.pv.len() {
            let pv_move = root_move.pv[ply];
            let mut legal = legal_root_moves(pos);
            let config =
                self.tb
                    .rank_root_moves(self.settings.syzygy, pos, &mut legal, false, &time_abort);
            let rank = legal
                .iter()
                .find(|rm| rm.pv[0] == pv_move)
                .expect("legal PV move")
                .tb_rank;
            if legal[0].tb_rank != rank {
                break;
            }

            ply += 1;
            pos.do_move(pv_move);

            // No repetitions or drawing moves along the PV in the TB regime.
            if config.root_in_tb
                && ((rule50 && pos.is_draw(ply as i32)) || pos.is_repetition(ply as i32))
            {
                pos.undo_move(pv_move);
                ply -= 1;
                break;
            }

            // The PV shown is validated and ends in the TB; if it can't be
            // validated in time, it isn't shown.
            if config.root_in_tb && time_abort() {
                break;
            }
        }

        // Keep the verified part of the PV.
        root_move.pv.truncate(ply);

        // Step 2: extend the PV to mate, as if exploring syzygy-tables.info with the
        // top-ranked moves (minimal DTZ); optimal mates only for simple endgames.
        while !(rule50 && pos.is_draw(0)) {
            if time_abort() {
                break;
            }

            // Break DTZ ties by restricting the opponent's mobility, without
            // giving the opponent a capture.
            let mut legal = legal_root_moves(pos);
            for rm in &mut legal {
                pos.do_move(rm.pv[0]);
                for &m_opp in MoveList::new(pos, GenType::Legal).iter() {
                    rm.tb_rank -= if pos.capture(m_opp) { 100 } else { 1 };
                }
                pos.undo_move(rm.pv[0]);
            }

            // Mate found.
            if legal.is_empty() {
                break;
            }

            // Sort by that rank (stable), breaking ties of the DTZ ranking below.
            legal.sort_by_key(|rm| std::cmp::Reverse(rm.tb_rank));

            // The winning side minimizes DTZ, the losing side maximizes it.
            let config =
                self.tb
                    .rank_root_moves(self.settings.syzygy, pos, &mut legal, true, &time_abort);

            // Without DTZ a mate might not be found: bail out.
            if !config.root_in_tb || config.cardinality > 0 {
                break;
            }

            let pv_move = legal[0].pv[0];
            root_move.pv.push(pv_move);
            pos.do_move(pv_move);
        }

        // A draw here is exceptional: it can't happen without the 50-move rule or in
        // engine play (with a winning score and correct TB play), but a position
        // reached with a non-optimal 50-move counter can be a 50-move draw that the
        // DTZ rounding can't always rank (e.g. 8/8/6k1/3B4/3K4/4N3/8/8 w - - 54 106).
        // The score then follows the PV. A TB loss score may still be shown if the
        // engine hasn't found a drawing move yet.
        if pos.is_draw(0) {
            v = VALUE_DRAW;
        }

        // Undo the PV moves.
        for &m in root_move.pv.iter().rev() {
            pos.undo_move(m);
        }

        // Report if the extension couldn't complete in time.
        if time_abort() {
            self.listener.on_info_string(
                "Syzygy based PV extension requires more time, increase Move Overhead as needed.",
            );
        }
        v
    }

    // ---- iterative deepening -------------------------------------------------

    /// Repeatedly searches with increasing depth until time runs out, the search is
    /// stopped, or the depth limit is reached. Returns whether the final PV was sent.
    fn iterative_deepening(&mut self, pos: &mut Position) -> bool {
        let mut last_best_move_pv: Vec<Move> = Vec::new();
        let mut last_best_move_depth: Depth = 0;
        let mut last_best_move_score = -VALUE_INFINITE;

        let mut best_value = -VALUE_INFINITE;
        let us = pos.side_to_move();
        let mut time_reduction = 1.0;
        let mut tot_best_move_changes = 0.0;
        let mut iter_idx = 0;

        // Stack with sentinels at ss-7..ss-1.
        let ss = STACK_OFFSET;
        self.stack = vec![Stack::default(); STACK_SIZE];
        for i in 1..=7 {
            self.stack[ss - i].static_eval = VALUE_NONE;
        }
        for i in 0..=(MAX_PLY as usize + 2) {
            self.stack[ss + i].ply = i as i32;
        }
        self.pv_table = vec![PvMoves::new(); STACK_SIZE + 1];

        if let Some(m) = self.manager.as_deref_mut() {
            m.iter_value = if m.best_previous_score == VALUE_INFINITE {
                [VALUE_ZERO; 4]
            } else {
                [m.best_previous_score; 4]
            };
        }

        let mut multi_pv = self.settings.multi_pv as usize;
        let mut skill = Skill::new(
            self.settings.skill_level,
            if self.settings.limit_strength {
                self.settings.elo
            } else {
                0
            },
        );

        // With a strength handicap, search several lines to choose a weaker move from.
        if skill.enabled() {
            multi_pv = multi_pv.max(4);
        }
        multi_pv = multi_pv.min(self.root_moves.len());

        let mut search_again_counter = 0;
        let mut uci_pv_sent = false;

        self.hist
            .low_ply
            .iter()
            .for_each(|row| row.iter().for_each(|s| s.set(102)));
        for side in self.hist.main.iter() {
            for s in side.iter().take(UINT_16_HISTORY_SIZE) {
                s.set(s.get() * 729 / 1024);
            }
        }

        while self.root_depth + 1 < MAX_PLY
            && !self.control.stopped()
            // Helper threads ignore the depth limit; they stop with the main thread.
            && !(self.limits.depth != 0 && self.is_main() && self.root_depth >= self.limits.depth)
        {
            self.root_depth += 1;

            // Age out the PV variability metric; new iteration.
            if self.is_main() {
                tot_best_move_changes /= 2.0;
                uci_pv_sent = false;
            }

            // Save the last iteration's scores before the first PV line is searched
            // and all the move scores except the (new) PV are set to -VALUE_INFINITE.
            for (i, rm) in self.root_moves.iter_mut().enumerate() {
                rm.previous_score = rm.score;
                rm.previous_pv = rm.pv.clone();
                rm.previous_score_exact = i < multi_pv;
            }

            let mut pv_first = 0;
            self.pv_last = 0;

            if !self.control.increase_depth() {
                search_again_counter += 1;
            }

            // MultiPV loop: a full root search for each PV line.
            self.pv_idx = 0;
            while self.pv_idx < multi_pv {
                let pv_idx = self.pv_idx;
                if pv_idx == self.pv_last {
                    pv_first = self.pv_last;
                    self.pv_last += 1;
                    while self.pv_last < self.root_moves.len() {
                        if self.root_moves[self.pv_last].tb_rank
                            != self.root_moves[pv_first].tb_rank
                        {
                            break;
                        }
                        self.pv_last += 1;
                    }
                }

                let previous_pv = self.root_moves[pv_idx].previous_pv.clone();
                self.last_iteration_idx_pv.assign(&previous_pv);

                // Reset seldepth for each depth and PV line.
                self.sel_depth = 0;

                // Aspiration window around the average score (thread index 0).
                let mut delta = 5
                    + (self.thread_idx % 8) as i32
                    + self.root_moves[pv_idx].mean_squared_score.abs() / 10193;
                let avg = self.root_moves[pv_idx].average_score;
                let mut alpha = (avg - delta).max(-VALUE_INFINITE);
                let mut beta = (avg + delta).min(VALUE_INFINITE);

                // Optimism from the root move's average score.
                self.optimism[us.index()] = 114 * avg / (avg.abs() + 85);
                self.optimism[(!us).index()] = -self.optimism[us.index()];

                // Widen the window progressively on fail high/low.
                let mut failed_high_cnt = 0;
                loop {
                    // Search a bit shallower after failing high, but at least one
                    // effective increment every four "search again" steps.
                    let adjusted_depth =
                        (self.root_depth - failed_high_cnt - 3 * (search_again_counter + 1) / 4)
                            .max(1);
                    self.root_delta = beta - alpha;
                    best_value = self.search::<ROOT>(pos, ss, alpha, beta, adjusted_depth, false);

                    // Bring the best move to the front, with a stable sort (all values
                    // but the PV ones are -VALUE_INFINITE).
                    let pv_last = self.pv_last;
                    sort_root_moves(&mut self.root_moves[pv_idx..pv_last]);

                    if self.control.stopped() {
                        break;
                    }

                    // Intermediate output on fail high/low, only above 10M nodes.
                    if self.is_main()
                        && multi_pv == 1
                        && (best_value <= alpha || best_value >= beta)
                        && self.nodes > NODES_LIMIT_OUTPUT
                    {
                        let mut rms = std::mem::take(&mut self.root_moves);
                        self.output_pv(pos, &mut rms, self.root_depth);
                        self.root_moves = rms;
                    }

                    if best_value <= alpha {
                        beta = alpha;
                        alpha = (best_value - delta).max(-VALUE_INFINITE);
                        failed_high_cnt = 0;
                        if let Some(m) = self.manager.as_deref_mut() {
                            m.stop_on_ponderhit = false;
                        }
                    } else if best_value >= beta {
                        alpha = (beta - delta).max(alpha);
                        beta = (best_value + delta).min(VALUE_INFINITE);
                        failed_high_cnt += 1;
                    } else {
                        break;
                    }

                    delta += 47 * delta / 128;
                    debug_assert!(alpha >= -VALUE_INFINITE && beta <= VALUE_INFINITE);
                }

                if self.control.stopped() && pv_idx != 0 {
                    // In MultiPV, don't let an aborted line spoil a proven loss score
                    // from an earlier line, and don't trust an exact loss from an
                    // aborted search.
                    let rms = &mut self.root_moves;
                    if (is_loss(rms[pv_idx - 1].score) && rms[pv_idx].less(&rms[pv_idx - 1]))
                        || rms[pv_idx].is_exact_loss()
                    {
                        if rms[pv_idx].previous_score != -VALUE_INFINITE
                            && rms[pv_idx].previous_score_exact
                            && rms[pv_idx].previous_score <= rms[pv_idx - 1].score
                        {
                            let rm = &mut rms[pv_idx];
                            rm.score = rm.previous_score;
                            rm.uci_score = rm.previous_score;
                            rm.previous_score = -VALUE_INFINITE;
                            rm.pv = rm.previous_pv.clone();
                            rm.unset_inexact();
                        } else {
                            if is_loss(rms[pv_idx - 1].score) {
                                let s = rms[pv_idx - 1].score;
                                let rm = &mut rms[pv_idx];
                                rm.score = s;
                                rm.uci_score = s;
                                rm.previous_score = -VALUE_INFINITE;
                                rm.pv.truncate(1);
                                rm.inexact_upper = true;
                            } else {
                                rms[pv_idx].inexact_upper = false;
                            }
                            rms[pv_idx].inexact_lower = !rms[pv_idx].inexact_upper;
                        }
                    }

                    // Mark all loss scores from partially searched moves as inexact.
                    for rm in &mut rms[pv_idx + 1..multi_pv] {
                        if rm.is_exact_loss() {
                            rm.inexact_lower = true;
                        }
                    }
                }

                // Sort the PV lines searched so far and update the GUI.
                sort_root_moves(&mut self.root_moves[pv_first..pv_idx + 1]);

                if self.is_main()
                    && !self.control.stopped()
                    && (pv_idx + 1 == multi_pv || self.nodes > NODES_LIMIT_OUTPUT)
                {
                    let mut rms = std::mem::take(&mut self.root_moves);
                    self.output_pv(pos, &mut rms, self.root_depth);
                    self.root_moves = rms;
                    uci_pv_sent = pv_idx + 1 == multi_pv;
                }

                if self.control.stopped() {
                    break;
                }
                self.pv_idx += 1;
            }

            let rm0 = &self.root_moves[0];
            let forgotten_mate = last_best_move_score != -VALUE_INFINITE
                && is_mate_or_mated(last_best_move_score)
                && (rm0.score.abs() < last_best_move_score.abs() || rm0.is_inexact());

            if !self.control.stopped() {
                if last_best_move_pv.is_empty() || last_best_move_pv[0] != rm0.pv[0] {
                    last_best_move_depth = self.root_depth;
                }
                // Don't replace (shorter) mate scores from a previous iteration.
                if !forgotten_mate {
                    last_best_move_pv = rm0.pv.clone();
                    last_best_move_score = rm0.score;
                }
            }

            let aborted_loss_search =
                self.control.stopped() && self.pv_idx == 0 && rm0.is_exact_loss();

            // An exact loss score from an aborted search can't be trusted, nor can a
            // search that lost a mate found earlier: roll back to the last best move.
            if aborted_loss_search || (rm0.score != -VALUE_INFINITE && forgotten_mate) {
                if !last_best_move_pv.is_empty() {
                    let first = last_best_move_pv[0];
                    if let Some(idx) = self.root_moves.iter().position(|rm| rm.pv[0] == first) {
                        self.root_moves[..=idx].rotate_right(1);
                    }
                    let rm = &mut self.root_moves[0];
                    rm.score = last_best_move_score;
                    rm.uci_score = last_best_move_score;
                    rm.pv = last_best_move_pv.clone();
                    rm.unset_inexact();
                    if self.is_main() {
                        uci_pv_sent = false;
                    }
                } else if aborted_loss_search {
                    // For an aborted depth-1 search, the loss score is inexact.
                    self.root_moves[0].inexact_lower = true;
                }
            }

            // Found a "mate in x" after a completed iteration?
            let rm0 = &self.root_moves[0];
            if self.limits.mate != 0
                && !self.control.stopped()
                && is_mate_or_mated(rm0.score)
                && VALUE_MATE - rm0.score.abs() <= 2 * self.limits.mate
            {
                self.control.stop();
            }

            if !self.is_main() {
                continue;
            }

            // With a strength handicap, pick a weaker move once the depth is reached.
            if skill.enabled() && skill.time_to_pick(self.root_depth) {
                skill.pick_best(&self.root_moves, multi_pv);
            }

            // Use part of the time gained from a previously stable move.
            for t in self.threads {
                tot_best_move_changes += t.best_move_changes.swap(0, Ordering::Relaxed) as f64;
            }

            // Time for another iteration? Can we stop now?
            if self.limits.use_time_management()
                && !self.control.stopped()
                && !self.mgr().stop_on_ponderhit
            {
                let rm0 = &self.root_moves[0];
                let nodes_effort = rm0.effort * 100000 / self.nodes.max(1);

                let falling_eval = ((11.48
                    + 2.30 * f64::from(self.mgr().best_previous_average_score - best_value)
                    + 1.1 * f64::from(self.mgr().iter_value[iter_idx] - best_value))
                    / 100.0)
                    .clamp(0.576, 1.728);

                // A best move stable over several iterations allows a time reduction.
                time_reduction = interpolate(
                    f64::from(self.root_depth - last_best_move_depth),
                    4.96,
                    18.79,
                    0.639,
                    1.712,
                )
                .clamp(0.629, 1.544);

                let reduction =
                    (1.468 + self.mgr().previous_time_reduction) / (2.284 * time_reduction);
                // One thread: threads.size() == 1.
                let best_move_instability =
                    1.077 + 2.229 * tot_best_move_changes / self.threads.len() as f64;
                let high_best_move_effort =
                    interpolate_i64(nodes_effort as i64, 75800, 104510, 0.969, 0.714)
                        .clamp(0.693, 0.838);

                let mut total_time = self.mgr().tm.optimum() as f64
                    * falling_eval
                    * reduction
                    * best_move_instability
                    * high_best_move_effort;

                // Cap the time to 0.5s with a single legal move.
                if self.root_moves.len() == 1 {
                    total_time = total_time.min(500.0);
                }

                let elapsed_time = self.elapsed();

                // Stop on exceeding total or maximum time, or when no better move can exist.
                if elapsed_time as f64 > total_time.min(self.mgr().tm.maximum() as f64)
                    || self.root_moves[multi_pv - 1].score >= mate_in(3)
                    || self.root_moves[0].score == mated_in(2)
                {
                    // While pondering, keep going until "ponderhit" or "stop".
                    if self.control.pondering() {
                        self.mgr_mut().stop_on_ponderhit = true;
                    } else {
                        self.control.stop();
                    }
                } else {
                    self.control.set_increase_depth(
                        self.control.pondering() || elapsed_time as f64 <= total_time * 0.50,
                    );
                }
            }

            self.mgr_mut().iter_value[iter_idx] = best_value;
            iter_idx = (iter_idx + 1) & 3;
        }

        if !self.is_main() {
            return false;
        }

        self.mgr_mut().previous_time_reduction = time_reduction;

        // With a strength handicap, swap the best PV line with the weaker one.
        if skill.enabled() {
            let best = if skill.best.is_some() {
                skill.best
            } else {
                skill.pick_best(&self.root_moves, multi_pv)
            };
            if let Some(i) = self.root_moves.iter().position(|rm| rm.pv[0] == best) {
                self.root_moves.swap(0, i);
            }
        }

        uci_pv_sent
    }

    // ---- main search ---------------------------------------------------------

    fn search<const NT: u8>(
        &mut self,
        pos: &mut Position,
        ss: usize,
        mut alpha: Value,
        mut beta: Value,
        mut depth: Depth,
        cut_node: bool,
    ) -> Value {
        let pv_node = NT != NON_PV;
        let root_node = NT == ROOT;
        let all_node = !(pv_node || cut_node);
        let seek_mate = self.root_depth >= 16 && self.root_moves[self.pv_idx].score.abs() >= 2000;

        // Dive into quiescence search at depth zero.
        if depth <= 0 {
            return if pv_node {
                self.qsearch::<PV>(pos, ss, alpha, beta)
            } else {
                self.qsearch::<NON_PV>(pos, ss, alpha, beta)
            };
        }

        // Limit the depth if extensions made it too large.
        depth = depth.min(MAX_PLY - 1);

        // Upcoming move that draws by repetition?
        if !root_node && alpha < VALUE_DRAW && pos.upcoming_repetition(self.stack[ss].ply) {
            alpha = value_draw(self.nodes);
            if alpha >= beta {
                return alpha;
            }
        }

        debug_assert!(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
        debug_assert!(pv_node || alpha == beta - 1);
        debug_assert!(0 < depth && depth < MAX_PLY);
        debug_assert!(!(pv_node && cut_node));

        let hist = self.hist;
        let shared = self.shared;
        let tt = self.tt;
        let mut captures_searched = SearchedList::new();
        let mut quiets_searched = SearchedList::new();

        // Step 1. Initialize node
        self.stack[ss].in_check = pos.checkers().any();
        let prior_capture = pos.captured_piece() != Piece::NONE;
        let us = pos.side_to_move();
        self.stack[ss].move_count = 0;
        let mut best_value = -VALUE_INFINITE;
        let mut max_value = VALUE_INFINITE;
        let ply = self.stack[ss].ply;

        self.stack[ss].follow_pv = root_node
            || (self.stack[ss - 1].follow_pv
                && ((ply - 1) as usize) < self.last_iteration_idx_pv.len
                && self.stack[ss - 1].current_move
                    == self.last_iteration_idx_pv.moves[(ply - 1) as usize]);

        // Check for the remaining time.
        if self.is_main() {
            self.check_time();
        }

        // selDepth counts from 1, ply from 0.
        if pv_node && self.sel_depth < ply + 1 {
            self.sel_depth = ply + 1;
        }

        if !root_node {
            // Step 2. Aborted search or immediate draw
            if self.control.stopped() || pos.is_draw(ply) || ply >= MAX_PLY {
                return if ply >= MAX_PLY && !self.stack[ss].in_check {
                    self.evaluate(pos)
                } else {
                    value_draw(self.nodes)
                };
            }

            // Step 3. Mate distance pruning: even mating at the next move scores at
            // most mate_in(ply + 1); if a shorter mate was already found above, this
            // node can't improve alpha (and conversely when being mated).
            alpha = mated_in(ply).max(alpha);
            beta = mate_in(ply + 1).min(beta);
            if alpha >= beta {
                return alpha;
            }
        }

        debug_assert!((0..MAX_PLY).contains(&ply));

        let prev_move = self.stack[ss - 1].current_move;
        let prev_sq = if prev_move.is_ok() {
            prev_move.to_sq()
        } else {
            Square::NONE
        };
        let mut best_move = Move::NONE;
        let prior_reduction = self.stack[ss - 1].reduction;
        self.stack[ss - 1].reduction = 0;
        self.stack[ss].stat_score = 0;
        self.stack[ss + 2].cutoff_cnt = 0;

        let correction_value = self.correction_value(pos, ss);

        // Step 4. Transposition table lookup
        let excluded_move = self.stack[ss].excluded_move;
        let pos_key = pos.key();
        let (tt_hit, mut tt_data, tt_writer) = tt.probe(pos_key);

        self.stack[ss].tt_hit = tt_hit;
        tt_data.mv = if root_node {
            self.root_moves[self.pv_idx].pv[0]
        } else if tt_hit {
            tt_data.mv
        } else {
            Move::NONE
        };
        tt_data.value = if tt_hit {
            value_from_tt(tt_data.value, ply, pos.rule50_count())
        } else {
            VALUE_NONE
        };
        self.stack[ss].tt_pv = if excluded_move.is_some() {
            self.stack[ss].tt_pv
        } else {
            pv_node || (tt_hit && tt_data.is_pv)
        };
        let tt_capture = tt_data.mv.is_some() && pos.capture_stage(tt_data.mv);

        // Step 5. Static evaluation of the position
        let mut unadjusted_static_eval = VALUE_NONE;
        let mut eval;

        if self.stack[ss].in_check {
            // Skip early pruning when in check.
            eval = self.stack[ss - 2].static_eval;
            self.stack[ss].static_eval = eval;
        } else if excluded_move.is_some() {
            eval = self.stack[ss].static_eval;
            unadjusted_static_eval = eval;
        } else if self.stack[ss].tt_hit {
            // Never assume anything about values stored in the TT.
            unadjusted_static_eval = tt_data.eval;
            if !is_valid(unadjusted_static_eval) {
                unadjusted_static_eval = self.evaluate(pos);
            }
            eval = to_corrected_static_eval(unadjusted_static_eval, correction_value);
            self.stack[ss].static_eval = eval;

            // The TT value can be a better position evaluation.
            if is_valid(tt_data.value)
                && has(
                    tt_data.bound,
                    if tt_data.value > eval {
                        Bound::LOWER
                    } else {
                        Bound::UPPER
                    },
                )
            {
                eval = tt_data.value;
            }
        } else {
            unadjusted_static_eval = self.evaluate(pos);
            eval = to_corrected_static_eval(unadjusted_static_eval, correction_value);
            self.stack[ss].static_eval = eval;

            // The static evaluation is saved as it was before correction.
            tt_writer.write(
                pos_key,
                VALUE_NONE,
                self.stack[ss].tt_pv,
                Bound::NONE,
                DEPTH_UNSEARCHED,
                Move::NONE,
                unadjusted_static_eval,
                tt.generation(),
            );
        }

        // improving: static eval better than at our previous move (going back past
        // in-check plies); opponentWorsening: better for us than at the last ply.
        let mut improving = self.stack[ss].static_eval > self.stack[ss - 2].static_eval;
        let opponent_worsening = self.stack[ss].static_eval > -self.stack[ss - 1].static_eval;

        // Hindsight adjustment of reductions based on the static evaluation difference.
        if prior_reduction >= 3 && !opponent_worsening {
            depth += 1;
        }
        if prior_reduction >= 2
            && depth >= 2
            && self.stack[ss].static_eval + self.stack[ss - 1].static_eval > 166
        {
            depth -= 1;
        }

        // Step 6. Early TT cutoff at non-PV nodes (always validating the TT value, as
        // entries can be racy).
        if !pv_node
            && excluded_move == Move::NONE
            && tt_data.depth > depth - i32::from(tt_data.value <= beta)
            && is_valid(tt_data.value)
            && has(
                tt_data.bound,
                if tt_data.value >= beta {
                    Bound::LOWER
                } else {
                    Bound::UPPER
                },
            )
            && (cut_node == (tt_data.value >= beta) || depth > 4)
        {
            // A quiet ttMove that fails high updates the move ordering heuristics.
            if tt_data.mv.is_some() && tt_data.value >= beta {
                if !tt_capture {
                    self.update_quiet_histories(pos, ss, tt_data.mv, (112 * depth).min(695));
                }
                // Extra penalty for early quiet moves of the previous ply.
                if prev_sq != Square::NONE && self.stack[ss - 1].move_count < 5 && !prior_capture {
                    self.update_continuation_histories(
                        ss - 1,
                        pos.piece_on(prev_sq),
                        prev_sq,
                        -2210,
                    );
                }
            }

            // Partial workaround for the graph history interaction problem: no TT
            // cutoffs at high rule-50 counts.
            if pos.rule50_count() < 96 {
                if depth >= 7
                    && tt_data.mv.is_some()
                    && pos.pseudo_legal(tt_data.mv)
                    && pos.legal(tt_data.mv)
                    && !is_decisive(tt_data.value)
                {
                    pos.do_move(tt_data.mv);
                    let next_pos_key = pos.key();
                    let (_, tt_data_next, _) = tt.probe(next_pos_key);
                    pos.undo_move(tt_data.mv);

                    // Check that the TT value after the TT move also gives a cutoff.
                    if !is_valid(tt_data_next.value) {
                        return tt_data.value;
                    }
                    if (tt_data.value >= beta) == (-tt_data_next.value >= beta) {
                        return tt_data.value;
                    }
                } else {
                    return tt_data.value;
                }
            }
        } else if !pv_node
            && excluded_move == Move::NONE
            && tt_data.depth > depth - i32::from(tt_data.value <= beta)
            && is_valid(tt_data.value)
            && tt_data.bound != Bound::EXACT
            && has(
                tt_data.bound,
                if tt_data.value >= beta {
                    Bound::UPPER
                } else {
                    Bound::LOWER
                },
            )
            && depth > 5
        {
            // No cutoff only because of the bound's direction: the entry is useless now.
            tt_writer.penalize(1);
        }

        // Step 7. Tablebases probe
        if !root_node && excluded_move == Move::NONE && self.tb_config.cardinality != 0 {
            let pieces_count = pos.count_both(PieceType::ALL);
            let cardinality = self.tb_config.cardinality;

            if pieces_count <= cardinality
                && (pieces_count < cardinality || depth >= self.tb_config.probe_depth)
                && pos.rule50_count() == 0
                && !pos.can_castle(CastlingRights::ANY)
            {
                let mut err = ProbeState::Ok;
                let wdl = self.tb.probe_wdl(pos, &mut err) as i32;

                // Force a time check on the next occasion.
                if let Some(m) = self.manager.as_deref_mut() {
                    m.calls_cnt = 0;
                }

                if err != ProbeState::Fail {
                    self.threads[self.thread_idx]
                        .tb_hits
                        .fetch_add(1, Ordering::Relaxed);

                    let draw_score = i32::from(self.tb_config.use_rule50);
                    let tb_value = VALUE_TB - ply;

                    // Scores in the range VALUE_TB to VALUE_TB_WIN_IN_MAX_PLY.
                    let (value, b) = if wdl < -draw_score {
                        (-tb_value, Bound::UPPER)
                    } else if wdl > draw_score {
                        (tb_value, Bound::LOWER)
                    } else {
                        (VALUE_DRAW + 2 * wdl * draw_score, Bound::EXACT)
                    };

                    let cutoff = if b == Bound::LOWER {
                        value >= beta
                    } else {
                        value <= alpha
                    };
                    if b == Bound::EXACT || cutoff {
                        tt_writer.write(
                            pos_key,
                            value_to_tt(value, ply),
                            self.stack[ss].tt_pv,
                            b,
                            (depth + 6).min(MAX_PLY - 1),
                            Move::NONE,
                            VALUE_NONE,
                            tt.generation(),
                        );
                        return value;
                    }

                    if pv_node {
                        if b == Bound::LOWER {
                            best_value = value;
                            alpha = alpha.max(best_value);
                        } else {
                            max_value = value;
                        }
                    }
                }
            }
        }

        let mut probcut_beta;
        let mut value;

        'moves_loop: {
            if self.stack[ss].in_check {
                break 'moves_loop;
            }

            // Use the static evaluation difference to improve quiet move ordering.
            if prev_move.is_ok() && !self.stack[ss - 1].in_check && !prior_capture {
                let eval_diff = (-(self.stack[ss - 1].static_eval + self.stack[ss].static_eval))
                    .clamp(-189, 194)
                    + 60;
                hist.main[(!us).index()][usize::from(prev_move.raw())].update(eval_diff * 11);
                if !tt_hit
                    && pos.piece_on(prev_sq).type_of() != PieceType::PAWN
                    && prev_move.type_of() != MoveType::Promotion
                {
                    shared.pawn_entry(pos)[pos.piece_on(prev_sq).index()][prev_sq.index()]
                        .update(eval_diff * 13);
                }
            }

            // Step 8. Razoring: if the eval is really low, return the qsearch value.
            if !pv_node && eval < alpha - 482 * depth * depth {
                return self.qsearch::<NON_PV>(pos, ss, alpha, beta);
            }

            // Step 9. Futility pruning: child node. The depth condition is important
            // for mate finding.
            if !self.stack[ss].tt_pv
                && depth < (if seek_mate { 6 } else { 19 })
                && eval >= beta
                && (tt_data.mv == Move::NONE || tt_capture)
                && !is_loss(beta)
                && !is_win(eval)
            {
                let mut futility_mult = (45 + depth * 4).min(85);
                futility_mult -= 20 * i32::from(!self.stack[ss].tt_hit);

                let futility_margin = futility_mult * depth
                    - (2789 * i32::from(improving) + 335 * i32::from(opponent_worsening))
                        * futility_mult
                        / 1024
                    + correction_value.abs() / 198435;

                if eval - futility_margin >= beta {
                    return (661 * beta + 363 * eval) / 1024;
                }
            }

            // Step 10. Null move search with verification search
            if cut_node
                && self.stack[ss].static_eval >= beta - 13 * depth - 47 * i32::from(improving) + 365
                && excluded_move == Move::NONE
                && pos.non_pawn_material(us) != 0
                && ply >= self.nmp_min_ply
                && beta >= -2000
            {
                debug_assert!(self.stack[ss - 1].current_move != Move::NULL);

                // Null move dynamic reduction based on depth.
                let r = 7 + depth / 3 + ((self.stack[ss].static_eval - beta) / 256).max(0);
                self.do_null_move(pos, ss);
                let null_value =
                    -self.search::<NON_PV>(pos, ss + 1, -beta, -beta + 1, depth - r, false);
                pos.undo_null_move();

                // Don't return unproven mate or TB scores.
                if null_value >= beta && !is_win(null_value) {
                    if self.nmp_min_ply != 0 || depth < 16 {
                        return null_value;
                    }

                    debug_assert_eq!(self.nmp_min_ply, 0, "recursive verification");

                    // Verification search at high depths, with null move pruning
                    // disabled until ply exceeds nmpMinPly.
                    self.nmp_min_ply = ply + 3 * (depth - r) / 4;
                    let v = self.search::<NON_PV>(pos, ss, beta - 1, beta, depth - r, false);
                    self.nmp_min_ply = 0;

                    if v >= beta {
                        return null_value;
                    }
                }
            }

            improving |= self.stack[ss].static_eval >= beta;

            // Step 11. Internal iterative reductions: reduce PV/cut nodes without a TT move.
            if !self.stack[ss].follow_pv && !all_node && depth >= 6 && tt_data.mv == Move::NONE {
                depth -= 1;
            }

            // Step 12. ProbCut: if a good capture and a reduced search beat beta by a
            // margin, prune the previous move.
            probcut_beta = beta + 241 - 64 * i32::from(improving);
            if depth >= 3
                && !is_decisive(beta)
                && !(is_valid(tt_data.value) && tt_data.value < probcut_beta)
            {
                debug_assert!(probcut_beta < VALUE_INFINITE && probcut_beta > beta);

                let mut mp = MovePicker::new_probcut(
                    pos,
                    tt_data.mv,
                    probcut_beta - self.stack[ss].static_eval,
                    &hist.capture,
                );
                let probcut_depth = depth - if improving { 5 } else { 3 };

                loop {
                    let mv = mp.next_move(pos);
                    if mv == Move::NONE {
                        break;
                    }
                    if mv == excluded_move || !pos.legal(mv) {
                        continue;
                    }
                    debug_assert!(pos.capture_stage(mv));

                    let gives_check = pos.gives_check(mv);
                    self.do_move(pos, mv, gives_check, ss);

                    // A preliminary qsearch to verify that the move holds.
                    value = -self.qsearch::<NON_PV>(pos, ss + 1, -probcut_beta, -probcut_beta + 1);

                    // If it held, the regular search.
                    if value >= probcut_beta && probcut_depth > 0 {
                        value = -self.search::<NON_PV>(
                            pos,
                            ss + 1,
                            -probcut_beta,
                            -probcut_beta + 1,
                            probcut_depth,
                            !cut_node,
                        );
                    }

                    self.undo_move(pos, mv);

                    if value >= probcut_beta {
                        tt_writer.write(
                            pos_key,
                            value_to_tt(value, ply),
                            self.stack[ss].tt_pv,
                            Bound::LOWER,
                            probcut_depth + 1,
                            mv,
                            unadjusted_static_eval,
                            tt.generation(),
                        );
                        if !is_decisive(value) {
                            return value - (probcut_beta - beta);
                        }
                    }
                }
            }
        }

        // moves_loop: when in check, search starts here.

        // Step 13. A small ProbCut idea
        probcut_beta = beta + 428;
        if has(tt_data.bound, Bound::LOWER)
            && tt_data.depth >= depth - 4
            && tt_data.value >= probcut_beta
            && !is_decisive(beta)
            && is_valid(tt_data.value)
            && !is_decisive(tt_data.value)
        {
            return probcut_beta;
        }

        let cont_hist: [&PieceToHistory; 6] =
            std::array::from_fn(|i| self.cont_hist(self.stack[ss - 1 - i].continuation_history));
        let mut mp = MovePicker::new(
            pos,
            tt_data.mv,
            depth,
            &hist.main,
            &hist.low_ply,
            &hist.capture,
            &cont_hist,
            shared,
            ply,
        );

        value = best_value;
        let mut move_count = 0;

        // Step 14. Loop through all pseudo-legal moves until none remain or a beta
        // cutoff occurs.
        loop {
            let mv = mp.next_move(pos);
            if mv == Move::NONE {
                break;
            }
            debug_assert!(mv.is_ok());

            if mv == excluded_move {
                continue;
            }

            if !pos.legal(mv) {
                continue;
            }

            // At the root, obey "searchmoves" and, in MultiPV, skip lines already
            // searched.
            if root_node
                && !self.root_moves[self.pv_idx..self.pv_last]
                    .iter()
                    .any(|rm| rm.pv[0] == mv)
            {
                continue;
            }

            move_count += 1;
            self.stack[ss].move_count = move_count;

            if root_node && self.is_main() && self.nodes > NODES_LIMIT_OUTPUT {
                self.listener.on_iter(&InfoIteration {
                    depth,
                    currmove: uci_move(mv, pos.is_chess960()).to_string(),
                    currmovenumber: move_count as usize + self.pv_idx,
                });
            }

            // No child PV unless this move gets a PV search (C++ sets it to nullptr).
            if pv_node {
                self.pv_table[ss + 1].len = 0;
            }

            let mut extension = 0;
            let capture = pos.capture_stage(mv);
            let moved_piece = pos.moved_piece(mv);
            let gives_check = pos.gives_check(mv);
            let to = mv.to_sq();

            // The new depth for this move.
            let mut new_depth = depth - 1;

            let delta = beta - alpha;
            let mut r = self.reduction(improving, depth, move_count, delta);

            // Increase the reduction for ttPv nodes.
            if self.stack[ss].tt_pv {
                r += 929;
            }

            // Step 15. Pruning at shallow depths. Depth conditions are important for
            // mate finding.
            if !root_node && pos.non_pawn_material(us) != 0 && !is_loss(best_value) {
                // Skip quiet moves if the move count exceeds the threshold.
                if move_count >= (3 + depth * depth) / (2 - i32::from(improving)) {
                    mp.skip_quiet_moves();
                }

                // Reduced depth of the next LMR search.
                let mut lmr_depth = new_depth - r / 1024;

                if capture || gives_check {
                    let captured_piece = pos.piece_on(to);
                    let capt_hist = hist.capture[moved_piece.index()][to.index()]
                        [captured_piece.type_of().index()]
                    .get();

                    // Futility pruning for captures.
                    if !gives_check && lmr_depth < 8 {
                        let futility_value = self.stack[ss].static_eval
                            + 234
                            + 247 * lmr_depth
                            + PIECE_VALUE[captured_piece.index()]
                            + 134 * capt_hist / 1024;
                        if futility_value <= alpha {
                            continue;
                        }
                    }

                    // SEE-based pruning for captures and checks, avoiding pruning
                    // sacrifices of our last piece for stalemate.
                    let margin = 177 * depth + capt_hist * 34 / 1024;
                    if (alpha >= VALUE_DRAW
                        || pos.non_pawn_material(us) != PIECE_VALUE[moved_piece.index()])
                        && !pos.see_ge(mv, -margin)
                    {
                        continue;
                    }
                } else if !self.stack[ss].follow_pv || !pv_node {
                    let d_index = depth.min(LMR_DIVISOR.len() as i32) as usize - 1;
                    let mut history = cont_hist[0][moved_piece.index()][to.index()].get()
                        + cont_hist[1][moved_piece.index()][to.index()].get()
                        + shared.pawn_entry(pos)[moved_piece.index()][to.index()].get();

                    // Continuation-history-based pruning.
                    if history < -4136 * depth {
                        continue;
                    }

                    history += 69 * hist.main[us.index()][usize::from(mv.raw())].get() / 32;
                    lmr_depth += history / LMR_DIVISOR[d_index];

                    let futility_value = self.stack[ss].static_eval
                        + 119 * lmr_depth
                        + 90 * i32::from(self.stack[ss].static_eval > alpha)
                        + 164;

                    // Futility pruning: parent node.
                    if !self.stack[ss].in_check && lmr_depth < 12 && futility_value <= alpha {
                        if best_value <= futility_value
                            && !is_decisive(best_value)
                            && !is_win(futility_value)
                        {
                            best_value = futility_value;
                        }
                        continue;
                    }

                    lmr_depth = lmr_depth.max(0);

                    // Prune moves with negative SEE.
                    if !pos.see_ge(mv, -23 * lmr_depth * lmr_depth) {
                        continue;
                    }
                }
            }

            // Step 16. Singular extensions: if the TT move fails high but all others
            // fail low on a lowered window, extend it ("only move"); otherwise prune
            // (multi-cut) or reduce it.
            if !root_node
                && mv == tt_data.mv
                && excluded_move == Move::NONE
                && depth >= 6 + i32::from(self.stack[ss].tt_pv)
                && is_valid(tt_data.value)
                && !is_decisive(tt_data.value)
                && has(tt_data.bound, Bound::LOWER)
                && tt_data.depth >= depth - 3
                && !self.is_shuffling(mv, ss, pos)
                && !seek_mate
            {
                let singular_beta = tt_data.value
                    - (59 + 66 * i32::from(self.stack[ss].tt_pv && !pv_node)) * depth / 63;
                let singular_depth = new_depth / 2;

                self.stack[ss].excluded_move = mv;
                value = self.search::<NON_PV>(
                    pos,
                    ss,
                    singular_beta - 1,
                    singular_beta,
                    singular_depth,
                    cut_node,
                );
                self.stack[ss].excluded_move = Move::NONE;

                if value < singular_beta {
                    let corr_val_adj = correction_value.abs() / 198368;
                    let ply_beyond_root = i32::from(ply > self.root_depth);
                    let double_margin = -2 + 204 * i32::from(pv_node)
                        - 152 * i32::from(!tt_capture)
                        - corr_val_adj
                        - 1175 * hist.tt_move.get() / 114178
                        - ply_beyond_root * 38;
                    let triple_margin = 70 + 279 * i32::from(pv_node)
                        - 188 * i32::from(!tt_capture)
                        + 81 * i32::from(self.stack[ss].tt_pv)
                        - corr_val_adj
                        - ply_beyond_root * 43;

                    extension = 1
                        + i32::from(value < singular_beta - double_margin)
                        + i32::from(value < singular_beta - triple_margin);
                    depth += 1;
                } else if value >= beta && !is_decisive(value) {
                    // Multi-cut: the TT move is expected to fail high, and without it a
                    // reduced search still fails high, so several moves do.
                    hist.tt_move.update(-421 - 110 * depth);

                    if !self.stack[ss].in_check && value > self.stack[ss].static_eval {
                        let bonus = ((value - self.stack[ss].static_eval) * singular_depth * 177
                            / 1024)
                            .clamp(-CORRECTION_HISTORY_LIMIT / 4, CORRECTION_HISTORY_LIMIT / 4);
                        self.update_correction_history(pos, ss, bonus);
                    }
                    return value;
                } else if tt_data.value >= beta || cut_node {
                    // Negative extension.
                    extension = -3;
                }
            }

            let node_count = if root_node { self.nodes } else { 0 };

            // Step 17. Make the move
            self.do_move(pos, mv, gives_check, ss);

            new_depth += extension;

            // Step 18. Late move reductions/extensions (LMR)

            // Decrease the reduction for ttPv nodes.
            if self.stack[ss].tt_pv {
                r -= 3023
                    + i32::from(pv_node) * 1004
                    + i32::from(tt_data.value > alpha) * 885
                    + i32::from(tt_data.depth >= depth) * (816 + i32::from(cut_node) * 940);
            }

            // Base reduction offset compensating for other tweaks.
            r += 697;
            r -= move_count * 65;
            r -= correction_value.abs() / 26310;

            if cut_node {
                r += 4026 + 933 * i32::from(tt_data.mv == Move::NONE);
            }

            if tt_capture {
                r += 1079;
            }

            // More reduction if the next ply had many fail highs.
            if self.stack[ss + 1].cutoff_cnt > 1 {
                r += 264
                    + 1095 * i32::from(self.stack[ss + 1].cutoff_cnt > 2)
                    + 1138 * i32::from(all_node);
            } else if mv == tt_data.mv {
                // The first picked move (the TT move) gets less reduction.
                r -= 2179;
            }

            self.stack[ss].stat_score = if capture {
                let captured = pos.captured_piece();
                873 * PIECE_VALUE[captured.index()] / 128
                    + hist.capture[moved_piece.index()][to.index()][captured.type_of().index()]
                        .get()
            } else {
                (2252 * hist.main[us.index()][usize::from(mv.raw())].get()
                    + 1126 * cont_hist[0][moved_piece.index()][to.index()].get()
                    + 1093 * cont_hist[1][moved_piece.index()][to.index()].get())
                    / 1024
            };

            // Decrease/increase the reduction for moves with a good/bad history.
            r -= self.stack[ss].stat_score * 439 / 4096;

            if !capture && !is_decisive(alpha) {
                r += 3 * (alpha - eval).clamp(-64, 96);
            }

            // Scale up reductions for expected ALL nodes.
            if all_node {
                r += r * 276 / (256 * depth + 268);
            }

            if depth >= 2 && move_count > 1 {
                // Cap the LMR depth at newDepth, but allow a small extension beyond it
                // when the reduction is negative.
                let d = 1.max((new_depth - r / 1024).min(new_depth + 2)) + i32::from(pv_node);

                self.stack[ss].reduction = new_depth - d;
                value = -self.search::<NON_PV>(pos, ss + 1, -(alpha + 1), -alpha, d, true);
                self.stack[ss].reduction = 0;

                // Full-depth search when the reduced search fails high, deeper or
                // shallower depending on the result.
                if value > alpha {
                    let do_deeper_search = d < new_depth && value > best_value + 53;
                    let do_shallower_search = value < best_value + 8;
                    new_depth += i32::from(do_deeper_search) - i32::from(do_shallower_search);

                    if new_depth > d {
                        value = -self.search::<NON_PV>(
                            pos,
                            ss + 1,
                            -(alpha + 1),
                            -alpha,
                            new_depth,
                            !cut_node,
                        );
                    }

                    // Post-LMR continuation history update.
                    self.update_continuation_histories(ss, moved_piece, to, 1334);
                }
            }
            // Step 19. Full-depth search when LMR is skipped
            else if !pv_node || move_count > 1 {
                // More reduction without a TT move.
                if tt_data.mv == Move::NONE {
                    r += 1127;
                }
                // If the expected reduction is high, reduce the search depth here.
                value = -self.search::<NON_PV>(
                    pos,
                    ss + 1,
                    -(alpha + 1),
                    -alpha,
                    new_depth - i32::from(r > 5234) - i32::from(r > 5487 && new_depth > 2),
                    !cut_node,
                );
            }

            // Step 20. At PV nodes, a full PV search on the first move or after a fail
            // high; otherwise let the parent fail low and try another move.
            if pv_node && (move_count == 1 || value > alpha) {
                self.pv_table[ss + 1].len = 0;

                // Extend the TT move when about to dive into qsearch.
                if mv == tt_data.mv
                    && ((is_valid(tt_data.value)
                        && is_decisive(tt_data.value)
                        && tt_data.depth > 0)
                        || tt_data.depth > 1)
                {
                    new_depth = new_depth.max(1);
                }

                value = -self.search::<PV>(pos, ss + 1, -beta, -alpha, new_depth, false);
            }

            // Step 21. Undo move
            self.undo_move(pos, mv);

            debug_assert!(value > -VALUE_INFINITE && value < VALUE_INFINITE);

            // Step 22. New best move? After a stop, the result can't be trusted:
            // return without updating the best move, PV or TT.
            if self.control.stopped() {
                return VALUE_ZERO;
            }

            if root_node {
                let pv_idx = self.pv_idx;
                let sel_depth = self.sel_depth;
                let nodes = self.nodes;
                let child_pv: Vec<Move> = self.pv_table[ss + 1].as_slice().to_vec();
                let rm = self
                    .root_moves
                    .iter_mut()
                    .find(|rm| rm.pv[0] == mv)
                    .expect("root move");

                rm.effort += nodes - node_count;

                let n = nodes - node_count;
                let e_prev = (rm.effort - n).max(1);

                // Exponential moving average parameters.
                const SCALE: u64 = 32;
                const CHI_NUMERATOR: u64 = 3;
                const CHI_DENOMINATOR: u64 = 2; // chi = 1.5
                const MIN_WEIGHT: u64 = 12; // 37.5%
                const MAX_WEIGHT: u64 = 24; // 75%

                let w = ((SCALE * n * CHI_DENOMINATOR)
                    / (n * CHI_DENOMINATOR + CHI_NUMERATOR * e_prev))
                    .clamp(MIN_WEIGHT, MAX_WEIGHT);
                let w_mss = w.min(16);
                let v2 = i64::from(value) * i64::from(value.abs());

                if rm.average_score == -VALUE_INFINITE {
                    rm.average_score = value;
                } else {
                    // C++: (value * w + averageScore * (Scale - w)) / Scale, in u64.
                    let s = (value as u64)
                        .wrapping_mul(w)
                        .wrapping_add((rm.average_score as u64).wrapping_mul(SCALE - w));
                    rm.average_score = (s / SCALE) as Value;
                }

                if rm.mean_squared_score == -VALUE_INFINITE * VALUE_INFINITE {
                    rm.mean_squared_score = value * value.abs();
                } else {
                    rm.mean_squared_score = ((v2 * w_mss as i64
                        + i64::from(rm.mean_squared_score) * (SCALE - w_mss) as i64)
                        / SCALE as i64) as Value;
                }

                // PV move or new best move?
                if move_count == 1 || value > alpha {
                    rm.score = value;
                    rm.uci_score = value;
                    rm.sel_depth = sel_depth;
                    rm.unset_inexact();

                    if value >= beta {
                        rm.inexact_lower = true;
                        rm.uci_score = beta;
                    } else if value <= alpha {
                        rm.inexact_upper = true;
                        rm.uci_score = alpha;
                    }

                    rm.pv.truncate(1);
                    rm.pv.extend_from_slice(&child_pv);

                    // Count best-move changes for time management (first PV line only).
                    if move_count > 1 && pv_idx == 0 {
                        self.threads[self.thread_idx]
                            .best_move_changes
                            .fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    // All other moves get the lowest score: the stable sort keeps their
                    // order, pushing the PV up.
                    rm.score = -VALUE_INFINITE;
                }
            }

            // An alternative move equal in value to the best move is sometimes
            // promoted, by pretending it just exceeds alpha.
            let inc = i32::from(
                value == best_value
                    && ply + 2 >= self.root_depth
                    && (self.nodes as i32 & 14) == 0
                    && !is_win(value.abs() + 1),
            );

            if value + inc > best_value {
                best_value = value;

                if value + inc > alpha {
                    best_move = mv;

                    // Update the PV, even on a fail high.
                    if pv_node && !root_node {
                        let (lo, hi) = self.pv_table.split_at_mut(ss + 1);
                        lo[ss].update(mv, &hi[0]);
                    }

                    if value >= beta {
                        self.stack[ss].cutoff_cnt += i32::from(extension < 2 || pv_node);
                        break; // Fail high
                    }

                    // Reduce other moves after finding at least one score improvement.
                    if depth > 3 && depth < 12 && !is_decisive(value) {
                        depth -= 3;
                    }

                    debug_assert!(depth > 0);
                    alpha = value; // Always alpha < beta
                }
            }

            // Remember moves worse than the best, to update their stats later.
            if mv != best_move && move_count as usize <= SEARCHEDLIST_CAPACITY {
                if capture {
                    captures_searched.push(mv);
                } else {
                    quiets_searched.push(mv);
                }
            }
        }

        // Step 23. Checkmate, stalemate, or update the best move's stats.

        // Adjust the best value for fail highs.
        if best_value >= beta && !is_decisive(best_value) && !is_decisive(alpha) {
            best_value = (best_value * depth + beta) / (depth + 1);
        }

        // No legal moves: mate or stalemate (or a fail low in a singular search).
        if move_count == 0 {
            best_value = if excluded_move.is_some() {
                alpha
            } else if self.stack[ss].in_check {
                mated_in(ply)
            } else {
                VALUE_DRAW
            };
        } else if best_move.is_some() {
            self.update_all_stats(
                pos,
                ss,
                best_move,
                prev_sq,
                &quiets_searched,
                &captures_searched,
                depth,
                tt_data.mv,
                pv_node,
            );
            if !pv_node {
                hist.tt_move
                    .update(if best_move == tt_data.mv { 918 } else { -747 });
            }
        } else if !prior_capture && prev_sq != Square::NONE {
            // Bonus for the prior quiet countermove that caused the fail low.
            let prev = self.stack[ss - 1];
            let mut bonus_scale = -241;
            bonus_scale -= prev.stat_score / 98;
            bonus_scale += (59 * depth).min(420);
            bonus_scale += 186 * i32::from(prev.move_count > 9);
            bonus_scale += 142
                * i32::from(
                    !self.stack[ss].in_check && best_value <= self.stack[ss].static_eval - 106,
                );
            bonus_scale += 159 * i32::from(!prev.in_check && best_value <= -prev.static_eval - 68);
            bonus_scale = bonus_scale.max(0);

            let scaled_bonus = (150 * depth - 85).min(1337) * bonus_scale;
            let prev_pc = pos.piece_on(prev_sq);

            self.update_continuation_histories(
                ss - 1,
                prev_pc,
                prev_sq,
                scaled_bonus * 263 / 16384,
            );
            hist.main[(!us).index()][usize::from(prev.current_move.raw())]
                .update(scaled_bonus * 215 / 32768);

            if prev_pc.type_of() != PieceType::PAWN
                && prev.current_move.type_of() != MoveType::Promotion
            {
                shared.pawn_entry(pos)[prev_pc.index()][prev_sq.index()]
                    .update(scaled_bonus * 324 / 8192);
            }
        } else if prior_capture && prev_sq != Square::NONE {
            // Bonus for the prior capture countermove that caused the fail low.
            let captured = pos.captured_piece();
            debug_assert!(captured != Piece::NONE);
            hist.capture[pos.piece_on(prev_sq).index()][prev_sq.index()]
                [captured.type_of().index()]
            .update(892);
        }

        if pv_node {
            best_value = best_value.min(max_value);
        }

        // Without a good move, if the previous position was ttPv, the opponent's last
        // move was probably good: add this position to the search tree.
        if best_value <= alpha {
            self.stack[ss].tt_pv = self.stack[ss].tt_pv || self.stack[ss - 1].tt_pv;
        }

        // Step 24. Write to the TT (static eval as it was before correction).
        if excluded_move == Move::NONE && !(root_node && self.pv_idx != 0) {
            let bound = if best_value >= beta {
                Bound::LOWER
            } else if pv_node && best_move.is_some() {
                Bound::EXACT
            } else {
                Bound::UPPER
            };
            let tt_depth = if move_count != 0 {
                depth
            } else {
                (depth + 6).min(MAX_PLY - 1)
            };
            tt_writer.write(
                pos_key,
                value_to_tt(best_value, ply),
                self.stack[ss].tt_pv,
                bound,
                tt_depth,
                best_move,
                unadjusted_static_eval,
                tt.generation(),
            );
        }

        // Adjust the correction history if the best move isn't a capture and the error
        // direction matches the bound.
        if !self.stack[ss].in_check
            && !(best_move.is_some() && pos.capture(best_move))
            && (best_value > self.stack[ss].static_eval) == best_move.is_some()
        {
            let bonus = ((best_value - self.stack[ss].static_eval)
                * depth
                * (if best_move.is_some() { 12 } else { 18 })
                / 128)
                .clamp(-CORRECTION_HISTORY_LIMIT / 4, CORRECTION_HISTORY_LIMIT / 4);
            self.update_correction_history(pos, ss, 1061 * bonus / 1024);
        }

        debug_assert!(-VALUE_INFINITE < best_value && best_value < VALUE_INFINITE);
        best_value
    }

    // ---- quiescence search ---------------------------------------------------

    /// Searches captures (or evasions) until the position is quiet, to fight the
    /// horizon effect. See <https://www.chessprogramming.org/Quiescence_Search>.
    fn qsearch<const NT: u8>(
        &mut self,
        pos: &mut Position,
        ss: usize,
        mut alpha: Value,
        beta: Value,
    ) -> Value {
        let pv_node = NT == PV;
        debug_assert!(alpha >= -VALUE_INFINITE && alpha < beta && beta <= VALUE_INFINITE);
        debug_assert!(pv_node || alpha == beta - 1);

        let ply = self.stack[ss].ply;

        // Upcoming move that draws by repetition?
        if alpha < VALUE_DRAW && pos.upcoming_repetition(ply) {
            alpha = value_draw(self.nodes);
            if alpha >= beta {
                return alpha;
            }
        }

        let hist = self.hist;
        let tt = self.tt;

        // Step 1. Initialize node
        if pv_node {
            // The child PV buffer starts empty, as the C++ frame-local one does.
            self.pv_table[ss + 1].len = 0;
            self.pv_table[ss].len = 0;
        }

        let mut best_move = Move::NONE;
        self.stack[ss].in_check = pos.checkers().any();
        let in_check = self.stack[ss].in_check;
        let mut move_count = 0;

        if pv_node && self.sel_depth < ply + 1 {
            self.sel_depth = ply + 1;
        }

        // Step 2. Immediate draw or maximum ply
        if pos.is_draw(ply) || ply >= MAX_PLY {
            return if ply >= MAX_PLY && !in_check {
                self.evaluate(pos)
            } else {
                VALUE_DRAW
            };
        }

        debug_assert!((0..MAX_PLY).contains(&ply));

        // Step 3. Transposition table lookup
        let pos_key = pos.key();
        let (tt_hit, mut tt_data, tt_writer) = tt.probe(pos_key);
        self.stack[ss].tt_hit = tt_hit;
        tt_data.mv = if tt_hit { tt_data.mv } else { Move::NONE };
        tt_data.value = if tt_hit {
            value_from_tt(tt_data.value, ply, pos.rule50_count())
        } else {
            VALUE_NONE
        };
        let pv_hit = tt_hit && tt_data.is_pv;

        // Early TT cutoff at non-PV nodes.
        if !pv_node
            && tt_data.depth >= DEPTH_QS
            && is_valid(tt_data.value)
            && has(
                tt_data.bound,
                if tt_data.value >= beta {
                    Bound::LOWER
                } else {
                    Bound::UPPER
                },
            )
        {
            return tt_data.value;
        }

        // Step 4. Static evaluation
        let mut unadjusted_static_eval = VALUE_NONE;
        let mut best_value;
        let futility_base;

        if in_check {
            best_value = -VALUE_INFINITE;
            futility_base = -VALUE_INFINITE;
        } else {
            let correction_value = self.correction_value(pos, ss);

            if tt_hit {
                // Never assume anything about values stored in the TT.
                unadjusted_static_eval = tt_data.eval;
                if !is_valid(unadjusted_static_eval) {
                    unadjusted_static_eval = self.evaluate(pos);
                }
                best_value = to_corrected_static_eval(unadjusted_static_eval, correction_value);
                self.stack[ss].static_eval = best_value;

                // The TT value can be a better position evaluation.
                if is_valid(tt_data.value)
                    && !is_decisive(tt_data.value)
                    && has(
                        tt_data.bound,
                        if tt_data.value > best_value {
                            Bound::LOWER
                        } else {
                            Bound::UPPER
                        },
                    )
                {
                    best_value = tt_data.value;
                }
            } else {
                unadjusted_static_eval = self.evaluate(pos);
                best_value = to_corrected_static_eval(unadjusted_static_eval, correction_value);
                self.stack[ss].static_eval = best_value;
            }

            // Stand pat: return immediately if the static value is at least beta.
            if best_value >= beta {
                if !is_decisive(best_value) {
                    best_value = (441 * best_value + 583 * beta) / 1024;
                }
                if !tt_hit {
                    tt_writer.write(
                        pos_key,
                        VALUE_NONE,
                        false,
                        Bound::LOWER,
                        DEPTH_UNSEARCHED,
                        Move::NONE,
                        unadjusted_static_eval,
                        tt.generation(),
                    );
                }
                return best_value;
            }

            if best_value > alpha {
                alpha = best_value;
            }

            futility_base = self.stack[ss].static_eval + 306;
        }

        let cont_hist: [&PieceToHistory; 1] =
            [self.cont_hist(self.stack[ss - 1].continuation_history)];
        let prev_move = self.stack[ss - 1].current_move;
        let prev_sq = if prev_move.is_ok() {
            prev_move.to_sq()
        } else {
            Square::NONE
        };

        // Captures, or evasions only when in check.
        let mut mp = MovePicker::new(
            pos,
            tt_data.mv,
            DEPTH_QS,
            &hist.main,
            &hist.low_ply,
            &hist.capture,
            &cont_hist,
            self.shared,
            ply,
        );

        // Step 5. Loop through all pseudo-legal moves until none remain or a beta
        // cutoff occurs.
        loop {
            let mv = mp.next_move(pos);
            if mv == Move::NONE {
                break;
            }
            debug_assert!(mv.is_ok());

            if !pos.legal(mv) {
                continue;
            }

            let gives_check = pos.gives_check(mv);
            let capture = pos.capture_stage(mv);

            move_count += 1;

            // Step 6. Pruning
            if !is_loss(best_value) {
                // Futility and move-count pruning.
                if !gives_check
                    && mv.to_sq() != prev_sq
                    && !is_loss(futility_base)
                    && mv.type_of() != MoveType::Promotion
                {
                    if move_count > 2 {
                        continue;
                    }

                    let futility_value =
                        futility_base + PIECE_VALUE[pos.piece_on(mv.to_sq()).index()];

                    // Static eval plus the captured piece's value far below alpha?
                    if futility_value <= alpha {
                        best_value = best_value.max(futility_value);
                        continue;
                    }

                    // Static exchange evaluation low enough?
                    if !pos.see_ge(mv, alpha - futility_base) {
                        best_value = best_value.max(alpha.min(futility_base));
                        continue;
                    }
                }

                // Skip non-captures.
                if !capture {
                    continue;
                }

                // Don't search moves with bad enough SEE values.
                if !pos.see_ge(mv, -74) {
                    continue;
                }
            }

            // Step 7. Make and search the move
            self.do_move(pos, mv, gives_check, ss);
            let value = -self.qsearch::<NT>(pos, ss + 1, -beta, -alpha);
            self.undo_move(pos, mv);

            debug_assert!(value > -VALUE_INFINITE && value < VALUE_INFINITE);

            // Step 8. New best move?
            if value > best_value {
                best_value = value;

                if value > alpha {
                    best_move = mv;

                    // Update the PV, even on a fail high.
                    if pv_node {
                        let (lo, hi) = self.pv_table.split_at_mut(ss + 1);
                        lo[ss].update(mv, &hi[0]);
                    }

                    if value < beta {
                        alpha = value;
                    } else {
                        break; // Fail high
                    }
                }
            }
        }

        // Step 9. Checkmate and stalemate
        if move_count == 0 {
            if in_check {
                debug_assert!(MoveList::new(pos, GenType::Legal).is_empty());
                return mated_in(ply);
            }

            // Only check for stalemate under specific conditions.
            let us = pos.side_to_move();
            if (pos.by_color_type(us, PieceType::PAWN).pawn_single_push(us) & !pos.pieces())
                .is_empty()
                && pos.non_pawn_material(us) == 0
                && pos.captured_piece().type_of() >= PieceType::KNIGHT
                && MoveList::new(pos, GenType::Legal).is_empty()
            {
                best_value = VALUE_DRAW;
            }
        }

        if !is_decisive(best_value) && best_value > beta {
            best_value = (462 * best_value + 562 * beta) / 1024;
        }

        // Step 10. Save to the TT (static eval as it was before correction).
        tt_writer.write(
            pos_key,
            value_to_tt(best_value, ply),
            pv_hit,
            if best_value >= beta {
                Bound::LOWER
            } else {
                Bound::UPPER
            },
            DEPTH_QS,
            best_move,
            unadjusted_static_eval,
            tt.generation(),
        );

        debug_assert!(-VALUE_INFINITE < best_value && best_value < VALUE_INFINITE);
        best_value
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// What every search thread shares during one search.
struct SearchContext<'a> {
    tt: &'a TranspositionTable,
    tablebases: &'a Tablebases,
    tb_config: TbConfig,
    shared: &'a SharedHistories,
    network: &'a Network,
    control: &'a SearchControl,
    settings: &'a Settings,
    listener: &'a dyn SearchListener,
    threads: &'a [ThreadCounters],
}

impl<'a> Searcher<'a> {
    /// A searcher for thread `thread_idx` (C++ `start_thinking` resetting a worker).
    fn new(
        ctx: &SearchContext<'a>,
        thread_idx: usize,
        worker: &'a mut Worker,
        manager: Option<&'a mut SearchManager>,
        limits: Limits,
        root_moves: Vec<RootMove>,
    ) -> Searcher<'a> {
        let Worker {
            histories,
            acc_stack,
            caches,
            reductions,
        } = worker;
        acc_stack.reset();
        Searcher {
            hist: histories,
            shared: ctx.shared,
            tt: ctx.tt,
            tb: ctx.tablebases,
            tb_config: ctx.tb_config,
            network: ctx.network,
            control: ctx.control,
            settings: ctx.settings,
            listener: ctx.listener,
            reductions,
            acc_stack,
            caches,
            manager,
            thread_idx,
            threads: ctx.threads,
            limits,
            root_moves,
            nodes: 0,
            sel_depth: 0,
            nmp_min_ply: 0,
            optimism: [VALUE_ZERO; Color::NB],
            root_depth: 0,
            root_delta: 0,
            pv_idx: 0,
            pv_last: 0,
            last_iteration_idx_pv: PvMoves::new(),
            stack: Vec::new(),
            pv_table: Vec::new(),
        }
    }
}

/// Picks the thread whose best move to play (C++ `ThreadPool::get_best_thread`):
/// votes weighted by score, preferring decisive scores (the shortest mate) and, on
/// equal votes, the longer PV. `results[i]` are thread `i`'s sorted root moves.
fn best_thread(results: &[&[RootMove]]) -> usize {
    let min_score = results.iter().map(|rms| rms[0].score).min().unwrap();
    let vote = |m: Move| -> i64 {
        results
            .iter()
            .filter(|rms| rms[0].pv[0] == m)
            .map(|rms| i64::from(rms[0].score - min_score + 14))
            .sum()
    };
    let decisive =
        |rm: &RootMove| rm.score != -VALUE_INFINITE && is_decisive(rm.score) && !rm.is_inexact();

    let mut best = 0;
    for (i, rms) in results.iter().enumerate() {
        let best_move = &results[best][0];
        let new_move = &rms[0];
        let (best_vote, new_vote) = (vote(best_move.pv[0]), vote(new_move.pv[0]));

        if decisive(best_move) {
            // Make sure to pick the shortest mate / TB conversion.
            if decisive(new_move) && new_move.score.abs() > best_move.score.abs() {
                best = i;
            }
        } else if decisive(new_move)
            || (!is_loss(new_move.score)
                && (new_vote > best_vote
                    || (new_vote == best_vote && new_move.pv.len() > best_move.pv.len())))
        {
            best = i;
        }
    }
    best
}

/// Runs a search with all threads of `state` and reports through the job's
/// listener (C++ `Worker::start_searching` of the main thread, which starts and
/// waits for the helpers). Called on the main search thread.
pub fn start_searching(job: SearchJob, state: &mut SearchThreads) {
    let SearchJob {
        mut pos,
        mut limits,
        root_moves,
        tt,
        tablebases,
        network,
        settings,
        control,
        listener,
    } = job;
    let SearchThreads {
        workers,
        manager,
        shared,
    } = state;

    // Rank the root moves by tablebase result when the root is in the tables
    // (C++ does this in start_thinking, before the search starts).
    let mut root_moves: Vec<RootMove> = root_moves.into_iter().map(RootMove::new).collect();
    let tb_config =
        tablebases.rank_root_moves(settings.syzygy, &mut pos, &mut root_moves, false, &|| false);

    let us = pos.side_to_move();
    let game_ply = pos.game_ply();
    let mut adjust = manager.original_time_adjust;
    manager
        .tm
        .init(&mut limits, us, game_ply, &settings, &mut adjust);
    manager.original_time_adjust = adjust;
    tt.new_search();
    listener.on_start();

    if root_moves.is_empty() {
        let v = if pos.checkers().any() {
            -VALUE_MATE
        } else {
            VALUE_DRAW
        };
        listener.on_update_no_moves(&InfoShort {
            depth: 0,
            score: Score::new(v, &pos),
        });
        listener.on_bestmove(&uci_move(Move::NONE, pos.is_chess960()).to_string(), "");
        return;
    }

    let counters: Vec<ThreadCounters> = workers.iter().map(|_| ThreadCounters::default()).collect();
    let ctx = SearchContext {
        tt: &tt,
        tablebases: &tablebases,
        tb_config,
        shared,
        network: &network.network,
        control: &control,
        settings: &settings,
        listener: &*listener,
        threads: &counters,
    };
    let (main_worker, helper_workers) = workers.split_first_mut().expect("at least one worker");

    std::thread::scope(|scope| {
        // The main thread starts the helpers, then searches itself.
        let helpers: Vec<_> = helper_workers
            .iter_mut()
            .enumerate()
            .map(|(i, worker)| {
                let (ctx, mut pos) = (&ctx, pos.clone());
                let (limits, root_moves) = (limits.clone(), root_moves.clone());
                std::thread::Builder::new()
                    .name(format!("search {}", i + 1))
                    .stack_size(SEARCH_STACK_SIZE)
                    .spawn_scoped(scope, move || {
                        let mut s = Searcher::new(ctx, i + 1, worker, None, limits, root_moves);
                        s.iterative_deepening(&mut pos);
                        (s.root_moves, s.root_depth)
                    })
                    .expect("failed to spawn a search thread")
            })
            .collect();

        let mut s = Searcher::new(&ctx, 0, main_worker, Some(manager), limits, root_moves);
        let mut uci_pv_sent = s.iterative_deepening(&mut pos);

        // At the depth limit, a ponder or infinite search must still wait for "stop"
        // or "ponderhit" before reporting.
        control.wait_while_pondering_or_infinite(s.limits.infinite);

        // Stop the helpers (also raising the flag if "ponderhit" just cleared
        // pondering), then wait for them.
        control.stop();
        let mut helper_results: Vec<(Vec<RootMove>, Depth)> = helpers
            .into_iter()
            .map(|h| h.join().expect("search thread panicked"))
            .collect();

        // In nodes-as-time mode, spend the searched nodes.
        if s.limits.npmsec != 0 {
            let spent = s.nodes_searched() as i64 - s.limits.inc[us.index()];
            s.mgr_mut().tm.advance_nodes_time(spent);
        }

        let skill = Skill::new(
            settings.skill_level,
            if settings.limit_strength {
                settings.elo
            } else {
                0
            },
        );
        let best = if s.limits.depth == 0 && !skill.enabled() {
            let mut all: Vec<&[RootMove]> = vec![&s.root_moves];
            all.extend(helper_results.iter().map(|(rms, _)| rms.as_slice()));
            best_thread(&all)
        } else {
            0
        };

        // The best thread's root moves and depth (moved out of the searcher).
        let (mut best_moves, best_depth) = if best == 0 {
            (std::mem::take(&mut s.root_moves), s.root_depth)
        } else {
            std::mem::take(&mut helper_results[best - 1])
        };

        let m = s.mgr_mut();
        m.best_previous_score = best_moves[0].score;
        m.best_previous_average_score = best_moves[0].average_score;

        if best_moves[0].pv.len() == 1 && best_moves[0].extract_ponder_from_tt(&tt, &mut pos) {
            uci_pv_sent = false;
        }

        // Send the PV if it changed since the last output, or came from a helper.
        if !uci_pv_sent || best != 0 {
            s.output_pv(&mut pos, &mut best_moves, best_depth);
        }

        let rm0 = &best_moves[0];
        let ponder = if rm0.pv.len() > 1 {
            uci_move(rm0.pv[1], pos.is_chess960()).to_string()
        } else {
            String::new()
        };
        let bestmove = uci_move(rm0.pv[0], pos.is_chess960()).to_string();
        listener.on_bestmove(&bestmove, &ponder);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rm(m: Move, score: Value, pv_len: usize) -> RootMove {
        let mut r = RootMove::new(m);
        r.score = score;
        r.pv.resize(pv_len, Move::NONE);
        r
    }

    #[test]
    fn best_thread_votes_like_stockfish() {
        let a = Move::new(Square::E2, Square::E4);
        let b = Move::new(Square::D2, Square::D4);

        // Votes: a = 0 + 14, b = (20 + 14) + (10 + 14): b wins, and of the threads
        // playing b the one with the longer PV.
        let t0 = [rm(a, 10, 3)];
        let t1 = [rm(b, 30, 3)];
        let t2 = [rm(b, 20, 5)];
        assert_eq!(best_thread(&[&t0, &t1, &t2]), 2);
        assert_eq!(best_thread(&[&t0]), 0);

        // An exact mate beats any vote; a shorter mate beats a longer one.
        let mate5 = [rm(a, mate_in(5), 2)];
        let mate3 = [rm(b, mate_in(3), 2)];
        assert_eq!(best_thread(&[&t1, &t2, &mate5]), 2);
        assert_eq!(best_thread(&[&mate5, &mate3, &t1]), 1);

        // An inexact (aborted) mate score isn't decisive: an exact longer mate wins.
        let mut inexact = rm(a, mate_in(3), 2);
        inexact.inexact_lower = true;
        let mate9 = [rm(b, mate_in(9), 2)];
        assert_eq!(best_thread(&[&[inexact], &mate9]), 1);

        // A proven (exact) loss is decisive, so it is trusted over a draw score; an
        // inexact one is not.
        let lost = [rm(b, mated_in(10), 9)];
        let draw = [rm(a, 0, 2)];
        assert_eq!(best_thread(&[&draw, &lost]), 1);
        let mut inexact_lost = rm(b, mated_in(10), 9);
        inexact_lost.inexact_upper = true;
        assert_eq!(best_thread(&[&draw, &[inexact_lost]]), 0);
    }

    #[test]
    fn value_tt_round_trip_and_rule50_downgrade() {
        for v in [0, 123, -456, mate_in(7), mated_in(9)] {
            assert_eq!(value_from_tt(value_to_tt(v, 5), 5, 0), v);
        }
        // A mate in 7 plies that the 50-move rule could prevent is downgraded.
        assert_eq!(
            value_from_tt(value_to_tt(mate_in(7), 0), 0, 95),
            VALUE_TB_WIN_IN_MAX_PLY - 1
        );
        assert_eq!(value_from_tt(VALUE_NONE, 3, 0), VALUE_NONE);
    }
}
