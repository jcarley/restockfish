// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! The engine facade the UCI layer talks to. Partial port of Stockfish `engine.h` /
//! `engine.cpp`: position handling, options and perft. Search, threads, the
//! transposition table, NNUE and tablebases aren't ported yet; their options are
//! registered with Stockfish's names, defaults and ranges but only store a value.

use std::thread::JoinHandle;

use crate::evaluate;
use crate::movegen::{GenType, MoveList};
use crate::search::{
    self, SEARCH_STACK_SIZE, SearchControl, SearchJob, SearchListener, SearchThreads,
};
use crate::tt::TranspositionTable;
use std::path::PathBuf;
use std::sync::Arc;

use crate::nnue::network::{LoadedNetwork, Network, load_file};
use crate::notation;
use crate::numa::NumaConfig;
use crate::perft::divide;
use crate::position::{Position, PositionSetError};
use crate::syzygy::{ProbeState, Tablebases, TbOptions};
use crate::types::{CastlingRights, Depth, MAX_MOVES, Move};
use crate::ucioption::{OptionsMap, SetOutcome, UciOption};

/// Maximum `Hash` size in MiB (64-bit builds).
pub const MAX_HASH_MB: i32 = 33_554_432;

pub use crate::nnue::network::EVAL_FILE_DEFAULT_NAME;

/// `UCI_Elo` range (C++ `Search::Skill::LowestElo/HighestElo`).
pub const LOWEST_ELO: i32 = 1320;
pub const HIGHEST_ELO: i32 = 3190;

/// Maximum `Threads`: at least 1024, or 4 per hardware thread.
pub fn max_threads() -> i32 {
    let hw = std::thread::available_parallelism().map_or(1, |n| n.get());
    1024.max(4 * hw as i32)
}

pub use crate::search::Limits;

/// Typed snapshot of the UCI options the search reads, refreshed whenever an option
/// changes (instead of looking options up by name in hot code).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    pub threads: i32,
    pub hash_mb: i32,
    pub ponder: bool,
    pub multi_pv: i32,
    pub skill_level: i32,
    pub move_overhead: i32,
    pub nodestime: i32,
    pub chess960: bool,
    pub limit_strength: bool,
    pub elo: i32,
    pub show_wdl: bool,
    /// `Syzygy50MoveRule`, `SyzygyProbeDepth` and `SyzygyProbeLimit`.
    pub syzygy: TbOptions,
}

impl Settings {
    pub fn from_options(o: &OptionsMap) -> Settings {
        Settings {
            threads: o.get("Threads").as_int(),
            hash_mb: o.get("Hash").as_int(),
            ponder: o.get("Ponder").as_bool(),
            multi_pv: o.get("MultiPV").as_int(),
            skill_level: o.get("Skill Level").as_int(),
            move_overhead: o.get("Move Overhead").as_int(),
            nodestime: o.get("nodestime").as_int(),
            chess960: o.get("UCI_Chess960").as_bool(),
            limit_strength: o.get("UCI_LimitStrength").as_bool(),
            elo: o.get("UCI_Elo").as_int(),
            show_wdl: o.get("UCI_ShowWDL").as_bool(),
            syzygy: TbOptions {
                rule50: o.get("Syzygy50MoveRule").as_bool(),
                probe_depth: o.get("SyzygyProbeDepth").as_int(),
                probe_limit: o.get("SyzygyProbeLimit").as_int(),
            },
        }
    }
}

pub struct Engine {
    pos: Position,
    options: OptionsMap,
    /// The loaded NNUE network and the `EvalFile` value it was loaded for.
    network: Option<(Arc<LoadedNetwork>, String)>,
    settings: Settings,
    /// Shared with the search thread(s); replaced (not mutated) on resize.
    tt: Arc<TranspositionTable>,
    control: Arc<SearchControl>,
    /// Search threads' state kept between searches; `None` means "build afresh and
    /// cleared at the next `go`" (new game, new network or thread count, C++
    /// `ThreadPool::set`/`clear`). While a search runs, the main search thread owns
    /// it and returns it when joined.
    search_state: Option<Box<SearchThreads>>,
    /// The running (or finished but not yet joined) search, if any.
    search_thread: Option<JoinHandle<Box<SearchThreads>>>,
    /// The Syzygy tables found on `SyzygyPath`; replaced (not mutated) when it
    /// changes or on a new game.
    tablebases: Arc<Tablebases>,
    /// The `NumaPolicy` configuration, and the node each search thread would be
    /// bound to (empty: unbound). Reported like C++; nothing is actually bound.
    numa: NumaConfig,
    bound_nodes: Vec<usize>,
}

impl Drop for Engine {
    /// Like C++ `~Engine`, waits for a running search (after `quit` stopped it).
    fn drop(&mut self) {
        self.wait_for_search_finished();
    }
}

impl Default for Engine {
    fn default() -> Self {
        Engine::new()
    }
}

impl Engine {
    pub fn new() -> Engine {
        let mut options = OptionsMap::new();
        options.add("Debug Log File", UciOption::string(""));
        options.add("NumaPolicy", UciOption::string("auto"));
        options.add("Threads", UciOption::spin(1, 1, max_threads()));
        options.add("Hash", UciOption::spin(16, 1, MAX_HASH_MB));
        options.add("Clear Hash", UciOption::button());
        options.add("Ponder", UciOption::check(false));
        options.add("MultiPV", UciOption::spin(1, 1, MAX_MOVES as i32));
        options.add("Skill Level", UciOption::spin(20, 0, 20));
        options.add("Move Overhead", UciOption::spin(10, 0, 5000));
        options.add("nodestime", UciOption::spin(0, 0, 10000));
        options.add("UCI_Chess960", UciOption::check(false));
        options.add("UCI_LimitStrength", UciOption::check(false));
        options.add(
            "UCI_Elo",
            UciOption::spin(LOWEST_ELO, LOWEST_ELO, HIGHEST_ELO),
        );
        options.add("UCI_ShowWDL", UciOption::check(false));
        options.add("SyzygyPath", UciOption::string(""));
        options.add("SyzygyProbeDepth", UciOption::spin(1, 1, 100));
        options.add("Syzygy50MoveRule", UciOption::check(true));
        options.add("SyzygyProbeLimit", UciOption::spin(7, 0, 7));
        options.add("EvalFile", UciOption::string(EVAL_FILE_DEFAULT_NAME));

        let mut engine = Engine {
            pos: Position::startpos(),
            settings: Settings::from_options(&options),
            options,
            network: None,
            tt: Arc::new(TranspositionTable::new(16)),
            control: Arc::default(),
            tablebases: Arc::new(Tablebases::empty()),
            numa: NumaConfig::system(),
            bound_nodes: Vec::new(),
            search_state: None,
            search_thread: None,
        };
        // C++ loads the default (embedded) network at startup; here it's read from the
        // current or binary directory if present. Loading is shared process-wide.
        engine.load_network(EVAL_FILE_DEFAULT_NAME);
        engine.set_tt_size(engine.settings.hash_mb as usize);
        engine
    }

    /// Resizes (and clears) the transposition table. Waits for a running search.
    pub fn set_tt_size(&mut self, mb: usize) {
        self.wait_for_search_finished();
        // A new table comes zeroed; one of the same size is just cleared.
        if self.tt.cluster_count() == TranspositionTable::clusters_for(mb) {
            self.tt.clear();
        } else {
            self.tt = Arc::new(TranspositionTable::new(mb));
        }
    }

    /// The threads that will search (C++ `thread_allocation_information_as_string`;
    /// threads are never bound to NUMA nodes here).
    pub fn thread_allocation_information(&self) -> String {
        let n = self.settings.threads;
        let mut s = format!("Using {n} thread{}", if n > 1 { "s" } else { "" });
        let binding = self.thread_binding_information();
        if !binding.is_empty() {
            s += &format!(" with NUMA node thread binding: {binding}");
        }
        s
    }

    /// Threads per NUMA node they would be bound to, e.g. `2/4:2/4`, or empty if
    /// unbound (C++ `thread_binding_information_as_string`).
    pub fn thread_binding_information(&self) -> String {
        self.numa.binding_information(&self.bound_nodes)
    }

    /// The processors available (C++ `numa_config_information_as_string`).
    pub fn numa_config_information(&self) -> String {
        format!("Available processors: {}", self.available_processors())
    }

    /// The NUMA nodes' processors, e.g. `0-9` (C++ `get_numa_config_as_string`).
    pub fn available_processors(&self) -> String {
        self.numa.to_string()
    }

    /// New threads (built at the next `go`), their would-be NUMA binding, and a
    /// cleared hash table (C++ `resize_threads`).
    fn resize_threads(&mut self) {
        self.wait_for_search_finished();
        self.search_state = None;
        let policy = self.options.get("NumaPolicy").as_str().to_string();
        self.bound_nodes = self
            .numa
            .bound_nodes(&policy, self.settings.threads as usize);
        self.set_tt_size(self.settings.hash_mb as usize);
    }

    /// Hash table occupation in per mille, counting entries up to `max_age` searches old.
    pub fn hashfull(&self, max_age: i32) -> i32 {
        self.tt.hashfull(max_age)
    }

    /// The `EvalFile` setting, or the default network name if it's empty.
    fn eval_file(&self) -> String {
        let name = self.options.get("EvalFile").as_str();
        if name.is_empty() {
            EVAL_FILE_DEFAULT_NAME.to_string()
        } else {
            name.to_string()
        }
    }

    /// Loads network `name` unless it's already the loaded one: the default network
    /// from the binary if embedded, otherwise from the current directory and then the
    /// binary's directory (C++ `Network::load`). On failure the
    /// previously loaded network, if any, stays loaded.
    fn load_network(&mut self, name: &str) {
        if self
            .network
            .as_ref()
            .is_some_and(|(_, loaded)| loaded == name)
        {
            return;
        }
        let binary_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()));
        let mut candidates =
            std::iter::once(PathBuf::from(name)).chain(binary_dir.map(|d| d.join(name)));
        // Like C++, the default network comes from the binary if it was embedded, and
        // only otherwise from disk.
        let embedded = if name == EVAL_FILE_DEFAULT_NAME {
            crate::nnue::network::embedded()
        } else {
            None
        };
        if let Some(net) = embedded.or_else(|| candidates.find_map(|path| load_file(&path))) {
            self.wait_for_search_finished();
            self.network = Some((net, name.to_string()));
            // C++ `load_network` clears the threads (caches hold network weights).
            self.search_state = None;
        }
    }

    /// Makes sure the network named by `EvalFile` is loaded (C++ `verify_network`).
    /// Returns the lines to report as `info string`: the network summary on success,
    /// or C++'s ERROR block on failure, after which the engine must exit.
    pub fn verify_network(&mut self) -> Result<Vec<String>, Vec<String>> {
        let name = self.eval_file();
        self.load_network(&name);

        match &self.network {
            Some((net, loaded)) if *loaded == name => Ok(vec![
                format!(
                    "NNUE evaluation using {name} ({}MiB, {})",
                    net.network.size_mib(),
                    Network::architecture_string()
                ),
            ]
            .into_iter()
            .chain((1..=self.numa.num_nodes()).map(|i| format!("Network replica {i}: Local memory.")))
            .collect()),
            _ => Err(vec![
                "ERROR: Network evaluation parameters compatible with the engine must be available.".to_string(),
                format!("ERROR: The network file {name} was not loaded successfully."),
                "ERROR: The UCI option EvalFile might need to specify the full path, including the directory name, to the network file.".to_string(),
                format!("ERROR: The default net can be downloaded from: https://tests.stockfishchess.org/api/nn/{EVAL_FILE_DEFAULT_NAME}"),
                "ERROR: The engine will be terminated now.".to_string(),
            ]),
        }
    }

    /// Writes the loaded network to `filename` (C++ `Network::save` via `export_net`).
    /// Without a filename, only the default network may be saved, under its own name.
    /// Returns the message to print.
    pub fn export_network(&mut self, filename: Option<&str>) -> String {
        // C++ has the default network loaded from startup; here it's loaded lazily.
        let name = self.eval_file();
        self.load_network(&name);

        let Some((net, loaded)) = &self.network else {
            return "Failed to export a net. No network file is currently loaded. \
                    Please load a network file first."
                .to_string();
        };
        if filename.is_none() && loaded != EVAL_FILE_DEFAULT_NAME {
            return "Failed to export a net. A non-embedded net can only be saved if the \
                    filename is specified"
                .to_string();
        }

        let path = filename.unwrap_or(EVAL_FILE_DEFAULT_NAME);
        match std::fs::write(path, net.network.to_bytes(&net.description)) {
            Ok(()) => format!("Network saved successfully to {path}"),
            Err(_) => "Failed to export a net".to_string(),
        }
    }

    /// The `eval` trace for the current position (set up afresh from its FEN, like
    /// C++). Call [`Engine::verify_network`] first.
    pub fn trace_eval(&self) -> String {
        let (network, _) = self.network.as_ref().expect("verify_network succeeded");
        let pos = Position::from_fen(&self.pos.fen(), self.chess960())
            .expect("current position is valid");
        evaluate::trace(&pos, &network.network)
    }

    pub fn options(&self) -> &OptionsMap {
        &self.options
    }

    /// The `UCI_Chess960` setting, applied when a position is set up. Moves are always
    /// formatted with the flag of the position that produced them.
    pub fn chess960(&self) -> bool {
        self.settings.chess960
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Handles the arguments of a UCI `setoption` command. Returns a message for the
    /// GUI, if any: `No such option: <name>`, or an `info string` C++ prints.
    pub fn setoption(&mut self, args: &str) -> Option<String> {
        self.setoption_reporting(args).0
    }

    /// [`Engine::setoption`], also returning the name of the option that was set (its
    /// registered spelling), if one was. Effects outside the engine, like the
    /// `Debug Log File`, are up to the caller.
    pub fn setoption_reporting(&mut self, args: &str) -> (Option<String>, Option<String>) {
        match self.options.setoption(args) {
            SetOutcome::NoSuchOption(name) => (Some(format!("No such option: {name}")), None),
            SetOutcome::Changed(name) => (self.apply_option(&name), Some(name)),
            SetOutcome::Rejected => (None, None),
        }
    }

    /// Applies the side effects of option `name` having been set; returns a message.
    fn apply_option(&mut self, name: &str) -> Option<String> {
        self.settings = Settings::from_options(&self.options);
        // `Debug Log File` concerns the I/O, so the caller handles it.
        match name {
            "EvalFile" => {
                let file = self.eval_file();
                self.load_network(&file);
                None
            }
            "Hash" => {
                self.set_tt_size(self.settings.hash_mb as usize);
                None
            }
            // C++ reports the new thread allocation.
            "Threads" => {
                self.resize_threads();
                Some(format!(
                    "info string {}",
                    self.thread_allocation_information()
                ))
            }
            "NumaPolicy" => {
                let value = self.options.get("NumaPolicy").as_str().to_string();
                let Some(numa) = NumaConfig::from_option(&value) else {
                    return Some(format!(
                        "info string NumaPolicy: invalid value '{value}', keeping previous config."
                    ));
                };
                self.numa = numa;
                self.resize_threads();
                Some(format!(
                    "info string {}\ninfo string {}",
                    self.numa_config_information(),
                    self.thread_allocation_information()
                ))
            }
            "Clear Hash" => self.search_clear(),
            "SyzygyPath" => self.init_tablebases(),
            _ => None,
        }
    }

    /// Sets the position from a FEN and a list of moves in UCI notation.
    pub fn set_position(&mut self, fen: &str, moves: &[&str]) -> Result<(), PositionSetError> {
        let mut pos = Position::from_fen(fen, self.chess960())?;
        for mv in moves {
            let m = notation::to_move(&pos, mv);
            if m == Move::NONE {
                return Err(PositionSetError(format!("Illegal move: {mv}")));
            }
            pos.do_move(m);
        }
        self.pos = pos;
        Ok(())
    }

    pub fn position(&self) -> &Position {
        &self.pos
    }

    /// Mirrors the position with colors swapped (debug command). History is dropped.
    pub fn flip(&mut self) -> Result<(), PositionSetError> {
        self.pos = self.pos.flip()?;
        Ok(())
    }

    /// Per-move perft counts for the current position, with each move already in UCI
    /// notation. Like C++, the position is set up afresh from its FEN using the current
    /// `UCI_Chess960` setting (which also decides the castling notation).
    pub fn perft(&self, depth: Depth) -> Result<Vec<(String, u64)>, PositionSetError> {
        let mut pos = Position::from_fen(&self.pos.fen(), self.chess960())?;
        let chess960 = pos.is_chess960();
        Ok(divide(&mut pos, depth)
            .into_iter()
            .map(|(m, n)| (notation::uci_move(m, chess960).to_string(), n))
            .collect())
    }

    /// Starts searching the current position in the background (C++ `Engine::go` /
    /// `ThreadPool::start_thinking`) and returns immediately. Output goes to
    /// `listener`. A previous search is waited for first. Call
    /// [`Engine::verify_network`] beforehand.
    pub fn go(&mut self, limits: Limits, listener: Arc<dyn SearchListener>) {
        debug_assert_eq!(limits.perft, 0);
        self.wait_for_search_finished();
        self.control.start(limits.ponder_mode);

        // `searchmoves` restricts the root moves; if none are usable, all legal moves.
        let mut root_moves: Vec<Move> = limits
            .searchmoves
            .iter()
            .map(|uci_move| notation::to_move(&self.pos, uci_move))
            .filter(|&m| m != Move::NONE)
            .collect();
        if root_moves.is_empty() {
            root_moves = MoveList::new(&self.pos, GenType::Legal).to_vec();
        }

        let (network, _) = self.network.as_ref().expect("verify_network succeeded");
        let network = Arc::clone(network);
        let threads = self.settings.threads as usize;
        let mut state = self
            .search_state
            .take()
            .unwrap_or_else(|| Box::new(SearchThreads::new(threads, &network.network)));
        state.manager.start();

        let job = SearchJob {
            pos: self.pos.clone(),
            limits,
            root_moves,
            tt: Arc::clone(&self.tt),
            tablebases: Arc::clone(&self.tablebases),
            network,
            settings: self.settings.clone(),
            control: Arc::clone(&self.control),
            listener,
        };
        let handle = std::thread::Builder::new()
            .name("search".into())
            .stack_size(SEARCH_STACK_SIZE)
            .spawn(move || {
                search::start_searching(job, &mut state);
                state
            })
            .expect("failed to spawn the search thread");
        self.search_thread = Some(handle);
    }

    /// Asks a running search to stop; it then reports its best move.
    pub fn stop(&self) {
        self.control.stop();
    }

    /// `ponderhit`: the opponent played the expected move; stop pondering.
    pub fn ponderhit(&self) {
        self.control.ponderhit();
    }

    /// Blocks until the current search, if any, has finished.
    pub fn wait_for_search_finished(&mut self) {
        if let Some(handle) = self.search_thread.take() {
            self.search_state = Some(handle.join().expect("search thread panicked"));
        }
    }

    /// `ucinewgame` / `Clear Hash`: waits for the search, then clears the
    /// transposition table, histories, caches and time-management state.
    ///
    /// Like C++, this also reloads the tablebases (releasing their mapped files),
    /// which reports the tables found again; that line is returned.
    pub fn search_clear(&mut self) -> Option<String> {
        self.wait_for_search_finished();
        self.tt.clear();
        self.search_state = None;
        self.init_tablebases()
    }

    /// Finds the tablebases on `SyzygyPath` (C++ `Tablebases::init`). Returns the
    /// `info string` with the tables found, if a path is set.
    fn init_tablebases(&mut self) -> Option<String> {
        self.wait_for_search_finished();
        let path = self.options.get("SyzygyPath").as_str().to_string();
        let (tablebases, info) = Tablebases::init(&path);
        self.tablebases = Arc::new(tablebases);
        info
    }

    /// The tablebase lines of the `d` command: the WDL and DTZ probe results (and
    /// probe states) of the current position, when tables cover it.
    pub fn tablebase_lines(&self) -> Option<String> {
        let tb = &self.tablebases;
        if tb.max_cardinality < self.pos.pieces().count() as i32
            || self.pos.can_castle(CastlingRights::ANY)
        {
            return None;
        }
        // Like C++, probe a fresh copy of the position (no move history).
        let mut p = Position::from_fen(&self.pos.fen(), self.pos.is_chess960()).ok()?;
        let (mut s1, mut s2) = (ProbeState::Ok, ProbeState::Ok);
        let wdl = tb.probe_wdl(&mut p, &mut s1);
        let dtz = tb.probe_dtz(&mut p, &mut s2);
        Some(format!(
            "Tablebases WDL: {:>4} ({})\nTablebases DTZ: {dtz:>4} ({})",
            wdl as i32, s1 as i32, s2 as i32
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::START_FEN;
    use std::sync::Mutex;

    #[test]
    fn registers_stockfish_options_in_order() {
        let e = Engine::new();
        let listing = e.options().to_string();
        let names: Vec<&str> = listing
            .lines()
            .skip(1)
            .map(|l| {
                l.trim_start_matches("option name ")
                    .split(" type ")
                    .next()
                    .unwrap()
            })
            .collect();
        assert_eq!(
            names,
            [
                "Debug Log File",
                "NumaPolicy",
                "Threads",
                "Hash",
                "Clear Hash",
                "Ponder",
                "MultiPV",
                "Skill Level",
                "Move Overhead",
                "nodestime",
                "UCI_Chess960",
                "UCI_LimitStrength",
                "UCI_Elo",
                "UCI_ShowWDL",
                "SyzygyPath",
                "SyzygyProbeDepth",
                "Syzygy50MoveRule",
                "SyzygyProbeLimit",
                "EvalFile",
            ]
        );
        assert!(listing.contains("option name Hash type spin default 16 min 1 max 33554432"));
        assert!(listing.contains("option name EvalFile type string default nn-1a298aa575a0.nnue"));
    }

    #[test]
    fn set_position_applies_moves_and_rejects_illegal_ones() {
        let mut e = Engine::new();
        e.set_position(START_FEN, &["e2e4", "e7e5", "g1f3"])
            .unwrap();
        assert_eq!(
            e.position().fen(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
        );

        let err = e.set_position(START_FEN, &["e2e4", "e2e4"]).unwrap_err();
        assert_eq!(err.0, "Illegal move: e2e4");
        // A failed set_position leaves the previous position in place.
        assert_eq!(
            e.position().fen(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
        );
    }

    #[test]
    fn chess960_option_controls_castling_notation() {
        let mut e = Engine::new();
        let fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
        e.set_position(fen, &["e1g1"]).unwrap();
        assert!(
            e.position()
                .fen()
                .starts_with("r3k2r/8/8/8/8/8/8/R4RK1 b kq")
        );

        assert_eq!(e.setoption("name UCI_Chess960 value true"), None);
        assert!(
            e.set_position(fen, &["e1g1"]).is_err(),
            "960 castling is king-takes-rook"
        );
        e.set_position(fen, &["e1h1"]).unwrap();
        assert!(
            e.position()
                .fen()
                .starts_with("r3k2r/8/8/8/8/8/8/R4RK1 b ha")
        );
    }

    #[test]
    fn go_reports_through_the_listener_and_unknown_options() {
        struct Capture(Mutex<Vec<(String, String)>>);
        impl SearchListener for Capture {
            fn on_bestmove(&self, best: &str, ponder: &str) {
                self.0.lock().unwrap().push((best.into(), ponder.into()));
            }
        }
        let capture = Arc::new(Capture(Mutex::new(Vec::new())));

        let mut e = Engine::new();
        if e.verify_network().is_ok() {
            // Golden result from the C++ engine.
            let depth1 = Limits {
                depth: 1,
                ..Limits::default()
            };
            e.go(depth1, capture.clone());
            e.wait_for_search_finished();
            assert_eq!(
                capture.0.lock().unwrap().pop(),
                Some(("d2d4".to_string(), String::new()))
            );
        }
        // Without legal moves, the search answers at once (unlimited search).
        e.set_position("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", &[])
            .unwrap();
        e.go(Limits::default(), capture.clone());
        e.wait_for_search_finished();
        assert_eq!(
            capture.0.lock().unwrap().pop(),
            Some(("(none)".to_string(), String::new()))
        );
        assert_eq!(
            e.setoption("name Bogus value 1"),
            Some("No such option: Bogus".into())
        );
    }

    #[test]
    fn hash_options_resize_and_clear_the_table() {
        let mut e = Engine::new();
        assert_eq!(e.tt.cluster_count(), TranspositionTable::clusters_for(16));

        let (_, _, w) = e.tt.probe(42);
        w.write(
            42,
            1,
            false,
            crate::types::Bound::EXACT,
            5,
            Move::NONE,
            0,
            e.tt.generation(),
        );
        assert!(e.tt.probe(42).0);
        e.setoption("name Clear Hash");
        assert!(!e.tt.probe(42).0, "Clear Hash empties the table");

        e.setoption("name Hash value 2");
        assert_eq!(e.tt.cluster_count(), TranspositionTable::clusters_for(2));
        e.setoption("name Hash value 0"); // out of range: rejected, table unchanged
        assert_eq!(e.tt.cluster_count(), TranspositionTable::clusters_for(2));
    }
}
