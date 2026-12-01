// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! The UCI protocol front end. Port of Stockfish `uci.h` / `uci.cpp`.
//!
//! `go` searches on a background thread, so `stop`, `ponderhit` and `isready` work
//! during it. Not ported yet: `speedtest`.

use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::benchmark;
use crate::engine::{Engine, Limits, MAX_HASH_MB, max_threads};
use crate::position::START_FEN;
use crate::search::{InfoFull, InfoIteration, InfoShort, SearchListener};
use crate::types::Color;

/// Engine name and version as reported by `uci` (C++ `engine_version_info`).
pub const ENGINE_VERSION: &str = "Stockfish 19";
pub const ENGINE_AUTHOR: &str = "the Stockfish developers (see AUTHORS file)";

const HELP: &str = "\nStockfish is a powerful chess engine for playing and analyzing.\
\nIt is released as free software licensed under the GNU GPLv3 License.\
\nStockfish is normally used with a graphical user interface (GUI) and implements\
\nthe Universal Chess Interface (UCI) protocol to communicate with a GUI, an API, etc.\
\nFor any further information, visit https://github.com/official-stockfish/Stockfish#readme\
\nor read the corresponding README.md and Copying.txt files distributed along with this program.\n";

/// Compiler description printed by the `compiler` command (C++ `compiler_info`).
pub fn compiler_info() -> String {
    format!(
        "\nCompiled by                : {}\
         \nCompilation architecture   : {}\
         \nCompilation settings       : {}bit{}\n",
        env!("RESTOCKFISH_RUSTC_VERSION"),
        std::env::consts::ARCH,
        usize::BITS,
        if cfg!(debug_assertions) { " DEBUG" } else { "" },
    )
}

/// Parses the arguments of a `go` command. On a missing or non-numeric argument,
/// returns the offending keyword (C++ treats it as a critical error).
pub fn parse_limits(args: &str) -> Result<Limits, String> {
    let mut limits = Limits::default();
    let mut tokens = args.split_whitespace();

    fn num<T: std::str::FromStr>(
        tokens: &mut std::str::SplitWhitespace,
        key: &str,
    ) -> Result<T, String> {
        tokens
            .next()
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| key.to_string())
    }

    let (white, black) = (Color::WHITE.index(), Color::BLACK.index());
    while let Some(token) = tokens.next() {
        match token {
            // Must be the last command on the line.
            "searchmoves" => {
                limits.searchmoves = tokens.by_ref().map(str::to_ascii_lowercase).collect();
            }
            "wtime" => limits.time[white] = num(&mut tokens, token)?,
            "btime" => limits.time[black] = num(&mut tokens, token)?,
            "winc" => limits.inc[white] = num(&mut tokens, token)?,
            "binc" => limits.inc[black] = num(&mut tokens, token)?,
            "movestogo" => limits.movestogo = num(&mut tokens, token)?,
            "depth" => limits.depth = num(&mut tokens, token)?,
            "nodes" => {
                // Like C++ `>>` into an unsigned integer, a negative count wraps
                // (so `nodes -1` means "no practical limit").
                let n: i128 = num(&mut tokens, token)?;
                if n.unsigned_abs() > u128::from(u64::MAX) {
                    return Err(token.to_string());
                }
                limits.nodes = n as u64; // two's-complement wrap for negatives
            }
            "movetime" => limits.movetime = num(&mut tokens, token)?,
            "mate" => limits.mate = num(&mut tokens, token)?,
            "perft" => limits.perft = num(&mut tokens, token)?,
            "infinite" => limits.infinite = true,
            "ponder" => limits.ponder_mode = true,
            _ => {}
        }
    }
    Ok(limits)
}

/// Why a command failed.
enum Failure {
    /// C++ `terminate_on_critical_error`: reported as `CRITICAL ERROR`, then exit 1.
    Critical(String),
    /// Already reported (e.g. the network ERROR block); just exit 1.
    Terminate,
}

impl From<String> for Failure {
    fn from(reason: String) -> Failure {
        Failure::Critical(reason)
    }
}

/// Whether the command loop should keep going after a command.
#[derive(Debug, PartialEq, Eq)]
pub enum Flow {
    Continue,
    Quit,
    /// A critical error was reported; the process should exit with this code.
    Exit(i32),
}

/// Thread-safe, cloneable output: each call writes and flushes one whole line under a
/// lock, so lines from the UCI thread and the search thread never interleave (C++
/// `sync_cout`).
#[derive(Clone)]
pub struct Output(Arc<Mutex<OutputInner>>);

struct OutputInner {
    out: Box<dyn Write + Send>,
    /// The `Debug Log File`, if logging.
    log: Option<std::fs::File>,
    /// The last byte logged: a prefix starts each line (C++ keeps this across log
    /// files too).
    last_logged: u8,
}

impl OutputInner {
    /// Logs `bytes`, starting each line with `prefix` (C++ `Tie::log`).
    fn log(&mut self, prefix: &[u8; 3], bytes: &[u8]) {
        let Some(file) = &mut self.log else {
            return;
        };
        let mut logged = Vec::with_capacity(bytes.len() + 3);
        for &b in bytes {
            if self.last_logged == b'\n' {
                logged.extend_from_slice(prefix);
            }
            logged.push(b);
            self.last_logged = b;
        }
        let _ = file.write_all(&logged);
    }
}

impl Output {
    pub fn new(writer: impl Write + Send + 'static) -> Output {
        Output(Arc::new(Mutex::new(OutputInner {
            out: Box::new(writer),
            log: None,
            last_logged: b'\n',
        })))
    }

    pub fn stdout() -> Output {
        Output::new(std::io::stdout())
    }

    /// In-memory output for tests, with a handle to read what was written.
    pub fn buffer() -> (Output, Arc<Mutex<Vec<u8>>>) {
        struct Shared(Arc<Mutex<Vec<u8>>>);
        impl Write for Shared {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let data = Arc::new(Mutex::new(Vec::new()));
        (Output::new(Shared(Arc::clone(&data))), data)
    }

    /// Writes `s` and a newline, then flushes; logs it as engine output (`<< `). A
    /// closed stdout (e.g. the GUI went away) isn't worth crashing over, so errors
    /// are ignored.
    pub fn line(&self, s: &str) {
        let mut inner = self.0.lock().unwrap();
        let text = format!("{s}\n");
        let _ = inner.out.write_all(text.as_bytes());
        let _ = inner.out.flush();
        inner.log(b"<< ", text.as_bytes());
    }

    /// Logs a line read from the GUI (`>> `), as read (with its newline, if any).
    pub fn log_input(&self, raw: &[u8]) {
        self.0.lock().unwrap().log(b">> ", raw);
    }

    /// Starts logging input and output to `path` (truncating it), or stops if `path`
    /// is empty; a previous log is closed first (C++ `start_logger`). Fails with
    /// C++'s message if the file can't be created.
    pub fn start_log(&self, path: &str) -> Result<(), String> {
        let mut inner = self.0.lock().unwrap();
        inner.log = None;
        if path.is_empty() {
            return Ok(());
        }
        match std::fs::File::create(path) {
            Ok(f) => {
                inner.log = Some(f);
                Ok(())
            }
            // C++ prints the path quoted, as std::filesystem::path does.
            Err(_) => Err(format!(
                "Unable to open debug log file \"{}\"",
                path.replace('\\', "\\\\").replace('"', "\\\"")
            )),
        }
    }
}

/// Prints search output in UCI format (C++ `UCIEngine::on_*` callbacks).
struct UciListener {
    out: Output,
}

impl SearchListener for UciListener {
    fn on_update_no_moves(&self, info: &InfoShort) {
        self.out.line(&format!(
            "info depth {} score {}",
            info.depth,
            info.score.uci()
        ));
    }

    fn on_update_full(&self, info: &InfoFull) {
        let mut s = format!(
            "info depth {} seldepth {} multipv {} score {}",
            info.depth,
            info.sel_depth,
            info.multi_pv,
            info.score.uci()
        );
        if !info.bound.is_empty() {
            s.push(' ');
            s.push_str(info.bound);
        }
        if let Some(wdl) = &info.wdl {
            s.push_str(" wdl ");
            s.push_str(wdl);
        }
        s.push_str(&format!(
            " nodes {} nps {} hashfull {} tbhits {} time {} pv {}",
            info.nodes, info.nps, info.hashfull, info.tb_hits, info.time_ms, info.pv
        ));
        self.out.line(&s);
    }

    fn on_iter(&self, info: &InfoIteration) {
        self.out.line(&format!(
            "info depth {} currmove {} currmovenumber {}",
            info.depth, info.currmove, info.currmovenumber
        ));
    }

    fn on_info_string(&self, message: &str) {
        self.out.line(&format!("info string {message}"));
    }

    fn on_bestmove(&self, bestmove: &str, ponder: &str) {
        if ponder.is_empty() {
            self.out.line(&format!("bestmove {bestmove}"));
        } else {
            self.out
                .line(&format!("bestmove {bestmove} ponder {ponder}"));
        }
    }
}

/// A [`UciListener`] that also records the node count of the last PV line (the
/// searched nodes, for `bench`).
struct NodeCountingListener {
    inner: UciListener,
    nodes: AtomicU64,
}

impl SearchListener for NodeCountingListener {
    fn on_update_no_moves(&self, info: &InfoShort) {
        self.inner.on_update_no_moves(info);
    }

    fn on_update_full(&self, info: &InfoFull) {
        self.nodes.store(info.nodes, Ordering::Relaxed);
        self.inner.on_update_full(info);
    }

    fn on_iter(&self, info: &InfoIteration) {
        self.inner.on_iter(info);
    }

    fn on_info_string(&self, message: &str) {
        self.inner.on_info_string(message);
    }

    fn on_bestmove(&self, bestmove: &str, ponder: &str) {
        self.inner.on_bestmove(bestmove, ponder);
    }
}

/// Times `speedtest` searches: from the start of each search to its best move,
/// adding up the nodes of its last PV line. Prints nothing.
#[derive(Default)]
struct SpeedtestListener {
    state: Mutex<SpeedtestState>,
}

#[derive(Default)]
struct SpeedtestState {
    started: Option<Instant>,
    last_nodes: u64,
    total_time: std::time::Duration,
    total_nodes: u64,
}

impl SpeedtestListener {
    fn reset(&self) {
        *self.state.lock().unwrap() = SpeedtestState::default();
    }

    fn totals(&self) -> (std::time::Duration, u64) {
        let st = self.state.lock().unwrap();
        (st.total_time, st.total_nodes)
    }
}

impl SearchListener for SpeedtestListener {
    fn on_start(&self) {
        let mut st = self.state.lock().unwrap();
        st.started = Some(Instant::now());
        st.last_nodes = 0;
    }

    fn on_update_full(&self, info: &InfoFull) {
        self.state.lock().unwrap().last_nodes = info.nodes;
    }

    fn on_bestmove(&self, _bestmove: &str, _ponder: &str) {
        let mut st = self.state.lock().unwrap();
        if let Some(start) = st.started {
            st.total_time += start.elapsed();
        }
        st.total_nodes += st.last_nodes;
    }
}

/// The UCI command interpreter (C++ `UCIEngine`), writing responses to `out`.
pub struct UciEngine {
    engine: Engine,
    out: Output,
}

impl UciEngine {
    pub fn new(out: Output) -> UciEngine {
        UciEngine {
            engine: Engine::new(),
            out,
        }
    }

    /// Prints the startup banner, then runs the command loop. With command-line `args`,
    /// executes them as a single command and returns; otherwise reads commands from
    /// `input` until `quit` or EOF. Returns the process exit code.
    pub fn run(&mut self, args: &[String], mut input: impl BufRead) -> i32 {
        // C++ main() prints this before anything else.
        self.line(&format!("{ENGINE_VERSION} by {ENGINE_AUTHOR}"));

        if !args.is_empty() {
            // Like C++, each argument is followed by a space. A search started this
            // way runs to completion (the engine waits for it when dropped).
            let cmd: String = args.iter().map(|a| format!("{a} ")).collect();
            let code = match self.execute(&cmd) {
                Flow::Exit(code) => code,
                Flow::Continue | Flow::Quit => 0,
            };
            self.engine.wait_for_search_finished();
            return code;
        }

        let mut buf = Vec::new();
        loop {
            // Lines are read as bytes, like C++ getline: invalid UTF-8 is replaced
            // rather than ending the session. EOF (or a read error) means quit.
            buf.clear();
            let cmd = match input.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => "quit".to_string(),
                Ok(_) => {
                    self.out.log_input(&buf);
                    if buf.last() == Some(&b'\n') {
                        buf.pop();
                    }
                    String::from_utf8_lossy(&buf).into_owned()
                }
            };
            match self.execute(&cmd) {
                Flow::Continue => {}
                Flow::Quit => {
                    self.engine.wait_for_search_finished();
                    return 0;
                }
                Flow::Exit(code) => return code,
            }
        }
    }

    /// Executes one command line.
    pub fn execute(&mut self, cmd: &str) -> Flow {
        let (token, rest) = match cmd.trim_start().split_once(char::is_whitespace) {
            Some((t, r)) => (t, r),
            None => (cmd.trim(), ""),
        };

        let result = match token {
            "quit" => {
                self.engine.stop();
                return Flow::Quit;
            }
            "stop" => {
                self.engine.stop();
                Ok(())
            }
            // The GUI played the expected move: keep searching, but no longer as a ponder search.
            "ponderhit" => {
                self.engine.ponderhit();
                Ok(())
            }
            "uci" => {
                let options = self.engine.options().to_string();
                self.line(&format!(
                    "id name {ENGINE_VERSION}\nid author {ENGINE_AUTHOR}\n{options}"
                ));
                self.line("uciok");
                Ok(())
            }
            "setoption" => self.setoption(rest),
            "go" => {
                // Sent after `go` for old GUIs and python-chess.
                let numa = self.engine.numa_config_information();
                self.info_string(&numa);
                let threads = self.engine.thread_allocation_information();
                self.info_string(&threads);
                self.go(rest)
            }
            "position" => self.position(rest),
            "ucinewgame" => {
                self.search_clear();
                Ok(())
            }
            "isready" => {
                self.line("readyok");
                Ok(())
            }
            "flip" => self.engine.flip().map_err(|e| e.0.into()),
            "d" => {
                let mut board = self.engine.position().to_string();
                if let Some(tb) = self.engine.tablebase_lines() {
                    board = format!("{board}\n{tb}");
                }
                self.line(&board);
                Ok(())
            }
            "compiler" => {
                self.line(&compiler_info());
                Ok(())
            }
            "eval" => self.eval(),
            "export_net" => {
                let message = self.engine.export_network(rest.split_whitespace().next());
                self.line(&message);
                Ok(())
            }
            "bench" => self.bench(rest),
            "speedtest" => self.speedtest(rest),
            "--help" | "help" | "--license" | "license" => {
                self.line(HELP);
                Ok(())
            }
            t if t.is_empty() || t.starts_with('#') => Ok(()),
            _ => {
                self.line(&format!(
                    "Unknown command: '{cmd}'. Type help for more information."
                ));
                Ok(())
            }
        };

        let flow = match result {
            Ok(()) => Flow::Continue,
            Err(Failure::Critical(reason)) => {
                // Unrecoverable (C++ terminate_on_critical_error); the process exits.
                self.line(&format!(
                    "info string CRITICAL ERROR: Command `{cmd}` failed. Reason: {reason}\n"
                ));
                Flow::Exit(1)
            }
            Err(Failure::Terminate) => Flow::Exit(1),
        };
        if flow != Flow::Continue {
            // Exiting: a running search must not outlive the process's last words.
            self.engine.stop();
        }
        flow
    }

    /// Loads/checks the network, reporting it as C++ `verify_network` does. Without a
    /// usable network the engine must terminate.
    fn verify_network(&mut self) -> Result<(), Failure> {
        let report = self.engine.verify_network();
        let failed = report.is_err();
        for line in report.unwrap_or_else(|e| e) {
            self.info_string(&line);
        }
        if failed {
            Err(Failure::Terminate)
        } else {
            Ok(())
        }
    }

    /// `ucinewgame`: clears the search state; prints the tablebase report that
    /// reloading the tablebases produces, as C++ does.
    fn search_clear(&mut self) {
        if let Some(info) = self.engine.search_clear() {
            self.line(&info);
        }
    }

    fn setoption(&mut self, args: &str) -> Result<(), Failure> {
        self.engine.wait_for_search_finished();
        let (msg, changed) = self.engine.setoption_reporting(args);
        if let Some(msg) = msg {
            self.line(&msg);
        }
        // Like C++, (re)start logging on every set, even to the same file.
        if changed.as_deref() == Some("Debug Log File") {
            let path = self
                .engine
                .options()
                .get("Debug Log File")
                .as_str()
                .to_string();
            if let Err(message) = self.out.start_log(&path) {
                eprintln!("{message}");
                return Err(Failure::Terminate);
            }
        }
        Ok(())
    }

    fn eval(&mut self) -> Result<(), Failure> {
        self.verify_network()?;
        let trace = self.engine.trace_eval();
        self.line(&format!("\n{trace}"));
        Ok(())
    }

    /// Starts a search (in the background) or runs perft, with `listener` receiving
    /// the search output. Returns the perft node count, or 0 for a search.
    fn go_with(&mut self, args: &str, listener: Arc<dyn SearchListener>) -> Result<u64, Failure> {
        let limits =
            parse_limits(args).map_err(|token| format!("Invalid argument for '{token}'"))?;
        // Like C++, perft and search both require the network.
        self.verify_network()?;

        if limits.perft != 0 {
            let per_move = self.engine.perft(limits.perft).map_err(|e| e.0)?;
            let nodes: u64 = per_move.iter().map(|(_, n)| n).sum();
            for (m, n) in per_move {
                self.line(&format!("{m}: {n}"));
            }
            self.line(&format!("\nNodes searched: {nodes}\n"));
            return Ok(nodes);
        }

        self.engine.go(limits, listener);
        Ok(0)
    }

    fn go(&mut self, args: &str) -> Result<(), Failure> {
        let listener = Arc::new(UciListener {
            out: self.out.clone(),
        });
        self.go_with(args, listener).map(|_| ())
    }

    /// `bench [ttSize] [threads] [limit] [fenFile] [limitType]`: searches a list of
    /// positions and reports the total node count (the "bench signature") and speed
    /// on stderr, like C++. Engine output goes to stdout as usual.
    fn bench(&mut self, args: &str) -> Result<(), Failure> {
        let list = benchmark::setup_bench(&self.engine.position().fen(), args).map_err(|msg| {
            eprintln!("{msg}");
            Failure::Terminate
        })?;
        let num = list
            .iter()
            .filter(|c| c.starts_with("go ") || c.starts_with("eval"))
            .count();

        let mut nodes = 0;
        let mut cnt = 1;
        let mut start = Instant::now();

        for cmd in &list {
            let (token, rest) = cmd.split_once(' ').unwrap_or((cmd, ""));
            match token {
                "go" | "eval" => {
                    eprintln!("\nPosition: {cnt}/{num} ({})", self.engine.position().fen());
                    cnt += 1;
                    if token == "go" {
                        let listener = Arc::new(NodeCountingListener {
                            inner: UciListener {
                                out: self.out.clone(),
                            },
                            nodes: AtomicU64::new(0),
                        });
                        nodes += self.go_with(rest, listener.clone())?;
                        self.engine.wait_for_search_finished();
                        nodes += listener.nodes.load(Ordering::Relaxed);
                    } else {
                        self.eval()?;
                    }
                }
                "setoption" => self.setoption(rest)?,
                "position" => self.position(rest)?,
                "ucinewgame" => {
                    self.search_clear(); // may take a while
                    start = Instant::now();
                }
                _ => {}
            }
        }

        // + 1 avoids dividing by zero.
        let elapsed = start.elapsed().as_millis() as u64 + 1;
        crate::misc::dbg_print();
        eprintln!(
            "\n===========================\n\
             Total time (ms) : {elapsed}\n\
             Nodes searched  : {nodes}\n\
             Nodes/second    : {}",
            1000 * nodes / elapsed
        );
        Ok(())
    }

    /// `speedtest [threads] [hash MiB] [seconds]`: replays recorded games with
    /// timed searches (all threads by default) and reports the speed and hash use on
    /// stderr (C++ `UCIEngine::benchmark`). Search output is silenced.
    fn speedtest(&mut self, args: &str) -> Result<(), Failure> {
        const NUM_WARMUP_POSITIONS: usize = 3;

        let hardware = std::thread::available_parallelism().map_or(1, |n| n.get()) as i64;
        let setup = benchmark::setup_benchmark(
            args,
            hardware,
            i64::from(max_threads()),
            i64::from(MAX_HASH_MB),
        );
        for warning in &setup.warnings {
            eprintln!("{warning}");
        }
        let num_go = setup
            .commands
            .iter()
            .filter(|c| c.starts_with("go "))
            .count();

        self.setoption(&format!("name Threads value {}", setup.threads))?;
        self.setoption(&format!("name Hash value {}", setup.tt_size))?;
        self.setoption("name UCI_Chess960 value false")?;
        // C++ verifies (silently) at each go; check once, up front.
        if self.engine.verify_network().is_err() {
            return Err(Failure::Terminate);
        }

        let listener = Arc::new(SpeedtestListener::default());
        let mut cnt = 1;

        // Warmup
        for cmd in &setup.commands {
            let (token, rest) = cmd.split_once(' ').unwrap_or((cmd, ""));
            match token {
                "go" => {
                    eprint!("\rWarmup position {cnt}/{NUM_WARMUP_POSITIONS}");
                    cnt += 1;
                    self.run_silently(rest, &listener)?;
                }
                "position" => self.position(rest)?,
                "ucinewgame" => self.search_clear(),
                _ => {}
            }
            if cnt > NUM_WARMUP_POSITIONS {
                break;
            }
        }
        eprintln!();

        // Hash use after each search: entries of this search only, and of any age.
        const HASHFULL_AGES: [i32; 2] = [0, 999];
        let (mut max_hashfull, mut total_hashfull) = ([0; 2], [0; 2]);
        let mut readings = 0;

        self.search_clear();
        listener.reset();
        cnt = 1;
        for cmd in &setup.commands {
            let (token, rest) = cmd.split_once(' ').unwrap_or((cmd, ""));
            match token {
                "go" => {
                    eprint!("\rPosition {cnt}/{num_go}");
                    cnt += 1;
                    self.run_silently(rest, &listener)?;
                    readings += 1;
                    for (i, age) in HASHFULL_AGES.into_iter().enumerate() {
                        let h = self.engine.hashfull(age);
                        max_hashfull[i] = max_hashfull[i].max(h);
                        total_hashfull[i] += h;
                    }
                }
                "position" => self.position(rest)?,
                "ucinewgame" => self.search_clear(),
                _ => {}
            }
        }

        let (total_time, nodes) = listener.totals();
        let binding = match self.engine.thread_binding_information() {
            b if b.is_empty() => "none".to_string(),
            b => b,
        };
        let total_ms = (total_time.as_millis() as u64).max(1);
        crate::misc::dbg_print();
        eprintln!();
        eprintln!(
            "===========================\n\
             Version                    : {ENGINE_VERSION}{}\
             Large pages                : no\n\
             User invocation            : speedtest {}\n\
             Filled invocation          : speedtest {}\n\
             Available processors       : {}\n\
             Thread count               : {}\n\
             Thread binding             : {}\n\
             TT size [MiB]              : {}\n\
             Hash max, avg [per mille]  : \n    \
             single search          : {}, {}\n    \
             single game            : {}, {}\n\
             Total nodes searched       : {nodes}\n\
             Total search time [s]      : {}\n\
             Nodes/second               : {}",
            compiler_info(),
            setup.original_invocation,
            setup.filled_invocation,
            self.engine.available_processors(),
            setup.threads,
            binding,
            setup.tt_size,
            max_hashfull[0],
            total_hashfull[0] / readings.max(1),
            max_hashfull[1],
            total_hashfull[1] / readings.max(1),
            crate::misc::format_double(total_ms as f64 / 1000.0),
            1000 * nodes / total_ms,
        );
        Ok(())
    }

    /// Runs one `go` to completion with output going to `listener` only.
    fn run_silently(
        &mut self,
        args: &str,
        listener: &Arc<SpeedtestListener>,
    ) -> Result<(), Failure> {
        let limits =
            parse_limits(args).map_err(|token| format!("Invalid argument for '{token}'"))?;
        self.engine.go(limits, listener.clone());
        self.engine.wait_for_search_finished();
        Ok(())
    }

    /// `position (startpos | fen <fen>) [moves <m1> <m2> ...]`
    fn position(&mut self, args: &str) -> Result<(), Failure> {
        let mut tokens = args.split_whitespace();
        let fen = match tokens.next() {
            Some("startpos") => {
                tokens.next(); // the "moves" token, if any
                START_FEN.to_string()
            }
            Some("fen") => {
                let parts: Vec<&str> = tokens.by_ref().take_while(|&t| t != "moves").collect();
                // C++ appends a space after each FEN token.
                parts.iter().map(|p| format!("{p} ")).collect()
            }
            _ => return Ok(()),
        };

        let moves: Vec<&str> = tokens.collect();
        Ok(self.engine.set_position(&fen, &moves).map_err(|e| e.0)?)
    }

    /// Prints each non-blank line of `s` as `info string <line>`.
    fn info_string(&mut self, s: &str) {
        for line in s.lines().filter(|l| !l.trim().is_empty()) {
            self.line(&format!("info string {line}"));
        }
    }

    fn line(&self, s: &str) {
        self.out.line(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BANNER: &str = "Stockfish 19 by the Stockfish developers (see AUTHORS file)\n";

    /// Output after the startup banner (which is checked), and the exit code.
    fn run_bytes(script: &[u8], args: &[&str]) -> (String, i32) {
        let (output, buffer) = Output::buffer();
        let mut uci = UciEngine::new(output);
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        let code = uci.run(&args, script);
        drop(uci);
        let out = String::from_utf8(buffer.lock().unwrap().clone()).unwrap();
        let rest = out
            .strip_prefix(BANNER)
            .expect("output starts with the banner");
        (rest.to_string(), code)
    }

    fn run_script(script: &str) -> (String, i32) {
        run_bytes(script.as_bytes(), &[])
    }

    #[test]
    fn debug_log_file_records_the_session() {
        let path = std::env::temp_dir().join(format!("restockfish-log-{}.txt", std::process::id()));
        let p = path.to_str().unwrap();
        let (out, code) = run_script(&format!(
            "setoption name Debug Log File value {p}\n\
             isready\n\
             bogus\n\
             setoption name Debug Log File value \n\
             isready\n"
        ));
        assert_eq!(code, 0);
        assert!(out.ends_with(
            "readyok\nUnknown command: 'bogus'. Type help for more information.\nreadyok\n"
        ));
        // The command that starts the log isn't in it; the one that stops it is.
        let log = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(
            log,
            ">> isready\n\
             << readyok\n\
             >> bogus\n\
             << Unknown command: 'bogus'. Type help for more information.\n\
             >> setoption name Debug Log File value \n"
        );

        // An unwritable log ends the engine (C++ exits with this message on stderr).
        let (_, code) =
            run_script("setoption name Debug Log File value /nonexistent-dir/x.log\nisready\n");
        assert_eq!(code, 1);
    }

    #[test]
    fn numa_policy_reports_like_stockfish() {
        // Observed from the C++ engine.
        let (out, _) = run_script(
            "setoption name NumaPolicy value 0-3:4-7\n\
             setoption name Threads value 4\n\
             setoption name NumaPolicy value 5-1\n\
             setoption name NumaPolicy value none\n",
        );
        let n = crate::numa::system_threads();
        let all = if n > 1 {
            format!("0-{}", n - 1)
        } else {
            "0".to_string()
        };
        assert_eq!(
            out,
            format!(
                "info string Available processors: 0-3:4-7\n\
                 info string Using 1 thread with NUMA node thread binding: 1/4:0/4\n\
                 info string Using 4 threads with NUMA node thread binding: 2/4:2/4\n\
                 info string NumaPolicy: invalid value '5-1', keeping previous config.\n\
                 info string Available processors: {all}\n\
                 info string Using 4 threads\n"
            )
        );
    }

    #[test]
    fn go_argument_parsing() {
        let l = parse_limits("wtime 300000 btime 290000 winc 2000 binc 2000 movestogo 40").unwrap();
        assert_eq!(
            (l.time, l.inc, l.movestogo),
            ([300000, 290000], [2000, 2000], 40)
        );
        assert!(l.use_time_management());

        let l =
            parse_limits("depth 12 nodes 5000000 mate 3 movetime 1000 infinite ponder").unwrap();
        assert_eq!(
            (l.depth, l.nodes, l.mate, l.movetime),
            (12, 5000000, 3, 1000)
        );
        assert!(l.infinite && l.ponder_mode && !l.use_time_management());

        let l = parse_limits("depth 5 searchmoves E2E4 d2d4").unwrap();
        assert_eq!(l.searchmoves, ["e2e4", "d2d4"]);

        assert_eq!(parse_limits("depth").unwrap_err(), "depth");
        assert_eq!(parse_limits("wtime abc").unwrap_err(), "wtime");
        assert_eq!(parse_limits("bogus 7 perft 2").unwrap().perft, 2);

        // Negative node counts wrap like C++ `>>` into u64; out-of-range is an error.
        assert_eq!(parse_limits("nodes -1").unwrap().nodes, u64::MAX);
        assert_eq!(
            parse_limits("nodes 18446744073709551615").unwrap().nodes,
            u64::MAX
        );
        assert_eq!(
            parse_limits("nodes 18446744073709551616").unwrap_err(),
            "nodes"
        );
    }

    #[test]
    fn handshake_and_option_listing() {
        let (out, code) = run_script("uci\nisready\nquit\n");
        assert_eq!(code, 0);
        assert!(out.starts_with(
            "id name Stockfish 19\nid author the Stockfish developers (see AUTHORS file)\n\
             \noption name Debug Log File type string default <empty>\n"
        ));
        assert!(out.ends_with(
            "option name EvalFile type string default nn-1a298aa575a0.nnue\nuciok\nreadyok\n"
        ));
    }

    #[test]
    fn position_and_perft() {
        let (out, _) = run_script("position startpos moves e2e4 e7e5\ngo perft 1\n");
        assert!(out.contains("g1f3: 1\n"));
        assert!(out.ends_with("\nNodes searched: 29\n\n"));

        let (out, _) = run_script(
            "position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1\n\
             go perft 2\n",
        );
        assert!(out.contains("e1g1: 43\n"));
        assert!(out.contains("Nodes searched: 2039\n"));
    }

    #[test]
    fn chess960_perft_uses_king_takes_rook_notation() {
        let (out, _) = run_script(
            "setoption name UCI_Chess960 value true\n\
             position fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1\ngo perft 1\n",
        );
        assert!(out.contains("e1h1: 1\n") && out.contains("e1a1: 1\n"));
        assert!(!out.contains("e1g1"));
    }

    #[test]
    fn go_searches_like_stockfish() {
        // No legal moves: no network needed.
        let (out, _) = run_script("position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1\ngo\n");
        assert!(
            out.ends_with("info depth 0 score mate 0\nbestmove (none)\n"),
            "{out}"
        );

        if default_net().is_none() {
            return;
        }
        // Golden output from the C++ engine (time and nps vary).
        let mut s = Session::new();
        s.send("position startpos");
        s.send("go depth 5");
        s.uci.engine.wait_for_search_finished();
        let out = s.output();
        let last: Vec<&str> = out.lines().rev().take(2).collect();
        assert_eq!(last[0], "bestmove e2e4 ponder c7c6");
        let info = last[1];
        assert!(
            info.starts_with("info depth 5 seldepth 7 multipv 1 score cp 19 nodes 1692 nps "),
            "{info}"
        );
        assert!(
            info.ends_with(" pv e2e4 c7c6 g1f3 d7d5 e4d5 c6d5")
                && info.contains(" hashfull 0 tbhits 0 time "),
            "{info}"
        );
    }

    #[test]
    fn critical_errors_exit() {
        let (out, code) = run_script("position startpos moves e2e5\nisready\n");
        assert_eq!(code, 1);
        assert_eq!(
            out,
            "info string CRITICAL ERROR: Command `position startpos moves e2e5` failed. \
             Reason: Illegal move: e2e5\n\n"
        );

        let (out, code) = run_script("position fen 8/8/8 w - - 0 1\n");
        assert_eq!(code, 1);
        assert!(out.contains("Reason: Invalid FEN."));

        let (out, code) = run_script("go depth\n");
        assert_eq!(code, 1);
        assert!(out.contains("Reason: Invalid argument for 'depth'"));
    }

    #[test]
    fn misc_commands() {
        let (out, _) = run_script("d\n");
        assert!(out.contains("Fen: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"));

        let (out, _) = run_script("position startpos moves e2e4\nflip\nd\n");
        assert!(out.contains("Fen: rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"));

        let (out, _) = run_script("setoption name Nope value 3\nfoo bar\n# comment\n\n");
        assert_eq!(
            out,
            "No such option: Nope\n\
             Unknown command: 'foo bar'. Type help for more information.\n"
        );
    }

    #[test]
    fn one_shot_command_line() {
        let (out, code) = run_bytes(b"isready\n", &["go", "perft", "2"]);
        assert_eq!(code, 0);
        assert!(out.ends_with("\nNodes searched: 400\n\n"));
        assert!(
            !out.contains("readyok"),
            "stdin is ignored in one-shot mode"
        );
    }

    #[test]
    fn invalid_utf8_input_does_not_end_the_session() {
        let (out, code) = run_bytes(
            // A string option without visible effects (the missing network file
            // isn't loaded, and the current network stays).
            b"setoption name EvalFile value caf\xe9\nisready\n",
            &[],
        );
        assert_eq!(code, 0);
        assert_eq!(out, "readyok\n");
    }

    /// The real network in the repo root, if present (tests needing it skip otherwise).
    fn default_net() -> Option<std::path::PathBuf> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(crate::nnue::network::EVAL_FILE_DEFAULT_NAME);
        path.exists().then_some(path).or_else(|| {
            eprintln!("skipping: network file not found");
            None
        })
    }

    #[test]
    fn missing_network_terminates_go_and_perft() {
        for go in ["go perft 1", "go depth 1"] {
            let (out, code) = run_script(&format!(
                "setoption name EvalFile value missing.nnue\n{go}\nisready\n"
            ));
            assert_eq!(code, 1, "{go}");
            assert!(out.contains(
                "info string ERROR: The network file missing.nnue was not loaded successfully.\n"
            ));
            assert!(
                out.ends_with("info string ERROR: The engine will be terminated now.\n"),
                "{go}: {out}"
            );
            assert!(!out.contains("CRITICAL ERROR") && !out.contains("readyok"));
        }
    }

    #[test]
    fn perft_reports_network_first() {
        if default_net().is_none() {
            return;
        }
        let (out, _) = run_script("go perft 1\n");
        let processors = Engine::new().numa_config_information();
        assert!(
            out.starts_with(&format!(
                "info string {processors}\n\
                 info string Using 1 thread\n\
                 info string NNUE evaluation using nn-1a298aa575a0.nnue (109MiB, (86896, 1024, 32, 32, 1))\n\
                 info string Network replica 1: Local memory.\n"
            )),
            "{out}"
        );
    }

    #[test]
    fn eval_file_switching_and_export() {
        let Some(net) = default_net() else { return };
        let dir = std::env::temp_dir().join(format!("restockfish-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let link = dir.join("linked.nnue");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&net, &link).unwrap();
        let exported = dir.join("exported.nnue");
        let link_s = link.display();
        let exported_s = exported.display();

        let (out, code) = run_script(&format!(
            "setoption name EvalFile value {link_s}\neval\nexport_net\nexport_net {exported_s}\n"
        ));
        assert_eq!(code, 0);
        assert!(out.contains(&format!(
            "info string NNUE evaluation using {link_s} (109MiB"
        )));
        assert!(out.contains("Failed to export a net. A non-embedded net can only be saved if the filename is specified\n"));
        assert!(out.contains(&format!("Network saved successfully to {exported_s}\n")));
        assert!(
            std::fs::read(&exported).unwrap() == std::fs::read(&net).unwrap(),
            "export is byte-identical"
        );

        // As in C++, a failed EvalFile load keeps the previous network loaded.
        let (out, _) = run_script(&format!(
            "setoption name EvalFile value {link_s}\nsetoption name EvalFile value missing.nnue\nexport_net\n"
        ));
        assert_eq!(
            out,
            "Failed to export a net. A non-embedded net can only be saved if the filename is specified\n"
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Drives a UCI engine command by command, for timing-sensitive tests.
    struct Session {
        uci: UciEngine,
        buffer: Arc<Mutex<Vec<u8>>>,
    }

    impl Session {
        fn new() -> Session {
            let (output, buffer) = Output::buffer();
            Session {
                uci: UciEngine::new(output),
                buffer,
            }
        }

        fn send(&mut self, cmd: &str) -> Flow {
            self.uci.execute(cmd)
        }

        fn output(&self) -> String {
            String::from_utf8(self.buffer.lock().unwrap().clone()).unwrap()
        }

        fn bestmove_count(&self) -> usize {
            self.output().matches("bestmove ").count()
        }

        /// Gives a background search time to (wrongly) report early.
        fn settle() {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }

    #[test]
    fn infinite_search_waits_for_stop_while_isready_answers() {
        if default_net().is_none() {
            return;
        }
        let mut s = Session::new();
        s.send("go infinite");
        s.send("isready");
        Session::settle();
        assert!(
            s.output().contains("readyok\n"),
            "isready must not wait for the search"
        );
        assert_eq!(
            s.bestmove_count(),
            0,
            "no bestmove before stop in an infinite search"
        );

        s.send("stop");
        s.uci.engine.wait_for_search_finished();
        // Where the search stops depends on timing.
        let out = s.output();
        assert!(
            out.lines().last().unwrap().starts_with("bestmove "),
            "{out}"
        );
        assert_eq!(s.bestmove_count(), 1);
    }

    #[test]
    fn ponder_search_waits_for_ponderhit() {
        if default_net().is_none() {
            return;
        }
        let mut s = Session::new();
        s.send("go ponder wtime 1000 btime 1000");
        Session::settle();
        assert_eq!(s.bestmove_count(), 0, "no bestmove while pondering");

        s.send("ponderhit");
        s.uci.engine.wait_for_search_finished();
        assert_eq!(s.bestmove_count(), 1);
    }

    #[test]
    fn quit_and_eof_stop_a_running_search() {
        if default_net().is_none() {
            return;
        }
        // EOF acts as quit: the infinite search is stopped and reports exactly once.
        let (out, code) = run_script("go infinite\n");
        assert_eq!(code, 0);
        assert_eq!(out.matches("bestmove ").count(), 1);

        let mut s = Session::new();
        s.send("go infinite");
        assert_eq!(s.send("quit"), Flow::Quit);
        s.uci.engine.wait_for_search_finished();
        assert_eq!(s.bestmove_count(), 1);
    }

    #[test]
    fn new_go_and_setoption_wait_for_the_previous_search() {
        if default_net().is_none() {
            return;
        }
        let mut s = Session::new();
        // Two searches in a row: each reports once, in order.
        s.send("go depth 1");
        s.send("position startpos moves e2e4");
        s.send("go depth 1");
        s.send("setoption name MultiPV value 2"); // waits for the search
        assert_eq!(s.bestmove_count(), 2);
        assert!(s.output().ends_with("bestmove e7e5\n"), "{}", s.output());
        assert_eq!(s.uci.engine.settings().multi_pv, 2);
    }
}
