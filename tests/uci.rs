// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Process-level behaviour of the real binary: stdin handling, exit codes and
//! command-line arguments. Command semantics are unit-tested in `src/uci.rs`.

use std::io::Write;
use std::process::{Command, Output, Stdio};

const BANNER: &str = "Stockfish 19 by the Stockfish developers (see AUTHORS file)\n";

fn engine() -> Command {
    Command::new(env!("CARGO_BIN_EXE_restockfish"))
}

fn run_stdin(script: &str) -> Output {
    let mut child = engine()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn engine");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(script.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn stdout(o: &Output) -> String {
    String::from_utf8(o.stdout.clone()).unwrap()
}

#[test]
fn eof_ends_the_session() {
    // No `quit`: EOF must end the session cleanly.
    let out = run_stdin("isready\nposition startpos moves e2e4\ngo perft 1\n");
    assert!(out.status.success());
    let text = stdout(&out);
    assert!(text.starts_with(&format!("{BANNER}readyok\n")));
    assert!(text.ends_with("\nNodes searched: 20\n\n"));
}

#[test]
fn quit_stops_reading() {
    let out = run_stdin("isready\nquit\nisready\n");
    assert!(out.status.success());
    assert_eq!(stdout(&out), format!("{BANNER}readyok\n"));
}

#[test]
fn one_shot_arguments() {
    let out = engine().args(["go", "perft", "3"]).output().unwrap();
    assert!(out.status.success());
    let text = stdout(&out);
    // `go` first reports the processors (machine-dependent) and the threads.
    let rest = text.strip_prefix(BANNER).unwrap();
    assert!(
        rest.starts_with("info string Available processors: 0"),
        "{text}"
    );
    assert!(rest.contains("\ninfo string Using 1 thread\n"), "{text}");
    assert!(text.ends_with("\nNodes searched: 8902\n\n"));
}

#[test]
fn critical_error_exits_with_status_1() {
    let out = run_stdin("position startpos moves e2e4 e2e4\nisready\n");
    assert_eq!(out.status.code(), Some(1));
    let text = stdout(&out);
    assert!(text.contains("CRITICAL ERROR: Command `position startpos moves e2e4 e2e4` failed."));
    assert!(
        !text.contains("readyok"),
        "nothing runs after a critical error"
    );
}
