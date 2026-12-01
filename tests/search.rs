// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! The search must reproduce Stockfish exactly: replays `data/search_script.txt` and
//! compares every `info depth` line and best move with the output of the C++ engine
//! (`data/search_golden.txt`, `time` and `nps` removed). Covers persistence of the
//! histories across searches, `ucinewgame`, MultiPV, WDL and Chess960; a second
//! script does the same with Syzygy tablebases.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};

/// Removes the timing-dependent fields of an `info` line.
fn strip_timing(line: &str) -> String {
    let mut out = Vec::new();
    let mut tokens = line.split(' ');
    while let Some(t) = tokens.next() {
        if t == "time" || t == "nps" {
            tokens.next();
        } else {
            out.push(t);
        }
    }
    out.join(" ")
}

/// Replays `tests/data/<script>` (with `<SYZYGY>` replaced by `syzygy_dir`) and
/// compares every `info depth` line and best move with `tests/data/<golden>`.
fn replay_matches_golden(script: &str, golden: &str, syzygy_dir: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let script = std::fs::read_to_string(root.join("tests/data").join(script)).unwrap();
    let golden = std::fs::read_to_string(root.join("tests/data").join(golden)).unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_restockfish"))
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn engine");
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let mut got = Vec::new();
    for cmd in script.lines() {
        let cmd = cmd.replace("<SYZYGY>", syzygy_dir);
        writeln!(stdin, "{cmd}").unwrap();
        stdin.flush().unwrap();
        if !cmd.starts_with("go") {
            continue;
        }
        // EOF would stop the search, so read its output before sending more.
        loop {
            let mut line = String::new();
            assert_ne!(stdout.read_line(&mut line).unwrap(), 0, "engine exited");
            let line = line.trim_end();
            if line.starts_with("info depth") || line.starts_with("bestmove") {
                got.push(strip_timing(line));
            }
            if line.starts_with("bestmove") {
                break;
            }
        }
    }
    writeln!(stdin, "quit").unwrap();
    child.wait().unwrap();

    let expected: Vec<&str> = golden.lines().collect();
    for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
        assert_eq!(g, e, "line {}", i + 1);
    }
    assert_eq!(got.len(), expected.len());
}

fn have_network() -> bool {
    let found = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("nn-1a298aa575a0.nnue")
        .exists();
    if !found {
        eprintln!("skipping: network file not found");
    }
    found
}

#[test]
fn search_output_matches_stockfish() {
    if have_network() {
        replay_matches_golden("search_script.txt", "search_golden.txt", "");
    }
}

/// Searches with the 3-4-5-man Syzygy tables (in the gitignored `syzygy/`): root
/// ranking, in-search probes, TB scores, PV extension, MultiPV and a high 50-move
/// counter.
#[test]
fn syzygy_search_matches_stockfish() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("syzygy");
    if !dir.join("KRvK.rtbz").exists() {
        eprintln!("skipping: tablebases not found in syzygy/");
        return;
    }
    if have_network() {
        replay_matches_golden(
            "syzygy_script.txt",
            "syzygy_golden.txt",
            dir.to_str().unwrap(),
        );
    }
}

#[test]
fn bench_signature_matches_stockfish() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    if !root.join("nn-1a298aa575a0.nnue").exists() {
        eprintln!("skipping: network file not found");
        return;
    }
    // Depth 7 keeps debug builds quick; `bench` (depth 13) gives 2497913 in C++.
    let out = Command::new(env!("CARGO_BIN_EXE_restockfish"))
        .current_dir(root)
        .args(["bench", "16", "1", "7"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("\nPosition: 51/51 ("), "{stderr}");
    assert!(stderr.contains("\nNodes searched  : 108256\n"), "{stderr}");
    assert_eq!(stdout.matches("\nbestmove ").count(), 51);
}

#[test]
fn multithreaded_bench_completes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    if !root.join("nn-1a298aa575a0.nnue").exists() {
        eprintln!("skipping: network file not found");
        return;
    }
    // Helper threads ignore the depth limit and must stop with the main thread.
    let out = Command::new(env!("CARGO_BIN_EXE_restockfish"))
        .current_dir(root)
        .args(["bench", "16", "3", "5"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stdout.starts_with(
        "Stockfish 19 by the Stockfish developers (see AUTHORS file)\ninfo string Using 3 threads\n"
    ));
    assert_eq!(stdout.matches("\nbestmove ").count(), 51);
    assert!(stderr.contains("\nPosition: 51/51 ("), "{stderr}");
}

#[test]
fn speedtest_reports_like_stockfish() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    if !root.join("nn-1a298aa575a0.nnue").exists() {
        eprintln!("skipping: network file not found");
        return;
    }
    let out = Command::new(env!("CARGO_BIN_EXE_restockfish"))
        .current_dir(root)
        .args(["speedtest", "2", "16", "1"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    // Search output is silenced; setting Threads reports the allocation.
    assert!(
        stdout.ends_with("\ninfo string Using 2 threads\n"),
        "{stdout}"
    );
    assert!(
        stderr.starts_with(
            "\rWarmup position 1/3\rWarmup position 2/3\rWarmup position 3/3\n\rPosition 1/258"
        ),
        "{stderr}"
    );
    for line in [
        "\rPosition 258/258\n===========================\nVersion                    : Stockfish 19\n",
        "\nUser invocation            : speedtest 2 16 1\n",
        "\nFilled invocation          : speedtest 2 16 1\n",
        "\nThread count               : 2\n",
        "\nTT size [MiB]              : 16\n",
        "\nHash max, avg [per mille]  : \n    single search          : ",
        "\nTotal nodes searched       : ",
        "\nNodes/second               : ",
    ] {
        assert!(stderr.contains(line), "missing {line:?} in {stderr}");
    }
}
