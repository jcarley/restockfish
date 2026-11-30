// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

use std::process::ExitCode;

use restockfish::perft::divide;
use restockfish::position::{Position, START_FEN};
use restockfish::uci;

const USAGE: &str = "usage: restockfish perft <depth> [--chess960] [fen]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("perft") => run_perft(&args[1..]),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::FAILURE
        }
    }
}

/// Prints the per-move node counts and the total, in the same format as Stockfish's
/// `go perft`, so the output can be diffed against the C++ engine.
fn run_perft(args: &[String]) -> ExitCode {
    let Some(Ok(depth)) = args.first().map(|d| d.parse::<i32>()) else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };

    let chess960 = args[1..].iter().any(|a| a == "--chess960");
    let fen_parts: Vec<&str> = args[1..]
        .iter()
        .filter(|a| *a != "--chess960")
        .map(String::as_str)
        .collect();
    let fen = if fen_parts.is_empty() {
        START_FEN.to_string()
    } else {
        fen_parts.join(" ")
    };

    let mut pos = match Position::from_fen(&fen, chess960) {
        Ok(pos) => pos,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };

    let mut nodes = 0;
    for (m, n) in divide(&mut pos, depth) {
        println!("{}: {n}", uci::format_move(m, chess960));
        nodes += n;
    }
    println!("\nNodes searched: {nodes}\n");
    ExitCode::SUCCESS
}
