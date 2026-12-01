// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! UCI engine binary. With no arguments, reads UCI commands from stdin; otherwise runs
//! the arguments as a single command, e.g. `restockfish go perft 5`.

use std::process::ExitCode;

use restockfish::uci::{Output, UciEngine};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut uci = UciEngine::new(Output::stdout());
    let code = uci.run(&args, std::io::stdin().lock());
    ExitCode::from(code as u8)
}
