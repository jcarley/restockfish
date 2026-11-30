// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Oracle: whatever update path the stack takes (forward, both-sides forward,
//! hybrid king move, cache refresh + backward), the resulting accumulator must equal
//! a from-scratch refresh exactly, for both perspectives.

use std::sync::OnceLock;

use super::*;
use crate::misc::Prng;
use crate::movegen::{GenType, MoveList};
use crate::nnue::network::{EVAL_FILE_DEFAULT_NAME, Network};

/// The real network if present, otherwise one with pseudo-random weights (the
/// oracle holds for any weights).
fn network() -> &'static Network {
    static NET: OnceLock<Network> = OnceLock::new();
    NET.get_or_init(|| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(EVAL_FILE_DEFAULT_NAME);
        if let Some((net, _)) = std::fs::read(path)
            .ok()
            .and_then(|b| Network::from_bytes(&b))
        {
            return net;
        }
        eprintln!("real network not found; using random weights");
        let mut net = Network::zeroed();
        let mut rng = Prng::new(7);
        let ft = &mut net.feature_transformer;
        ft.biases
            .iter_mut()
            .for_each(|w| *w = rng.rand() as i16 >> 6);
        ft.weights
            .iter_mut()
            .for_each(|w| *w = rng.rand() as i16 >> 6);
        ft.psqt_weights
            .iter_mut()
            .for_each(|w| *w = rng.rand() as i32 >> 12);
        ft.threat_and_pp_weights
            .iter_mut()
            .for_each(|w| *w = rng.rand() as i8);
        ft.threat_and_pp_psqt_weights
            .iter_mut()
            .for_each(|w| *w = rng.rand() as i32 >> 12);
        net
    })
}

const POSITIONS: &[(&str, bool)] = &[
    (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        false,
    ),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        false,
    ),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", false),
    (
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        false,
    ),
    (
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        false,
    ),
    (
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        false,
    ),
    ("8/1P4P1/8/3q4/4Q3/k7/1p4p1/4K3 w - - 0 1", false),
    (
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        true,
    ),
    (
        "2nnrbkr/p1qppppp/8/1ppb4/6PP/3PP3/PPP2P2/BQNNRBKR w HEhe - 1 9",
        true,
    ),
];

struct Harness {
    stack: AccumulatorStack,
    caches: AccumulatorCaches,
    checks: u64,
}

impl Harness {
    fn new() -> Harness {
        let ft = &network().feature_transformer;
        Harness {
            stack: AccumulatorStack::new(),
            caches: AccumulatorCaches::new(ft),
            checks: 0,
        }
    }

    /// Brings the stack up to date and compares with a full refresh.
    fn check(&mut self, pos: &Position, context: &str) {
        let net = network();
        self.stack
            .evaluate(pos, &net.feature_transformer, &mut self.caches);
        let expected = net.refreshed_accumulator(pos);
        let got = &self.stack.latest().acc;
        for c in [Color::WHITE, Color::BLACK] {
            let i = c.index();
            assert!(
                got.accumulation[i] == expected.accumulation[i],
                "accumulation {c:?} {context} at {}",
                pos.fen()
            );
            assert_eq!(
                got.psqt_accumulation[i],
                expected.psqt_accumulation[i],
                "psqt {c:?} {context} at {}",
                pos.fen()
            );
        }
        self.checks += 1;
    }

    fn do_move(&mut self, pos: &mut Position, m: crate::types::Move) {
        let gives_check = pos.gives_check(m);
        let dirties = self.stack.push();
        pos.do_move_dirty(m, gives_check, dirties);
    }

    fn undo_move(&mut self, pos: &mut Position, m: crate::types::Move) {
        pos.undo_move(m);
        self.stack.pop();
    }
}

/// Random games with lazy evaluation patterns: every ply, or at random plies, with
/// occasional take-backs and null moves. Caches persist across games.
fn random_games(h: &mut Harness, games: u32, plies: u32, seed: u64) {
    let mut rng = Prng::new(seed);
    for (g, &(fen, chess960)) in POSITIONS
        .iter()
        .cycle()
        .take(POSITIONS.len() * games as usize)
        .enumerate()
    {
        let mut pos = Position::from_fen(fen, chess960).unwrap();
        h.stack.reset();
        let every_ply = g % 2 == 0;
        let mut played = Vec::new();

        for ply in 0..plies {
            let moves = MoveList::new(&pos, GenType::Legal);
            if moves.is_empty() || played.len() + 2 >= AccumulatorStack::MAX_SIZE {
                break;
            }
            let m = moves[(rng.rand() % moves.len() as u64) as usize];
            h.do_move(&mut pos, m);
            played.push(m);

            if every_ply || rng.rand().is_multiple_of(3) {
                h.check(&pos, &format!("game {g} ply {ply}"));
            }
            // Occasionally take back a few moves and evaluate there.
            if rng.rand().is_multiple_of(17) {
                for _ in 0..(rng.rand() % 3 + 1).min(played.len() as u64) {
                    let m = played.pop().unwrap();
                    h.undo_move(&mut pos, m);
                }
                h.check(&pos, &format!("game {g} after takeback"));
            }
            // Null move: no new accumulator state.
            if pos.checkers().is_empty() && rng.rand().is_multiple_of(13) {
                pos.do_null_move();
                h.check(&pos, &format!("game {g} after null move"));
                pos.undo_null_move();
            }
        }
    }
}

/// Depth-first tree walk evaluating at every `stride`-th node.
fn walk(h: &mut Harness, pos: &mut Position, depth: u32, stride: u64, counter: &mut u64) {
    *counter += 1;
    if (*counter).is_multiple_of(stride) {
        h.check(pos, "tree walk");
    }
    if depth == 0 {
        return;
    }
    for &m in &MoveList::new(pos, GenType::Legal) {
        h.do_move(pos, m);
        walk(h, pos, depth - 1, stride, counter);
        h.undo_move(pos, m);
    }
}

fn run(games: u32, plies: u32, walk_depth: u32) -> PathStats {
    let mut h = Harness::new();
    random_games(&mut h, games, plies, 20261130);
    for &(fen, chess960) in POSITIONS {
        let mut pos = Position::from_fen(fen, chess960).unwrap();
        h.stack.reset();
        let mut counter = 0;
        walk(&mut h, &mut pos, walk_depth, 3, &mut counter);
    }
    eprintln!("{} checks, {:?}", h.checks, h.stack.stats);
    h.stack.stats
}

#[test]
fn incremental_matches_refresh() {
    let stats = run(2, 60, 2);
    assert!(stats.forward > 0, "forward path not exercised");
    assert!(stats.forward_both > 0, "forward-both path not exercised");
    assert!(stats.hybrid > 0, "hybrid path not exercised");
    assert!(stats.refresh > 0, "refresh path not exercised");
    assert!(stats.backward > 0, "backward path not exercised");
}

#[test]
#[ignore = "slow; run with --release -- --ignored"]
fn incremental_matches_refresh_deep() {
    run(30, 200, 3);
}

#[test]
fn evaluation_through_stack_matches_refresh() {
    // The network output (not just the accumulator) agrees along a game.
    let net = network();
    let mut h = Harness::new();
    let mut pos = Position::startpos();
    let mut rng = Prng::new(99);
    for _ in 0..40 {
        let moves = MoveList::new(&pos, GenType::Legal);
        if moves.is_empty() {
            break;
        }
        let m = moves[(rng.rand() % moves.len() as u64) as usize];
        h.do_move(&mut pos, m);
        let via_stack = net.evaluate(&pos, &mut h.stack, &mut h.caches);
        let acc = net.refreshed_accumulator(&pos);
        let via_refresh = net.evaluate_bucket(&pos, &acc, crate::nnue::network::bucket(&pos));
        assert_eq!(via_stack, via_refresh, "{}", pos.fen());
    }
}
