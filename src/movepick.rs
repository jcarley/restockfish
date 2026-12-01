// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Staged move ordering. Port of Stockfish `movepick.h/.cpp` (scalar path; the
//! AVX-512 sorter isn't ported). The C++ buffer pointers become indices.
//!
//! [`MovePicker::next_move`] returns one pseudo-legal move per call, best-looking
//! first: the TT move, then good captures (by capture history and victim value,
//! passing an SEE test), then quiet moves by history scores, then bad captures, then
//! bad quiets. Evasions, quiescence captures and ProbCut captures have their own
//! stages.

use crate::bitboard::Bitboard;
use crate::history::{
    ButterflyHistory, CapturePieceToHistory, LOW_PLY_HISTORY_SIZE, LowPlyHistory, PieceToHistory,
    SharedHistories,
};
use crate::movegen::{GenType, MoveList};
use crate::position::Position;
use crate::types::{Depth, MAX_MOVES, Move, PIECE_VALUE, PieceType};

/// A move with an ordering score (C++ `ExtMove`). Ordered by score only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtMove {
    pub mv: Move,
    pub value: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    // Main search.
    MainTt,
    CaptureInit,
    GoodCapture,
    QuietInit,
    GoodQuiet,
    BadCapture,
    BadQuiet,
    // Evasions (in check).
    EvasionTt,
    EvasionInit,
    Evasion,
    // ProbCut.
    ProbcutTt,
    ProbcutInit,
    Probcut,
    // Quiescence search.
    QsearchTt,
    QcaptureInit,
    Qcapture,
}

impl Stage {
    fn next(self) -> Stage {
        use Stage::*;
        match self {
            MainTt => CaptureInit,
            CaptureInit => GoodCapture,
            GoodCapture => QuietInit,
            QuietInit => GoodQuiet,
            GoodQuiet => BadCapture,
            BadCapture => BadQuiet,
            EvasionTt => EvasionInit,
            EvasionInit => Evasion,
            ProbcutTt => ProbcutInit,
            ProbcutInit => Probcut,
            QsearchTt => QcaptureInit,
            QcaptureInit => Qcapture,
            BadQuiet | Evasion | Probcut | Qcapture => unreachable!("no stage after {self:?}"),
        }
    }
}

/// Sorts `moves` in descending order of value down to `limit`, in place, like the C++
/// scalar implementation: values below `limit` end up after the sorted ones in an
/// unspecified (but deterministic) order. The first element counts as sorted
/// whatever its value.
pub fn partial_insertion_sort(moves: &mut [ExtMove], limit: i32) {
    let mut sorted_end = 0;
    for p in 1..moves.len() {
        if moves[p].value >= limit {
            let tmp = moves[p];
            sorted_end += 1;
            moves[p] = moves[sorted_end];
            let mut q = sorted_end;
            while q != 0 && moves[q - 1].value < tmp.value {
                moves[q] = moves[q - 1];
                q -= 1;
            }
            moves[q] = tmp;
        }
    }
}

/// Quiet moves scoring at most this are "bad" and tried after the bad captures.
const GOOD_QUIET_THRESHOLD: i32 = -14000;

/// The position isn't stored: the search makes and unmakes moves on it between
/// calls, so it is passed to [`MovePicker::next_move`] instead (it must be the same
/// position the picker was created for).
pub struct MovePicker<'a> {
    main_history: Option<&'a ButterflyHistory>,
    low_ply_history: Option<&'a LowPlyHistory>,
    capture_history: &'a CapturePieceToHistory,
    /// Continuation histories of the previous moves (index 0 = 1 ply ago, up to 6);
    /// the quiescence search passes only the first.
    continuation_history: &'a [&'a PieceToHistory],
    shared_history: Option<&'a SharedHistories>,
    tt_move: Move,
    moves: [ExtMove; MAX_MOVES],
    cur: usize,
    end_cur: usize,
    end_bad_captures: usize,
    end_captures: usize,
    end_generated: usize,
    stage: Stage,
    threshold: i32,
    depth: Depth,
    ply: i32,
    skip_quiets: bool,
}

impl<'a> MovePicker<'a> {
    /// Move picker for the main search (`depth > 0`) or quiescence search, or for
    /// evasions when in check. The TT move is used only if pseudo-legal.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pos: &Position,
        tt_move: Move,
        depth: Depth,
        main_history: &'a ButterflyHistory,
        low_ply_history: &'a LowPlyHistory,
        capture_history: &'a CapturePieceToHistory,
        continuation_history: &'a [&'a PieceToHistory],
        shared_history: &'a SharedHistories,
        ply: i32,
    ) -> MovePicker<'a> {
        let usable_tt = tt_move.is_some() && pos.pseudo_legal(tt_move);
        let first = if pos.checkers().any() {
            Stage::EvasionTt
        } else if depth > 0 {
            Stage::MainTt
        } else {
            Stage::QsearchTt
        };
        MovePicker {
            stage: if usable_tt { first } else { first.next() },
            ..Self::empty(
                tt_move,
                capture_history,
                continuation_history,
                depth,
                ply,
                0,
            )
        }
        .with_histories(main_history, low_ply_history, shared_history)
    }

    /// Move picker for ProbCut: captures whose SEE is at least `threshold`.
    pub fn new_probcut(
        pos: &Position,
        tt_move: Move,
        threshold: i32,
        capture_history: &'a CapturePieceToHistory,
    ) -> MovePicker<'a> {
        debug_assert!(pos.checkers().is_empty());
        let usable_tt =
            tt_move.is_some() && pos.capture_stage(tt_move) && pos.pseudo_legal(tt_move);
        MovePicker {
            stage: if usable_tt {
                Stage::ProbcutTt
            } else {
                Stage::ProbcutInit
            },
            ..Self::empty(tt_move, capture_history, &[], 0, 0, threshold)
        }
    }

    fn empty(
        tt_move: Move,
        capture_history: &'a CapturePieceToHistory,
        continuation_history: &'a [&'a PieceToHistory],
        depth: Depth,
        ply: i32,
        threshold: i32,
    ) -> MovePicker<'a> {
        MovePicker {
            main_history: None,
            low_ply_history: None,
            capture_history,
            continuation_history,
            shared_history: None,
            tt_move,
            moves: [ExtMove::default(); MAX_MOVES],
            cur: 0,
            end_cur: 0,
            end_bad_captures: 0,
            end_captures: 0,
            end_generated: 0,
            stage: Stage::MainTt,
            threshold,
            depth,
            ply,
            skip_quiets: false,
        }
    }

    fn with_histories(
        mut self,
        main: &'a ButterflyHistory,
        low_ply: &'a LowPlyHistory,
        shared: &'a SharedHistories,
    ) -> Self {
        self.main_history = Some(main);
        self.low_ply_history = Some(low_ply);
        self.shared_history = Some(shared);
        self
    }

    /// Stops emitting quiet moves (late move pruning).
    pub fn skip_quiet_moves(&mut self) {
        self.skip_quiets = true;
    }

    /// Generates moves of `gen_type` into the buffer at `self.cur` and scores them;
    /// returns the end index.
    fn score(&mut self, pos: &Position, gen_type: GenType) -> usize {
        let us = pos.side_to_move();
        let list = MoveList::new(pos, gen_type);

        // Squares attacked by pieces cheaper than each piece type.
        let mut threat_by_lesser = [Bitboard::EMPTY; PieceType::KING.0 as usize + 1];
        if gen_type == GenType::Quiets {
            let pawn = pos.attacks_by(!us, PieceType::PAWN);
            threat_by_lesser[PieceType::KNIGHT.index()] = pawn;
            threat_by_lesser[PieceType::BISHOP.index()] = pawn;
            threat_by_lesser[PieceType::ROOK.index()] = pos.attacks_by(!us, PieceType::KNIGHT)
                | pos.attacks_by(!us, PieceType::BISHOP)
                | pawn;
            threat_by_lesser[PieceType::QUEEN.index()] =
                pos.attacks_by(!us, PieceType::ROOK) | threat_by_lesser[PieceType::ROOK.index()];
        }

        let mut it = self.cur;
        for &m in list.iter() {
            let from = m.from_sq();
            let to = m.to_sq();
            let pc = pos.moved_piece(m);
            let pt = pc.type_of();
            let captured = pos.piece_on(to);
            let (pci, toi) = (pc.index(), to.index());

            let value = match gen_type {
                GenType::Captures => {
                    self.capture_history[pci][toi][captured.type_of().index()].get()
                        + 7 * PIECE_VALUE[captured.index()]
                }
                GenType::Quiets => {
                    let main = self.main_history.expect("main search picker");
                    let shared = self.shared_history.expect("main search picker");
                    let ch = self.continuation_history;
                    let mut v = 2 * main[us.index()][usize::from(m.raw())].get();
                    v += 2 * shared.pawn_entry(pos)[pci][toi].get();
                    v += ch[0][pci][toi].get();
                    v += ch[1][pci][toi].get();
                    v += ch[2][pci][toi].get();
                    v += ch[3][pci][toi].get();
                    v += ch[5][pci][toi].get();

                    // Bonus for checks.
                    if pos.check_squares(pt).contains(to) && pos.see_ge(m, -75) {
                        v += 16384;
                    }

                    // Penalty for moving onto a square attacked by a lesser piece, or
                    // bonus for escaping such an attack.
                    let threats = threat_by_lesser[pt.index()];
                    let escape =
                        i32::from(threats.contains(from)) - i32::from(threats.contains(to));
                    v += PIECE_VALUE[pt.index()] * 20 * escape;

                    if (self.ply as usize) < LOW_PLY_HISTORY_SIZE {
                        let low_ply = self.low_ply_history.expect("main search picker");
                        v += 8 * low_ply[self.ply as usize][usize::from(m.raw())].get()
                            / (1 + self.ply);
                    }
                    v
                }
                _ => {
                    // Evasions: captures by victim value first, then quiets by history.
                    if pos.capture_stage(m) {
                        PIECE_VALUE[captured.index()] + (1 << 28)
                    } else {
                        let main = self.main_history.expect("main search picker");
                        main[us.index()][usize::from(m.raw())].get()
                            + self.continuation_history[0][pci][toi].get()
                    }
                }
            };
            self.moves[it] = ExtMove { mv: m, value };
            it += 1;
        }
        it
    }

    /// Returns the next move from `cur..end_cur` passing `filter`, skipping the TT
    /// move (already emitted). `filter` may rearrange the buffer (it gets `self`).
    fn select(
        &mut self,
        pos: &Position,
        mut filter: impl FnMut(&mut Self, &Position) -> bool,
    ) -> Move {
        while self.cur < self.end_cur {
            if self.moves[self.cur].mv != self.tt_move && filter(self, pos) {
                self.cur += 1;
                return self.moves[self.cur - 1].mv;
            }
            self.cur += 1;
        }
        Move::NONE
    }

    /// The next pseudo-legal move, or `Move::NONE` when there are no more.
    pub fn next_move(&mut self, pos: &Position) -> Move {
        loop {
            match self.stage {
                Stage::MainTt | Stage::EvasionTt | Stage::QsearchTt | Stage::ProbcutTt => {
                    self.stage = self.stage.next();
                    return self.tt_move;
                }

                Stage::CaptureInit | Stage::ProbcutInit | Stage::QcaptureInit => {
                    self.cur = 0;
                    self.end_bad_captures = 0;
                    self.end_cur = self.score(pos, GenType::Captures);
                    self.end_captures = self.end_cur;
                    partial_insertion_sort(&mut self.moves[self.cur..self.end_cur], i32::MIN);
                    self.stage = self.stage.next();
                }

                Stage::GoodCapture => {
                    // Captures failing SEE are moved to the front, as bad captures.
                    let m = self.select(pos, |p, pos| {
                        let em = p.moves[p.cur];
                        if pos.see_ge(em.mv, -em.value / 18) {
                            return true;
                        }
                        p.moves.swap(p.end_bad_captures, p.cur);
                        p.end_bad_captures += 1;
                        false
                    });
                    if m.is_some() {
                        return m;
                    }
                    self.stage = Stage::QuietInit;
                }

                Stage::QuietInit => {
                    if !self.skip_quiets {
                        // Quiets go right after the captures (cur == end_captures here).
                        self.end_cur = self.score(pos, GenType::Quiets);
                        self.end_generated = self.end_cur;
                        partial_insertion_sort(
                            &mut self.moves[self.cur..self.end_cur],
                            -3560 * self.depth,
                        );
                    }
                    self.stage = Stage::GoodQuiet;
                }

                Stage::GoodQuiet => {
                    if !self.skip_quiets {
                        let m =
                            self.select(pos, |p, _| p.moves[p.cur].value > GOOD_QUIET_THRESHOLD);
                        if m.is_some() {
                            return m;
                        }
                    }
                    // Loop over the bad captures next.
                    self.cur = 0;
                    self.end_cur = self.end_bad_captures;
                    self.stage = Stage::BadCapture;
                }

                Stage::BadCapture => {
                    let m = self.select(pos, |_, _| true);
                    if m.is_some() {
                        return m;
                    }
                    // Then over the quiets again, for the bad ones.
                    self.cur = self.end_captures;
                    self.end_cur = self.end_generated;
                    self.stage = Stage::BadQuiet;
                }

                Stage::BadQuiet => {
                    if self.skip_quiets {
                        return Move::NONE;
                    }
                    return self.select(pos, |p, _| p.moves[p.cur].value <= GOOD_QUIET_THRESHOLD);
                }

                Stage::EvasionInit => {
                    self.cur = 0;
                    self.end_cur = self.score(pos, GenType::Evasions);
                    self.end_generated = self.end_cur;
                    partial_insertion_sort(&mut self.moves[self.cur..self.end_cur], i32::MIN);
                    self.stage = Stage::Evasion;
                }

                Stage::Evasion | Stage::Qcapture => return self.select(pos, |_, _| true),

                Stage::Probcut => {
                    let threshold = self.threshold;
                    return self.select(pos, |p, pos| pos.see_ge(p.moves[p.cur].mv, threshold));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{
        Fill, new_butterfly_history, new_capture_history, new_continuation_history,
        new_low_ply_history,
    };
    use crate::misc::Prng;
    use crate::types::Square;

    fn ext(values: &[i32]) -> Vec<ExtMove> {
        values
            .iter()
            .map(|&value| ExtMove {
                mv: Move::NONE,
                value,
            })
            .collect()
    }

    fn values(moves: &[ExtMove]) -> Vec<i32> {
        moves.iter().map(|m| m.value).collect()
    }

    #[test]
    fn partial_insertion_sort_matches_cpp_order() {
        // Worked through the C++ algorithm by hand.
        let mut m = ext(&[5, 1, 9, 3, 7]);
        partial_insertion_sort(&mut m, 4);
        assert_eq!(values(&m), [9, 7, 5, 3, 1]);

        // The first element counts as sorted even when below the limit.
        let mut m = ext(&[1, 8, 2, 6]);
        partial_insertion_sort(&mut m, 5);
        assert_eq!(values(&m), [8, 6, 1, 2]);

        let mut m = ext(&[3, -2, 7, 7, 0]);
        partial_insertion_sort(&mut m, i32::MIN);
        assert_eq!(values(&m), [7, 7, 3, 0, -2]);
    }

    struct Histories {
        main: Box<ButterflyHistory>,
        low_ply: Box<LowPlyHistory>,
        capture: Box<CapturePieceToHistory>,
        cont: Box<crate::history::ContinuationHistory>,
        shared: SharedHistories,
    }

    /// Histories filled with pseudo-random values, so orderings vary.
    fn random_histories(seed: u64) -> Histories {
        let h = Histories {
            main: new_butterfly_history(),
            low_ply: new_low_ply_history(),
            capture: new_capture_history(),
            cont: new_continuation_history(),
            shared: SharedHistories::new(1),
        };
        let mut rng = Prng::new(seed);
        let mut r = || (rng.rand() % 20000) as i32 - 10000;
        for side in h.main.iter() {
            for s in side.iter() {
                s.set(r());
            }
        }
        h.low_ply.fill(0);
        for a in h.capture.iter().flatten().flatten() {
            a.set(r());
        }
        for a in h.cont.iter().flatten().flatten().flatten() {
            a.set(r());
        }
        for a in h.shared.pawn_history.iter().flatten().flatten() {
            a.set(r() / 4);
        }
        h
    }

    fn drain(mp: &mut MovePicker, pos: &Position) -> Vec<Move> {
        let mut out = Vec::new();
        loop {
            let m = mp.next_move(pos);
            if m == Move::NONE {
                return out;
            }
            out.push(m);
        }
    }

    fn sorted(mut v: Vec<Move>) -> Vec<u16> {
        v.sort_by_key(|m| m.raw());
        v.into_iter().map(|m| m.raw()).collect()
    }

    const FENS: &[&str] = &[
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "4k3/8/8/8/8/8/3q4/4K3 w - - 0 1",
    ];

    #[test]
    fn every_stage_emits_exactly_its_moves_once() {
        let h = random_histories(11);
        let cont_refs: Vec<&PieceToHistory> = (0..6).map(|i| &h.cont[i + 1][i * 7]).collect();
        let mut rng = Prng::new(5);

        for fen in FENS {
            let pos = Position::from_fen(fen, false).unwrap();
            let in_check = pos.checkers().any();
            let gen_main = if in_check {
                GenType::Evasions
            } else {
                GenType::NonEvasions
            };
            let pseudo_legal = MoveList::new(&pos, gen_main).to_vec();
            let captures_or_evasions = if in_check {
                pseudo_legal.clone()
            } else {
                MoveList::new(&pos, GenType::Captures).to_vec()
            };

            // Try with no TT move, each real move as the TT move, and a bogus one.
            let mut tt_moves = vec![Move::NONE, Move::new(Square::A1, Square::H8)];
            tt_moves.extend(
                pseudo_legal
                    .iter()
                    .copied()
                    .filter(|_| rng.rand().is_multiple_of(4)),
            );

            for &tt in &tt_moves {
                let usable = tt.is_some() && pos.pseudo_legal(tt);
                let new = |depth| {
                    MovePicker::new(
                        &pos, tt, depth, &h.main, &h.low_ply, &h.capture, &cont_refs, &h.shared, 2,
                    )
                };

                // Main search: all pseudo-legal moves, the TT move first.
                let got = drain(&mut new(5), &pos);
                assert_eq!(
                    sorted(got.clone()),
                    sorted(pseudo_legal.clone()),
                    "{fen} tt {tt:?}"
                );
                if usable {
                    assert_eq!(got[0], tt);
                }

                // Quiescence: captures (or evasions), plus a usable TT move.
                let mut expected = captures_or_evasions.clone();
                if usable && !expected.contains(&tt) {
                    expected.push(tt);
                }
                assert_eq!(
                    sorted(drain(&mut new(0), &pos)),
                    sorted(expected),
                    "qsearch {fen}"
                );

                // Skipping quiets from the start leaves the captures (and TT move).
                if !in_check {
                    let mut mp = new(5);
                    mp.skip_quiet_moves();
                    let mut expected = captures_or_evasions.clone();
                    if usable && !expected.contains(&tt) {
                        expected.push(tt);
                    }
                    assert_eq!(
                        sorted(drain(&mut mp, &pos)),
                        sorted(expected),
                        "skip quiets {fen}"
                    );

                    // ProbCut: captures passing SEE, plus a usable capturing TT move.
                    for threshold in [-200, 0, 300] {
                        let mut mp = MovePicker::new_probcut(&pos, tt, threshold, &h.capture);
                        let mut expected: Vec<Move> = MoveList::new(&pos, GenType::Captures)
                            .iter()
                            .copied()
                            .filter(|&m| m != tt && pos.see_ge(m, threshold))
                            .collect();
                        if tt.is_some() && pos.capture_stage(tt) && pos.pseudo_legal(tt) {
                            expected.push(tt);
                        }
                        assert_eq!(
                            sorted(drain(&mut mp, &pos)),
                            sorted(expected),
                            "probcut {threshold} {fen}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn good_captures_come_before_quiets_and_in_score_order() {
        let h = random_histories(3);
        let cont_refs: Vec<&PieceToHistory> = (0..6).map(|i| &h.cont[i + 1][i]).collect();
        let pos = Position::from_fen(FENS[1], false).unwrap();
        let mut mp = MovePicker::new(
            &pos,
            Move::NONE,
            5,
            &h.main,
            &h.low_ply,
            &h.capture,
            &cont_refs,
            &h.shared,
            2,
        );

        // The first moves are captures that pass the SEE test, in descending score.
        let mut last_score = i32::MAX;
        loop {
            let m = mp.next_move(&pos);
            if !pos.capture_stage(m) {
                break;
            }
            let score = h.capture[pos.moved_piece(m).index()][m.to_sq().index()]
                [pos.piece_on(m.to_sq()).type_of().index()]
            .get()
                + 7 * PIECE_VALUE[pos.piece_on(m.to_sq()).index()];
            assert!(score <= last_score, "captures out of order");
            last_score = score;
        }
    }
}
