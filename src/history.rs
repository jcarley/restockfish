// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! History statistics for move ordering, reductions and evaluation correction. Port
//! of Stockfish `history.h`.
//!
//! Every entry is a relaxed atomic. The C++ uses relaxed atomics only for the tables
//! shared between threads; here per-thread tables use them too, so histories can be
//! updated through shared references while a `MovePicker` borrows them (relaxed
//! loads and stores compile to plain ones).

use std::sync::atomic::{AtomicI16, Ordering::Relaxed};

use crate::position::Position;
use crate::types::{Color, Piece, PieceType, Square};

pub const PAWN_HISTORY_BASE_SIZE: usize = 8192;
pub const UINT_16_HISTORY_SIZE: usize = 1 << 16;
pub const CORRHIST_BASE_SIZE: usize = UINT_16_HISTORY_SIZE;
pub const CORRECTION_HISTORY_LIMIT: i32 = 1024;
pub const LOW_PLY_HISTORY_SIZE: usize = 5;

/// One statistic, kept within `[-D, D]` by the "gravity" update (C++ `StatsEntry`).
#[derive(Default)]
#[repr(transparent)]
pub struct Stat<const D: i32>(AtomicI16);

impl<const D: i32> Stat<D> {
    #[inline(always)]
    pub fn get(&self) -> i32 {
        i32::from(self.0.load(Relaxed))
    }

    #[inline(always)]
    pub fn set(&self, v: i32) {
        self.0.store(v as i16, Relaxed);
    }

    /// Adds `bonus` (clamped to `[-D, D]`), pulled back towards zero in proportion to
    /// the current value, so the result stays within `[-D, D]`.
    #[inline(always)]
    pub fn update(&self, bonus: i32) {
        let clamped = bonus.clamp(-D, D);
        let val = self.get();
        let new = val + clamped - val * clamped.abs() / D;
        debug_assert!(new.abs() <= D);
        self.set(new);
    }
}

/// Values that are, or contain, statistics and can be filled with one value.
pub trait Fill {
    fn fill(&self, v: i32);
}

impl<const D: i32> Fill for Stat<D> {
    fn fill(&self, v: i32) {
        self.set(v);
    }
}

impl<T: Fill, const N: usize> Fill for [T; N] {
    fn fill(&self, v: i32) {
        self.iter().for_each(|x| x.fill(v));
    }
}

impl<T: Fill> Fill for [T] {
    fn fill(&self, v: i32) {
        self.iter().for_each(|x| x.fill(v));
    }
}

/// An array of default statistics.
fn stats<const D: i32, const N: usize>() -> [Stat<D>; N] {
    std::array::from_fn(|_| Stat::default())
}

/// A boxed `[T; N]` built element by element on the heap (these tables are far too
/// big for the stack).
fn heap_array<T, const N: usize>(mut make: impl FnMut() -> T) -> Box<[T; N]> {
    let v: Vec<T> = (0..N).map(|_| make()).collect();
    v.into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

/// Quiet-move success by `[color][move.raw()]` (from/to squares and move type).
/// See <https://www.chessprogramming.org/Butterfly_Boards>.
pub type ButterflyHistory = [[Stat<7183>; UINT_16_HISTORY_SIZE]; Color::NB];

/// Like the butterfly history, but per ply near the root: `[ply][move.raw()]`.
pub type LowPlyHistory = [[Stat<7183>; UINT_16_HISTORY_SIZE]; LOW_PLY_HISTORY_SIZE];

/// Capture success by `[moved piece][to][captured piece type]`.
pub type CapturePieceToHistory = [[[Stat<10692>; PieceType::NB]; Square::NB]; Piece::NB];

/// Move success by `[piece][to]`.
pub type PieceToHistory = [[Stat<30000>; Square::NB]; Piece::NB];

/// Success of a move given an earlier one: `[earlier piece][earlier to]` gives a
/// [`PieceToHistory`] for the later move.
pub type ContinuationHistory = [[PieceToHistory; Square::NB]; Piece::NB];

/// Static-evaluation correction by `[piece][to]` of a move.
pub type PieceToCorrectionHistory = [[Stat<CORRECTION_HISTORY_LIMIT>; Square::NB]; Piece::NB];

/// Correction for the static evaluation after a move pair (C++
/// `CorrectionHistory<Continuation>`).
pub type ContinuationCorrectionHistory = [[PieceToCorrectionHistory; Square::NB]; Piece::NB];

/// Pawn-structure history: one `[piece][to]` table per pawn-key bucket.
pub type PawnHistoryEntry = [[Stat<8192>; Square::NB]; Piece::NB];

/// Single TT-move statistic.
pub type TTMoveHistory = Stat<8192>;

pub fn new_butterfly_history() -> Box<ButterflyHistory> {
    heap_array(stats)
}

pub fn new_low_ply_history() -> Box<LowPlyHistory> {
    heap_array(stats)
}

pub fn new_capture_history() -> Box<CapturePieceToHistory> {
    heap_array(|| std::array::from_fn(|_| stats()))
}

pub fn new_continuation_history() -> Box<ContinuationHistory> {
    heap_array(|| std::array::from_fn(|_| std::array::from_fn(|_| stats())))
}

pub fn new_continuation_correction_history() -> Box<ContinuationCorrectionHistory> {
    heap_array(|| std::array::from_fn(|_| std::array::from_fn(|_| stats())))
}

/// The histories each search thread keeps for itself (fields of the C++ `Worker`).
pub struct ThreadHistories {
    pub main: Box<ButterflyHistory>,
    pub low_ply: Box<LowPlyHistory>,
    pub capture: Box<CapturePieceToHistory>,
    pub continuation_correction: Box<ContinuationCorrectionHistory>,
    pub tt_move: TTMoveHistory,
}

impl Default for ThreadHistories {
    fn default() -> Self {
        ThreadHistories {
            main: new_butterfly_history(),
            low_ply: new_low_ply_history(),
            capture: new_capture_history(),
            continuation_correction: new_continuation_correction_history(),
            tt_move: Stat::default(),
        }
    }
}

impl ThreadHistories {
    /// Initial values for a new game (part of C++ `Worker::clear`). The low-ply
    /// history isn't reset here; it is refilled at the start of every search.
    pub fn clear(&self) {
        self.main.fill(-5);
        self.capture.fill(-742);
        self.tt_move.set(0);
        self.continuation_correction.fill(5);
    }
}

/// Correction of the static evaluation by pawn, minor-piece and per-color non-pawn
/// structure, for one side to move.
#[derive(Default)]
pub struct CorrectionBundle {
    pub pawn: Stat<CORRECTION_HISTORY_LIMIT>,
    pub minor: Stat<CORRECTION_HISTORY_LIMIT>,
    pub non_pawn_white: Stat<CORRECTION_HISTORY_LIMIT>,
    pub non_pawn_black: Stat<CORRECTION_HISTORY_LIMIT>,
}

impl CorrectionBundle {
    pub fn non_pawn(&self, c: Color) -> &Stat<CORRECTION_HISTORY_LIMIT> {
        if c == Color::WHITE {
            &self.non_pawn_white
        } else {
            &self.non_pawn_black
        }
    }
}

impl Fill for CorrectionBundle {
    fn fill(&self, v: i32) {
        self.pawn.set(v);
        self.minor.set(v);
        self.non_pawn_white.set(v);
        self.non_pawn_black.set(v);
    }
}

/// Histories shared between search threads (C++ `SharedHistories`; NUMA-node
/// grouping isn't ported). Sizes scale with the thread count, a power of two.
pub struct SharedHistories {
    /// `[bucket][side to move]`, bucket from the pawn, minor or non-pawn key.
    pub correction_history: Box<[[CorrectionBundle; Color::NB]]>,
    /// `[in check][capture]`, each 2 MiB.
    continuation_history: [[Box<ContinuationHistory>; 2]; 2],
    pub pawn_history: Box<[PawnHistoryEntry]>,
}

impl SharedHistories {
    pub fn new(thread_count: usize) -> SharedHistories {
        assert!(thread_count.is_power_of_two());
        SharedHistories {
            correction_history: (0..CORRHIST_BASE_SIZE * thread_count)
                .map(|_| Default::default())
                .collect(),
            continuation_history: std::array::from_fn(|_| {
                std::array::from_fn(|_| new_continuation_history())
            }),
            pawn_history: (0..PAWN_HISTORY_BASE_SIZE * thread_count)
                .map(|_| std::array::from_fn(|_| stats()))
                .collect(),
        }
    }

    /// Initial values for a new game (the shared part of C++ `Worker::clear`).
    pub fn clear(&self) {
        self.correction_history.fill(-5);
        self.pawn_history.fill(-1338);
        for block in self.continuation_history.iter().flatten() {
            block.fill(-586);
        }
    }

    /// The continuation history for moves made `in_check` / as a `capture`.
    #[inline]
    pub fn continuation_history(&self, in_check: bool, capture: bool) -> &ContinuationHistory {
        &self.continuation_history[usize::from(in_check)][usize::from(capture)]
    }

    #[inline]
    pub fn pawn_entry(&self, pos: &Position) -> &PawnHistoryEntry {
        &self.pawn_history[pos.pawn_key() as usize & (self.pawn_history.len() - 1)]
    }

    #[inline]
    fn correction(&self, key: u64) -> &[CorrectionBundle; Color::NB] {
        &self.correction_history[key as usize & (self.correction_history.len() - 1)]
    }

    #[inline]
    pub fn pawn_correction_entry(&self, pos: &Position) -> &[CorrectionBundle; Color::NB] {
        self.correction(pos.pawn_key())
    }

    #[inline]
    pub fn minor_piece_correction_entry(&self, pos: &Position) -> &[CorrectionBundle; Color::NB] {
        self.correction(pos.minor_piece_key())
    }

    #[inline]
    pub fn non_pawn_correction_entry(
        &self,
        c: Color,
        pos: &Position,
    ) -> &[CorrectionBundle; Color::NB] {
        self.correction(pos.non_pawn_key(c))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gravity_update_matches_cpp_arithmetic() {
        let s = Stat::<7183>::default();
        s.update(100);
        assert_eq!(s.get(), 100);
        s.update(100); // 100 + 100 - 100*100/7183 = 199
        assert_eq!(s.get(), 199);

        s.set(-500);
        s.update(-300); // -500 - 300 - (-150000/7183 = -20, truncated) = -780
        assert_eq!(s.get(), -780);

        // Bonuses are clamped to [-D, D] and values never leave [-D, D].
        let s = Stat::<1024>::default();
        for _ in 0..1000 {
            s.update(5000);
            assert!(s.get() <= 1024);
        }
        assert_eq!(s.get(), 1024);
        s.update(i32::MIN / 2);
        assert_eq!(s.get(), 1024 - 1024 - 1024 * 1024 / 1024);
    }

    #[test]
    fn tables_allocate_and_fill() {
        let b = new_butterfly_history();
        b.fill(-5);
        assert_eq!(b[1][12345].get(), -5);

        let cont = new_continuation_history();
        cont.fill(-586);
        assert_eq!(
            cont[Piece::B_QUEEN.index()][63][Piece::W_KNIGHT.index()][0].get(),
            -586
        );

        let shared = SharedHistories::new(1);
        shared.correction_history.fill(-5);
        shared.pawn_history.fill(-1338);
        let pos = Position::startpos();
        assert_eq!(
            shared.pawn_entry(&pos)[Piece::W_PAWN.index()][Square::E4.index()].get(),
            -1338
        );
        assert_eq!(shared.pawn_correction_entry(&pos)[0].minor.get(), -5);
        assert!(!std::ptr::eq(
            shared.continuation_history(false, true),
            shared.continuation_history(true, true)
        ));
    }
}
