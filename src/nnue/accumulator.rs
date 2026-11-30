// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Incrementally updated accumulators. Port of Stockfish `nnue/nnue_accumulator.h/.cpp`.
//!
//! The search pushes one [`AccumulatorState`] per move (with the move's [`Dirties`]),
//! and accumulators are computed lazily on evaluation, per perspective, by the cheapest
//! of: forward incremental updates from the last computed state (both perspectives at
//! once when possible); a "hybrid" update for a king move within the same board half;
//! or a refresh from the per-king-square cache ("Finny tables", an idea from Luecx,
//! author of Koivisto) followed by backward updates to the states in between.
//!
//! All arithmetic is wrapping i16/i32, as in the C++ vector code, so the order of
//! additions doesn't affect the result.

use super::feature_transformer::{Accumulator, FeatureTransformer, HALF_DIMENSIONS, PSQT_BUCKETS};
use super::features::{full_threats, half_ka_v2_hm, pp_3wide};
use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{Color, Dirties, MAX_PLY, Piece, PieceType, Square};

type PsqList = half_ka_v2_hm::IndexList;
type ThreatList = full_threats::IndexList;

/// One ply: the accumulator (valid per perspective when `computed`) and the
/// changes the move into this ply made.
#[derive(Clone)]
pub struct AccumulatorState {
    pub acc: Accumulator,
    pub computed: [bool; Color::NB],
    pub dirties: Dirties,
}

/// A cached piece-square-only accumulator for one king square and perspective,
/// together with the board it was computed for.
#[derive(Clone)]
struct CacheEntry {
    accumulation: [i16; HALF_DIMENSIONS],
    psqt_accumulation: [i32; PSQT_BUCKETS],
    pieces: [Piece; Square::NB],
    piece_bb: Bitboard,
}

/// Per-thread refresh cache: one entry per king square and perspective.
pub struct AccumulatorCaches {
    /// Indexed `[king square * 2 + perspective]`.
    entries: Box<[CacheEntry]>,
}

impl AccumulatorCaches {
    pub fn new(ft: &FeatureTransformer) -> AccumulatorCaches {
        let mut caches = AccumulatorCaches {
            entries: vec![
                CacheEntry {
                    accumulation: [0; HALF_DIMENSIONS],
                    psqt_accumulation: [0; PSQT_BUCKETS],
                    pieces: [Piece::NONE; Square::NB],
                    piece_bb: Bitboard::EMPTY,
                };
                Square::NB * Color::NB
            ]
            .into_boxed_slice(),
        };
        caches.clear(ft);
        caches
    }

    /// Resets every entry to the empty board: biases only, no pieces.
    pub fn clear(&mut self, ft: &FeatureTransformer) {
        for e in self.entries.iter_mut() {
            e.accumulation.copy_from_slice(&ft.biases);
            e.psqt_accumulation = [0; PSQT_BUCKETS];
            e.pieces = [Piece::NONE; Square::NB];
            e.piece_bb = Bitboard::EMPTY;
        }
    }

    fn index(ksq: Square, perspective: Color) -> usize {
        ksq.index() * Color::NB + perspective.index()
    }
}

/// Which update paths ran, for tests to confirm coverage.
#[cfg(test)]
#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct PathStats {
    pub forward: u64,
    pub forward_both: u64,
    pub hybrid: u64,
    pub refresh: u64,
    pub backward: u64,
}

/// Stack of accumulator states, one per ply from the search root.
pub struct AccumulatorStack {
    states: Box<[AccumulatorState]>,
    size: usize,
    #[cfg(test)]
    pub(crate) stats: PathStats,
}

impl Default for AccumulatorStack {
    fn default() -> Self {
        Self::new()
    }
}

const MIN_PIECE_COUNT_HYBRID: i32 = 15;

impl AccumulatorStack {
    pub const MAX_SIZE: usize = MAX_PLY as usize + 1;

    pub fn new() -> AccumulatorStack {
        let empty = AccumulatorState {
            acc: Accumulator {
                accumulation: [[0; HALF_DIMENSIONS]; Color::NB],
                psqt_accumulation: [[0; PSQT_BUCKETS]; Color::NB],
            },
            computed: [false; Color::NB],
            dirties: Dirties::default(),
        };
        AccumulatorStack {
            states: vec![empty; Self::MAX_SIZE].into_boxed_slice(),
            size: 1,
            #[cfg(test)]
            stats: PathStats::default(),
        }
    }

    /// The state for the current position.
    pub fn latest(&self) -> &AccumulatorState {
        &self.states[self.size - 1]
    }

    /// Starts over at a new root position; nothing is computed.
    pub fn reset(&mut self) {
        let root = &mut self.states[0];
        root.dirties = Dirties::default();
        root.computed = [false; Color::NB];
        self.size = 1;
    }

    /// Pushes a state for a move about to be made; pass the returned `Dirties` to
    /// [`Position::do_move_dirty`]. (Null moves don't push.)
    pub fn push(&mut self) -> &mut Dirties {
        assert!(self.size < Self::MAX_SIZE, "accumulator stack overflow");
        let st = &mut self.states[self.size];
        st.computed = [false; Color::NB];
        st.dirties.dirty_threats.clear();
        st.dirties.dirty_pawn_pairs = Default::default();
        self.size += 1;
        &mut st.dirties
    }

    /// Pops the state of a move that was undone.
    pub fn pop(&mut self) {
        debug_assert!(self.size > 1);
        self.size -= 1;
    }

    /// Brings the latest accumulator up to date for both perspectives.
    pub fn evaluate(
        &mut self,
        pos: &Position,
        ft: &FeatureTransformer,
        cache: &mut AccumulatorCaches,
    ) {
        let last_white = self.find_last_usable_accumulator(Color::WHITE);
        let last_black = self.find_last_usable_accumulator(Color::BLACK);

        if self.states[last_white].computed[Color::WHITE.index()]
            && self.states[last_black].computed[Color::BLACK.index()]
        {
            self.forward_update_incremental_both(pos, ft, last_white, last_black);
        } else {
            self.evaluate_side(Color::WHITE, pos, ft, cache, last_white);
            self.evaluate_side(Color::BLACK, pos, ft, cache, last_black);
        }
    }

    fn evaluate_side(
        &mut self,
        perspective: Color,
        pos: &Position,
        ft: &FeatureTransformer,
        cache: &mut AccumulatorCaches,
        last_usable: usize,
    ) {
        let p = perspective.index();
        if self.states[last_usable].computed[p] {
            self.forward_update_incremental(perspective, pos, ft, last_usable);
            return;
        }

        let dp = self.latest().dirties.dirty_piece;
        if dp.pc == Piece::new(perspective, PieceType::KING)
            && self.size >= 2
            && self.states[self.size - 2].computed[p]
            && pos.count_both(PieceType::ALL) >= MIN_PIECE_COUNT_HYBRID
            // King stays on the same half of the board, so threat features don't change orientation.
            && (dp.from.0 & 0b100) == (dp.to.0 & 0b100)
            && dp.add_sq == Square::NONE
        // not castling
        {
            #[cfg(test)]
            {
                self.stats.hybrid += 1;
            }
            let (prev, rest) = self.states[self.size - 2..self.size].split_at_mut(1);
            update_accumulator_hybrid(perspective, pos, ft, &mut rest[0], &prev[0], cache);
            return;
        }

        #[cfg(test)]
        {
            self.stats.refresh += 1;
        }
        let last = self.size - 1;
        update_accumulator_refresh_cache(perspective, ft, pos, &mut self.states[last], cache);
        self.backward_update_incremental(perspective, pos, ft, last_usable);
    }

    /// The latest state that is either computed or right before a change that needs
    /// a refresh (a move of the perspective's own king, changing its king bucket).
    fn find_last_usable_accumulator(&self, perspective: Color) -> usize {
        for idx in (1..self.size).rev() {
            let st = &self.states[idx];
            if st.computed[perspective.index()]
                || half_ka_v2_hm::requires_refresh(&st.dirties.dirty_piece, perspective)
            {
                return idx;
            }
        }
        0
    }

    fn forward_update_incremental(
        &mut self,
        perspective: Color,
        pos: &Position,
        ft: &FeatureTransformer,
        begin: usize,
    ) {
        debug_assert!(self.states[begin].computed[perspective.index()]);
        let ksq = pos.king_square(perspective);
        for next in begin + 1..self.size {
            #[cfg(test)]
            {
                self.stats.forward += 1;
            }
            let (done, todo) = self.states.split_at_mut(next);
            update_accumulator_incremental(
                true,
                perspective,
                ft,
                ksq,
                &mut todo[0],
                &done[next - 1],
            );
        }
        debug_assert!(self.latest().computed[perspective.index()]);
    }

    /// Fills states `end..size-1` from the (refreshed) latest one, undoing each later
    /// state's changes. All of them have the current king square.
    fn backward_update_incremental(
        &mut self,
        perspective: Color,
        pos: &Position,
        ft: &FeatureTransformer,
        end: usize,
    ) {
        debug_assert!(self.latest().computed[perspective.index()]);
        let ksq = pos.king_square(perspective);
        for next in (end..self.size - 1).rev() {
            #[cfg(test)]
            {
                self.stats.backward += 1;
            }
            let (todo, done) = self.states.split_at_mut(next + 1);
            update_accumulator_incremental(false, perspective, ft, ksq, &mut todo[next], &done[0]);
        }
        debug_assert!(self.states[end].computed[perspective.index()]);
    }

    fn forward_update_incremental_both(
        &mut self,
        pos: &Position,
        ft: &FeatureTransformer,
        white_begin: usize,
        black_begin: usize,
    ) {
        let white_ksq = pos.king_square(Color::WHITE);
        let black_ksq = pos.king_square(Color::BLACK);
        let shared_begin = white_begin.max(black_begin);

        // Catch up the lagging perspective, then do the common suffix for both at once.
        for (c, begin, ksq) in [
            (Color::WHITE, white_begin, white_ksq),
            (Color::BLACK, black_begin, black_ksq),
        ] {
            for next in begin + 1..=shared_begin {
                #[cfg(test)]
                {
                    self.stats.forward += 1;
                }
                let (done, todo) = self.states.split_at_mut(next);
                update_accumulator_incremental(true, c, ft, ksq, &mut todo[0], &done[next - 1]);
            }
        }
        for next in shared_begin + 1..self.size {
            #[cfg(test)]
            {
                self.stats.forward_both += 1;
            }
            let (done, todo) = self.states.split_at_mut(next);
            update_accumulator_incremental_both(
                ft,
                white_ksq,
                black_ksq,
                &mut todo[0],
                &done[next - 1],
            );
        }
        debug_assert!(self.latest().computed == [true, true]);
    }
}

/// `to = from - removed + added` for one perspective's accumulation and PSQT.
#[allow(clippy::too_many_arguments)]
fn apply_combined(
    ft: &FeatureTransformer,
    from_acc: &[i16; HALF_DIMENSIONS],
    from_psqt: &[i32; PSQT_BUCKETS],
    to_acc: &mut [i16; HALF_DIMENSIONS],
    to_psqt: &mut [i32; PSQT_BUCKETS],
    psq_added: &[u16],
    psq_removed: &[u16],
    thr_added: &[u16],
    thr_removed: &[u16],
) {
    to_acc.copy_from_slice(from_acc);
    to_psqt.copy_from_slice(from_psqt);
    for &i in psq_removed {
        ft.apply_psq(to_acc, to_psqt, usize::from(i), false);
    }
    for &i in psq_added {
        ft.apply_psq(to_acc, to_psqt, usize::from(i), true);
    }
    for &i in thr_removed {
        ft.apply_threat(to_acc, to_psqt, usize::from(i), false);
    }
    for &i in thr_added {
        ft.apply_threat(to_acc, to_psqt, usize::from(i), true);
    }
}

/// Computes `target` from `computed` for one perspective. Forward: `target` is the
/// later state and its changes apply. Backward: `target` is the earlier state and
/// `computed`'s changes are undone (added and removed swapped).
fn update_accumulator_incremental(
    forward: bool,
    perspective: Color,
    ft: &FeatureTransformer,
    ksq: Square,
    target: &mut AccumulatorState,
    computed: &AccumulatorState,
) {
    let p = perspective.index();
    debug_assert!(computed.computed[p] && !target.computed[p]);

    let dirties = if forward {
        &target.dirties
    } else {
        &computed.dirties
    };
    let (mut psq_removed, mut psq_added) = (PsqList::new(), PsqList::new());
    let (mut thr_removed, mut thr_added) = (ThreatList::new(), ThreatList::new());
    {
        let (psq_r, psq_a, thr_r, thr_a) = if forward {
            (
                &mut psq_removed,
                &mut psq_added,
                &mut thr_removed,
                &mut thr_added,
            )
        } else {
            (
                &mut psq_added,
                &mut psq_removed,
                &mut thr_added,
                &mut thr_removed,
            )
        };
        full_threats::append_changed_indices(
            perspective,
            ksq,
            &dirties.dirty_threats,
            thr_r,
            thr_a,
        );
        pp_3wide::append_changed_indices(perspective, ksq, &dirties.dirty_pawn_pairs, thr_r, thr_a);
        half_ka_v2_hm::append_changed_indices(perspective, ksq, &dirties.dirty_piece, psq_r, psq_a);
    }

    apply_combined(
        ft,
        &computed.acc.accumulation[p],
        &computed.acc.psqt_accumulation[p],
        &mut target.acc.accumulation[p],
        &mut target.acc.psqt_accumulation[p],
        &psq_added,
        &psq_removed,
        &thr_added,
        &thr_removed,
    );
    target.computed[p] = true;
}

/// Forward update of both perspectives at once.
fn update_accumulator_incremental_both(
    ft: &FeatureTransformer,
    white_ksq: Square,
    black_ksq: Square,
    target: &mut AccumulatorState,
    computed: &AccumulatorState,
) {
    debug_assert!(computed.computed == [true, true] && target.computed == [false, false]);
    let mut psq_removed = [PsqList::new(), PsqList::new()];
    let mut psq_added = [PsqList::new(), PsqList::new()];
    let [mut wr, mut wa, mut br, mut ba] = [
        ThreatList::new(),
        ThreatList::new(),
        ThreatList::new(),
        ThreatList::new(),
    ];

    let d = &target.dirties;
    full_threats::append_changed_indices_both(
        white_ksq,
        black_ksq,
        &d.dirty_threats,
        &mut wr,
        &mut wa,
        &mut br,
        &mut ba,
    );
    pp_3wide::append_changed_indices_both(
        white_ksq,
        black_ksq,
        &d.dirty_pawn_pairs,
        &mut wr,
        &mut wa,
        &mut br,
        &mut ba,
    );
    for (c, ksq) in [(Color::WHITE, white_ksq), (Color::BLACK, black_ksq)] {
        let i = c.index();
        let (removed, added) = (&mut psq_removed[i], &mut psq_added[i]);
        half_ka_v2_hm::append_changed_indices(c, ksq, &d.dirty_piece, removed, added);
    }

    let thr = [(&wa, &wr), (&ba, &br)];
    for c in [Color::WHITE, Color::BLACK] {
        let i = c.index();
        let (thr_added, thr_removed) = thr[i];
        apply_combined(
            ft,
            &computed.acc.accumulation[i],
            &computed.acc.psqt_accumulation[i],
            &mut target.acc.accumulation[i],
            &mut target.acc.psqt_accumulation[i],
            &psq_added[i],
            &psq_removed[i],
            thr_added,
            thr_removed,
        );
    }
    target.computed = [true, true];
}

/// Squares whose piece differs between two boards.
fn changed_pieces(old: &[Piece; Square::NB], new: &[Piece; Square::NB]) -> Bitboard {
    let mut changed = 0u64;
    for s in 0..Square::NB {
        changed |= u64::from(old[s] != new[s]) << s;
    }
    Bitboard(changed)
}

/// Piece-square indices of the pieces on `squares` of `board`, for king square `ksq`.
fn psq_indices(
    perspective: Color,
    squares: Bitboard,
    board: &[Piece; Square::NB],
    ksq: Square,
) -> PsqList {
    let mut list = PsqList::new();
    for s in squares {
        list.push(half_ka_v2_hm::make_index(perspective, s, board[s.index()], ksq) as u16);
    }
    list
}

/// Updates the accumulator for a king move within the same board half (so threat
/// orientation is unchanged), and the cache entry for the new king square.
///
/// The piece-square part comes from the cache entry for the new king square; the
/// threat part is taken over from the previous accumulator by adding it and
/// subtracting the old king square's (corrected) cache entry.
fn update_accumulator_hybrid(
    perspective: Color,
    pos: &Position,
    ft: &FeatureTransformer,
    target: &mut AccumulatorState,
    computed: &AccumulatorState,
    cache: &mut AccumulatorCaches,
) {
    let p = perspective.index();
    let dp = target.dirties.dirty_piece;
    debug_assert!(dp.pc == Piece::new(perspective, PieceType::KING) && dp.to != Square::NONE);
    debug_assert!(computed.computed[p] && !target.computed[p]);

    let (old_ksq, new_ksq) = (dp.from, dp.to);
    debug_assert!(old_ksq != new_ksq);

    // The board before the king move.
    let current = pos.board();
    let mut previous = *current;
    let mut previous_bb = pos.pieces();
    if dp.remove_sq != Square::NONE {
        debug_assert_eq!(dp.remove_sq, new_ksq);
        previous[new_ksq.index()] = dp.remove_pc;
    } else {
        previous[new_ksq.index()] = Piece::NONE;
        previous_bb &= !new_ksq.bb();
    }
    previous[old_ksq.index()] = dp.pc;
    previous_bb |= old_ksq;

    let [old_entry, new_entry] = cache
        .entries
        .get_disjoint_mut([
            AccumulatorCaches::index(old_ksq, perspective),
            AccumulatorCaches::index(new_ksq, perspective),
        ])
        .expect("distinct king squares");

    // "Remove"/"add" relative to the cache entry, to get the wanted accumulator.
    let old_changed = changed_pieces(&old_entry.pieces, &previous);
    let old_remove = psq_indices(
        perspective,
        old_changed & old_entry.piece_bb,
        &old_entry.pieces,
        old_ksq,
    );
    let old_add = psq_indices(perspective, old_changed & previous_bb, &previous, old_ksq);
    let new_changed = changed_pieces(&new_entry.pieces, current);
    let new_remove = psq_indices(
        perspective,
        new_changed & new_entry.piece_bb,
        &new_entry.pieces,
        new_ksq,
    );
    let new_add = psq_indices(perspective, new_changed & pos.pieces(), current, new_ksq);

    let (mut thr_removed, mut thr_added) = (ThreatList::new(), ThreatList::new());
    full_threats::append_changed_indices(
        perspective,
        new_ksq,
        &target.dirties.dirty_threats,
        &mut thr_removed,
        &mut thr_added,
    );
    pp_3wide::append_changed_indices(
        perspective,
        new_ksq,
        &target.dirties.dirty_pawn_pairs,
        &mut thr_removed,
        &mut thr_added,
    );

    // Bring the new king square's entry up to date.
    for &i in new_remove.iter() {
        ft.apply_psq(
            &mut new_entry.accumulation,
            &mut new_entry.psqt_accumulation,
            usize::from(i),
            false,
        );
    }
    for &i in new_add.iter() {
        ft.apply_psq(
            &mut new_entry.accumulation,
            &mut new_entry.psqt_accumulation,
            usize::from(i),
            true,
        );
    }

    // target = new entry + previous accumulator - (old entry corrected to the previous board) ± threats
    let to_acc = &mut target.acc.accumulation[p];
    let to_psqt = &mut target.acc.psqt_accumulation[p];
    for j in 0..HALF_DIMENSIONS {
        to_acc[j] = new_entry.accumulation[j]
            .wrapping_add(computed.acc.accumulation[p][j])
            .wrapping_sub(old_entry.accumulation[j]);
    }
    for j in 0..PSQT_BUCKETS {
        to_psqt[j] = new_entry.psqt_accumulation[j]
            .wrapping_add(computed.acc.psqt_accumulation[p][j])
            .wrapping_sub(old_entry.psqt_accumulation[j]);
    }
    for &i in old_remove.iter() {
        ft.apply_psq(to_acc, to_psqt, usize::from(i), true);
    }
    for &i in old_add.iter() {
        ft.apply_psq(to_acc, to_psqt, usize::from(i), false);
    }
    for &i in thr_removed.iter() {
        ft.apply_threat(to_acc, to_psqt, usize::from(i), false);
    }
    for &i in thr_added.iter() {
        ft.apply_threat(to_acc, to_psqt, usize::from(i), true);
    }

    new_entry.pieces = *current;
    new_entry.piece_bb = pos.pieces();
    target.computed[p] = true;
}

/// Refreshes the accumulator: the piece-square part from the cache entry for the
/// current king square (brought up to date with the board), plus all active threat
/// and pawn-pair features computed from scratch.
fn update_accumulator_refresh_cache(
    perspective: Color,
    ft: &FeatureTransformer,
    pos: &Position,
    state: &mut AccumulatorState,
    cache: &mut AccumulatorCaches,
) {
    let p = perspective.index();
    let ksq = pos.king_square(perspective);
    let entry = &mut cache.entries[AccumulatorCaches::index(ksq, perspective)];

    let changed = changed_pieces(&entry.pieces, pos.board());
    let removed = psq_indices(perspective, changed & entry.piece_bb, &entry.pieces, ksq);
    let added = psq_indices(perspective, changed & pos.pieces(), pos.board(), ksq);
    for &i in removed.iter() {
        ft.apply_psq(
            &mut entry.accumulation,
            &mut entry.psqt_accumulation,
            usize::from(i),
            false,
        );
    }
    for &i in added.iter() {
        ft.apply_psq(
            &mut entry.accumulation,
            &mut entry.psqt_accumulation,
            usize::from(i),
            true,
        );
    }
    entry.pieces = *pos.board();
    entry.piece_bb = pos.pieces();

    let mut active = ThreatList::new();
    full_threats::append_active_indices(perspective, pos, &mut active);
    pp_3wide::append_active_indices(perspective, pos, &mut active);

    let (to_acc, to_psqt) = (
        &mut state.acc.accumulation[p],
        &mut state.acc.psqt_accumulation[p],
    );
    to_acc.copy_from_slice(&entry.accumulation);
    to_psqt.copy_from_slice(&entry.psqt_accumulation);
    for &i in active.iter() {
        ft.apply_threat(to_acc, to_psqt, usize::from(i), true);
    }
    state.computed[p] = true;
}

#[cfg(test)]
mod tests;
