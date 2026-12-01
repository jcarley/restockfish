// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! The transposition table. Port of Stockfish `tt.h/.cpp`.
//!
//! One table is shared by all search threads. Like the C++, accesses are racy by
//! design: every field is a relaxed atomic, so concurrent probes and writes may see
//! a mix of two positions' data (the search tolerates this) but never undefined
//! behavior. Large pages and NUMA-aware parallel clearing are not ported.

use std::sync::atomic::{AtomicI16, AtomicU8, AtomicU16, Ordering::Relaxed};

use crate::types::{
    Bound, DEPTH_NONE, Depth, Key, Move, VALUE_INFINITE, VALUE_NONE, Value, is_decisive,
};

const GENERATION_BITS: u8 = 5;
const GENERATION_MASK: u8 = (1 << GENERATION_BITS) - 1;
const BOUND_SHIFT: u8 = GENERATION_BITS;
const BOUND_MASK: u8 = 0b11 << BOUND_SHIFT;
const PV_SHIFT: u8 = BOUND_SHIFT + 2;
const PV_MASK: u8 = 1 << PV_SHIFT;

/// A copy of the data in an entry (C++ `TTData`). May be self-inconsistent if
/// another thread wrote the entry concurrently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TTData {
    pub mv: Move,
    pub value: Value,
    pub eval: Value,
    pub depth: Depth,
    pub bound: Bound,
    pub is_pv: bool,
}

impl TTData {
    /// What a probe returns on a miss.
    pub const EMPTY: TTData = TTData {
        mv: Move::NONE,
        value: VALUE_NONE,
        eval: VALUE_NONE,
        depth: DEPTH_NONE,
        bound: Bound::NONE,
        is_pv: false,
    };
}

/// A 10-byte entry: key (16 bits), depth (8), pv/bound/generation packed (8),
/// move (16), value (16), static evaluation (16). The depth is stored offset by
/// `DEPTH_NONE`, so a zero `depth8` means "unoccupied".
#[derive(Default)]
#[repr(C)]
pub struct TTEntry {
    key16: AtomicU16,
    depth8: AtomicU8,
    gen_bound8: AtomicU8,
    move16: AtomicU16,
    value16: AtomicI16,
    eval16: AtomicI16,
}

impl TTEntry {
    fn read(&self) -> TTData {
        let gen_bound8 = self.gen_bound8.load(Relaxed);
        TTData {
            mv: Move::from_raw(self.move16.load(Relaxed)),
            value: Value::from(self.value16.load(Relaxed)),
            eval: Value::from(self.eval16.load(Relaxed)),
            depth: DEPTH_NONE + Depth::from(self.depth8.load(Relaxed)),
            bound: Bound((gen_bound8 & BOUND_MASK) >> BOUND_SHIFT),
            is_pv: gen_bound8 & PV_MASK != 0,
        }
    }

    fn is_occupied(&self) -> bool {
        self.depth8.load(Relaxed) != 0
    }

    /// Age in generations, counted like clock hours (0 - 1 == 31).
    fn relative_age(&self, generation: u8) -> u8 {
        generation.wrapping_sub(self.gen_bound8.load(Relaxed)) & GENERATION_MASK
    }

    /// Stores a node's data, unless the existing entry is judged more valuable.
    #[allow(clippy::too_many_arguments)]
    fn save(
        &self,
        k: Key,
        v: Value,
        pv: bool,
        b: Bound,
        d: Depth,
        m: Move,
        ev: Value,
        generation: u8,
    ) {
        let key16 = k as u16;
        let same_key = key16 == self.key16.load(Relaxed);

        // Keep the old move if we don't have a new one.
        if m.is_some() || !same_key {
            self.move16.store(m.raw(), Relaxed);
        }

        // Overwrite less valuable entries (cheapest checks first).
        let depth8 = i32::from(self.depth8.load(Relaxed));
        if b == Bound::EXACT
            || !same_key
            || d - DEPTH_NONE + 2 * i32::from(pv) > depth8 - 4
            || self.relative_age(generation) != 0
        {
            debug_assert!(d > DEPTH_NONE && d - DEPTH_NONE < 256);
            debug_assert!(generation <= GENERATION_MASK);
            self.key16.store(key16, Relaxed);
            self.depth8.store((d - DEPTH_NONE) as u8, Relaxed);
            self.gen_bound8.store(
                generation | (b.0 << BOUND_SHIFT) | (u8::from(pv) << PV_SHIFT),
                Relaxed,
            );
            self.value16.store(v as i16, Relaxed);
            self.eval16.store(ev as i16, Relaxed);
        }
        // Secondary aging, important for elementary mate finding.
        else if depth8 + DEPTH_NONE >= 5
            && Bound((self.gen_bound8.load(Relaxed) & BOUND_MASK) >> BOUND_SHIFT) != Bound::EXACT
        {
            let v16 = Value::from(self.value16.load(Relaxed));
            // Guard against racy garbage, defaulting to "unoccupied".
            if v16.abs() < VALUE_INFINITE && is_decisive(v16) {
                self.depth8.store((depth8 - 1).max(0) as u8, Relaxed);
            }
        }
    }
}

/// Writes to one entry of the table (C++ `TTWriter`). Writes may be declined if the
/// existing data is judged more valuable.
#[derive(Clone, Copy)]
pub struct TTWriter<'a> {
    entry: &'a TTEntry,
}

impl TTWriter<'_> {
    #[allow(clippy::too_many_arguments)]
    pub fn write(
        &self,
        k: Key,
        v: Value,
        pv: bool,
        b: Bound,
        d: Depth,
        m: Move,
        ev: Value,
        generation: u8,
    ) {
        self.entry.save(k, v, pv, b, d, m, ev, generation);
    }

    /// Makes the entry less valuable by reducing its stored depth.
    pub fn penalize(&self, penalty: i32) {
        let depth8 = i32::from(self.entry.depth8.load(Relaxed));
        self.entry
            .depth8
            .store((depth8 - penalty).max(0) as u8, Relaxed);
    }
}

const CLUSTER_SIZE: usize = 3;

/// Three entries plus padding: 32 bytes, so clusters never straddle cache lines.
#[derive(Default)]
#[repr(C, align(32))]
struct Cluster {
    entry: [TTEntry; CLUSTER_SIZE],
    _padding: [u8; 2],
}

pub struct TranspositionTable {
    table: Box<[Cluster]>,
    generation8: AtomicU8,
}

impl TranspositionTable {
    /// Number of clusters in a table of `mb_size` MiB.
    pub fn clusters_for(mb_size: usize) -> usize {
        mb_size * 1024 * 1024 / std::mem::size_of::<Cluster>()
    }

    /// A cleared table of `mb_size` MiB.
    pub fn new(mb_size: usize) -> TranspositionTable {
        let cluster_count = Self::clusters_for(mb_size);
        TranspositionTable {
            table: std::iter::repeat_with(Cluster::default)
                .take(cluster_count)
                .collect(),
            generation8: AtomicU8::new(0),
        }
    }

    pub fn cluster_count(&self) -> usize {
        self.table.len()
    }

    /// Zeroes every entry and resets the generation.
    pub fn clear(&self) {
        self.generation8.store(0, Relaxed);
        for cluster in self.table.iter() {
            for e in &cluster.entry {
                e.key16.store(0, Relaxed);
                e.depth8.store(0, Relaxed);
                e.gen_bound8.store(0, Relaxed);
                e.move16.store(0, Relaxed);
                e.value16.store(0, Relaxed);
                e.eval16.store(0, Relaxed);
            }
        }
    }

    /// Must be called at the start of each root search, to age entries.
    pub fn new_search(&self) {
        let g = self.generation8.load(Relaxed);
        // Don't overflow into the bound/pv bits.
        self.generation8
            .store(g.wrapping_add(1) & GENERATION_MASK, Relaxed);
    }

    /// The current generation, used when writing.
    pub fn generation(&self) -> u8 {
        self.generation8.load(Relaxed)
    }

    /// Approximate per-mille occupation by entries at most `max_age` generations old,
    /// sampled from the first 1000 clusters.
    pub fn hashfull(&self, max_age: i32) -> i32 {
        let generation = self.generation();
        let count: usize = self.table[..1000.min(self.table.len())]
            .iter()
            .flat_map(|c| &c.entry)
            .filter(|e| e.is_occupied() && i32::from(e.relative_age(generation)) <= max_age)
            .count();
        (count / CLUSTER_SIZE) as i32
    }

    /// Looks up a position. Returns whether an occupied entry with the same 16-bit
    /// key was found (possibly a collision), a copy of its data, and a writer for it;
    /// on a miss, the writer targets the least valuable entry of the cluster (lowest
    /// depth minus 8 times relative age).
    pub fn probe(&self, key: Key) -> (bool, TTData, TTWriter<'_>) {
        let cluster = &self.table[self.cluster_index(key)];
        let key16 = key as u16;

        if let Some(e) = cluster
            .entry
            .iter()
            .find(|e| e.key16.load(Relaxed) == key16)
        {
            return (e.is_occupied(), e.read(), TTWriter { entry: e });
        }

        let generation = self.generation();
        let worth = |e: &TTEntry| {
            i32::from(e.depth8.load(Relaxed)) - 8 * i32::from(e.relative_age(generation))
        };
        let mut replace = &cluster.entry[0];
        for e in &cluster.entry[1..] {
            if worth(replace) > worth(e) {
                replace = e;
            }
        }
        (false, TTData::EMPTY, TTWriter { entry: replace })
    }

    /// The cluster for `key`: the high 64 bits of `key * cluster_count`.
    fn cluster_index(&self, key: Key) -> usize {
        ((u128::from(key) * self.table.len() as u128) >> 64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Square, VALUE_MATE};

    /// Keys that land in the same cluster of a 1 MiB table (2^15 clusters, indexed
    /// by the key's top 15 bits) but differ in their low 16 bits.
    fn key(cluster: u64, low: u64) -> Key {
        (cluster << 49) | low
    }

    fn m(from: Square, to: Square) -> Move {
        Move::new(from, to)
    }

    #[test]
    fn layout_matches_cpp() {
        assert_eq!(std::mem::size_of::<TTEntry>(), 10);
        assert_eq!(std::mem::size_of::<Cluster>(), 32);
        assert_eq!(
            TranspositionTable::new(16).cluster_count(),
            16 * 1024 * 1024 / 32
        );
    }

    #[test]
    fn write_then_probe() {
        let tt = TranspositionTable::new(1);
        let k = key(5, 0xBEEF);
        let (hit, data, w) = tt.probe(k);
        assert!(!hit);
        assert_eq!(data, TTData::EMPTY);

        w.write(
            k,
            -123,
            true,
            Bound::LOWER,
            7,
            m(Square::E2, Square::E4),
            45,
            tt.generation(),
        );
        let (hit, data, _) = tt.probe(k);
        assert!(hit);
        assert_eq!(
            data,
            TTData {
                mv: m(Square::E2, Square::E4),
                value: -123,
                eval: 45,
                depth: 7,
                bound: Bound::LOWER,
                is_pv: true
            }
        );

        // Same low 16 bits in the same cluster: a (deliberately accepted) collision.
        assert!(tt.probe(key(5, 0x1_0000 | 0xBEEF)).0);
        // Different cluster: a miss.
        assert!(!tt.probe(key(6, 0xBEEF)).0);
    }

    #[test]
    fn save_keeps_move_and_more_valuable_data() {
        let tt = TranspositionTable::new(1);
        let k = key(1, 1);
        let mv = m(Square::G1, Square::F3);
        let (_, _, w) = tt.probe(k);
        w.write(k, 10, false, Bound::LOWER, 20, mv, 0, 0);

        // Shallower non-exact data for the same key doesn't overwrite, but a new move does.
        let (_, _, w) = tt.probe(k);
        w.write(k, 99, false, Bound::UPPER, 3, Move::NONE, 0, 0);
        let (_, d, _) = tt.probe(k);
        assert_eq!((d.value, d.depth, d.mv), (10, 20, mv));

        // An exact bound always overwrites; without a new move, the old one is kept.
        w.write(k, 55, false, Bound::EXACT, 1, Move::NONE, 0, 0);
        let (_, d, _) = tt.probe(k);
        assert_eq!((d.value, d.depth, d.bound, d.mv), (55, 1, Bound::EXACT, mv));

        // Depth within 4 of the stored one (with a pv bonus) overwrites.
        w.write(k, 7, true, Bound::LOWER, -2, Move::NONE, 0, 0);
        let (_, d, _) = tt.probe(k);
        assert_eq!((d.value, d.depth), (7, -2));
    }

    #[test]
    fn secondary_aging_of_decisive_values() {
        let tt = TranspositionTable::new(1);
        let k = key(2, 2);
        let (_, _, w) = tt.probe(k);
        w.write(
            k,
            VALUE_MATE - 10,
            false,
            Bound::LOWER,
            30,
            Move::NONE,
            0,
            0,
        );
        // A declined shallow write of the same key ages a decisive, non-exact entry.
        w.write(k, 0, false, Bound::UPPER, 1, Move::NONE, 0, 0);
        assert_eq!(tt.probe(k).1.depth, 29);
    }

    #[test]
    fn replacement_prefers_shallow_and_old_entries() {
        let tt = TranspositionTable::new(1);
        let gen0 = tt.generation();
        for (low, depth) in [(1, 10), (2, 3), (3, 12)] {
            let k = key(9, low);
            let (_, _, w) = tt.probe(k);
            w.write(k, 0, false, Bound::LOWER, depth, Move::NONE, 0, gen0);
        }
        // A new key replaces the shallowest entry (depth 3).
        let k4 = key(9, 4);
        let (hit, _, w) = tt.probe(k4);
        assert!(!hit);
        w.write(k4, 0, false, Bound::LOWER, 5, Move::NONE, 0, gen0);
        assert!(!tt.probe(key(9, 2)).0, "depth-3 entry was replaced");

        // Two generations later, refresh two entries: the old depth-10 entry (worth
        // 13 - 8*2 = -3) is now worth less than a fresh depth-1 one (worth 4).
        tt.new_search();
        tt.new_search();
        for (low, depth) in [(4, 1), (3, 12)] {
            let k = key(9, low);
            let (hit, _, w) = tt.probe(k);
            assert!(hit);
            w.write(
                k,
                0,
                false,
                Bound::LOWER,
                depth,
                Move::NONE,
                0,
                tt.generation(),
            );
        }
        let k5 = key(9, 5);
        let (_, _, w) = tt.probe(k5);
        w.write(
            k5,
            0,
            false,
            Bound::LOWER,
            1,
            Move::NONE,
            0,
            tt.generation(),
        );
        assert!(!tt.probe(key(9, 1)).0, "the old deep entry was replaced");
        assert!(tt.probe(key(9, 4)).0, "the fresh shallow entry survived");
    }

    #[test]
    fn generations_wrap_and_hashfull() {
        let tt = TranspositionTable::new(1);
        for _ in 0..32 {
            tt.new_search();
        }
        assert_eq!(tt.generation(), 0);

        assert_eq!(tt.hashfull(0), 0);
        for c in 0..300u64 {
            // 3 entries in each of 300 of the first 1000 clusters.
            for low in 1..=3 {
                let k = (c << 49) | low;
                let (_, _, w) = tt.probe(k);
                w.write(k, 0, false, Bound::LOWER, 5, Move::NONE, 0, tt.generation());
            }
        }
        assert_eq!(tt.hashfull(0), 300);
        tt.new_search();
        assert_eq!(tt.hashfull(0), 0, "entries are a generation old");
        assert_eq!(tt.hashfull(1), 300);

        let (_, _, w) = tt.probe(1 << 49 | 1);
        w.penalize(100);
        assert!(!tt.probe(1 << 49 | 1).0, "penalized to unoccupied");

        tt.clear();
        assert_eq!(tt.hashfull(31), 0);
    }
}
