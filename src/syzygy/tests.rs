// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

use super::*;

#[test]
fn index_tables_match_the_encoding() {
    let t = &*INDICES;

    // 462 legal, non-mirrored king pairs with the first king in a1-d1-d4.
    let max_kk = t.map_kk.iter().flatten().copied().max().unwrap();
    assert_eq!(max_kk, 461);

    // 10 squares in the a1-d1-d4 triangle (b1 first), 28 below the a1-h8 diagonal.
    assert_eq!(t.map_a1d1d4[Square::B1.index()], 0);
    assert_eq!(*t.map_a1d1d4.iter().max().unwrap(), 9);
    assert_eq!(*t.map_b1h1h7.iter().max().unwrap(), 27);

    // Pascal's triangle.
    assert_eq!(t.binomial[2][5], 10);
    assert_eq!(t.binomial[5][63], 7_028_847);
    assert_eq!(t.binomial[0][40], 1);

    // Pawn squares a2..h7 map to 47 down to 0; a2 leads (highest value).
    assert_eq!(t.map_pawns[Square::A2.index()], 47);
    assert_eq!(t.map_pawns[Square::H2.index()], 46);
    let mut seen: Vec<i32> = (8..56).map(|s| t.map_pawns[s]).collect();
    seen.sort();
    assert_eq!(seen, (0..48).collect::<Vec<_>>());

    // One leading pawn: 6 ranks per file a-d.
    assert_eq!(t.lead_pawns_size[1], [6, 6, 6, 6]);
}

#[test]
fn table_info_matches_positions() {
    let key = |fen: &str| Position::from_fen(fen, false).unwrap().material_key();

    let krk = table_info("KRvK");
    assert_eq!(krk.key, key("8/8/8/8/8/k7/8/K1R5 w - - 0 1"));
    assert_eq!(krk.key2, key("8/8/8/8/8/K7/8/k1r5 w - - 0 1"));
    assert_eq!(krk.piece_count, 3);
    assert!(!krk.has_pawns && krk.has_unique_pieces);

    // Same pieces on both sides: both keys are equal.
    let kqkq = table_info("KQvKQ");
    assert_eq!(kqkq.key, kqkq.key2);

    // No unique piece apart from the kings.
    assert!(!table_info("KRRvK").has_unique_pieces);

    // With pawns on both sides, the side with fewer pawns leads.
    let kppkp = table_info("KPPvKP");
    assert!(kppkp.has_pawns);
    assert_eq!(kppkp.pawn_count, [1, 2]);
    assert_eq!(table_info("KPvK").pawn_count, [1, 0]);
    assert_eq!(table_info("KRvKP").pawn_count, [1, 0]);
}

#[test]
fn init_without_paths_finds_nothing() {
    let (tb, info) = Tablebases::init("");
    assert_eq!(tb.max_cardinality, 0);
    assert!(info.is_none());

    // A path without tables still reports, like C++.
    let (tb, info) = Tablebases::init("/nonexistent-syzygy-dir");
    assert_eq!(tb.max_cardinality, 0);
    assert_eq!(
        info.as_deref(),
        Some("info string Found 0 WDL and 0 DTZ tablebase files (up to 0-man).")
    );

    let mut pos = Position::from_fen("8/8/8/8/8/k7/8/K1R5 w - - 0 1", false).unwrap();
    let mut state = ProbeState::Ok;
    tb.probe_wdl(&mut pos, &mut state);
    assert_eq!(state, ProbeState::Fail);

    // KvK needs no table.
    let mut kk = Position::from_fen("8/8/8/8/8/k7/8/K7 w - - 0 1", false).unwrap();
    assert_eq!(tb.probe_wdl(&mut kk, &mut state), WdlScore::Draw);
    assert_eq!(state, ProbeState::Ok);
}

#[test]
fn hash_finds_every_inserted_key() {
    let mut tb = Tablebases::empty();
    // Keys colliding on the low 12 bits exercise the Robin Hood probing.
    let keys: Vec<Key> = (0..50u64).map(|i| (i << 20) | (i % 3)).collect();
    for (i, &k) in keys.iter().enumerate() {
        tb.insert(k, i as u32);
    }
    for (i, &k) in keys.iter().enumerate() {
        assert_eq!(tb.get(k), Some(i));
    }
    assert_eq!(tb.get(0xDEAD_0000_0000_0007), None);
}

/// The 3-4-5-man tables, if present in the repo root (gitignored; see CLAUDE.md).
fn syzygy_dir() -> Option<String> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("syzygy");
    if dir.join("KRvK.rtbw").exists() {
        Some(dir.to_string_lossy().into_owned())
    } else {
        eprintln!("skipping: tablebases not found in syzygy/");
        None
    }
}

#[test]
fn probes_match_stockfish() {
    let Some(dir) = syzygy_dir() else {
        return;
    };
    let (tb, _) = Tablebases::init(&dir);
    assert_eq!(tb.max_cardinality, 5);

    // Golden values from the C++ engine's `d` command: (fen, wdl, wdl state, dtz,
    // dtz state).
    for (fen, wdl, s1, dtz, s2) in GOLDEN {
        let mut pos = Position::from_fen(fen, false).unwrap();
        let (mut r1, mut r2) = (ProbeState::Ok, ProbeState::Ok);
        let w = tb.probe_wdl(&mut pos, &mut r1);
        let d = tb.probe_dtz(&mut pos, &mut r2);
        assert_eq!(
            (w as i32, r1 as i32, d, r2 as i32),
            (*wdl, *s1, *dtz, *s2),
            "{fen}"
        );
        // Probing leaves the position as it was.
        assert_eq!(pos.fen(), Position::from_fen(fen, false).unwrap().fen());
    }
}

#[rustfmt::skip]
const GOLDEN: &[(&str, i32, i32, i32, i32)] = &[
    ("3b4/6k1/8/4K2b/3b4/8/8/8 w - - 0 1", -2, 1, -12, 1),
    ("8/3bKb2/8/8/8/3k4/b7/8 b - - 0 1", 0, 1, 0, 1),
    ("5b2/7b/8/8/1k6/8/K7/2b5 b - - 0 1", 2, 1, 1, 1),
    ("8/8/1B6/4K3/5b2/8/3k4/7B w - - 0 1", 2, 2, 1, 2),
    ("8/8/1b6/6N1/6K1/8/4k3/7b w - - 0 1", -1, 1, -106, 1),
    ("8/8/8/3B4/7k/B1n5/8/7K w - - 0 1", 1, 1, 115, 1),
    ("8/8/7K/8/7k/3N2NP/8/8 b - - 0 1", 0, 2, 0, 2),
    ("5Q2/6k1/8/2K5/7B/8/8/1B6 b - - 0 1", -2, 2, -1, 2),
    ("5b2/4k3/K7/8/7b/6p1/8/8 b - - 0 1", 2, 1, 1, 2),
    ("1K6/1q6/2k5/8/7N/8/3P4/8 w - - 0 1", -2, 1, -1, -1),
    ("K7/8/4n3/8/2k3B1/8/7B/8 b - - 0 1", -1, 1, -120, 1),
    ("8/3K4/8/Q7/2b5/1k6/5b2/8 b - - 0 1", -1, 1, -112, 1),
    ("3K3N/1N5p/8/8/8/3k4/8/8 w - - 0 1", 1, 1, 102, 1),
    ("8/8/8/8/5Pp1/1K5B/8/k7 b - f3 0 1", 2, 2, 1, 2),
    ("8/k7/2K5/8/6pP/8/8/5B2 b - h3 0 1", 0, 1, 0, 1),
    ("8/8/8/1Pp5/8/k7/6B1/6K1 w - c6 0 1", 2, 2, 1, 2),
    ("8/5k2/8/5Pp1/2K1B3/8/8/8 w - g6 0 1", 2, 2, 1, 2),
    ("8/3P4/Pk6/6K1/8/5P2/8/8 b - - 0 1", -2, 1, -2, 2),
    ("8/2PKP3/8/8/2P5/7k/8/8 w - - 0 1", 2, 1, 1, 2),
    ("8/3K4/8/8/P7/4P1P1/2k5/8 w - - 0 1", 2, 1, 1, 2),
];
