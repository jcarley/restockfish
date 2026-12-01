// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! The binary carries the default network (`embedded-net` feature, when the net was
//! present at build time): a copy run from a directory without any network file
//! must still search and evaluate.

#[cfg(embedded_net)]
#[test]
fn binary_runs_without_a_network_file() {
    use std::process::Command;

    // A private directory holding only a copy of the binary; run from inside it so
    // neither the working directory nor the binary's directory has the net.
    let dir = std::env::temp_dir().join(format!("restockfish-embedded-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let exe = dir.join(format!("restockfish{}", std::env::consts::EXE_SUFFIX));
    std::fs::copy(env!("CARGO_BIN_EXE_restockfish"), &exe).unwrap();

    let out = Command::new(&exe)
        .current_dir(&dir)
        .args(["bench", "16", "1", "3"])
        .output()
        .unwrap();
    let export = Command::new(&exe)
        .current_dir(&dir)
        .arg("export_net")
        .output()
        .unwrap();
    let exported = std::fs::read(dir.join("nn-1a298aa575a0.nnue"));
    let original = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("nn-1a298aa575a0.nnue"),
    );
    std::fs::remove_dir_all(&dir).unwrap();

    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stdout.contains("info string NNUE evaluation using nn-1a298aa575a0.nnue (109MiB"),
        "{stdout}"
    );
    assert!(stderr.contains("\nPosition: 51/51 ("), "{stderr}");
    assert_eq!(stdout.matches("\nbestmove ").count(), 51);

    // Exporting writes the embedded network back out, byte for byte.
    assert!(
        String::from_utf8(export.stdout)
            .unwrap()
            .contains("Network saved successfully")
    );
    if let Ok(original) = original {
        assert!(exported.unwrap() == original, "exported network differs");
    }
}

#[cfg(not(embedded_net))]
#[test]
fn binary_runs_without_a_network_file() {
    eprintln!("skipping: built without an embedded network");
}
