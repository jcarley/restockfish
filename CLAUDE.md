# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

`restockfish` is a rewrite of the **Stockfish** chess engine from C++ to Rust. The reference C++ source lives outside this repo at `/Users/jcarley/Downloads/stockfish/src`; consult the matching C++ file when porting or checking behavior.

Rough map of the C++ source (top-level `.cpp`/`.h` pairs unless noted):
- Core types/board: `types.h`, `bitboard`, `attacks`, `position`
- Move generation/ordering: `movegen`, `movepick`, `history.h`, `perft.h`
- Search: `search` (the largest file), `tt` (transposition table), `timeman`, `thread`
- Evaluation: `evaluate`, `score`, and the `nnue/` directory (network, accumulator, feature transformer, `features/`, `layers/`)
- Endgame tablebases: `syzygy/`
- Protocol/front end: `main.cpp`, `uci`, `ucioption`, `engine`, `benchmark`
- Platform/infra (likely to change most in Rust): `memory`, `misc`, `numa.h`, `shm*.h`, `thread_native.h`, `incbin/`, `tune`, `Makefile`

## Project state and layout

Library crate (`src/lib.rs`) plus a thin `src/main.rs` binary. Rust edition **2024**, no dependencies, licensed `GPL-3.0-or-later` (Stockfish's `Copying.txt` is in `LICENSE`; ported files carry the Stockfish copyright header). 64-bit only — C++ `Is64Bit == false` branches are not ported.

Ported so far (each Rust module names its C++ source in its doc comment):
- `types.rs` ← `types.h` (except NNUE `DirtyPiece`/`DirtyThreat`/`DirtyPawnPairs`)
- `bitboard.rs` ← `bitboard.h/.cpp`
- `attacks.rs` ← `attacks.h/.cpp` (magic bitboards only; ARM hyperbola and AVX2 paths not ported)
- `misc.rs` ← `PRNG` from `misc.h`

### Porting conventions
- C++ enums with arithmetic (`Square`, `Piece`, `PieceType`, `Color`, `File`, `Rank`, `Direction`, `CastlingRights`, `Bound`) are `#[repr(transparent)]` newtypes with associated consts (`Square::E4`, `PieceType::KNIGHT`); `Bitboard(u64)` likewise, with `&`/`|`/`^` overloads against `Square`. `Value`/`Depth`/`Key` stay plain type aliases.
- Trait operators can't run in `const fn`, so compile-time tables (e.g. `PSEUDO_ATTACKS`) are built with raw `u64` math in `while` loops and wrapped at the end. Store them in `static`s, not `const`s — runtime-indexing a `const` array can copy it per use.
- Hot-path lookups index 64-entry arrays with `sq_index(s)` (`debug_assert!(is_ok)` + `& 63`) so release builds drop bounds checks.
- Naming: attack lookups drop the C++ `_bb` suffix (`attacks`, `piece_attacks`, `rook_attacks`, `bishop_rook_attacks`, `knight_attacks`); geometry tables keep it (`line_bb`, `between_bb`, `ray_pass_bb`). Sentinels are associated consts (`Move::NONE`, `Move::NULL`).
- Where C++ relies on silent unsigned wraparound, use explicit `wrapping_*` ops — debug builds (and `cargo test`) panic on overflow.
- Runtime-built tables live in a single `LazyLock` (`attacks::TABLES`); its initializer must not call the public lookups that read it (re-entrant init) — use the local `Slider` values instead. `attacks::init()` forces it eagerly.
- C++ pawn attacks live in rows 0/1 of `PseudoAttacks`; in Rust they are a separate `[color][square]` table.
- Magic search must keep the C++ 64-bit seeds and epoch logic; tests assert table sizes `0x1480`/`0x19000` and exhaustively check magic lookups against the slow `sliding_attack`.

## Commands

```sh
cargo build                 # debug build
cargo build --release       # optimized build
cargo run                   # build and run the binary
cargo test                  # run all tests
cargo test <name_substring> # run tests whose name matches
cargo test <name> -- --exact --nocapture   # one exact test, show stdout
cargo clippy --all-targets -- -D warnings  # lint
cargo fmt                   # format (cargo fmt --check in CI-style checks)
```

### Cross-platform release builds (Makefile)

`make help` lists targets. Binaries land in `dist/` (gitignored).

- `make setup` — one-time: adds rustup targets, installs `zig` (brew) and `cargo-zigbuild`
- `make macos` — native `cargo build` for arm64 + x86_64, merged with `lipo` into a universal binary (needs a macOS host)
- `make linux` — static musl binaries (x86_64, arm64) via `cargo zigbuild`
- `make windows` — `x86_64-pc-windows-gnu` `.exe` via `cargo zigbuild`
- `make all` — all of the above
