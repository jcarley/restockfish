# restockfish

A Rust port of [Stockfish](https://stockfishchess.org), the UCI chess engine.

restockfish reproduces Stockfish's behaviour exactly rather than approximately. It
uses the same move generation, the same NNUE evaluation and the same search, so with
one thread it searches the same trees as the C++ engine. The default `bench` gives
**2497913** nodes, the same signature as the Stockfish version it was ported from.

- Rust 2024 edition, no dependencies.
- Licensed GPL-3.0-or-later, like Stockfish (see [LICENSE](LICENSE)).
- 64-bit only.
- It reports its name as `Stockfish 19` over UCI, like the original.

## Features

- **Full UCI engine.** It has all 19 Stockfish options, with the same names, defaults
  and ranges. It also supports Stockfish's extra commands: `d`, `eval`, `bench`,
  `speedtest`, `go perft`, `flip`, `compiler` and `export_net`.
- **NNUE evaluation.** It uses Stockfish's current network (`nn-1a298aa575a0.nnue`),
  with its three feature sets: HalfKAv2_hm, FullThreats and pawn pairs. The network is
  updated incrementally as moves are made, and the network file is embedded in the
  release binary.
- **Search.** The complete Stockfish search: transposition table, move ordering
  histories, time management, MultiPV and skill levels. Lazy SMP spreads it over
  multiple threads.
- **Syzygy endgame tablebases.** It probes WDL and DTZ tables for positions with 7 or
  fewer pieces, ranks root moves by their tablebase result and extends decisive
  principal variations.
- **SIMD.** On AArch64 it uses NEON kernels for the network, chosen at run time
  (`sdot` when available). Other platforms use portable code that gives bit-identical
  results.

## Building

You need a Rust toolchain that supports edition 2024.

```sh
make net                  # download the NNUE network (99 MB, checksum-verified)
cargo build --release     # binary at target/release/restockfish
```

Without the network file the build still succeeds but prints a warning. The binary
then looks for `nn-1a298aa575a0.nnue` at run time, first in the current directory and
then next to the binary.

### Release builds for other platforms

The Makefile builds self-contained binaries into `dist/`. Run `make help` for the full
list.

| Command | Output |
|---|---|
| `make setup` | One-time setup: installs the rustup targets, `zig` and `cargo-zigbuild` |
| `make macos` | Universal macOS binary (arm64 + x86_64) |
| `make linux` | Static musl binaries (x86_64, arm64) |
| `make windows` | Windows x86_64 `.exe` |
| `make all` | All of the above |

## Usage

restockfish is a UCI engine. To play against it, load the binary into any UCI chess
GUI, such as Cute Chess, Arena or En Croissant.

To drive it from a terminal, run it with no arguments and type UCI commands:

```text
$ ./target/release/restockfish
uci
position startpos moves e2e4 e7e5
go depth 20
quit
```

Commands can also be piped in:

```sh
printf 'position fen r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3\ngo movetime 3000\n' \
  | ./target/release/restockfish
```

If you pass arguments, they run as a single command and the engine then exits:

```sh
./target/release/restockfish bench          # standard benchmark (2497913 nodes)
./target/release/restockfish go perft 5     # move-generation count from the start
./target/release/restockfish d              # print the board
./target/release/restockfish eval           # NNUE evaluation breakdown
```

### Endgame tablebases

`make syzygy` downloads the 3-4-5-piece Syzygy tables (290 files, about 1 GB) from the
Lichess mirror and checks every file's SHA-256 checksum. It saves them to `syzygy/` by
default, or to another folder with `SYZYGY_DIR=path`. If a download is interrupted,
run it again: files already present are skipped.

To use them, point the engine at the folder:

```text
setoption name SyzygyPath value /path/to/syzygy
```

## How it's verified

Each part of the port was checked against the C++ Stockfish binary by sending the same
UCI commands to both engines and comparing the output:

- **Move generation:** perft node counts for the standard and Chess960 test positions.
  The test suite also cross-checks the generator against an independent brute-force
  generator.
- **Evaluation:** `eval` output is identical on all of Stockfish's benchmark positions.
- **Search:** every `info depth` line and the `bestmove` (with timings removed) are
  identical on all 308 benchmark positions searched to depth 16. MultiPV, mate
  searches, `searchmoves` and Chess960 are also covered.
- **Tablebases:** probe results are identical on 7,250 random positions plus 240 en
  passant positions, and endgame searches with tables match the C++ engine.

The test suite (`cargo test`) replays recorded C++ output for search and tablebase
scripts. Mutation testing was used to confirm that the tests catch deliberately
introduced bugs.

```sh
cargo test                                  # unit and integration tests
cargo test --release -- --ignored           # deep perft and generator cross-checks
cargo clippy --all-targets -- -D warnings
```

## Performance

On an M1 Max, `bench` runs at about 1.08M nodes/s, roughly 68% of the C++ binary's
speed. The network code is now close to C++. Most of the remaining gap is in the
search, move ordering, transposition table and move making. x86 SIMD kernels
(SSE/AVX2) are not written yet, so x86 builds use the portable code.

## Project layout

Each Rust module corresponds to a Stockfish source file, and its doc comment names
that file.

| Path | Ported from |
|---|---|
| `src/types.rs`, `bitboard.rs`, `attacks.rs` | `types.h`, `bitboard`, `attacks` |
| `src/position.rs` | `position` |
| `src/movegen.rs`, `movepick.rs`, `history.rs` | `movegen`, `movepick`, `history.h` |
| `src/search.rs`, `tt.rs`, `timeman.rs` | `search`, `thread`, `tt`, `timeman` |
| `src/evaluate.rs`, `score.rs`, `src/nnue/` | `evaluate`, `score`, `nnue/` |
| `src/syzygy/` | `syzygy/tbprobe` |
| `src/uci.rs`, `engine.rs`, `ucioption.rs`, `benchmark.rs` | `uci`, `engine`, `ucioption`, `benchmark` |
| `src/numa.rs`, `misc.rs` | `numa.h`, `misc` |

[`docs/phases.md`](docs/phases.md) records the later porting phases and their
outcomes. [`CLAUDE.md`](CLAUDE.md) has detailed notes on porting conventions and
implementation details.

## Credits

Stockfish is developed by [the Stockfish developers](https://github.com/official-stockfish/Stockfish/blob/master/AUTHORS).
restockfish is a translation of their work and keeps their copyright notices and
license.
