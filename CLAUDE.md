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
- `position.rs` ← `position.h/.cpp` (no TT/history prefetch, tablebase `Display` lines, or endgame-code `set()`). NNUE dirty tracking: `do_move_dirty(m, gives_check, &mut Dirties)` records `DirtyPiece`, threat changes (`update_piece_threats`) and pawn bitboards; plain `do_move` skips it (`Option` plumbing through `*_dts` placement helpers), so perft cost is unchanged
- `nnue/features/` ← `nnue/features/*`: `half_ka_v2_hm` (piece-square), `full_threats` (threats; lookup tables built at compile time from `attacks::PSEUDO_ATTACKS_TABLE`/`PAWN_ATTACKS_TABLE`), `pp_3wide` (pawn pairs, indexed after threats). NNUE port in progress (branch `port-nnue`, one commit per stage): all 5 stages done (features + dirty tracking, file I/O, evaluation + `eval`, accumulator stack, UCI wiring); ready to merge into `main`
- Network loading: like C++ (`incbin`), the `restockfish` binary embeds the default net — Cargo feature `embedded-net` (default on): `build.rs` finds `nn-1a298aa575a0.nnue` in the crate root and sets `cfg(embedded_net)` + `RESTOCKFISH_EMBEDDED_NET`; only `main.rs` does `include_bytes!` and calls `nnue::network::register_embedded`, so the library and test binaries stay small (`tests/embedded.rs` runs a copy of the binary from a directory without the net). If the file is missing at build time, `build.rs` warns and the binary loads from disk; cargo re-runs `build.rs` only when the file's mtime is newer than its last run, so `touch` a net restored from an old copy. `Engine::new` loads the default net at startup like C++: the embedded copy first (`network::embedded()`, parsed once), then disk — cwd first, then the binary's directory; `nnue::network::load_file` caches parsed networks process-wide (keyed by path/size/mtime) so repeated engines/tests don't re-parse 99 MB. `setoption EvalFile` loads immediately (a failed load keeps the old net); `go`, `go perft` and `eval` verify the net first, printing C++'s messages, and terminate (exit 1, no CRITICAL ERROR) if it's missing. `export_net [file]` matches C++ (byte-identical output). Without an embedded net, put/symlink the net next to the binary to run it from another directory. Loading a different net drops the search state (C++ `load_network` → `threads.clear()`)
- `nnue/accumulator.rs` ← `nnue_accumulator.h/.cpp`: `AccumulatorStack` (push before `do_move_dirty`, pop after `undo_move`, no push for null moves, `reset` at a new root) and `AccumulatorCaches` (Finny tables). Lazy evaluation picks forward / forward-both / hybrid king move / cache refresh + backward exactly like C++. `src/nnue/accumulator/tests.rs` checks every path against a full refresh (random games with take-backs and null moves, tree walks; requires every path to be exercised; mutation-tested)
- `evaluate.rs` ← `evaluate.cpp` + trace from `nnue_misc.cpp`: `blend` (optimism/complexity/material/rule50/clamp, i64 intermediates as in C++), `evaluate`, `trace`. `score.rs` ← win-rate model / `to_cp` / `wdl` from `uci.cpp`. Layer kernels are scalar and order-independent (exact integer sums). `Engine::verify_network` lazily loads `EvalFile` from cwd then the binary dir, with C++'s messages; `eval` output is verified identical to the C++ engine on all 303 bench FENs (+5 extras); golden values from C++ live in `evaluate.rs` tests and `tests/data/kiwipete_eval_trace.txt`
- `nnue/common.rs` ← `nnue_common.h`: constants, `Reader`/`Writer` over byte slices, LEB128 with the C++ decode quirk (`shift % 32`, sign-extend only while `shift < 32`) and exact encoder; `nnue/layers.rs`, `nnue/feature_transformer.rs`, `nnue/architecture.rs`, `nnue/network.rs` ← the matching C++ files (parameters + hashes so far). Weights are kept in the file's natural order — the C++ scalar path doesn't permute/scramble. `Network::from_bytes` enforces version, all hashes, exact LEB128 byte counts and EOF; `to_bytes` reproduces the file byte-for-byte
- `movegen.rs` ← `movegen.h/.cpp` (portable path; `ExtMove` deferred to the move-picker port)
- `perft.rs` ← `perft.h`
- `notation.rs` ← `UCIEngine::square/move/to_move` from `uci.cpp`: UCI move/square notation, a leaf module used by `position`, `engine` and `uci`
- `uci.rs` ← `uci.h/.cpp`: startup banner (from `main.cpp`), command loop, `go`/`position` parsing. search `info`/`bestmove` output via `UciListener`, `bench`, `speedtest`
- `benchmark.rs` ← `benchmark.h/.cpp`: `setup_bench` + default positions, and `setup_benchmark` + the 5 recorded games (258 positions) for `speedtest [threads] [hash] [seconds]` (movetimes reproduce the C++ float/double mix; golden values from a Python emulation). `speedtest` silences search output (`SpeedtestListener`, timed from `SearchListener::on_start`) and prints C++'s report on stderr (`format_like_ostream` = ostream's 6 significant digits; `Large pages: no`, `Thread binding: none`). At 10 threads it runs at the same ~61% of C++ speed as one thread. `bench [ttSize] [threads] [limit] [fenFile] [limitType]` output matches C++ (stdout identical except the `Network replica` line; `Position:` lines and totals on stderr). Bench signature (default `bench`): **2497913** nodes, same as C++; `tests/search.rs` checks `bench 16 1 7` = 108256
- `ucioption.rs` ← `ucioption.h/.cpp`; `engine.rs` ← the non-search parts of `engine.h/.cpp` (position, options, perft) plus `Limits` (C++ `Search::LimitsType`)
- `main.rs` ← `main.cpp`: no args = UCI loop on stdin; args = one command (`restockfish go perft 5`, `restockfish d`). Identifies as `Stockfish 19` (the C++ `version`), like the original
- `build.rs` records the rustc version for the `compiler` command and finds the net to embed

### Porting conventions
- C++ enums with arithmetic (`Square`, `Piece`, `PieceType`, `Color`, `File`, `Rank`, `Direction`, `CastlingRights`, `Bound`) are `#[repr(transparent)]` newtypes with associated consts (`Square::E4`, `PieceType::KNIGHT`); `Bitboard(u64)` likewise, with `&`/`|`/`^` overloads against `Square`. `Value`/`Depth`/`Key` stay plain type aliases.
- Trait operators can't run in `const fn`, so compile-time tables (e.g. `PSEUDO_ATTACKS`) are built with raw `u64` math in `while` loops and wrapped at the end. Store them in `static`s, not `const`s — runtime-indexing a `const` array can copy it per use.
- Hot-path lookups index 64-entry arrays with `sq_index(s)` (`debug_assert!(is_ok)` + `& 63`) so release builds drop bounds checks.
- Naming: attack lookups drop the C++ `_bb` suffix (`attacks`, `piece_attacks`, `rook_attacks`, `bishop_rook_attacks`, `knight_attacks`); geometry tables keep it (`line_bb`, `between_bb`, `ray_pass_bb`). Sentinels are associated consts (`Move::NONE`, `Move::NULL`).
- Where C++ relies on silent unsigned wraparound, use explicit `wrapping_*` ops — debug builds (and `cargo test`) panic on overflow.
- Runtime-built tables live in a single `LazyLock` (`attacks::TABLES`); its initializer must not call the public lookups that read it (re-entrant init) — use the local `Slider` values instead. `attacks::init()` forces it eagerly.
- C++ pawn attacks live in rows 0/1 of `PseudoAttacks`; in Rust they are a separate `[color][square]` table.
- `Position` owns its `StateInfo`s (C++ uses caller-owned structs linked by raw `previous` pointers): the current state is the inline field `st`, earlier plies live in `history: Vec<StateInfo>`. `do_move` pushes `st` onto `history` and updates `st` in place; `undo_move` pops it back; `st_back(n)` replaces walking `previous`. `do_move` requires a *legal* move — debug builds assert `pos_is_ok()` after every move, like C++.
- Zobrist keys are a compile-time `static` built with `misc::prng_step` from the C++ seed (1070372) in the C++ draw order, so hash keys match Stockfish's. The cuckoo tables are still a `LazyLock`.
- `put_piece`/`remove_piece`/`swap_piece` are `pub(crate)`: they leave keys and check info stale, so outside code must go through `do_move`/`from_fen`.
- FEN whitespace uses `is_space` (C `isspace`, which includes `\x0B`), not `u8::is_ascii_whitespace`.
- C++ `<Color, GenType>` templates become `const` generic `u8` params in `movegen.rs` (enum const generics are unstable).
- UCI options have no `on_change` closures (they'd capture the engine): `OptionsMap::set` returns `SetOutcome`, and `Engine::setoption` applies side effects by option name. All 19 Stockfish options are registered with exact names/defaults/ranges; only `UCI_Chess960` has an effect so far.
- Command handlers return `Result<(), String>`; `UciEngine::execute` turns an `Err` into the C++ `CRITICAL ERROR` line and `Flow::Exit(1)`.
- Format a move with the `is_chess960()` flag of the position that produced it (`UCI_Chess960` only takes effect when a position is set up, as in C++).
- Search port in progress (branch `port-search`, one commit per stage; plan: 1 async boundary ✔, 2 TT + timeman + Score ✔, 3 history + MovePicker ✔, 4 search.cpp ✔, 5 bench + perf ✔). `history.rs` ← `history.h`: every entry is a `Stat<D>` (relaxed `AtomicI16`, gravity `update`), even per-thread tables, so histories can be updated through `&` while a `MovePicker` borrows them; big tables are built on the heap (`new_*_history`, `SharedHistories`, whose continuation block is 4 separately boxed 2 MiB tables). `movepick.rs` ← `movepick.h/.cpp` with indices for the C++ buffer pointers and the exact scalar `partial_insertion_sort`; its exact ordering is verified through search node counts. `tt.rs` ← `tt.h/.cpp` (10-byte entries of relaxed atomics in 32-byte clusters, `probe` returns `(hit, TTData, TTWriter)`; owned by `Engine` as `Arc<TranspositionTable>`, replaced on `Hash` resize, cleared by `Clear Hash`/`ucinewgame`). `timeman.rs` ← `timeman.h/.cpp` (golden values from an independent Python transcription). `score::Score` ← `score.h/.cpp` + `format_score`. `search.rs` ← `search.h/.cpp` minus tablebases, with Lazy SMP from `thread.h/.cpp`: a `Searcher<'a>` holds `&` refs to histories/TT/network plus the per-search state, and `search::<NT>`/`qsearch::<NT>` take `pos: &mut Position` (`NT` = `NON_PV`/`PV`/`ROOT` const u8). The C++ `Stack*` is an index into `stack: Vec<Stack>` (root at index 7; sentinels below); continuation-history pointers become `ContIdx`/`CorrIdx` indices (default = the C++ `[0][0][NO_PIECE][0]` sentinel). PV buffers: `pv_table[i + 1]` is the frame-local `pv` of the frame at stack index `i` (cleared per move at PV nodes, like C++ setting `(ss+1)->pv = nullptr`). Read `ss->` fields live from `self.stack[ss]` — recursive calls on the same `ss` (singular search, null-move verification) rewrite them. Reproduce C++ unsigned arithmetic exactly (`bonus * u64(n) / 256` and `averageScore` are floor divisions via wraparound). Persistent state: `search::SearchThreads` = one `Worker` per thread (thread histories, accumulator stack, Finny caches, reductions) + the main thread's `SearchManager` (time management, previous scores) + `SharedHistories` (sized for the next power of two of the thread count); it lives in `Engine` as `Option<Box<SearchThreads>>`, moved into the main search thread and returned on join; `None` = rebuild cleared at the next `go` (`ucinewgame`, `Clear Hash`, new net, `Threads` change, which also clears the TT like C++). Lazy SMP: per `go`, `start_searching` spawns the helpers with `std::thread::scope` (64 MB stacks) borrowing a `SearchContext`; `Searcher.manager` is `Some` only on the main thread (`is_main()` guards C++'s `mainThread` checks: time checks, output, time management, skill, depth limit — helpers run until `stop`); each thread publishes `nodes`/`best_move_changes`/`tb_hits` in its `ThreadCounters` (relaxed atomics) for `nodes_searched()`; helpers return their root moves and `best_thread` (C++ `get_best_thread` vote) picks the move. NUMA: single node (no binding, one network); `go` prints `Available processors: 0-N` and `Using N thread(s)`. One thread reproduces C++ exactly; more threads are nondeterministic (bench scales ~linearly: ×7.9 at 8 threads). Verification: `go depth N` output (every `info depth` line minus time/nps, and `bestmove`) is identical to C++ on all 308 bench FENs at depth 16 with `ucinewgame` between, plus MultiPV/WDL/nodes/mate/searchmoves/Chess960/no-`ucinewgame` sequences; `tests/search.rs` replays `tests/data/search_script.txt` against C++ golden output (mutation-tested). Async boundary: `uci::Output` is a cloneable `Arc<Mutex<..>>` line writer (search thread and UCI thread share it); `search::SearchListener` (C++ `UpdateContext`) receives search output; `search::SearchControl` holds stop/ponder/increase-depth atomics plus a condvar for the post-search wait (C++ busy-waits); `Engine::go(limits, listener)` waits for the previous search, builds root moves like `start_thinking`, clones the position and runs `search::start_searching` on a thread (64 MB stack, joined by `wait_for_search_finished`/`Drop`). Like C++, `setoption`/`ucinewgame`/`go` wait for the search; `isready`/`position` don't; `quit`/EOF stop then join; one-shot CLI commands run the search to completion. `engine::Settings` is the typed options snapshot, refreshed on every change
- `UciEngine<W: Write>` takes its output writer and `run(args, input)` takes any `BufRead`, so tests drive it in-memory; `tests/uci.rs` runs the real binary.
- `gen` is a reserved keyword in edition 2024 — use `gen_type`.
- Performance (portable, no `std::arch`): release profile uses fat LTO + 1 codegen unit. `FeatureTransformer::apply_changes` applies all feature changes per 64-lane tile kept in registers (TILE 32 falls off a codegen cliff; 128 ties). Layer inputs are ≤ 127, so `AffineTransform::propagate` reads them as `i8` (signed `sdot`). `ValueList` storage is `MaybeUninit` (zero-filling index lists was measurable). Tried without gain: sparse-input `fc_0` in plain Rust (~50% of input chunks are nonzero; it needs a broadcast `vdotq_s32` kernel to win), u32 `sqr_clipped_relu`, uninitialized `MoveList`/`MovePicker` buffers. Bench speed on an M1 Max: ~950k nps vs ~1.55M for the C++ binary. Profile with `sample <pid>` on a `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only` build. Keep the bench signature unchanged by any optimization
- Magic search must keep the C++ 64-bit seeds and epoch logic; tests assert table sizes `0x1480`/`0x19000` and exhaustively check magic lookups against the slow `sliding_attack`.

## Commands

```sh
cargo build                 # debug build
cargo build --release       # optimized build
cargo run                   # build and run the binary
cargo test                  # run all tests
cargo test <name_substring> # run tests whose name matches
cargo test <name> -- --exact --nocapture   # one exact test, show stdout
cargo test --release -- --ignored           # deep perft + movegen cross-check (seconds in release, very slow in debug)
cargo run --release -- go perft 5                    # one-shot UCI command (perft divide from startpos)
printf 'position fen <fen>\ngo perft 4\n' | cargo run --release   # perft from any position
cargo clippy --all-targets -- -D warnings  # lint
cargo fmt                   # format (cargo fmt --check in CI-style checks)
```

### Verification
- `tests/perft.rs`: node counts for the standard perft positions and Chess960 positions; shallow depths run by default, deep ones are `#[ignore]`d.
- `src/movegen_crosscheck.rs` (test-only module inside the crate, since it uses the `pub(crate)` raw placement methods): compares `GenType::Legal` at every node against an independent brute-force generator (tracks castling rights and e.p. itself; applies moves by raw piece placement). Use it to localize perft mismatches.
- `nnue/features/tests.rs`: oracle for dirty tracking — for every move, active features after == before − removed + added (multisets, both perspectives, all three feature sets), over tree walks and random games; plus color-flip symmetry and C++ dimension sizes. Mutation-tested (dropping discovered threats or the same-ray guard is caught).
- `position.rs` tests check every incrementally updated key/field against a from-scratch `from_fen(fen())` after each move.
- Reference C++ engine: `/Users/jcarley/Downloads/stockfish/stockfish-macos-universal` (runs; quarantine cleared). Diff against it by piping the same UCI script into both binaries — `uci`, `d` (FEN/Key/Checkers) and `go perft` divides are verified identical. The local C++ toolchain is broken (missing libc++ headers), so C++ test harnesses can't be compiled.
- NNUE net: `nn-1a298aa575a0.nnue` (99 MB, SHA-256 prefix verified) is in the repo root, gitignored. Re-download with `make net` if missing.

### Cross-platform release builds (Makefile)

`make help` lists targets. Binaries land in `dist/` (gitignored). Every build target first ensures the net exists: `make net` downloads it with curl and checks the SHA-256 prefix in its name, so dist binaries are self-contained (~100 MB each; the universal macOS binary ~200 MB, one copy per slice). This Mac has no Rosetta, so x86_64 binaries can't be run here.

- `make setup` — one-time: adds rustup targets, installs `zig` (brew) and `cargo-zigbuild`
- `make macos` — native `cargo build` for arm64 + x86_64, merged with `lipo` into a universal binary (needs a macOS host)
- `make linux` — static musl binaries (x86_64, arm64) via `cargo zigbuild`
- `make windows` — `x86_64-pc-windows-gnu` `.exe` via `cargo zigbuild`
- `make all` — all of the above
