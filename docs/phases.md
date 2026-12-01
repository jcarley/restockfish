# Next phases

Candidate phases after the Lazy SMP phase, which is merged into `main`. The C++
reference source is at `/Users/jcarley/Downloads/stockfish/src`.

## Recommended order

| Order | Phase | Size | Status |
|---|---|---|---|
| 1st | 2. Embedding the network in the binary | small | ✅ Complete |
| 2nd | 5. Deferred tidy-ups | small to medium | ✅ Complete |
| 3rd | 1. Syzygy endgame tablebases | large | ✅ Complete |
| 4th | 4. Remaining options and small features | small | ✅ Complete |
| 5th | 3. Hand-written vector code for the network (SIMD) | medium to large | ✅ Complete (NEON; x86 deferred) |

Why this order:

1. **Embedding the network first.** It's the smallest phase with the biggest
   practical payoff: until it's done, the `make` release builds don't run on their
   own. Nothing else depends on it, so there's no reason to wait.
2. **Tidy-ups before Syzygy.** The tidy-ups change conventions across many files
   (integer types, `Display`-based formatting). Settling them before adding ~2,000
   lines of tablebase code means the new code follows the final conventions from
   the start, instead of being reworked afterwards.
3. **Syzygy next.** It's the last missing engine feature and the only one that
   changes how the engine plays, in endgames with 7 or fewer pieces. It touches the
   search (Step 7, root move ranking, PV extension), so it should land before any
   performance tuning of that code.
4. **Small features before SIMD.** `Debug Log File` and `NumaPolicy` finish the
   option set. The `dbg_*` statistics helpers are also handy tools for measuring
   during the SIMD phase.
5. **SIMD last.** It's pure speed with no new behaviour, and it's the riskiest
   phase (per-architecture `unsafe` code). Doing it last means it optimizes the
   final code, including the tablebase paths, and the bench result is settled
   before every kernel change is checked against it.

If only one phase can be done soon, do **2**. If engine strength matters more than
distribution, Syzygy (**1**) can move up to first: it doesn't depend on the others.

---

The phases are numbered as first listed; the order above refers to these numbers.

## 1. Syzygy endgame tablebases

Port `syzygy/tbprobe.cpp/.h` (~2,000 lines).

- **What it adds:** perfect play once 7 or fewer pieces remain.
  - The search probes the tables (C++ `search()` Step 7).
  - Root moves are ranked by tablebase result (`Tablebases::rank_root_moves`).
  - PVs are extended to the outcome (`syzygy_extend_pv`).
- **What it enables:**
  - The 4 options `SyzygyPath`, `SyzygyProbeDepth`, `Syzygy50MoveRule` and
    `SyzygyProbeLimit`, which are currently accepted but do nothing.
  - Real `tbhits` counts in search output.
- **Cost:** the biggest remaining feature.
- **Verification:** needs tablebase files to compare against the C++ engine. The
  3–5-piece set (about 1 GB) is enough.

## 2. Embedding the network in the binary

C++ embeds the default network with `incbin`.

- **Why:** `make macos/linux/windows` builds currently only work if the 99 MB
  `nn-1a298aa575a0.nnue` file sits next to the binary. C++ binaries are
  self-contained.
- **How:** use `include_bytes!`. Consider a Cargo feature or build option so
  `cargo test` and debug builds stay lean.
- **Cost:** small. This is the one real usability gap for distributing the
  engine.

## 3. Hand-written vector code for the network (SIMD)

Add `std::arch` kernels, keeping the current scalar code as the fallback.

- **Targets:** NEON (with `dotprod`) for Apple and ARM chips; AVX2/SSE for x86-64.
- **Main targets in the code:**
  - The first layer, `fc_0`, using C++'s sparse-input approach: skip all-zero
    4-byte input chunks with a broadcast dot-product kernel (`vdotq_s32` on NEON).
    About 50% of the chunks are zero.
  - The input transform (the feature transformer's output).
- **Expected gain:** maybe 10–20%, toward closing the gap with C++. Bench
  currently runs at about 61% of C++ speed (about 950k vs 1.55M nodes/s on an
  M1 Max).
- **Cost:** reverses the earlier choice of scalar, auto-vectorizable network code,
  and adds per-architecture `unsafe` code that each needs testing.
- **Rule:** results must stay bit-identical. The bench result must remain 2497913
  nodes.

**Outcome:**
- **Done (NEON, chosen at run time):** sparse `fc_0` with broadcast `sdot` (plus a
  plain-NEON version for CPUs without dotprod), a NEON transform that lists the
  nonzero chunks, the accumulator copy fused into the tile update, and a
  vectorizable squared ReLU. Bench ~958k → ~1.085M nodes/s (+13%, ~68% of C++),
  bit-identical.
- **Deferred:** x86 SSE/AVX2 kernels, until x86 can be run (this Mac has no Rosetta);
  x86 builds use the portable code.
- **Remaining gap is mostly outside the network:** per node, search, move picker,
  TT and `do_move` cost ~2× C++ (C++'s `MovePicker` constructor and `memmove`
  barely register in its profile).

## 4. Remaining options and small features

Small.

- **`Debug Log File`:** C++ copies all engine input and output to a log file
  (`start_logger` in `misc.cpp`).
- **`NumaPolicy`:** C++ checks the value and reports its NUMA setup and thread
  allocation. Here the machine stays a single NUMA node.
- **`dbg_*` statistics helpers:** `dbg_hit_on`, `dbg_mean_of` and friends, printed
  by `dbg_print` after `bench`/`speedtest`.

## 5. Deferred tidy-ups

Small to medium. No behaviour change.

- Integer types.
- Formatting via `Display` instead of ad-hoc string building.
- Cleanup in `movegen` and `main`.

**Outcome:**
- **Done:** one macro for the repeated `index()`/`iter()` code; a bit-operator
  macro shared by `CastlingRights` and `Bitboard`; `FusedIterator` for bitboard
  iteration; `Display`-based move and square notation, with each PV line written
  into one buffer.
- **Already fixed by earlier phases:** the `movegen` duplication, the `main.rs`
  argument parsing, and the attack-table builder recomputing empty-board attacks.
  An uninitialized `MoveList` buffer was measured as no gain.
- **Dropped on purpose:** unsigned piece counts (the counts feed C++-style signed
  arithmetic, so it would add casts rather than remove them) and replacing `any()`
  with `!is_empty()` (both read clearly; `any()` mirrors C++'s bool conversion).
