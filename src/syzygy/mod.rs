// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Syzygy endgame tablebases. Port of Stockfish `syzygy/tbprobe.h/.cpp`.
//!
//! Differences in shape from the C++:
//! - The tables are owned by a [`Tablebases`] value (the engine holds it in an `Arc`)
//!   instead of process-wide globals; the index tables (`MapPawns`, `Binomial`...)
//!   don't depend on the files and are built once.
//! - Files are memory-mapped on first use ([`mmap`]); the parsed `PairsData` hold byte
//!   offsets into the mapping instead of raw pointers. The mapping is page-aligned, so
//!   offset parity and 64-byte alignment equal the C++ address arithmetic.
//! - A table's material keys are computed from its piece counts instead of setting up
//!   a dummy position from its name.

mod mmap;

use std::path::PathBuf;
use std::sync::{LazyLock, OnceLock};

use crate::attacks::king_attacks;
use crate::bitboard::Bitboard;
use crate::movegen::{GenType, MoveList};
use crate::position::Position;
use crate::search::RootMove;
use crate::types::*;

/// Maximum number of pieces supported.
const TB_PIECES: usize = 7;
/// Maximum DTZ supported times 2, large enough to deal with the Syzygy limit.
#[allow(dead_code)] // Used by the search (next stage).
const MAX_DTZ: i32 = 1 << 18;

/// A WDL (win/draw/loss) result, from the side to move's point of view.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(i32)]
pub enum WdlScore {
    Loss = -2,
    /// Loss, but draw under the 50-move rule.
    BlessedLoss = -1,
    Draw = 0,
    /// Win, but draw under the 50-move rule.
    CursedWin = 1,
    Win = 2,
}

impl WdlScore {
    fn from_i32(v: i32) -> WdlScore {
        match v {
            -2 => WdlScore::Loss,
            -1 => WdlScore::BlessedLoss,
            0 => WdlScore::Draw,
            1 => WdlScore::CursedWin,
            2 => WdlScore::Win,
            _ => unreachable!("WDL value {v}"),
        }
    }
}

impl std::ops::Neg for WdlScore {
    type Output = WdlScore;
    fn neg(self) -> WdlScore {
        WdlScore::from_i32(-(self as i32))
    }
}

/// The outcome of a probe.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(i32)]
pub enum ProbeState {
    /// Probe failed (missing table).
    Fail = 0,
    Ok = 1,
    /// The DTZ table stores the other side to move.
    ChangeStm = -1,
    /// The best move zeroes the DTZ (capture or pawn move).
    ZeroingBestMove = 2,
}

/// How the search uses the tablebases, decided at the root (C++ `Tablebases::Config`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Config {
    pub cardinality: i32,
    pub root_in_tb: bool,
    pub use_rule50: bool,
    pub probe_depth: Depth,
}

/// The tablebase UCI options (`Syzygy50MoveRule`, `SyzygyProbeDepth`,
/// `SyzygyProbeLimit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TbOptions {
    pub rule50: bool,
    pub probe_depth: Depth,
    pub probe_limit: i32,
}

// ---------------------------------------------------------------------------
// Index tables
// ---------------------------------------------------------------------------

/// Encoding tables, the same for every table (built by C++ `Tablebases::init`).
struct Indices {
    map_pawns: [i32; 64],
    map_b1h1h7: [i32; 64],
    map_a1d1d4: [i32; 64],
    /// `[MapA1D1D4][square]`
    map_kk: [[i32; 64]; 10],
    /// `[k][n]`: ways to choose k elements from n.
    binomial: [[i32; 64]; 6],
    /// `[lead pawns count][square]`
    lead_pawn_idx: [[i32; 64]; 6],
    /// `[lead pawns count][file A..D]`
    lead_pawns_size: [[i32; 4]; 6],
}

fn off_a1h8(sq: Square) -> i32 {
    i32::from(sq.rank().0) - i32::from(sq.file().0)
}

static INDICES: LazyLock<Box<Indices>> = LazyLock::new(|| {
    let mut t = Box::new(Indices {
        map_pawns: [0; 64],
        map_b1h1h7: [0; 64],
        map_a1d1d4: [0; 64],
        map_kk: [[0; 64]; 10],
        binomial: [[0; 64]; 6],
        lead_pawn_idx: [[0; 64]; 6],
        lead_pawns_size: [[0; 4]; 6],
    });

    // map_b1h1h7 encodes a square below the a1-h8 diagonal to 0..27.
    let mut code = 0;
    for s in Square::iter() {
        if off_a1h8(s) < 0 {
            t.map_b1h1h7[s.index()] = code;
            code += 1;
        }
    }

    // map_a1d1d4 encodes a square in the a1-d1-d4 triangle to 0..9.
    let mut diagonal = Vec::new();
    code = 0;
    for s in (Square::A1.0..=Square::D4.0).map(Square) {
        if off_a1h8(s) < 0 && s.file() <= File::D {
            t.map_a1d1d4[s.index()] = code;
            code += 1;
        } else if off_a1h8(s) == 0 && s.file() <= File::D {
            diagonal.push(s);
        }
    }
    // Diagonal squares are encoded as last ones.
    for s in diagonal {
        t.map_a1d1d4[s.index()] = code;
        code += 1;
    }

    // map_kk encodes all the 462 legal positions of two kings where the first is in
    // the a1-d1-d4 triangle. If the first king is on the a1-d4 diagonal, the other
    // one shall not be above the a1-h8 diagonal.
    let mut both_on_diagonal = Vec::new();
    code = 0;
    for idx in 0..10 {
        for s1 in (Square::A1.0..=Square::D4.0).map(Square) {
            // B1 is mapped to 0.
            if t.map_a1d1d4[s1.index()] == idx && (idx != 0 || s1 == Square::B1) {
                for s2 in Square::iter() {
                    if (king_attacks(s1) | s1).contains(s2) {
                        continue; // Illegal position
                    } else if off_a1h8(s1) == 0 && off_a1h8(s2) > 0 {
                        continue; // First on diagonal, second above
                    } else if off_a1h8(s1) == 0 && off_a1h8(s2) == 0 {
                        both_on_diagonal.push((idx, s2));
                    } else {
                        t.map_kk[idx as usize][s2.index()] = code;
                        code += 1;
                    }
                }
            }
        }
    }
    // Legal positions with both kings on a diagonal are encoded as last ones.
    for (idx, s2) in both_on_diagonal {
        t.map_kk[idx as usize][s2.index()] = code;
        code += 1;
    }

    // Binomial coefficients by the Pascal rule.
    t.binomial[0][0] = 1;
    for n in 1..64 {
        for k in 0..6.min(n + 1) {
            t.binomial[k][n] = (if k > 0 { t.binomial[k - 1][n - 1] } else { 0 })
                + (if k < n { t.binomial[k][n - 1] } else { 0 });
        }
    }

    // map_pawns encodes squares a2-h7 to 0..47: the number of available squares
    // when the leading pawn is there. The pawn with the highest value is the
    // leading one: the one nearest the edge and, on the same file, the lowest.
    let mut available_squares = 47; // When the leading pawn is on a2

    // Tables for encoding the leading pawns group: with 7-man tables up to 5
    // leading pawns (KPPPPPK).
    for lead_pawns_cnt in 1..=5 {
        for f in 0..4u8 {
            // The index restarts on every file, since tables are split by file.
            let mut idx = 0;
            // Sum all combinations for the file, leading pawn on rank 2 upwards.
            for r in 1..=6u8 {
                let sq = Square::new(File(f), Rank(r));
                if lead_pawns_cnt == 1 {
                    t.map_pawns[sq.index()] = available_squares;
                    available_squares -= 1;
                    t.map_pawns[sq.flip_file().index()] = available_squares;
                    available_squares -= 1;
                }
                t.lead_pawn_idx[lead_pawns_cnt][sq.index()] = idx;
                idx += t.binomial[lead_pawns_cnt - 1][t.map_pawns[sq.index()] as usize];
            }
            t.lead_pawns_size[lead_pawns_cnt][f as usize] = idx;
        }
    }
    t
});

// ---------------------------------------------------------------------------
// Table data
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TbType {
    Wdl,
    Dtz,
}

/// Table flags; all refer to DTZ tables, the last also to WDL tables.
mod flag {
    pub const STM: u8 = 1;
    pub const MAPPED: u8 = 2;
    pub const WIN_PLIES: u8 = 4;
    pub const LOSS_PLIES: u8 = 8;
    pub const WIDE: u8 = 16;
    pub const SINGLE_VALUE: u8 = 128;
}

/// Huffman symbol.
type Sym = u16;
const SYM_COUNT: usize = 4096;

/// A recursive-pairing tree entry: the first 12 bits are the left-hand symbol, the
/// second 12 the right-hand one. For a symbol of length 1 the left-hand symbol is
/// the stored value.
#[derive(Clone, Copy)]
struct Lr([u8; 3]);

impl Lr {
    fn left(self) -> Sym {
        (Sym::from(self.0[1] & 0xF) << 8) | Sym::from(self.0[0])
    }

    fn right(self) -> Sym {
        (Sym::from(self.0[2]) << 4) | Sym::from(self.0[1] >> 4)
    }
}

/// Low-level indexing information to access the table data (C++ `PairsData`):
/// 8, 4 or 2 per table, depending on its type and on pawns. Byte offsets are into
/// the mapped file.
#[derive(Clone, Default)]
struct PairsData {
    flags: u8,
    /// Maximum and minimum length in bits of the Huffman symbols.
    max_sym_len: u8,
    min_sym_len: u8,
    blocks_num: u32,
    /// Block size in bytes.
    sizeof_block: usize,
    /// About every `span` values there is a sparse-index entry.
    span: usize,
    /// Offset of `lowestSym[]`: `lowestSym[l]` is the symbol of length `l` with the
    /// lowest value (little-endian `u16`s).
    lowest_sym: usize,
    /// `btree[sym]` stores the left and right symbols that expand `sym`.
    btree: Vec<Lr>,
    /// Offset of `blockLength[]`: number of stored positions (minus one) per block.
    block_length: usize,
    /// Size of `blockLength[]`: padded to be bigger than `blocks_num`.
    block_length_size: u32,
    /// Offset of the partial indices into `blockLength[]` (6-byte entries).
    sparse_index: usize,
    sparse_index_size: usize,
    /// Start and end of the Huffman-compressed data.
    data: usize,
    data_end: usize,
    /// `base64[l - min_sym_len]` is the 64-bit-padded lowest symbol of length `l`.
    base64: Vec<u64>,
    /// Number of values (-1) represented by a given Huffman symbol: 1..256.
    symlen: Vec<u8>,
    /// Position pieces: their order defines the groups.
    pieces: [Piece; TB_PIECES],
    /// Start index used for the encoding of each group's pieces.
    group_idx: [u64; TB_PIECES + 1],
    /// Number of pieces in each group: KRKN -> (3, 1).
    group_len: [i32; TB_PIECES + 1],
    /// WDL win, loss, cursed win, blessed loss (used in DTZ).
    map_idx: [u16; 4],
}

/// The material and indexing information of one table, known at init time (the
/// file-independent part of C++ `TBTable`).
#[derive(Clone, Debug)]
struct TableInfo {
    /// File name without extension, e.g. `KRvK`.
    name: String,
    /// Material keys with the first-named side as white (`key`) and as black.
    key: Key,
    key2: Key,
    piece_count: i32,
    has_pawns: bool,
    has_unique_pieces: bool,
    /// `[lead color, other color]`
    pawn_count: [u8; 2],
}

/// A table's file, once mapped and parsed.
struct Mapped {
    file: mmap::Mmap,
    /// `[wtm / btm][FILE_A..FILE_D or 0]`
    items: [[PairsData; 4]; 2],
    /// Offset of the DTZ value map.
    map: usize,
}

/// One `.rtbw` or `.rtbz` table (C++ `TBTable`), mapped on first access.
struct Table {
    kind: TbType,
    /// `None` once known to be missing.
    mapped: OnceLock<Option<Mapped>>,
}

impl Table {
    fn sides(&self) -> usize {
        if self.kind == TbType::Wdl { 2 } else { 1 }
    }
}

impl Mapped {
    fn get(&self, info: &TableInfo, sides: usize, stm: usize, f: usize) -> &PairsData {
        &self.items[stm % sides][if info.has_pawns { f } else { 0 }]
    }

    fn get_mut(&mut self, info: &TableInfo, sides: usize, stm: usize, f: usize) -> &mut PairsData {
        &mut self.items[stm % sides][if info.has_pawns { f } else { 0 }]
    }
}

// ---- byte access ------------------------------------------------------------

fn le_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn le_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn be_u32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(b[at..at + 4].try_into().unwrap())
}

fn be_u64(b: &[u8], at: usize) -> u64 {
    u64::from_be_bytes(b[at..at + 8].try_into().unwrap())
}

/// Whether `count` items of `stride` bytes fit between `p` and `end`.
fn fits(p: usize, count: u64, stride: u64, end: usize) -> bool {
    if p > end {
        return false;
    }
    let room = (end - p) as u64;
    count == 0 || stride <= room / count
}

// ---------------------------------------------------------------------------
// Decompression
// ---------------------------------------------------------------------------

/// The value at index `idx` of a table (C++ `decompress_pairs`).
///
/// Tables are compressed with a canonical Huffman code. The data is divided into
/// blocks of `sizeof_block` bytes, each storing a variable number of symbols. Each
/// symbol represents either a WDL or a (remapped) DTZ value, or a pair of other
/// symbols (recursively), so a block expands to up to 65536 values. The book of
/// symbols and codes is the same for all blocks of a table.
fn decompress_pairs(d: &PairsData, bytes: &[u8], idx: u64) -> i32 {
    // Special case where all table positions store the same value.
    if d.flags & flag::SINGLE_VALUE != 0 {
        return i32::from(d.min_sym_len);
    }

    // First find the block storing the value at `idx`. Block n stores
    // blockLength[n] + 1 values; the sparse index points to known indices into
    // blockLength[]: entry k is for the value with index I(k) = k * span + span / 2.
    let k = (idx / d.span as u64) as u32;

    let entry = d.sparse_index + 6 * k as usize;
    let mut block = le_u32(bytes, entry);
    let mut offset = i32::from(le_u16(bytes, entry + 4));

    // idx - I(k), from idx = k * span + idx % span.
    let diff = ((idx % d.span as u64) as i64 - (d.span / 2) as i64) as i32;
    offset += diff;

    debug_assert!(d.block_length_size > 0);
    if block >= d.block_length_size {
        block = d.block_length_size - 1;
    }

    let block_length = |b: u32| i32::from(le_u16(bytes, d.block_length + 2 * b as usize));

    // Move to the previous/next block until it contains idx, that is when
    // 0 <= offset <= blockLength[block].
    while offset < 0 && block > 0 {
        block -= 1;
        offset += block_length(block) + 1;
    }
    while offset > block_length(block) && block + 1 < d.block_length_size {
        offset -= block_length(block) + 1;
        block += 1;
    }

    // The start of the block of canonical Huffman symbols.
    let mut ptr = d.data + block as usize * d.sizeof_block;

    // The first 64 bits of the block: a (truncated) sequence of an unknown number
    // of symbols of unknown length, the first one starting at the beginning.
    let mut buf64 = if ptr + 8 <= d.data_end {
        be_u64(bytes, ptr)
    } else {
        0
    };
    ptr += 8;
    let mut buf64_size: i32 = 64;
    let mut sym: Sym;

    loop {
        // The symbol length - min_sym_len: for a symbol s64 of length l
        // right-padded to 64 bits, base64[l - 1] >= s64 >= base64[l].
        let mut len = 0usize;
        while buf64 < d.base64[len] {
            len += 1;
        }

        // Symbols of a given length are consecutive integers, so the offset of
        // ours within its length is the top bits of buf64 minus the base.
        let shift = 64 - len as u32 - u32::from(d.min_sym_len);
        sym = ((buf64 - d.base64[len]) >> shift) as Sym;
        // Plus the lowest symbol of that length.
        sym = sym.wrapping_add(le_u16(bytes, d.lowest_sym + 2 * len));
        sym &= (SYM_COUNT - 1) as Sym;

        // Done if the offset is within the values the symbol represents...
        if offset < i32::from(d.symlen[sym as usize]) + 1 {
            break;
        }

        // ...otherwise move past it.
        offset -= i32::from(d.symlen[sym as usize]) + 1;
        let real_len = len as u32 + u32::from(d.min_sym_len);
        buf64 = if real_len >= 64 { 0 } else { buf64 << real_len };
        buf64_size -= real_len as i32;

        if buf64_size <= 32 {
            // Refill the buffer.
            buf64_size += 32;
            if ptr + 4 <= d.data_end {
                let shift = 64 - buf64_size;
                if (0..64).contains(&shift) {
                    buf64 |= u64::from(be_u32(bytes, ptr)) << shift;
                }
            }
            ptr += 4;
        }
    }

    // The symbol expands into symlen[sym] + 1 values: binary-search for ours by
    // expanding into the left and right children until reaching a leaf. In
    // Recursive Pairing child symbols are adjacent.
    while d.symlen[sym as usize] != 0 {
        let left = d.btree[sym as usize].left();
        if offset < i32::from(d.symlen[left as usize]) + 1 {
            sym = left;
        } else {
            offset -= i32::from(d.symlen[left as usize]) + 1;
            sym = d.btree[sym as usize].right();
        }
    }

    i32::from(d.btree[sym as usize].left())
}

// ---------------------------------------------------------------------------
// Parsing a mapped file
// ---------------------------------------------------------------------------

/// Groups the pieces that are encoded together (C++ `set_groups`): a group holds
/// pieces of the same type and color, except the leading group, which without pawns
/// is formed by 3 different pieces (or by the king pair when there's no unique
/// piece apart from the kings). With pawns, pawns come first. E.g. KRKN -> KRK + N,
/// KNNK -> KK + NN, KPPKP -> P + PP + K + K.
fn set_groups(info: &TableInfo, d: &mut PairsData, order: [i32; 2], f: usize) {
    let t = &*INDICES;
    let mut n = 0;
    let mut first_len = if info.has_pawns {
        0
    } else if info.has_unique_pieces {
        3
    } else {
        2
    };
    d.group_len[n] = 1;

    for i in 1..info.piece_count as usize {
        first_len -= 1;
        if first_len > 0 || d.pieces[i] == d.pieces[i - 1] {
            d.group_len[n] += 1;
        } else {
            n += 1;
            d.group_len[n] = 1;
        }
    }
    n += 1;
    d.group_len[n] = 0; // Zero-terminated

    // The groups' encoding order is a per-table parameter: the first group is at
    // order[0] and the remaining pawns, if any, at order[1].
    let pp = info.has_pawns && info.pawn_count[1] != 0; // Pawns on both sides
    let mut next = if pp { 2 } else { 1 };
    let mut free_squares = 64 - d.group_len[0] - if pp { d.group_len[1] } else { 0 };
    let mut idx: u64 = 1;

    let mut k = 0;
    while next < n || k == order[0] || k == order[1] {
        if k == order[0] {
            // Leading pawns or pieces
            d.group_idx[0] = idx;
            idx *= if info.has_pawns {
                t.lead_pawns_size[d.group_len[0] as usize][f] as u64
            } else if info.has_unique_pieces {
                31332
            } else {
                462
            };
        } else if k == order[1] {
            // Remaining pawns
            d.group_idx[1] = idx;
            idx *= t.binomial[d.group_len[1] as usize][(48 - d.group_len[0]) as usize] as u64;
        } else {
            // Remaining pieces
            d.group_idx[next] = idx;
            idx *= t.binomial[d.group_len[next] as usize][free_squares as usize] as u64;
            free_squares -= d.group_len[next];
            next += 1;
        }
        k += 1;
    }
    d.group_idx[n] = idx;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Colour {
    White,
    Grey,
    Black,
}

/// Number of values (-1) a symbol expands to, following the recursive pairing tree.
/// Detects cycles (corrupt tables).
fn set_symlen(d: &mut PairsData, s: Sym, colour: &mut [Colour], cyclic: &mut bool) -> u8 {
    colour[s as usize] = Colour::Grey;
    let sr = d.btree[s as usize].right();
    if sr == 0xFFF {
        colour[s as usize] = Colour::Black;
        return 0;
    }
    let sl = d.btree[s as usize].left();
    if colour[sl as usize] == Colour::Grey || colour[sr as usize] == Colour::Grey {
        *cyclic = true;
        colour[s as usize] = Colour::Black;
        return 0;
    }
    if colour[sl as usize] == Colour::White {
        d.symlen[sl as usize] = set_symlen(d, sl, colour, cyclic);
    }
    if colour[sr as usize] == Colour::White {
        d.symlen[sr as usize] = set_symlen(d, sr, colour, cyclic);
    }
    colour[s as usize] = Colour::Black;
    d.symlen[sl as usize]
        .wrapping_add(d.symlen[sr as usize])
        .wrapping_add(1)
}

/// Reads one `PairsData` header (C++ `set_sizes`); returns the offset after it.
fn set_sizes(d: &mut PairsData, bytes: &[u8], mut data: usize, end: usize) -> Option<usize> {
    if !fits(data, 1, 1, end) {
        return None;
    }
    d.flags = bytes[data];
    data += 1;

    if d.flags & flag::SINGLE_VALUE != 0 {
        d.blocks_num = 0;
        d.block_length_size = 0;
        d.span = 0;
        d.sparse_index_size = 0;
        if !fits(data, 1, 1, end) {
            return None;
        }
        d.min_sym_len = bytes[data]; // The single value
        return Some(data + 1);
    }

    // group_len[] is zero-terminated; the matching group_idx[] is the table size.
    let zero = d.group_len[..7].iter().position(|&l| l == 0).unwrap_or(7);
    let tb_size = d.group_idx[zero];

    if !fits(data, 9, 1, end) {
        return None;
    }
    if bytes[data] >= 64 || bytes[data + 1] >= 64 {
        return None;
    }
    d.sizeof_block = 1usize << bytes[data];
    d.span = 1usize << bytes[data + 1];
    data += 2;
    d.sparse_index_size = tb_size.div_ceil(d.span as u64) as usize;
    let padding = bytes[data];
    data += 1;
    d.blocks_num = le_u32(bytes, data);
    data += 4;
    // Padded so the sparse index doesn't point out of range.
    d.block_length_size = d.blocks_num.wrapping_add(u32::from(padding));
    d.max_sym_len = bytes[data];
    d.min_sym_len = bytes[data + 1];
    data += 2;

    if d.min_sym_len == 0 || d.min_sym_len > d.max_sym_len || d.max_sym_len >= 64 {
        return None;
    }

    d.lowest_sym = data;
    let base64_size = usize::from(d.max_sym_len - d.min_sym_len) + 1;
    d.base64 = vec![0; base64_size];
    if !fits(data, base64_size as u64, 2, end) {
        return None;
    }

    // The canonical code is ordered so that longer symbols have a lower numeric
    // value (lowestSym[i] >= lowestSym[i + 1]); base64[] is computed so that
    // base64[i] >= base64[i + 1]. See https://en.wikipedia.org/wiki/Huffman_coding.
    let lowest = |i: usize| u64::from(le_u16(bytes, d.lowest_sym + 2 * i));
    for i in (0..base64_size.saturating_sub(1)).rev() {
        d.base64[i] = (d.base64[i + 1]
            .wrapping_add(lowest(i))
            .wrapping_sub(lowest(i + 1)))
            / 2;
        if d.base64[i].wrapping_mul(2) < d.base64[i + 1] {
            return None;
        }
    }

    // Shift so that base64[i] is shifted 1 bit more than base64[i + 1]: for any
    // symbol s64 of length i right-padded to 64 bits,
    // base64[i - 1] >= s64 >= base64[i].
    for (i, b) in d.base64.iter_mut().enumerate() {
        *b <<= 64 - i as u32 - u32::from(d.min_sym_len);
    }
    data += base64_size * 2;

    if !fits(data, 2, 1, end) {
        return None;
    }
    let symlen_size = usize::from(le_u16(bytes, data));
    data += 2;
    if !fits(data, symlen_size as u64, 3, end) {
        return None;
    }

    d.btree = vec![Lr([0x00, 0xF0, 0xFF]); SYM_COUNT];
    for (i, lr) in d.btree.iter_mut().take(symlen_size).enumerate() {
        let at = data + 3 * i;
        *lr = Lr([bytes[at], bytes[at + 1], bytes[at + 2]]);
    }

    // "Recursive Pairing" replaces the most frequent adjacent pair of symbols by a
    // new symbol, repeatedly. See
    // https://web.archive.org/web/20201106232444/http://www.larsson.dogma.net/dcc99.pdf
    d.symlen = vec![0; SYM_COUNT];
    let mut colour = vec![Colour::White; SYM_COUNT];
    let mut cyclic = false;
    for sym in 0..symlen_size {
        if colour[sym] == Colour::White {
            d.symlen[sym] = set_symlen(d, sym as Sym, &mut colour, &mut cyclic);
        }
    }
    if cyclic {
        return None;
    }

    Some(data + symlen_size * 3 + (symlen_size & 1))
}

/// Reads the DTZ value map (C++ `set_dtz_map`); WDL tables have none.
fn set_dtz_map(
    info: &TableInfo,
    m: &mut Mapped,
    sides: usize,
    kind: TbType,
    mut data: usize,
    max_file: usize,
    end: usize,
) -> Option<usize> {
    if kind == TbType::Wdl {
        return Some(data);
    }
    m.map = data;
    let map = data;

    for f in 0..=max_file {
        let flags = m.get(info, sides, 0, f).flags;
        if flags & flag::MAPPED == 0 {
            continue;
        }
        if flags & flag::WIDE != 0 {
            data += data & 1; // Word alignment: the table may be mixed
            for i in 0..4 {
                // A sequence like 3,x,x,x,1,x,0,2,x,x
                if !fits(data, 2, 1, end) {
                    return None;
                }
                // C++ subtracts u16 pointers: the byte distance halved (floored).
                let words = (data as isize - map as isize) >> 1;
                m.get_mut(info, sides, 0, f).map_idx[i] = (words + 1) as u16;
                let step = 2 * u64::from(le_u16(m.file.bytes(), data)) + 2;
                if !fits(data, step, 1, end) {
                    return None;
                }
                data += step as usize;
            }
        } else {
            for i in 0..4 {
                if !fits(data, 1, 1, end) {
                    return None;
                }
                m.get_mut(info, sides, 0, f).map_idx[i] = (data - map + 1) as u16;
                let step = u64::from(m.file.bytes()[data]) + 1;
                if !fits(data, step, 1, end) {
                    return None;
                }
                data += step as usize;
            }
        }
    }
    Some(data + (data & 1)) // Word alignment
}

/// Parses a just-mapped file (C++ `set`); `data` is past the 4-byte magic.
fn parse(info: &TableInfo, kind: TbType, file: mmap::Mmap) -> Option<Mapped> {
    const SPLIT: u8 = 1;
    const HAS_PAWNS: u8 = 2;

    let end = file.bytes().len();
    let mut m = Mapped {
        file,
        items: Default::default(),
        map: 0,
    };
    let table_sides = if kind == TbType::Wdl { 2 } else { 1 };
    let mut data = 4;

    let header = *m.file.bytes().get(data)?;
    if info.has_pawns != (header & HAS_PAWNS != 0)
        || (info.key != info.key2) != (header & SPLIT != 0)
    {
        return None;
    }
    data += 1;

    let sides = if table_sides == 2 && info.key != info.key2 {
        2
    } else {
        1
    };
    let max_file = if info.has_pawns { 3 } else { 0 };
    let pp = info.has_pawns && info.pawn_count[1] != 0; // Pawns on both sides
    debug_assert!(!pp || info.pawn_count[0] != 0);

    for f in 0..=max_file {
        for i in 0..sides {
            *m.get_mut(info, table_sides, i, f) = PairsData::default();
        }
        if !fits(data, u64::from(pp) + 1 + info.piece_count as u64, 1, end) {
            return None;
        }
        let bytes = m.file.bytes();
        let b0 = i32::from(bytes[data]);
        let b1 = if pp { i32::from(bytes[data + 1]) } else { 0 };
        let order = [
            [b0 & 0xF, if pp { b1 & 0xF } else { 0xF }],
            [b0 >> 4, if pp { b1 >> 4 } else { 0xF }],
        ];
        data += 1 + usize::from(pp);

        for k in 0..info.piece_count as usize {
            let byte = m.file.bytes()[data];
            for i in 0..sides {
                m.get_mut(info, table_sides, i, f).pieces[k] =
                    Piece(if i != 0 { byte >> 4 } else { byte & 0xF });
            }
            data += 1;
        }
        for (i, &ord) in order.iter().enumerate().take(sides) {
            set_groups(info, m.get_mut(info, table_sides, i, f), ord, f);
        }
    }

    data += data & 1; // Word alignment

    for f in 0..=max_file {
        for i in 0..sides {
            let Mapped { file, items, .. } = &mut m;
            let d = &mut items[i % table_sides][if info.has_pawns { f } else { 0 }];
            data = set_sizes(d, file.bytes(), data, end)?;
        }
    }

    data = set_dtz_map(info, &mut m, table_sides, kind, data, max_file, end)?;

    for f in 0..=max_file {
        for i in 0..sides {
            let d = m.get_mut(info, table_sides, i, f);
            d.sparse_index = data;
            if !fits(data, d.sparse_index_size as u64, 6, end) {
                return None;
            }
            data += d.sparse_index_size * 6;
        }
    }

    for f in 0..=max_file {
        for i in 0..sides {
            let d = m.get_mut(info, table_sides, i, f);
            d.block_length = data;
            if !fits(data, u64::from(d.block_length_size), 2, end) {
                return None;
            }
            data += d.block_length_size as usize * 2;
        }
    }

    for f in 0..=max_file {
        for i in 0..sides {
            data = (data + 0x3F) & !0x3F; // 64-byte alignment
            let d = m.get_mut(info, table_sides, i, f);
            d.data = data;
            if !fits(data, u64::from(d.blocks_num), d.sizeof_block as u64, end) {
                return None;
            }
            data += d.blocks_num as usize * d.sizeof_block;
            d.data_end = data;
        }
    }

    Some(m)
}

// ---------------------------------------------------------------------------
// The tables
// ---------------------------------------------------------------------------

/// Hash table size, indexed by the key's low 12 bits (plus 1 overflow bucket).
const HASH_SIZE: usize = 1 << 12;
const HASH_OVERFLOW: usize = 1;

#[derive(Clone, Copy, Default)]
struct HashEntry {
    key: Key,
    /// Index into `Tablebases::tables` (`None`: empty bucket).
    table: Option<u32>,
}

/// The tablebase files found on `SyzygyPath` (C++ `TBTables` and its globals).
pub struct Tablebases {
    paths: Vec<PathBuf>,
    /// For each material combination: its info and WDL and DTZ tables.
    tables: Vec<(TableInfo, Table, Table)>,
    hash: Box<[HashEntry; HASH_SIZE + HASH_OVERFLOW]>,
    found_wdl: usize,
    found_dtz: usize,
    /// The most pieces of any table found (C++ `MaxCardinality`).
    pub max_cardinality: i32,
}

const PIECE_TO_CHAR: &[u8] = b" PNBRQK  pnbrqk";

impl Tablebases {
    /// No tablebases.
    pub fn empty() -> Tablebases {
        Tablebases {
            paths: Vec::new(),
            tables: Vec::new(),
            hash: Box::new([HashEntry::default(); HASH_SIZE + HASH_OVERFLOW]),
            found_wdl: 0,
            found_dtz: 0,
            max_cardinality: 0,
        }
    }

    /// Finds the tablebase files in `paths` (directories separated by `:`, or `;` on
    /// Windows) without mapping them (C++ `Tablebases::init`). Returns the tables
    /// and, if any path was given, the `info string` C++ prints.
    pub fn init(paths: &str) -> (Tablebases, Option<String>) {
        let sep = if cfg!(windows) { ';' } else { ':' };
        let mut tb = Tablebases::empty();
        tb.paths = paths
            .split(sep)
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
            .collect();
        if tb.paths.is_empty() {
            return (tb, None);
        }

        use PieceType as Pt;
        let pts = [Pt::PAWN, Pt::KNIGHT, Pt::BISHOP, Pt::ROOK, Pt::QUEEN];
        let upto = |p: Pt| pts.iter().copied().filter(move |&q| q <= p);
        let below_king = || pts.iter().copied();
        let k = Pt::KING;

        // Every material combination, in the C++ order.
        for p1 in below_king() {
            tb.add(&[k, p1, k]);
            for p2 in upto(p1) {
                tb.add(&[k, p1, p2, k]);
                tb.add(&[k, p1, k, p2]);
                for p3 in below_king() {
                    tb.add(&[k, p1, p2, k, p3]);
                }
                for p3 in upto(p2) {
                    tb.add(&[k, p1, p2, p3, k]);
                    for p4 in upto(p3) {
                        tb.add(&[k, p1, p2, p3, p4, k]);
                        for p5 in upto(p4) {
                            tb.add(&[k, p1, p2, p3, p4, p5, k]);
                        }
                        for p5 in below_king() {
                            tb.add(&[k, p1, p2, p3, p4, k, p5]);
                        }
                    }
                    for p4 in below_king() {
                        tb.add(&[k, p1, p2, p3, k, p4]);
                        for p5 in upto(p4) {
                            tb.add(&[k, p1, p2, p3, k, p4, p5]);
                        }
                    }
                }
                for p3 in upto(p1) {
                    let max4 = if p1 == p3 { p2 } else { p3 };
                    for p4 in upto(max4) {
                        tb.add(&[k, p1, p2, k, p3, p4]);
                    }
                }
            }
        }

        let info = format!(
            "info string Found {} WDL and {} DTZ tablebase files (up to {}-man).",
            tb.found_wdl, tb.found_dtz, tb.max_cardinality
        );
        (tb, Some(info))
    }

    /// The first existing `name` in the search paths.
    fn find_file(&self, name: &str) -> Option<PathBuf> {
        self.paths
            .iter()
            .map(|p| p.join(name))
            .find(|p| std::fs::File::open(p).is_ok())
    }

    /// Adds the tables for one material combination if its WDL file exists (C++
    /// `TBTables::add`).
    fn add(&mut self, pieces: &[PieceType]) {
        let mut code: String = pieces
            .iter()
            .map(|pt| PIECE_TO_CHAR[pt.index()] as char)
            .collect();
        let second_king = code[1..].find('K').unwrap() + 1;
        code.insert(second_king, 'v'); // KRK -> KRvK

        if self.find_file(&format!("{code}.rtbz")).is_some() {
            self.found_dtz += 1;
        }
        if self.find_file(&format!("{code}.rtbw")).is_none() {
            return; // Only the WDL file is required
        }
        self.found_wdl += 1;
        self.max_cardinality = self.max_cardinality.max(pieces.len() as i32);

        let info = table_info(&code);
        let index = self.tables.len() as u32;
        let (key, key2) = (info.key, info.key2);
        let table = |kind| Table {
            kind,
            mapped: OnceLock::new(),
        };
        self.tables
            .push((info, table(TbType::Wdl), table(TbType::Dtz)));

        // Hash both colorings: KRvK with KR white and black.
        self.insert(key, index);
        self.insert(key2, index);
    }

    /// Robin Hood insertion into the hash table.
    fn insert(&mut self, mut key: Key, index: u32) {
        let mut home = key as u32 as usize & (HASH_SIZE - 1);
        let mut entry = HashEntry {
            key,
            table: Some(index),
        };
        // The last element stays empty so lookups can't overflow. The scan continues
        // from the current bucket even when `home` changes below.
        let start = home;
        for bucket in start..HASH_SIZE + HASH_OVERFLOW - 1 {
            let other = self.hash[bucket];
            if other.key == key || other.table.is_none() {
                self.hash[bucket] = entry;
                return;
            }
            // If we've probed for longer than this element, insert here and find
            // a new spot for the other element instead.
            let other_home = other.key as u32 as usize & (HASH_SIZE - 1);
            if other_home > home {
                std::mem::swap(&mut entry, &mut self.hash[bucket]);
                key = other.key;
                home = other_home;
            }
        }
        eprintln!("TB hash table size too low!");
        std::process::exit(1);
    }

    /// The tables for a material key.
    fn get(&self, key: Key) -> Option<usize> {
        let mut bucket = key as u32 as usize & (HASH_SIZE - 1);
        loop {
            let e = self.hash[bucket];
            if e.key == key || e.table.is_none() {
                return e.table.map(|i| i as usize);
            }
            bucket += 1;
        }
    }

    /// The table's file mapped and parsed, mapping it on first use (C++
    /// `mapped`). `None` if the file doesn't exist. Thread-safe.
    fn mapped<'a>(&self, info: &TableInfo, table: &'a Table) -> Option<&'a Mapped> {
        table
            .mapped
            .get_or_init(|| {
                let ext = if table.kind == TbType::Wdl {
                    "rtbw"
                } else {
                    "rtbz"
                };
                let fname = format!("{}.{ext}", info.name);
                let path = self.find_file(&fname)?;
                let file = match mmap::map(&path) {
                    Ok(f) => f,
                    Err(mmap::MapError::Open) => return None,
                    Err(mmap::MapError::Corrupt) => {
                        eprintln!("Corrupt tablebase file {}", path.display());
                        std::process::exit(1);
                    }
                    Err(mmap::MapError::Failed(why)) => {
                        eprintln!("{why}: {}", path.display());
                        std::process::exit(1);
                    }
                };
                const MAGICS: [[u8; 4]; 2] = [[0xD7, 0x66, 0x0C, 0xA5], [0x71, 0xE8, 0x23, 0x5D]];
                let magic = MAGICS[usize::from(table.kind == TbType::Wdl)];
                if file.bytes()[..4] != magic {
                    eprintln!("Corrupted table in file {}", path.display());
                    std::process::exit(1);
                }
                match parse(info, table.kind, file) {
                    Some(m) => Some(m),
                    None => {
                        eprintln!("Corrupted table in file {fname}");
                        std::process::exit(1);
                    }
                }
            })
            .as_ref()
    }

    // ---- probing ----------------------------------------------------------

    /// Looks up the position in the WDL (`dtz == false`) or DTZ table (C++
    /// `probe_table`). The value is a WDL score for WDL tables, a DTZ for DTZ ones.
    fn probe_table(
        &self,
        pos: &Position,
        result: &mut ProbeState,
        wdl: WdlScore,
        dtz: bool,
    ) -> i32 {
        if pos.count_both(PieceType::ALL) == 2 {
            return 0; // KvK
        }
        let Some(i) = self.get(pos.material_key()) else {
            *result = ProbeState::Fail;
            return 0;
        };
        let (info, wdl_table, dtz_table) = &self.tables[i];
        let table = if dtz { dtz_table } else { wdl_table };
        let Some(m) = self.mapped(info, table) else {
            *result = ProbeState::Fail;
            return 0;
        };
        do_probe_table(pos, info, table, m, wdl, result)
    }

    /// Best result of captures (and, for DTZ, pawn moves), combined with the table
    /// value (C++ `search`).
    ///
    /// For a position where the side to move has a winning capture the generator
    /// stores a "don't care" value to improve compression; similarly with a drawing
    /// capture the position is at least drawn, and a drawn position may store a loss.
    /// So the engine must probe the captures too and take the best result. DTZ
    /// tables don't store values when a following move is a winning zeroing move,
    /// and store wrong values when the best move is en passant: such cases are
    /// reported as `ZeroingBestMove`.
    fn search(&self, pos: &mut Position, result: &mut ProbeState, check_zeroing: bool) -> WdlScore {
        let mut best = WdlScore::Loss;
        let moves = MoveList::new(pos, GenType::Legal);
        let total = moves.len();
        let mut move_count = 0;

        for &m in moves.iter() {
            if !pos.capture(m)
                && (!check_zeroing || pos.moved_piece(m).type_of() != PieceType::PAWN)
            {
                continue;
            }
            move_count += 1;

            pos.do_move(m);
            let value = -self.search(pos, result, false);
            pos.undo_move(m);

            if *result == ProbeState::Fail {
                return WdlScore::Draw;
            }
            if value > best {
                best = value;
                if value >= WdlScore::Win {
                    *result = ProbeState::ZeroingBestMove; // Winning DTZ-zeroing move
                    return value;
                }
            }
        }

        // With all legal moves searched, don't probe: the stored score could be wrong
        // (tables have no positions with en passant rights; with only captures, e.g.
        // 4K3/4q3/6p1/2k5/6p1/8/8/8 w - - 0 7, ZeroingBestMove must be set).
        let no_more_moves = move_count != 0 && move_count == total;

        let value = if no_more_moves {
            best
        } else {
            let v = WdlScore::from_i32(self.probe_table(pos, result, WdlScore::Draw, false));
            if *result == ProbeState::Fail {
                return WdlScore::Draw;
            }
            v
        };

        // DTZ stores a "don't care" value if the best is a win.
        if best >= value {
            *result = if best > WdlScore::Draw || no_more_moves {
                ProbeState::ZeroingBestMove
            } else {
                ProbeState::Ok
            };
            return best;
        }
        *result = ProbeState::Ok;
        value
    }

    /// Probes the WDL table: the result for the side to move, valid unless `result`
    /// is `Fail`.
    pub fn probe_wdl(&self, pos: &mut Position, result: &mut ProbeState) -> WdlScore {
        *result = ProbeState::Ok;
        self.search(pos, result, false)
    }

    /// Probes the DTZ table, valid unless `result` is `Fail`. From the side to
    /// move's point of view:
    /// - `n < -100`: loss, but draw under the 50-move rule
    /// - `-100 <= n < -1`: loss in n ply (with a 50-move counter of 0)
    /// - `-1`: loss, the side to move is mated
    /// - `0`: draw
    /// - `1 < n <= 100`: win in n ply (with a 50-move counter of 0)
    /// - `100 < n`: win, but draw under the 50-move rule
    ///
    /// The value can be off by one: `-n` can mean a loss in n + 1 ply and `+n` a
    /// win in n + 1 ply (never for positions exactly on the edge of the 50-move
    /// rule). So a win is certain if dtz + 50-move counter <= 99; the engine must
    /// keep that true. Right after a zeroing move, n = 100 is also a certain win,
    /// and until the next zeroing move dtz + counter <= 100 must hold. In short: if
    /// a move gives dtz + counter <= 99, don't accept moves giving exactly 100.
    pub fn probe_dtz(&self, pos: &mut Position, result: &mut ProbeState) -> i32 {
        *result = ProbeState::Ok;
        let wdl = self.search(pos, result, true);

        if *result == ProbeState::Fail || wdl == WdlScore::Draw {
            return 0; // DTZ tables don't store draws
        }

        // DTZ stores a "don't care" value in this case, or a plain wrong one if the
        // best move is a losing en passant, so it can't be probed.
        if *result == ProbeState::ZeroingBestMove {
            return dtz_before_zeroing(wdl);
        }

        let dtz = self.probe_table(pos, result, wdl, true);
        if *result == ProbeState::Fail {
            return 0;
        }
        if *result != ProbeState::ChangeStm {
            let cursed = i32::from(wdl == WdlScore::BlessedLoss || wdl == WdlScore::CursedWin);
            return (dtz + 100 * cursed) * sign_of(wdl as i32);
        }

        // DTZ stores results for the other side: do a 1-ply search for the winning
        // move that minimizes DTZ.
        let mut min_dtz = 0xFFFF;
        for &m in MoveList::new(pos, GenType::Legal).iter() {
            let zeroing = pos.capture(m) || pos.moved_piece(m).type_of() == PieceType::PAWN;
            pos.do_move(m);

            // For zeroing moves, the dtz of the move before doing it; otherwise the
            // dtz of the next move sequence. Searching after the move gives the
            // score sign (even when winning, a capture can lose or draw).
            let mut dtz = if zeroing {
                -dtz_before_zeroing(self.search(pos, result, false))
            } else {
                -self.probe_dtz(pos, result)
            };

            // A mating move forces min_dtz to 1.
            if dtz == 1 && pos.checkers().any() && MoveList::new(pos, GenType::Legal).is_empty() {
                min_dtz = 1;
            }

            // Convert the 1-ply result (zeroing moves are already accounted for).
            if !zeroing {
                dtz += sign_of(dtz);
            }

            // Skip draws, and when winning pick only positive dtz.
            if dtz < min_dtz && sign_of(dtz) == sign_of(wdl as i32) {
                min_dtz = dtz;
            }

            pos.undo_move(m);
            if *result == ProbeState::Fail {
                return 0;
            }
        }

        // Without legal moves the position is mate.
        if min_dtz == 0xFFFF { -1 } else { min_dtz }
    }

    // ---- root ranking ---------------------------------------------------------

    /// Ranks the root moves with the DTZ tables (C++ `root_probe`). Returns false if
    /// a probe failed or `time_abort` fired.
    #[allow(dead_code)] // Used by the search (next stage).
    fn root_probe(
        &self,
        pos: &mut Position,
        root_moves: &mut [RootMove],
        rule50: bool,
        rank_dtz: bool,
        time_abort: &dyn Fn() -> bool,
    ) -> bool {
        let mut result = ProbeState::Ok;
        let cnt50 = pos.rule50_count();
        // Whether a position repeated since the last zeroing move.
        let rep = pos.has_repeated();
        let bound = if rule50 { MAX_DTZ / 2 - 100 } else { 1 };

        for rm in root_moves.iter_mut() {
            let m = rm.pv[0];
            pos.do_move(m);

            // The dtz of the move, counted from the root.
            let mut dtz = if pos.rule50_count() == 0 {
                // A zeroing move: one of -101/-1/0/1/101.
                dtz_before_zeroing(-self.probe_wdl(pos, &mut result))
            } else if (rule50 && pos.is_draw(1)) || pos.is_repetition(1) {
                // A draw by repetition or the 50-move rule; 1 ply from the root, this
                // is a true 3-fold repetition inside the game history.
                0
            } else {
                // The dtz of the new position, corrected by 1 ply.
                let d = -self.probe_dtz(pos, &mut result);
                d + sign_of(d)
            };

            // A mating move gets dtz 1.
            if pos.checkers().any() && dtz == 2 && MoveList::new(pos, GenType::Legal).is_empty() {
                dtz = 1;
            }

            pos.undo_move(m);

            if time_abort() || result == ProbeState::Fail {
                return false;
            }

            // Better moves rank higher; certain wins rank equally; losing moves rank
            // equally unless a 50-move draw is in sight.
            let r = if dtz > 0 {
                if dtz + cnt50 <= 99 && !rep {
                    MAX_DTZ - if rank_dtz { dtz } else { 0 }
                } else {
                    MAX_DTZ / 2 - (dtz + cnt50)
                }
            } else if dtz < 0 {
                if -dtz * 2 + cnt50 < 100 {
                    -MAX_DTZ - if rank_dtz { dtz } else { 0 }
                } else {
                    -MAX_DTZ / 2 + (-dtz + cnt50)
                }
            } else {
                0
            };
            rm.tb_rank = r;

            // The displayed score: at least 1 cp for cursed wins, growing to 49 cp as
            // the position gets closer to a real win.
            rm.tb_score = if r >= bound {
                VALUE_MATE - MAX_PLY - 1
            } else if r > 0 {
                (3.max(r - (MAX_DTZ / 2 - 200)) * PAWN_VALUE) / 200
            } else if r == 0 {
                VALUE_DRAW
            } else if r > -bound {
                ((-3).min(r + (MAX_DTZ / 2 - 200)) * PAWN_VALUE) / 200
            } else {
                -VALUE_MATE + MAX_PLY + 1
            };
        }
        true
    }

    /// Ranks the root moves with the WDL tables, when DTZ tables are missing (C++
    /// `root_probe_wdl`). Returns false if a probe failed.
    #[allow(dead_code)] // Used by the search (next stage).
    fn root_probe_wdl(
        &self,
        pos: &mut Position,
        root_moves: &mut [RootMove],
        rule50: bool,
    ) -> bool {
        const WDL_TO_RANK: [i32; 5] = [-MAX_DTZ, -MAX_DTZ + 101, 0, MAX_DTZ - 101, MAX_DTZ];
        let mut result = ProbeState::Ok;

        for rm in root_moves.iter_mut() {
            let m = rm.pv[0];
            pos.do_move(m);
            let mut wdl = if pos.is_draw(1) {
                WdlScore::Draw
            } else {
                -self.probe_wdl(pos, &mut result)
            };
            pos.undo_move(m);

            if result == ProbeState::Fail {
                return false;
            }
            rm.tb_rank = WDL_TO_RANK[(wdl as i32 + 2) as usize];

            if !rule50 {
                wdl = match wdl {
                    WdlScore::CursedWin | WdlScore::Win => WdlScore::Win,
                    WdlScore::BlessedLoss | WdlScore::Loss => WdlScore::Loss,
                    WdlScore::Draw => WdlScore::Draw,
                };
            }
            rm.tb_score = WDL_TO_VALUE[(wdl as i32 + 2) as usize];
        }
        true
    }

    /// Ranks the root moves by tablebase result if the root is in the tables, and
    /// decides how the search probes (C++ `rank_root_moves`).
    #[allow(dead_code)] // Used by the search (next stage).
    pub(crate) fn rank_root_moves(
        &self,
        options: TbOptions,
        pos: &mut Position,
        root_moves: &mut [RootMove],
        rank_dtz: bool,
        time_abort: &dyn Fn() -> bool,
    ) -> Config {
        let mut config = Config::default();
        if root_moves.is_empty() {
            return config;
        }
        config.use_rule50 = options.rule50;
        config.probe_depth = options.probe_depth;
        config.cardinality = options.probe_limit;

        let mut dtz_available = true;

        // Tables with fewer pieces than SyzygyProbeLimit are probed at any depth.
        if config.cardinality > self.max_cardinality {
            config.cardinality = self.max_cardinality;
            config.probe_depth = 0;
        }

        if config.cardinality >= pos.count_both(PieceType::ALL)
            && !pos.can_castle(CastlingRights::ANY)
        {
            // Rank by DTZ if checkmate is the only zeroing move.
            let rank_dtz = rank_dtz || pos.dtz_is_dtm();

            // Rank with the DTZ tables; bail out if time_abort fires.
            config.root_in_tb =
                self.root_probe(pos, root_moves, options.rule50, rank_dtz, time_abort);

            if !config.root_in_tb && !time_abort() {
                // DTZ tables are missing: try ranking with the WDL tables.
                dtz_available = false;
                config.root_in_tb = self.root_probe_wdl(pos, root_moves, options.rule50);
            }
        }

        if config.root_in_tb {
            // Sort by TB rank (stable).
            root_moves.sort_by_key(|rm| std::cmp::Reverse(rm.tb_rank));

            // Probe during the search only if DTZ isn't available and we're winning.
            if dtz_available || root_moves[0].tb_score <= VALUE_DRAW {
                config.cardinality = 0;
            }
        } else {
            // Clean up if root_probe() and root_probe_wdl() failed.
            for rm in root_moves.iter_mut() {
                rm.tb_rank = 0;
            }
        }
        config
    }
}

/// The C++ `WDL_to_value[]`: TB scores for `Loss..=Win`.
#[allow(dead_code)] // Used by the search (next stage).
const WDL_TO_VALUE: [Value; 5] = [
    -VALUE_MATE + MAX_PLY + 1,
    VALUE_DRAW - 2,
    VALUE_DRAW,
    VALUE_DRAW + 2,
    VALUE_MATE - MAX_PLY - 1,
];

/// The table information for a code like `KRvK` (the first side named is white).
fn table_info(code: &str) -> TableInfo {
    let (strong, weak) = code.split_once('v').unwrap();
    let pt_of = |ch: u8| -> PieceType {
        PieceType(PIECE_TO_CHAR.iter().position(|&c| c == ch).unwrap() as u8)
    };

    let mut counts = [0i32; Piece::NB];
    let mut counts2 = [0i32; Piece::NB];
    for (side, (c, c2)) in [
        (strong, (Color::WHITE, Color::BLACK)),
        (weak, (Color::BLACK, Color::WHITE)),
    ] {
        for &ch in side.as_bytes() {
            let pt = pt_of(ch);
            counts[Piece::new(c, pt).index()] += 1;
            counts2[Piece::new(c2, pt).index()] += 1;
        }
    }
    let count = |c: Color, pt: PieceType| counts[Piece::new(c, pt).index()];

    let has_unique_pieces = [Color::WHITE, Color::BLACK]
        .into_iter()
        .any(|c| (PieceType::PAWN.0..PieceType::KING.0).any(|pt| count(c, PieceType(pt)) == 1));

    // The leading color: with pawns on both sides, the side with fewer pawns (it
    // compresses better).
    let (wp, bp) = (
        count(Color::WHITE, PieceType::PAWN),
        count(Color::BLACK, PieceType::PAWN),
    );
    let white_leads = bp == 0 || (wp != 0 && bp >= wp);

    TableInfo {
        name: code.to_string(),
        key: Position::material_key_of(&counts),
        key2: Position::material_key_of(&counts2),
        piece_count: (code.len() - 1) as i32,
        has_pawns: wp + bp > 0,
        has_unique_pieces,
        pawn_count: if white_leads {
            [wp as u8, bp as u8]
        } else {
            [bp as u8, wp as u8]
        },
    }
}

/// DTZ tables don't store valid scores for moves that reset the 50-move counter
/// (captures and pawn moves), but the dtz of the previous move follows from the WDL.
fn dtz_before_zeroing(wdl: WdlScore) -> i32 {
    match wdl {
        WdlScore::Win => 1,
        WdlScore::CursedWin => 101,
        WdlScore::BlessedLoss => -101,
        WdlScore::Loss => -1,
        WdlScore::Draw => 0,
    }
}

fn sign_of(v: i32) -> i32 {
    v.signum()
}

/// Whether the DTZ table stores this side to move (WDL tables store both).
fn check_dtz_stm(info: &TableInfo, table: &Table, m: &Mapped, stm: usize, f: usize) -> bool {
    if table.kind == TbType::Wdl {
        return true;
    }
    let flags = m.get(info, table.sides(), stm, f).flags;
    usize::from(flags & flag::STM) == stm || (info.key == info.key2 && !info.has_pawns)
}

/// Maps a stored value back to a WDL score or a DTZ in plies (C++ `map_score`).
/// DTZ values are stored sorted by frequency, separately for each WDL result.
fn map_score(
    info: &TableInfo,
    table: &Table,
    m: &Mapped,
    f: usize,
    value: i32,
    wdl: WdlScore,
) -> i32 {
    if table.kind == TbType::Wdl {
        return value - 2;
    }
    const WDL_MAP: [usize; 5] = [1, 3, 0, 2, 0];

    let d = m.get(info, table.sides(), 0, f);
    let flags = d.flags;
    let bytes = m.file.bytes();
    let mut value = value;
    if flags & flag::MAPPED != 0 {
        let idx = usize::from(d.map_idx[WDL_MAP[(wdl as i32 + 2) as usize]]) + value as usize;
        value = if flags & flag::WIDE != 0 {
            i32::from(le_u16(bytes, m.map + 2 * idx))
        } else {
            i32::from(bytes[m.map + idx])
        };
    }

    // DTZ tables store distance to zero in moves or plies; return plies.
    if (wdl == WdlScore::Win && flags & flag::WIN_PLIES == 0)
        || (wdl == WdlScore::Loss && flags & flag::LOSS_PLIES == 0)
        || wdl == WdlScore::CursedWin
        || wdl == WdlScore::BlessedLoss
    {
        value *= 2;
    }
    value + 1
}

/// Computes the position's index in the table and probes it (C++
/// `do_probe_table`). k pieces of the same type and color, sorted by square
/// s1 <= ... <= sk, are encoded as Binomial[1][s1] + ... + Binomial[k][sk].
#[allow(clippy::needless_range_loop)] // Index-heavy; mirrors the C++ loops.
fn do_probe_table(
    pos: &Position,
    info: &TableInfo,
    table: &Table,
    m: &Mapped,
    wdl: WdlScore,
    result: &mut ProbeState,
) -> i32 {
    let t = &*INDICES;
    let mut squares = [Square::A1; TB_PIECES];
    let mut pieces = [Piece::NONE; TB_PIECES];
    let mut size = 0;
    let mut lead_pawns_cnt = 0;
    let mut lead_pawns = Bitboard::EMPTY;
    let mut tb_file = 0usize;
    let sides = table.sides();

    // Tables with the same pieces on both sides (key == key2) store only white to
    // move: with black to move, switch colors and flip the squares. Tables are
    // also stored with white as the stronger side (KRvK, not KvKR): if black is
    // stronger, switch too.
    let stm_black = pos.side_to_move() == Color::BLACK;
    let symmetric_black_to_move = info.key == info.key2 && stm_black;
    let black_stronger = pos.material_key() != info.key;
    let flip = symmetric_black_to_move || black_stronger;
    let flip_color = if flip { 8 } else { 0 };
    let flip_squares = if flip { 56 } else { 0 };
    let stm = usize::from(flip ^ stm_black);

    // With pawns, tables are split by the file (a-d after mirroring) of the
    // leading pawn: the one with the highest map_pawns value (nearest the edge,
    // then lowest).
    if info.has_pawns {
        // Pawns come first in every split table, and their color is the reference.
        let pc = Piece(m.get(info, sides, 0, 0).pieces[0].0 ^ flip_color);
        debug_assert!(pc.type_of() == PieceType::PAWN);

        lead_pawns = pos.by_color_type(pc.color(), PieceType::PAWN);
        for s in lead_pawns {
            squares[size] = Square(s.0 ^ flip_squares);
            size += 1;
        }
        lead_pawns_cnt = size;

        // Swap the first maximum (like std::max_element) to the front.
        let mut best = 0;
        for i in 1..lead_pawns_cnt {
            if t.map_pawns[squares[i].index()] > t.map_pawns[squares[best].index()] {
                best = i;
            }
        }
        squares.swap(0, best);

        tb_file = edge_distance(squares[0].file());
    }

    // DTZ tables store only one side to move: exit early otherwise.
    if !check_dtz_stm(info, table, m, stm, tb_file) {
        *result = ProbeState::ChangeStm;
        return 0;
    }

    // All the other pieces, mapped to the table's colors and squares.
    for s in pos.pieces() ^ lead_pawns {
        squares[size] = Square(s.0 ^ flip_squares);
        pieces[size] = Piece(pos.piece_on(s).0 ^ flip_color);
        size += 1;
    }
    debug_assert!(size >= 2);

    let d = m.get(info, sides, stm, tb_file);

    // Reorder the pieces into the table's sequence (the one that compresses best).
    for i in lead_pawns_cnt..size - 1 {
        for j in i + 1..size {
            if d.pieces[i] == pieces[j] {
                pieces.swap(i, j);
                squares.swap(i, j);
                break;
            }
        }
    }

    // Map the squares so that the lead piece is in the a1-d1-d4 triangle.
    if squares[0].file() > File::D {
        for sq in &mut squares[..size] {
            *sq = sq.flip_file();
        }
    }

    let mut idx: u64;
    'encode: {
        // Encode the leading pawns in ascending map_pawns order.
        if info.has_pawns {
            idx = t.lead_pawn_idx[lead_pawns_cnt][squares[0].index()] as u64;
            squares[1..lead_pawns_cnt].sort_by_key(|s| t.map_pawns[s.index()]);
            for i in 1..lead_pawns_cnt {
                idx += t.binomial[i][t.map_pawns[squares[i].index()] as usize] as u64;
            }
            break 'encode; // With pawns the special treatment ends here
        }

        // Without pawns, also flip so the leading piece is below rank 5.
        if squares[0].rank() > Rank::R4 {
            for sq in &mut squares[..size] {
                *sq = sq.flip_rank();
            }
        }

        // The first piece of the leading group not on the a1-d4 diagonal must be
        // below it.
        for i in 0..d.group_len[0] as usize {
            if off_a1h8(squares[i]) == 0 {
                continue;
            }
            if off_a1h8(squares[i]) > 0 {
                // a1-h8 diagonal flip: A3 -> C1
                for sq in &mut squares[i..size] {
                    *sq = Square(((sq.0 >> 3) | (sq.0 << 3)) & 63);
                }
            }
            break;
        }

        // Encode the leading group. With at least 3 unique pieces (kings included)
        // they are encoded together: placing the third piece, squares taken by the
        // first two are skipped ("comes later" -> minus one), and so on.
        if info.has_unique_pieces {
            let s = |i: usize| i64::from(squares[i].0);
            let r = |i: usize| i64::from(squares[i].rank().0);
            let adjust1 = i64::from(squares[1] > squares[0]);
            let adjust2 = i64::from(squares[2] > squares[0]) + i64::from(squares[2] > squares[1]);
            let b1h1h7 = |i: usize| i64::from(t.map_b1h1h7[squares[i].index()]);

            idx = if off_a1h8(squares[0]) != 0 {
                // First piece below the a1-h8 diagonal: map_a1d1d4 maps the b1-d1-d3
                // triangle to 0..5; 63 squares for the second piece and 62 for the
                // third.
                (i64::from(t.map_a1d1d4[squares[0].index()]) * 63 + (s(1) - adjust1)) * 62 + s(2)
                    - adjust2
            } else if off_a1h8(squares[1]) != 0 {
                // First on the diagonal, second below.
                (6 * 63 + r(0) * 28 + b1h1h7(1)) * 62 + s(2) - adjust2
            } else if off_a1h8(squares[2]) != 0 {
                // First two on the diagonal, third below.
                6 * 63 * 62 + 4 * 28 * 62 + r(0) * 7 * 28 + (r(1) - adjust1) * 28 + b1h1h7(2)
            } else {
                // All three on the a1-h8 diagonal.
                6 * 63 * 62
                    + 4 * 28 * 62
                    + 4 * 7 * 28
                    + r(0) * 7 * 6
                    + (r(1) - adjust1) * 6
                    + (r(2) - adjust2)
            } as u64;
        } else {
            // Fewer than 3 unique pieces (like KRRvKBB): just map the kings.
            idx = t.map_kk[t.map_a1d1d4[squares[0].index()] as usize][squares[1].index()] as u64;
        }
    }

    // encode_remaining:
    idx = idx.wrapping_mul(d.group_idx[0]);
    let mut group_start = d.group_len[0] as usize;

    // Encode the remaining pawns, then pieces, by ascending square.
    let mut remaining_pawns = info.has_pawns && info.pawn_count[1] != 0;
    let mut next = 0;
    loop {
        next += 1;
        let len = d.group_len[next] as usize;
        if len == 0 {
            break;
        }
        squares[group_start..group_start + len].sort();
        let mut n: u64 = 0;

        // Map a square down if it "comes later" than squares of earlier groups.
        for i in 0..len {
            let sq = squares[group_start + i];
            let adjust = squares[..group_start].iter().filter(|&&p| sq > p).count() as i32;
            let col = i32::from(sq.0) - adjust - 8 * i32::from(remaining_pawns);
            n += t.binomial[i + 1][col as usize] as u64;
        }

        remaining_pawns = false;
        idx = idx.wrapping_add(n.wrapping_mul(d.group_idx[next]));
        group_start += len;
    }

    // Decompress and map the score.
    let value = decompress_pairs(d, m.file.bytes(), idx);
    map_score(info, table, m, tb_file, value, wdl)
}

/// Distance of a file from the nearest board edge (0 for a/h, 3 for d/e).
fn edge_distance(f: File) -> usize {
    usize::from(f.0.min(7 - f.0))
}

#[cfg(test)]
mod tests;
