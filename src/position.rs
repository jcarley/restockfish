// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Board representation. Port of Stockfish `position.h` / `position.cpp`.
//!
//! Differences from the C++:
//! - C++ links caller-owned `StateInfo`s with raw `previous` pointers. Here `Position`
//!   owns a `Vec<StateInfo>` stack: `do_move` pushes, `undo_move` pops, and "previous"
//!   is the entry below. Moves played after `from_fen` stay on the stack, which is what
//!   repetition detection needs.
//! - Not ported (they need unported subsystems): NNUE dirty-piece/threat tracking,
//!   TT/history prefetch (`prefetch_key`), the tablebase lines of the `Display` output,
//!   and the endgame-code `set(code, color)` overload.

use std::fmt;
use std::sync::LazyLock;

use crate::attacks::{
    attacks, between_bb, bishop_attacks, bishop_rook_attacks, king_attacks, knight_attacks,
    line_bb, pawn_attacks, pseudo_attacks, ray_pass_bb, rook_attacks, sq_index,
};
use crate::bitboard::Bitboard;
use crate::misc::prng_step;
use crate::movegen::{GenType, MoveList};
use crate::notation;
use crate::types::*;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const PIECE_TO_CHAR: &[u8; 16] = b" PNBRQK  pnbrqk ";

const PIECES: [Piece; 12] = [
    Piece::W_PAWN,
    Piece::W_KNIGHT,
    Piece::W_BISHOP,
    Piece::W_ROOK,
    Piece::W_QUEEN,
    Piece::W_KING,
    Piece::B_PAWN,
    Piece::B_KNIGHT,
    Piece::B_BISHOP,
    Piece::B_ROOK,
    Piece::B_QUEEN,
    Piece::B_KING,
];

// ---------------------------------------------------------------------------
// Zobrist keys and cuckoo tables
// ---------------------------------------------------------------------------

struct Zobrist {
    psq: [[Key; Square::NB]; Piece::NB],
    enpassant: [Key; File::NB],
    castling: [Key; CastlingRights::NB],
    side: Key,
    no_pawns: Key,
}

/// Built at compile time with the same PRNG seed and draw order as C++, so hash keys
/// match Stockfish's exactly.
static ZOBRIST: Zobrist = {
    let mut rng = 1070372;
    let mut z = Zobrist {
        psq: [[0; Square::NB]; Piece::NB],
        enpassant: [0; File::NB],
        castling: [0; CastlingRights::NB],
        side: 0,
        no_pawns: 0,
    };

    // Draws the next key; `while` loops because iterators aren't usable in const.
    macro_rules! next_key {
        () => {{
            let (state, key) = prng_step(rng);
            rng = state;
            key
        }};
    }

    let mut p = 0;
    while p < PIECES.len() {
        let pc = PIECES[p].index();
        let mut s = 0;
        while s < Square::NB {
            z.psq[pc][s] = next_key!();
            s += 1;
        }
        p += 1;
    }
    // Pawns on these squares will promote.
    let mut i = 0;
    while i < 8 {
        z.psq[Piece::W_PAWN.index()][Square::A8.index() + i] = 0;
        z.psq[Piece::B_PAWN.index()][Square::A1.index() + i] = 0;
        i += 1;
    }

    let mut f = 0;
    while f < File::NB {
        z.enpassant[f] = next_key!();
        f += 1;
    }
    let mut cr = 0;
    while cr < CastlingRights::NB {
        z.castling[cr] = next_key!();
        cr += 1;
    }
    z.side = next_key!();
    z.no_pawns = prng_step(rng).1;
    z
};

#[inline(always)]
fn zobrist() -> &'static Zobrist {
    &ZOBRIST
}

#[inline(always)]
fn psq(pc: Piece, s: Square) -> Key {
    ZOBRIST.psq[pc.index() & 15][sq_index(s)]
}

const CUCKOO_SIZE: usize = 8192;

/// Marcel van Kervinck's cuckoo tables for detecting upcoming repetitions: Zobrist
/// hashes of all reversible moves, and the moves themselves.
/// See <http://web.archive.org/web/20201107002606/https://marcelk.net/2013-04-06/paper/upcoming-rep-v2.pdf>
struct Cuckoo {
    keys: Vec<Key>,
    moves: Vec<Move>,
}

fn h1(k: Key) -> usize {
    (k & 0x1fff) as usize
}

fn h2(k: Key) -> usize {
    ((k >> 16) & 0x1fff) as usize
}

static CUCKOO: LazyLock<Cuckoo> = LazyLock::new(|| {
    let z = zobrist();
    let mut keys = vec![0; CUCKOO_SIZE];
    let mut moves = vec![Move::NONE; CUCKOO_SIZE];
    let mut count = 0;

    for pc in PIECES {
        if pc.type_of() == PieceType::PAWN {
            continue;
        }
        for s1 in Square::iter() {
            for s2 in Square::iter().skip(s1.index() + 1) {
                if !pseudo_attacks(pc.type_of(), s1).contains(s2) {
                    continue;
                }
                let mut mv = Move::new(s1, s2);
                let mut key = psq(pc, s1) ^ psq(pc, s2) ^ z.side;
                let mut i = h1(key);
                loop {
                    std::mem::swap(&mut keys[i], &mut key);
                    std::mem::swap(&mut moves[i], &mut mv);
                    if mv == Move::NONE {
                        break; // Arrived at an empty slot
                    }
                    // Push the victim to its alternative slot.
                    i = if i == h1(key) { h2(key) } else { h1(key) };
                }
                count += 1;
            }
        }
    }

    debug_assert_eq!(count, 3668);
    Cuckoo { keys, moves }
});

/// Builds the cuckoo tables now instead of on first use (C++ `Position::init`; the
/// Zobrist keys are computed at compile time).
pub fn init() {
    LazyLock::force(&CUCKOO);
}

// ---------------------------------------------------------------------------
// StateInfo
// ---------------------------------------------------------------------------

/// Per-ply state needed to restore a position when a move is retracted.
#[derive(Clone, Copy, Debug)]
pub struct StateInfo {
    // Carried over from the previous ply and updated incrementally.
    pub material_key: Key,
    pub pawn_key: Key,
    pub minor_piece_key: Key,
    pub non_pawn_key: [Key; Color::NB],
    pub non_pawn_material: [Value; Color::NB],
    pub castling_rights: CastlingRights,
    pub rule50: i32,
    pub plies_from_null: i32,
    pub ep_square: Square,

    // Recomputed on every move.
    pub key: Key,
    pub checkers: Bitboard,
    pub blockers_for_king: [Bitboard; Color::NB],
    pub pinners: [Bitboard; Color::NB],
    pub check_squares: [Bitboard; PieceType::NB],
    pub captured_piece: Piece,
    /// Ply distance to the previous occurrence of this position, negative if that
    /// occurrence was itself a repetition (3-fold), or 0 if none.
    pub repetition: i32,
}

impl Default for StateInfo {
    fn default() -> Self {
        StateInfo {
            material_key: 0,
            pawn_key: 0,
            minor_piece_key: 0,
            non_pawn_key: [0; Color::NB],
            non_pawn_material: [VALUE_ZERO; Color::NB],
            castling_rights: CastlingRights::NONE,
            rule50: 0,
            plies_from_null: 0,
            ep_square: Square::NONE,
            key: 0,
            checkers: Bitboard::EMPTY,
            blockers_for_king: [Bitboard::EMPTY; Color::NB],
            pinners: [Bitboard::EMPTY; Color::NB],
            check_squares: [Bitboard::EMPTY; PieceType::NB],
            captured_piece: Piece::NONE,
            repetition: 0,
        }
    }
}

/// A FEN that is malformed or describes a position the engine can't handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PositionSetError(pub String);

impl fmt::Display for PositionSetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PositionSetError {}

fn err<T>(msg: impl Into<String>) -> Result<T, PositionSetError> {
    Err(PositionSetError(msg.into()))
}

// ---------------------------------------------------------------------------
// Position
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Position {
    board: [Piece; Square::NB],
    by_type: [Bitboard; PieceType::NB],
    by_color: [Bitboard; Color::NB],
    piece_count: [i32; Piece::NB],
    castling_rights_mask: [CastlingRights; Square::NB],
    castling_rook_square: [Square; CastlingRights::NB],
    castling_path: [Bitboard; CastlingRights::NB],
    /// The current state, kept inline so hot-path reads are plain field accesses.
    st: StateInfo,
    /// States of earlier plies, oldest first; `do_move` pushes, `undo_move` pops.
    history: Vec<StateInfo>,
    game_ply: i32,
    side_to_move: Color,
    chess960: bool,
}

/// C `isspace` in the classic locale (includes vertical tab, unlike `is_ascii_whitespace`).
fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t'..=b'\r')
}

/// Minimal byte cursor mirroring the C++ `istringstream >> noskipws` parsing.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn next(&mut self) -> Option<u8> {
        let c = self.bytes.get(self.pos).copied();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }

    fn skip_ws(&mut self) {
        while self.bytes.get(self.pos).is_some_and(|&c| is_space(c)) {
            self.pos += 1;
        }
    }

    /// Like C++ `>> int` with `skipws`: optional sign and leading digits.
    fn int(&mut self) -> Option<i64> {
        self.skip_ws();
        let start = self.pos;
        if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
            self.pos += 1;
        }
        while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
            self.pos += 1;
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        // Overflowing values saturate, so they fail the caller's range checks.
        text.parse::<i64>().ok().or_else(|| {
            let saturated = if text.starts_with('-') {
                i64::MIN
            } else {
                i64::MAX
            };
            text.bytes()
                .any(|c| c.is_ascii_digit())
                .then_some(saturated)
        })
    }
}

impl Position {
    fn empty_board() -> Position {
        Position {
            board: [Piece::NONE; Square::NB],
            by_type: [Bitboard::EMPTY; PieceType::NB],
            by_color: [Bitboard::EMPTY; Color::NB],
            piece_count: [0; Piece::NB],
            castling_rights_mask: [CastlingRights::NONE; Square::NB],
            castling_rook_square: [Square::NONE; CastlingRights::NB],
            castling_path: [Bitboard::EMPTY; CastlingRights::NB],
            st: StateInfo::default(),
            history: Vec::with_capacity(256),
            game_ply: 0,
            side_to_move: Color::WHITE,
            chess960: false,
        }
    }

    /// The standard starting position.
    pub fn startpos() -> Position {
        Position::from_fen(START_FEN, false).expect("START_FEN is valid")
    }

    /// Sets up a position from a FEN string (Shredder-FEN and X-FEN castling
    /// are accepted). The FEN is strictly validated, with the same rules and error
    /// messages as the C++ `Position::set`.
    ///
    /// FEN fields: piece placement (rank 8 to 1), side to move (`w`/`b`), castling
    /// rights (`KQkq`, rook files, or `-`), en passant target square (recorded only
    /// if a legal en passant capture exists), halfmove clock, fullmove number.
    pub fn from_fen(fen: &str, chess960: bool) -> Result<Position, PositionSetError> {
        let mut pos = Position::empty_board();
        let mut ss = Cursor {
            bytes: fen.as_bytes(),
            pos: 0,
        };

        pos.parse_placement(&mut ss)?;
        pos.validate_material()?;
        pos.parse_side_to_move(&mut ss)?;
        pos.parse_castling(&mut ss)?;
        pos.parse_en_passant(&mut ss)?;
        pos.parse_move_counters(&mut ss)?;

        pos.chess960 = chess960;
        pos.set_state();

        let stm = pos.side_to_move;
        if pos.attackers_to_exist(pos.king_square(!stm), pos.pieces(), stm) {
            return err("Unsupported position. King can be captured.");
        }

        debug_assert_eq!(pos.pos_is_ok(), Ok(()));
        Ok(pos)
    }

    /// FEN field 1: piece placement, rank 8 to rank 1.
    fn parse_placement(&mut self, ss: &mut Cursor) -> Result<(), PositionSetError> {
        let mut num_pieces = 0;
        let mut file: i32 = 0;
        let mut rank: i32 = 7;
        loop {
            let Some(token) = ss.next() else {
                return err("Invalid FEN. Unexpected end of stream.");
            };

            if is_space(token) {
                break;
            }

            if token.is_ascii_digit() {
                let diff = i32::from(token - b'0');
                if !(1..=8).contains(&diff) {
                    return err("Invalid FEN. Invalid number of squares to skip.");
                }
                file += diff;
                if file > 8 {
                    return err("Invalid FEN. Invalid file reached.");
                }
            } else if token == b'/' {
                if file != 8 {
                    return err("Invalid FEN. Trying to end rank when not at the end of it.");
                }
                rank -= 1;
                file = 0;
                if rank < 0 {
                    return err("Invalid FEN. Invalid rank reached.");
                }
            } else {
                if file >= 8 {
                    return err("Invalid FEN. Invalid file reached.");
                }
                let Some(idx) = PIECE_TO_CHAR[..15].iter().position(|&c| c == token) else {
                    return err(format!("Invalid FEN. Invalid piece: {}", token as char));
                };
                num_pieces += 1;
                if num_pieces > 32 {
                    return err("Invalid FEN. More than 32 pieces on the board.");
                }
                let sq = Square::new(File(file as u8), Rank(rank as u8));
                self.put_piece(Piece(idx as u8), sq);
                file += 1;
            }
        }

        if rank != 0 || file != 8 {
            return err("Invalid FEN. Board state encoding ended but cursor not at end.");
        }
        Ok(())
    }

    /// Rejects material the engine can't handle (pawns on back ranks, wrong king
    /// count, more pieces than promotions could produce).
    fn validate_material(&self) -> Result<(), PositionSetError> {
        if (self.by_type(PieceType::PAWN) & (Bitboard::RANK_1 | Bitboard::RANK_8)).any() {
            return err("Unsupported position. Pawns on the first or eighth rank.");
        }

        if self.count(Color::WHITE, PieceType::KING) != 1
            || self.count(Color::BLACK, PieceType::KING) != 1
        {
            return err("Unsupported position. Incorrect number of kings.");
        }

        for c in [Color::WHITE, Color::BLACK] {
            let name = if c == Color::WHITE { "WHITE" } else { "BLACK" };
            let pawns = self.count(c, PieceType::PAWN);
            if pawns > 8 {
                return err(format!(
                    "Unsupported position. {name} has more than 8 pawns."
                ));
            }
            let extra = |pt: PieceType, base: i32| (self.count(c, pt) - base).max(0);
            let additional = extra(PieceType::KNIGHT, 2)
                + extra(PieceType::BISHOP, 2)
                + extra(PieceType::ROOK, 2)
                + extra(PieceType::QUEEN, 1);
            if additional > 8 - pawns {
                return err(format!("Unsupported position. Too many pieces for {name}."));
            }
        }
        Ok(())
    }

    /// FEN field 2: `w` or `b`, followed by whitespace.
    fn parse_side_to_move(&mut self, ss: &mut Cursor) -> Result<(), PositionSetError> {
        self.side_to_move = match ss.next() {
            Some(b'w') => Color::WHITE,
            Some(b'b') => Color::BLACK,
            Some(t) => {
                return err(format!("Invalid FEN. Invalid side to move: {}", t as char));
            }
            None => return err("Invalid FEN. Unexpected end of stream."),
        };
        if !ss.next().is_some_and(is_space) {
            return err("Invalid FEN. Expected whitespace after side to move.");
        }
        Ok(())
    }

    /// FEN field 3: castling rights. Accepts standard FEN (KQkq), Shredder-FEN (rook
    /// files) and X-FEN. Rights without a matching king and rook are silently dropped.
    fn parse_castling(&mut self, ss: &mut Cursor) -> Result<(), PositionSetError> {
        let mut num_castling_rights = 0;
        while let Some(token) = ss.next() {
            if is_space(token) {
                break;
            }
            if num_castling_rights == 0 && token == b'-' {
                ss.skip_ws();
                break;
            }
            num_castling_rights += 1;
            if num_castling_rights > 4 {
                return err("Invalid FEN. Maximum of 4 castling rights can be specified.");
            }

            let c = if token.is_ascii_lowercase() {
                Color::BLACK
            } else {
                Color::WHITE
            };
            let rook = Piece::new(c, PieceType::ROOK);
            let king = Piece::new(c, PieceType::KING);
            let token = token.to_ascii_uppercase();
            let mut rsq = Square::NONE;
            let mut ksq = Square::NONE;

            if token == b'K' || token == b'Q' {
                // Look for a rook and then the king, scanning from the corner inwards.
                // Only the outermost rook counts. With castling rights the king is on
                // files B-G, so the last square needn't be checked.
                let dir: i8 = if token == b'K' { -1 } else { 1 };
                let mut sq = if token == b'K' {
                    Square::H1
                } else {
                    Square::A1
                }
                .relative(c);
                for _ in 0..7 {
                    let pc = self.piece_on(sq);
                    if pc == king {
                        ksq = sq;
                        break;
                    } else if pc == rook && rsq == Square::NONE {
                        rsq = sq;
                    }
                    sq = Square(sq.0.wrapping_add_signed(dir));
                }
            } else if (b'A'..=b'H').contains(&token) {
                let candidate = Square::new(File(token - b'A'), Rank::R1.relative(c));
                if self.piece_on(candidate) == rook {
                    rsq = candidate;
                }
                // With castling rights the king is on files B-G.
                for f in 1..7 {
                    let sq = Square::new(File(f), Rank::R1.relative(c));
                    if self.piece_on(sq) == king {
                        ksq = sq;
                    }
                }
            } else {
                return err(format!(
                    "Invalid FEN. Expected castling rights. Got: {}",
                    token as char
                ));
            }

            if ksq != Square::NONE && rsq != Square::NONE {
                self.set_castling_right(c, rsq);
            }
        }
        Ok(())
    }

    /// FEN field 4: en passant square, kept only if a legal en passant capture exists.
    fn parse_en_passant(&mut self, ss: &mut Cursor) -> Result<(), PositionSetError> {
        let col = ss.next().unwrap_or(b'-');
        if col == b'-' {
            return Ok(());
        }

        let stm = self.side_to_move;
        let Some(row) = ss.next() else {
            return err("Invalid FEN. Unexpected end of stream.");
        };
        let ep_row = if stm == Color::WHITE { b'6' } else { b'3' };
        if !((b'a'..=b'h').contains(&col) && row == ep_row) {
            return err("Invalid FEN. Invalid en-passant square.");
        }

        let ep = Square::new(File(col - b'a'), Rank(row - b'1'));
        let pawns = pawn_attacks(!stm, ep) & self.by_color_type(stm, PieceType::PAWN);
        let target = self.by_color_type(!stm, PieceType::PAWN) & (ep + (!stm).pawn_push());
        let occ = self.pieces() ^ target ^ ep;

        // Requires: a pawn of ours attacking the ep square, an enemy pawn in front of
        // it, and the ep square and the square behind it empty.
        let enpassant = pawns.any()
            && target.any()
            && (self.pieces() & (ep | (ep + stm.pawn_push()))).is_empty();

        // Some pawn must be able to capture without leaving its king in check.
        let ksq = self.king_square(stm);
        let legal_ep = pawns.into_iter().any(|p| {
            (self.attackers_to_occ(ksq, occ ^ p) & self.by_color(!stm) & !target).is_empty()
        });

        if enpassant && legal_ep {
            self.st.ep_square = ep;
        }
        Ok(())
    }

    /// FEN fields 5-6: halfmove clock and fullmove number. Missing fields default to 0.
    fn parse_move_counters(&mut self, ss: &mut Cursor) -> Result<(), PositionSetError> {
        let mut full_move = 0;
        if let Some(r) = ss.int() {
            self.st.rule50 = r.clamp(i32::MIN.into(), i32::MAX.into()) as i32;
            full_move = ss.int().unwrap_or(0);
        }

        // Values above 99 are allowed (ignoring the 50-move rule for TB purposes), but
        // capped since the counter scales evaluations during search.
        if !(0..=32767).contains(&self.st.rule50) {
            return err("Unsupported position. Rule50 counter out of range.");
        }
        if !(0..=100000).contains(&full_move) {
            return err("Unsupported position. Game ply out of range.");
        }

        // Fullmove numbers start at 1; also accept the common incorrect 0.
        let black = i32::from(self.side_to_move == Color::BLACK);
        self.game_ply = (2 * (full_move as i32 - 1)).max(0) + black;
        Ok(())
    }

    fn set_castling_right(&mut self, c: Color, rfrom: Square) {
        let kfrom = self.king_square(c);
        let side = if kfrom < rfrom {
            CastlingRights::KING_SIDE
        } else {
            CastlingRights::QUEEN_SIDE
        };
        let cr = side.for_color(c);

        self.st_mut().castling_rights |= cr;
        self.castling_rights_mask[kfrom.index()] |= cr;
        self.castling_rights_mask[rfrom.index()] |= cr;
        self.castling_rook_square[cr.index()] = rfrom;

        let king_side = !(cr & CastlingRights::KING_SIDE).is_empty();
        let kto = if king_side { Square::G1 } else { Square::C1 }.relative(c);
        let rto = if king_side { Square::F1 } else { Square::D1 }.relative(c);

        self.castling_path[cr.index()] =
            (between_bb(rfrom, rto) | between_bb(kfrom, kto)) & !(kfrom | rfrom);
    }

    /// Computes check-related info: pins for both kings, and the squares from which
    /// each piece type would give check to the side not to move.
    fn set_check_info(&mut self) {
        self.update_slider_blockers(Color::WHITE);
        self.update_slider_blockers(Color::BLACK);

        let them = !self.side_to_move;
        let ksq = self.king_square(them);
        let (bishop, rook) = bishop_rook_attacks(ksq, self.pieces());

        let st = self.st_mut();
        st.check_squares[PieceType::PAWN.index()] = pawn_attacks(them, ksq);
        st.check_squares[PieceType::KNIGHT.index()] = knight_attacks(ksq);
        st.check_squares[PieceType::BISHOP.index()] = bishop;
        st.check_squares[PieceType::ROOK.index()] = rook;
        st.check_squares[PieceType::QUEEN.index()] = bishop | rook;
        st.check_squares[PieceType::KING.index()] = Bitboard::EMPTY;
    }

    /// Computes the hash keys and other incrementally-updated data from scratch.
    /// Only used when setting up a position.
    fn set_state(&mut self) {
        let z = zobrist();
        let checkers = self.attackers_to(self.king_square(self.side_to_move))
            & self.by_color(!self.side_to_move);

        let mut key = 0;
        let mut pawn_key = z.no_pawns;
        let mut minor_piece_key = 0;
        let mut non_pawn_key = [0; Color::NB];
        let mut non_pawn_material = [VALUE_ZERO; Color::NB];

        for s in self.pieces() {
            let pc = self.piece_on(s);
            let k = psq(pc, s);
            key ^= k;

            if pc.type_of() == PieceType::PAWN {
                pawn_key ^= k;
            } else {
                non_pawn_key[pc.color().index()] ^= k;
                if pc.type_of() != PieceType::KING {
                    non_pawn_material[pc.color().index()] += PIECE_VALUE[pc.index()];
                    if pc.type_of() <= PieceType::BISHOP {
                        minor_piece_key ^= k;
                    }
                }
            }
        }

        let st = *self.st();
        if st.ep_square != Square::NONE {
            key ^= z.enpassant[st.ep_square.file().index()];
        }
        if self.side_to_move == Color::BLACK {
            key ^= z.side;
        }
        key ^= z.castling[st.castling_rights.index()];
        let material_key = self.compute_material_key();

        let st = self.st_mut();
        st.checkers = checkers;
        st.key = key;
        st.pawn_key = pawn_key;
        st.minor_piece_key = minor_piece_key;
        st.non_pawn_key = non_pawn_key;
        st.non_pawn_material = non_pawn_material;
        st.material_key = material_key;

        self.set_check_info();
    }

    fn compute_material_key(&self) -> Key {
        Self::material_key_of(&self.piece_count)
    }

    /// The material key of a position with these piece counts (indexed by `Piece`).
    /// The tablebases use it to find the table for a material combination.
    pub(crate) fn material_key_of(piece_count: &[i32; Piece::NB]) -> Key {
        let mut k = 0;
        for pc in PIECES {
            for cnt in 0..piece_count[pc.index()] as usize {
                k ^= zobrist().psq[pc.index()][8 + cnt];
            }
        }
        k
    }

    /// FEN of the position. Chess960 positions use Shredder-FEN castling (rook files).
    pub fn fen(&self) -> String {
        let mut s = String::new();

        for r in Rank::iter().rev() {
            let mut empty = 0;
            for f in File::iter() {
                let pc = self.piece_on(Square::new(f, r));
                if pc == Piece::NONE {
                    empty += 1;
                    continue;
                }
                if empty > 0 {
                    s.push((b'0' + empty) as char);
                    empty = 0;
                }
                s.push(PIECE_TO_CHAR[pc.index()] as char);
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if r != Rank::R1 {
                s.push('/');
            }
        }

        s += if self.side_to_move == Color::WHITE {
            " w "
        } else {
            " b "
        };

        let rights = [
            (CastlingRights::WHITE_OO, b'A', 'K'),
            (CastlingRights::WHITE_OOO, b'A', 'Q'),
            (CastlingRights::BLACK_OO, b'a', 'k'),
            (CastlingRights::BLACK_OOO, b'a', 'q'),
        ];
        for (cr, base, letter) in rights {
            if self.can_castle(cr) {
                s.push(if self.chess960 {
                    (base + self.castling_rook_square(cr).file().0) as char
                } else {
                    letter
                });
            }
        }
        if !self.can_castle(CastlingRights::ANY) {
            s.push('-');
        }

        let ep = self.ep_square();
        let ep = if ep == Square::NONE {
            "-".to_string()
        } else {
            notation::square(ep).to_string()
        };
        let full_move = 1 + (self.game_ply - i32::from(self.side_to_move == Color::BLACK)) / 2;
        s + &format!(" {ep} {} {full_move}", self.st().rule50)
    }

    // ---- state access -----------------------------------------------------

    #[inline(always)]
    pub fn st(&self) -> &StateInfo {
        &self.st
    }

    #[inline(always)]
    fn st_mut(&mut self) -> &mut StateInfo {
        &mut self.st
    }

    /// The state `n` plies back (0 = current).
    #[inline(always)]
    fn st_back(&self, n: usize) -> &StateInfo {
        if n == 0 {
            &self.st
        } else {
            &self.history[self.history.len() - n]
        }
    }

    // ---- board queries ----------------------------------------------------

    #[inline]
    pub fn side_to_move(&self) -> Color {
        self.side_to_move
    }

    #[inline]
    pub fn piece_on(&self, s: Square) -> Piece {
        self.board[sq_index(s)]
    }

    #[inline]
    pub fn board(&self) -> &[Piece; Square::NB] {
        &self.board
    }

    #[inline]
    pub fn empty(&self, s: Square) -> bool {
        self.piece_on(s) == Piece::NONE
    }

    #[inline]
    pub fn moved_piece(&self, m: Move) -> Piece {
        self.piece_on(m.from_sq())
    }

    /// All occupied squares.
    #[inline]
    pub fn pieces(&self) -> Bitboard {
        self.by_type[PieceType::ALL.index()]
    }

    #[inline]
    pub fn by_type(&self, pt: PieceType) -> Bitboard {
        self.by_type[pt.index()]
    }

    #[inline]
    pub fn by_types(&self, pt1: PieceType, pt2: PieceType) -> Bitboard {
        self.by_type[pt1.index()] | self.by_type[pt2.index()]
    }

    #[inline]
    pub fn by_color(&self, c: Color) -> Bitboard {
        self.by_color[c.index()]
    }

    #[inline]
    pub fn by_color_type(&self, c: Color, pt: PieceType) -> Bitboard {
        self.by_color(c) & self.by_type(pt)
    }

    #[inline]
    pub fn by_color_types(&self, c: Color, pt1: PieceType, pt2: PieceType) -> Bitboard {
        self.by_color(c) & self.by_types(pt1, pt2)
    }

    /// Number of pieces of type `pt` (or all pieces, for `PieceType::ALL`) of color `c`.
    #[inline]
    pub fn count(&self, c: Color, pt: PieceType) -> i32 {
        self.piece_count[Piece::new(c, pt).index()]
    }

    /// Number of pieces of type `pt` of both colors.
    #[inline]
    pub fn count_both(&self, pt: PieceType) -> i32 {
        self.count(Color::WHITE, pt) + self.count(Color::BLACK, pt)
    }

    /// Square of the single piece of type `pt` and color `c` (C++ `square<Pt>(c)`).
    #[inline]
    pub fn square(&self, c: Color, pt: PieceType) -> Square {
        debug_assert_eq!(self.count(c, pt), 1);
        self.by_color_type(c, pt).lsb()
    }

    #[inline]
    pub fn king_square(&self, c: Color) -> Square {
        self.square(c, PieceType::KING)
    }

    #[inline]
    pub fn ep_square(&self) -> Square {
        self.st().ep_square
    }

    // ---- castling ---------------------------------------------------------

    #[inline]
    pub fn can_castle(&self, cr: CastlingRights) -> bool {
        !(self.st().castling_rights & cr).is_empty()
    }

    #[inline]
    pub fn castling_impeded(&self, cr: CastlingRights) -> bool {
        debug_assert!(cr.0.is_power_of_two());
        (self.pieces() & self.castling_path[cr.index()]).any()
    }

    #[inline]
    pub fn castling_rook_square(&self, cr: CastlingRights) -> Square {
        debug_assert!(cr.0.is_power_of_two());
        self.castling_rook_square[cr.index()]
    }

    // ---- checks -----------------------------------------------------------

    #[inline]
    pub fn checkers(&self) -> Bitboard {
        self.st().checkers
    }

    /// Pieces (of either color) that block a slider attack on `c`'s king.
    #[inline]
    pub fn blockers_for_king(&self, c: Color) -> Bitboard {
        self.st().blockers_for_king[c.index()]
    }

    /// Sliders of color `c` pinning a piece to the enemy king.
    #[inline]
    pub fn pinners(&self, c: Color) -> Bitboard {
        self.st().pinners[c.index()]
    }

    /// Squares from which a piece of type `pt` would check the side not to move.
    #[inline]
    pub fn check_squares(&self, pt: PieceType) -> Bitboard {
        self.st().check_squares[pt.index()]
    }

    /// Recomputes `blockers_for_king[c]` and `pinners[!c]`.
    fn update_slider_blockers(&mut self, c: Color) {
        let ksq = self.king_square(c);

        // Snipers are enemy sliders that would attack the king if nothing were in between.
        let mut snipers = ((pseudo_attacks(PieceType::ROOK, ksq)
            & self.by_types(PieceType::QUEEN, PieceType::ROOK))
            | (pseudo_attacks(PieceType::BISHOP, ksq)
                & self.by_types(PieceType::QUEEN, PieceType::BISHOP)))
            & self.by_color(!c);
        let occupancy = self.pieces() ^ snipers;

        let mut blockers = Bitboard::EMPTY;
        let mut pinners = Bitboard::EMPTY;
        while snipers.any() {
            let sniper_sq = snipers.pop_lsb();
            let b = between_bb(ksq, sniper_sq) & occupancy;
            if b.any() && !b.more_than_one() {
                blockers |= b;
                if (b & self.by_color(c)).any() {
                    pinners |= sniper_sq;
                }
            }
        }

        let st = self.st_mut();
        st.blockers_for_king[c.index()] = blockers;
        st.pinners[(!c).index()] = pinners;
    }

    // ---- attacks ----------------------------------------------------------

    /// All pieces (of both colors) attacking `s`.
    #[inline]
    pub fn attackers_to(&self, s: Square) -> Bitboard {
        self.attackers_to_occ(s, self.pieces())
    }

    /// All pieces attacking `s`, with sliders blocked by `occupied`.
    pub fn attackers_to_occ(&self, s: Square, occupied: Bitboard) -> Bitboard {
        let (bishop, rook) = bishop_rook_attacks(s, occupied);
        (rook & self.by_types(PieceType::ROOK, PieceType::QUEEN))
            | (bishop & self.by_types(PieceType::BISHOP, PieceType::QUEEN))
            | (pawn_attacks(Color::BLACK, s) & self.by_color_type(Color::WHITE, PieceType::PAWN))
            | (pawn_attacks(Color::WHITE, s) & self.by_color_type(Color::BLACK, PieceType::PAWN))
            | (knight_attacks(s) & self.by_type(PieceType::KNIGHT))
            | (king_attacks(s) & self.by_type(PieceType::KING))
    }

    /// Whether any piece of color `c` attacks `s`, with sliders blocked by `occupied`.
    pub fn attackers_to_exist(&self, s: Square, occupied: Bitboard, c: Color) -> bool {
        (rook_attacks(s, occupied) & self.by_color_types(c, PieceType::ROOK, PieceType::QUEEN))
            .any()
            || (bishop_attacks(s, occupied)
                & self.by_color_types(c, PieceType::BISHOP, PieceType::QUEEN))
            .any()
            || (pawn_attacks(!c, s) & self.by_color_type(c, PieceType::PAWN)).any()
            || (knight_attacks(s) & self.by_color_type(c, PieceType::KNIGHT)).any()
            || (king_attacks(s) & self.by_color_type(c, PieceType::KING)).any()
    }

    /// Union of attacks by all pieces of type `pt` and color `c`.
    pub fn attacks_by(&self, c: Color, pt: PieceType) -> Bitboard {
        if pt == PieceType::PAWN {
            return self.by_color_type(c, PieceType::PAWN).pawn_attacks(c);
        }
        let mut threats = Bitboard::EMPTY;
        for s in self.by_color_type(c, pt) {
            threats |= attacks(pt, s, self.pieces());
        }
        threats
    }

    // ---- move properties --------------------------------------------------

    /// Whether a pseudo-legal move is legal.
    pub fn legal(&self, m: Move) -> bool {
        debug_assert!(m.is_ok());

        let us = self.side_to_move;
        let from = m.from_sq();
        let mut to = m.to_sq();

        debug_assert_eq!(self.moved_piece(m).color(), us);
        debug_assert_eq!(
            self.piece_on(self.king_square(us)),
            Piece::new(us, PieceType::KING)
        );

        // Castling generation doesn't check that the king's path is safe; do it now.
        if m.type_of() == MoveType::Castling {
            // The king's destination is the same as in standard chess, even in Chess960.
            to = if to > from { Square::G1 } else { Square::C1 }.relative(us);
            let step = if to > from {
                Direction::WEST
            } else {
                Direction::EAST
            };

            let mut s = to;
            while s != from {
                if self.attackers_to_exist(s, self.pieces(), !us) {
                    return false;
                }
                s += step;
            }

            // In Chess960 the castling rook may itself be blocking a check, e.g. an
            // enemy queen on a1 with the castling rook on b1.
            return !self.chess960 || !self.blockers_for_king(us).contains(m.to_sq());
        }

        // A king move is legal if the destination isn't attacked.
        if self.piece_on(from).type_of() == PieceType::KING {
            return !self.attackers_to_exist(to, self.pieces() ^ from, !us);
        }

        // Any other move is legal if the piece isn't pinned, or moves along the pin ray.
        !self.blockers_for_king(us).contains(from)
            || (line_bb(from, to) & self.by_color_type(us, PieceType::KING)).any()
    }

    /// Whether an arbitrary move (e.g. from a possibly corrupted TT entry) is pseudo-legal.
    pub fn pseudo_legal(&self, m: Move) -> bool {
        let us = self.side_to_move;
        let from = m.from_sq();
        let to = m.to_sq();
        let pc = self.moved_piece(m);

        // Slower but simpler path for uncommon move types.
        if m.type_of() != MoveType::Normal {
            let gen_type = if self.checkers().any() {
                GenType::Evasions
            } else {
                GenType::NonEvasions
            };
            return MoveList::new(self, gen_type).contains(m);
        }

        // A normal move must not encode a promotion piece.
        debug_assert_eq!(m.promotion_type(), PieceType::KNIGHT);

        if pc == Piece::NONE || pc.color() != us {
            return false;
        }

        if self.by_color(us).contains(to) {
            return false;
        }

        if pc.type_of() == PieceType::PAWN {
            // Promotions were handled above, so the destination can't be a back rank.
            if ((Bitboard::RANK_8 | Bitboard::RANK_1) & to).any() {
                return false;
            }

            let push = us.pawn_push();
            let is_capture = (pawn_attacks(us, from) & self.by_color(!us)).contains(to);
            let is_single_push = from + push == to && self.empty(to);
            let is_double_push = from + push + push == to
                && from.relative_rank(us) == Rank::R2
                && self.empty(to)
                && self.empty(to - push);

            if !(is_capture || is_single_push || is_double_push) {
                return false;
            }
        } else if !attacks(pc.type_of(), from, self.pieces()).contains(to) {
            return false;
        }

        if self.checkers().any() && pc.type_of() != PieceType::KING {
            // In double check only a king move can evade.
            if self.checkers().more_than_one() {
                return false;
            }
            // The move must block the check or capture the checker.
            if !between_bb(self.king_square(us), self.checkers().lsb()).contains(to) {
                return false;
            }
        }

        true
    }

    /// Whether a pseudo-legal move gives check.
    pub fn gives_check(&self, m: Move) -> bool {
        debug_assert!(m.is_ok());
        debug_assert_eq!(self.moved_piece(m).color(), self.side_to_move);

        let us = self.side_to_move;
        let from = m.from_sq();
        let to = m.to_sq();

        // Direct check?
        if self
            .check_squares(self.piece_on(from).type_of())
            .contains(to)
        {
            return true;
        }

        // Discovered check?
        if self.blockers_for_king(!us).contains(from) {
            return (line_bb(from, to) & self.by_color_type(!us, PieceType::KING)).is_empty()
                || m.type_of() == MoveType::Castling;
        }

        match m.type_of() {
            MoveType::Normal => false,
            MoveType::Promotion => (attacks(m.promotion_type(), to, self.pieces() ^ from)
                & self.by_color_type(!us, PieceType::KING))
            .any(),
            // Direct and ordinary discovered checks are handled above, leaving only a
            // discovered check through the captured pawn.
            MoveType::EnPassant => {
                let capsq = Square::new(to.file(), from.rank());
                let b = (self.pieces() ^ from ^ capsq) | to;
                let (bishop, rook) = bishop_rook_attacks(self.king_square(!us), b);
                (rook & self.by_color_types(us, PieceType::QUEEN, PieceType::ROOK)).any()
                    || (bishop & self.by_color_types(us, PieceType::QUEEN, PieceType::BISHOP)).any()
            }
            MoveType::Castling => {
                // Castling is encoded as "king captures rook".
                let rto = if to > from { Square::F1 } else { Square::D1 }.relative(us);
                self.check_squares(PieceType::ROOK).contains(rto)
            }
        }
    }

    #[inline]
    pub fn capture(&self, m: Move) -> bool {
        debug_assert!(m.is_ok());
        match m.type_of() {
            MoveType::Normal | MoveType::Promotion => !self.empty(m.to_sq()),
            MoveType::EnPassant => true,
            MoveType::Castling => false,
        }
    }

    /// Whether the move is generated in the capture stage (captures plus queen
    /// promotions), consistent with `GenType::Captures` to avoid duplicates.
    #[inline]
    pub fn capture_stage(&self, m: Move) -> bool {
        debug_assert!(m.is_ok());
        match m.type_of() {
            MoveType::Normal => !self.empty(m.to_sq()),
            MoveType::Promotion => !self.empty(m.to_sq()) || m.promotion_type() == PieceType::QUEEN,
            MoveType::EnPassant => true,
            MoveType::Castling => false,
        }
    }

    #[inline]
    pub fn captured_piece(&self) -> Piece {
        self.st().captured_piece
    }

    // ---- piece placement --------------------------------------------------

    #[inline]
    pub(crate) fn put_piece(&mut self, pc: Piece, s: Square) {
        self.board[sq_index(s)] = pc;
        self.by_type[PieceType::ALL.index()] |= s;
        self.by_type[pc.type_of().index()] |= s;
        self.by_color[pc.color().index()] |= s;
        self.piece_count[pc.index() & 15] += 1;
        self.piece_count[Piece::new(pc.color(), PieceType::ALL).index()] += 1;
    }

    #[inline]
    pub(crate) fn remove_piece(&mut self, s: Square) {
        let pc = self.board[sq_index(s)];
        self.by_type[PieceType::ALL.index()] ^= s;
        self.by_type[pc.type_of().index()] ^= s;
        self.by_color[pc.color().index()] ^= s;
        self.board[sq_index(s)] = Piece::NONE;
        self.piece_count[pc.index() & 15] -= 1;
        self.piece_count[Piece::new(pc.color(), PieceType::ALL).index()] -= 1;
    }

    #[inline]
    fn move_piece(&mut self, from: Square, to: Square) {
        let pc = self.board[sq_index(from)];
        let from_to = from | to;
        self.by_type[PieceType::ALL.index()] ^= from_to;
        self.by_type[pc.type_of().index()] ^= from_to;
        self.by_color[pc.color().index()] ^= from_to;
        self.board[sq_index(from)] = Piece::NONE;
        self.board[sq_index(to)] = pc;
    }

    #[inline]
    pub(crate) fn swap_piece(&mut self, s: Square, pc: Piece) {
        self.remove_piece(s);
        self.put_piece(pc, s);
    }

    // Placement variants that also record changed threats for NNUE. Order matters
    // and follows the C++: threats are computed with the piece on the board when it is
    // put, and before it is lifted when it is removed.

    #[inline]
    fn put_piece_dts(&mut self, pc: Piece, s: Square, dts: Option<&mut DirtyThreatList>) {
        self.put_piece(pc, s);
        if let Some(dts) = dts {
            self.update_piece_threats::<true>(pc, true, s, dts, Bitboard::ALL);
        }
    }

    #[inline]
    fn remove_piece_dts(&mut self, s: Square, dts: Option<&mut DirtyThreatList>) {
        if let Some(dts) = dts {
            let pc = self.piece_on(s);
            self.update_piece_threats::<true>(pc, false, s, dts, Bitboard::ALL);
        }
        self.remove_piece(s);
    }

    #[inline]
    fn move_piece_dts(&mut self, from: Square, to: Square, mut dts: Option<&mut DirtyThreatList>) {
        let pc = self.piece_on(from);
        let from_to = from | to;
        if let Some(dts) = dts.as_deref_mut() {
            self.update_piece_threats::<true>(pc, false, from, dts, from_to);
        }
        self.move_piece(from, to);
        if let Some(dts) = dts {
            self.update_piece_threats::<true>(pc, true, to, dts, from_to);
        }
    }

    #[inline]
    fn swap_piece_dts(&mut self, s: Square, pc: Piece, mut dts: Option<&mut DirtyThreatList>) {
        let old = self.piece_on(s);
        self.remove_piece(s);
        if let Some(dts) = dts.as_deref_mut() {
            self.update_piece_threats::<false>(old, false, s, dts, Bitboard::ALL);
        }
        self.put_piece(pc, s);
        if let Some(dts) = dts {
            self.update_piece_threats::<false>(pc, true, s, dts, Bitboard::ALL);
        }
    }

    /// Records the threat features that change when `pc` is put on (`put_piece`) or
    /// removed from `s`: threats `pc` makes, threats against `pc`, and (with
    /// `COMPUTE_RAY`) slider threats discovered or blocked along rays through `s`.
    /// Rays containing all of `no_rays_containing` are skipped, which avoids double
    /// counting when a piece moves along a ray it also leaves.
    fn update_piece_threats<const COMPUTE_RAY: bool>(
        &self,
        pc: Piece,
        put_piece: bool,
        s: Square,
        dts: &mut DirtyThreatList,
        no_rays_containing: Bitboard,
    ) {
        let occupied = self.pieces();
        let (b_attacks, r_attacks) = bishop_rook_attacks(s, occupied);
        let slider_attacks = b_attacks | r_attacks;
        let occupied_no_k = occupied ^ self.by_type(PieceType::KING);
        let pt = pc.type_of();
        let sliders = (self.by_types(PieceType::BISHOP, PieceType::QUEEN) & b_attacks)
            | (self.by_types(PieceType::ROOK, PieceType::QUEEN) & r_attacks);

        // Queens can only be threatened by queens among sliders.
        let can_slider_threat = |target: Piece, slider: Piece| {
            target.type_of() != PieceType::QUEEN || slider.type_of() == PieceType::QUEEN
        };

        let process_sliders = |dts: &mut DirtyThreatList, add_direct_attacks: bool| {
            for slider_sq in sliders {
                let slider = self.piece_on(slider_sq);
                let ray = ray_pass_bb(slider_sq, s);
                let discovered = ray & slider_attacks & occupied_no_k;

                debug_assert!(!discovered.more_than_one());
                if discovered.any() && (ray & no_rays_containing) != no_rays_containing {
                    let threatened_sq = discovered.lsb();
                    let threatened_pc = self.piece_on(threatened_sq);
                    if can_slider_threat(threatened_pc, slider) {
                        dts.push(DirtyThreat::new(
                            slider,
                            threatened_pc,
                            slider_sq,
                            threatened_sq,
                            !put_piece,
                        ));
                    }
                }

                if add_direct_attacks && can_slider_threat(pc, slider) {
                    dts.push(DirtyThreat::new(slider, pc, slider_sq, s, put_piece));
                }
            }
        };

        // Kings make no threats.
        if pt == PieceType::KING {
            if COMPUTE_RAY {
                process_sliders(dts, false);
            }
            return;
        }

        let threat_targets = if pt == PieceType::PAWN {
            self.by_types(PieceType::KNIGHT, PieceType::ROOK)
        } else if pt == PieceType::BISHOP || pt == PieceType::ROOK {
            self.by_types(PieceType::PAWN, PieceType::KNIGHT)
                | self.by_types(PieceType::BISHOP, PieceType::ROOK)
        } else {
            occupied_no_k
        };
        let threatened = threat_targets
            & match pt {
                PieceType::BISHOP => b_attacks,
                PieceType::ROOK => r_attacks,
                PieceType::QUEEN => slider_attacks,
                PieceType::PAWN => pawn_attacks(pc.color(), s),
                _ => pseudo_attacks(pt, s),
            };
        let mut incoming_threats = knight_attacks(s) & self.by_type(PieceType::KNIGHT);
        if pt == PieceType::KNIGHT || pt == PieceType::ROOK {
            incoming_threats |= (pawn_attacks(Color::WHITE, s)
                & self.by_color_type(Color::BLACK, PieceType::PAWN))
                | (pawn_attacks(Color::BLACK, s)
                    & self.by_color_type(Color::WHITE, PieceType::PAWN));
        }

        for threatened_sq in threatened {
            let threatened_pc = self.piece_on(threatened_sq);
            debug_assert!(threatened_sq != s && threatened_pc != Piece::NONE);
            dts.push(DirtyThreat::new(
                pc,
                threatened_pc,
                s,
                threatened_sq,
                put_piece,
            ));
        }

        if COMPUTE_RAY {
            process_sliders(dts, true);
        } else {
            incoming_threats |= if pt == PieceType::QUEEN {
                sliders & self.by_type(PieceType::QUEEN)
            } else {
                sliders
            };
        }

        for src_sq in incoming_threats {
            let src_pc = self.piece_on(src_sq);
            debug_assert!(src_sq != s && src_pc != Piece::NONE);
            dts.push(DirtyThreat::new(src_pc, pc, src_sq, s, put_piece));
        }
    }

    // ---- making moves -----------------------------------------------------

    /// Makes a legal move.
    pub fn do_move(&mut self, m: Move) {
        let gives_check = self.gives_check(m);
        self.do_move_with_check(m, gives_check);
    }

    /// Makes a legal move whose `gives_check` result is already known.
    pub fn do_move_with_check(&mut self, m: Move, gives_check: bool) {
        self.do_move_impl(m, gives_check, None);
    }

    /// Makes a legal move and records what it changed for NNUE incremental updates.
    /// `dirties` is overwritten.
    pub fn do_move_dirty(&mut self, m: Move, gives_check: bool, dirties: &mut Dirties) {
        dirties.dirty_threats.clear();
        self.do_move_impl(m, gives_check, Some(dirties));
    }

    fn do_move_impl(&mut self, m: Move, gives_check: bool, dirties: Option<&mut Dirties>) {
        debug_assert!(m.is_ok());
        let z = zobrist();

        // Split into disjoint borrows; all `None` when not tracking.
        let (mut dp, mut dts, mut dpps) = match dirties {
            Some(d) => (
                Some(&mut d.dirty_piece),
                Some(&mut d.dirty_threats),
                Some(&mut d.dirty_pawn_pairs),
            ),
            None => (None, None, None),
        };
        if let Some(dpps) = dpps.as_deref_mut() {
            dpps.before = [
                self.by_color_type(Color::WHITE, PieceType::PAWN),
                self.by_color_type(Color::BLACK, PieceType::PAWN),
            ];
        }

        // Save the current state; it is then updated in place into the new one.
        self.history.push(self.st);
        let prev_ep_square = self.st.ep_square;
        let prev_blockers = self.st.blockers_for_king;
        let mut k = self.st.key ^ z.side;

        // Rule 50 is reset below for captures and pawn moves.
        self.game_ply += 1;
        self.st.rule50 += 1;
        self.st.plies_from_null += 1;

        let us = self.side_to_move;
        let them = !us;
        let from = m.from_sq();
        let mut to = m.to_sq();
        let pc = self.piece_on(from);
        let mut captured = if m.type_of() == MoveType::EnPassant {
            Piece::new(them, PieceType::PAWN)
        } else {
            self.piece_on(to)
        };

        if let Some(dp) = dp.as_deref_mut() {
            *dp = DirtyPiece {
                pc,
                from,
                to,
                ..DirtyPiece::default()
            };
        }

        debug_assert_eq!(pc.color(), us);
        debug_assert!(
            captured == Piece::NONE
                || captured.color()
                    == if m.type_of() != MoveType::Castling {
                        them
                    } else {
                        us
                    }
        );
        debug_assert!(captured.type_of() != PieceType::KING);

        if m.type_of() == MoveType::Castling {
            debug_assert_eq!(pc, Piece::new(us, PieceType::KING));
            debug_assert_eq!(captured, Piece::new(us, PieceType::ROOK));

            let (kto, rfrom, rto) =
                self.do_castling(true, us, from, to, dts.as_deref_mut(), dp.as_deref_mut());
            to = kto;

            let rook_keys = psq(captured, rfrom) ^ psq(captured, rto);
            k ^= rook_keys;
            self.st.non_pawn_key[us.index()] ^= rook_keys;
            captured = Piece::NONE;
        } else if captured != Piece::NONE {
            let mut capsq = to;

            if captured.type_of() == PieceType::PAWN {
                if m.type_of() == MoveType::EnPassant {
                    capsq -= us.pawn_push();

                    debug_assert_eq!(pc, Piece::new(us, PieceType::PAWN));
                    debug_assert_eq!(to, prev_ep_square);
                    debug_assert_eq!(to.relative_rank(us), Rank::R6);
                    debug_assert_eq!(self.piece_on(to), Piece::NONE);
                    debug_assert_eq!(self.piece_on(capsq), Piece::new(them, PieceType::PAWN));

                    // Normal captures update the board further down.
                    self.remove_piece_dts(capsq, dts.as_deref_mut());
                }
                self.st.pawn_key ^= psq(captured, capsq);
            } else {
                self.st.non_pawn_material[them.index()] -= PIECE_VALUE[captured.index()];
                self.st.non_pawn_key[them.index()] ^= psq(captured, capsq);
                if captured.type_of() <= PieceType::BISHOP {
                    self.st.minor_piece_key ^= psq(captured, capsq);
                }
            }

            if let Some(dp) = dp.as_deref_mut() {
                dp.remove_pc = captured;
                dp.remove_sq = capsq;
            }

            k ^= psq(captured, capsq);
            // For en passant the pawn was already removed from the piece count.
            let not_ep = usize::from(m.type_of() != MoveType::EnPassant);
            self.st.material_key ^=
                z.psq[captured.index()][8 + self.piece_count[captured.index()] as usize - not_ep];

            self.st.rule50 = 0;
        }

        k ^= psq(pc, from) ^ psq(pc, to);

        if self.st.ep_square != Square::NONE {
            k ^= z.enpassant[self.st.ep_square.file().index()];
            self.st.ep_square = Square::NONE;
        }

        k ^= z.castling[self.st.castling_rights.index()];
        self.st.castling_rights &=
            !(self.castling_rights_mask[sq_index(from)] | self.castling_rights_mask[sq_index(to)]);
        k ^= z.castling[self.st.castling_rights.index()];

        if pc.type_of() == PieceType::PAWN {
            // Set the en passant square only if a legal en passant capture exists:
            // accurate e.p. info is needed for hash keys and repetition detection.
            if (to.0 ^ from.0) == 16 {
                let ep = to - us.pawn_push();
                let pawns = pawn_attacks(us, ep) & self.by_color_type(them, PieceType::PAWN);

                if pawns.any() {
                    let ksq = self.king_square(them);
                    let not_blockers = !prev_blockers[them.index()];
                    let no_discovery = not_blockers.contains(from) || from.file() == ksq.file();

                    // A discovered check makes e.p. illegal. Otherwise a legal capture
                    // exists if some capturing pawn isn't pinned, or is pinned along the
                    // line through the e.p. square and the king.
                    if no_discovery && (pawns & (not_blockers | line_bb(ep, ksq))).any() {
                        self.st.ep_square = ep;
                        k ^= z.enpassant[ep.file().index()];
                    }
                }
            } else if m.type_of() == MoveType::Promotion {
                let pt = m.promotion_type();
                let promotion = Piece::new(us, pt);

                debug_assert_eq!(to.relative_rank(us), Rank::R8);
                debug_assert!(pt >= PieceType::KNIGHT && pt <= PieceType::QUEEN);

                if let Some(dp) = dp {
                    dp.add_pc = promotion;
                    dp.add_sq = to;
                    dp.to = Square::NONE;
                }

                // psq(pc, to) is zero for a pawn on the last rank, so needn't be cleared.
                k ^= psq(promotion, to);
                self.st.material_key ^= z.psq[promotion.index()]
                    [8 + self.piece_count[promotion.index()] as usize]
                    ^ z.psq[pc.index()][8 + self.piece_count[pc.index()] as usize - 1];
                self.st.non_pawn_key[us.index()] ^= psq(promotion, to);
                if pt <= PieceType::BISHOP {
                    self.st.minor_piece_key ^= psq(promotion, to);
                }
                self.st.non_pawn_material[us.index()] += PIECE_VALUE[promotion.index()];
            }

            self.st.pawn_key ^= psq(pc, from) ^ psq(pc, to);
            self.st.rule50 = 0;
        } else {
            self.st.non_pawn_key[us.index()] ^= psq(pc, from) ^ psq(pc, to);
            if pc.type_of() <= PieceType::BISHOP {
                self.st.minor_piece_key ^= psq(pc, from) ^ psq(pc, to);
            }
        }

        self.st.key = k;

        // Move the piece. Castling was handled above.
        if m.type_of() != MoveType::Castling {
            let to_pc = if m.type_of() == MoveType::Promotion {
                Piece::new(us, m.promotion_type())
            } else {
                pc
            };

            if captured != Piece::NONE && m.type_of() != MoveType::EnPassant {
                self.remove_piece_dts(from, dts.as_deref_mut());
                self.swap_piece_dts(to, to_pc, dts.as_deref_mut());
            } else if pc == to_pc {
                self.move_piece_dts(from, to, dts.as_deref_mut());
            } else {
                self.remove_piece_dts(from, dts.as_deref_mut());
                self.put_piece_dts(to_pc, to, dts);
            }
        }

        if let Some(dpps) = dpps {
            dpps.after = [
                self.by_color_type(Color::WHITE, PieceType::PAWN),
                self.by_color_type(Color::BLACK, PieceType::PAWN),
            ];
        }

        self.st.captured_piece = captured;
        self.st.checkers = if gives_check {
            self.attackers_to(self.king_square(them)) & self.by_color(us)
        } else {
            Bitboard::EMPTY
        };

        self.side_to_move = them;
        self.set_check_info();

        // Repetition: ply distance to the previous occurrence of this position,
        // negative if that was already a repetition (3-fold), else 0.
        let end = self.st.rule50.min(self.st.plies_from_null);
        let mut repetition = 0;
        let mut i = 4;
        while i <= end {
            let stp = self.st_back(i as usize);
            if stp.key == self.st.key {
                repetition = if stp.repetition != 0 { -i } else { i };
                break;
            }
            i += 2;
        }
        self.st_mut().repetition = repetition;

        debug_assert_eq!(self.pos_is_ok(), Ok(()));
    }

    /// Unmakes a move, restoring the position exactly as it was before `do_move(m)`.
    pub fn undo_move(&mut self, m: Move) {
        debug_assert!(m.is_ok());

        self.side_to_move = !self.side_to_move;

        let us = self.side_to_move;
        let from = m.from_sq();
        let to = m.to_sq();
        let captured = self.st().captured_piece;

        debug_assert!(self.empty(from) || m.type_of() == MoveType::Castling);
        debug_assert!(captured.type_of() != PieceType::KING);

        if m.type_of() == MoveType::Promotion {
            debug_assert_eq!(to.relative_rank(us), Rank::R8);
            debug_assert_eq!(self.piece_on(to).type_of(), m.promotion_type());
            self.swap_piece(to, Piece::new(us, PieceType::PAWN));
        }

        if m.type_of() == MoveType::Castling {
            self.do_castling(false, us, from, to, None, None);
        } else {
            self.move_piece(to, from);

            if captured != Piece::NONE {
                let mut capsq = to;
                if m.type_of() == MoveType::EnPassant {
                    capsq -= us.pawn_push();

                    debug_assert_eq!(self.piece_on(from).type_of(), PieceType::PAWN);
                    debug_assert_eq!(to, self.st_back(1).ep_square);
                    debug_assert_eq!(to.relative_rank(us), Rank::R6);
                    debug_assert_eq!(self.piece_on(capsq), Piece::NONE);
                    debug_assert_eq!(captured, Piece::new(!us, PieceType::PAWN));
                }
                self.put_piece(captured, capsq);
            }
        }

        self.st = self
            .history
            .pop()
            .expect("undo_move without a matching do_move");
        self.game_ply -= 1;

        debug_assert_eq!(self.pos_is_ok(), Ok(()));
    }

    /// Moves king and rook for castling (`do_ = true`) or back (`do_ = false`).
    /// `to` is the encoded destination, i.e. the rook's square. Returns
    /// `(king destination, rook origin, rook destination)`.
    fn do_castling(
        &mut self,
        do_: bool,
        us: Color,
        from: Square,
        to: Square,
        mut dts: Option<&mut DirtyThreatList>,
        dp: Option<&mut DirtyPiece>,
    ) -> (Square, Square, Square) {
        let king_side = to > from;
        let rfrom = to;
        let rto = if king_side { Square::F1 } else { Square::D1 }.relative(us);
        let kto = if king_side { Square::G1 } else { Square::C1 }.relative(us);
        let rook = Piece::new(us, PieceType::ROOK);

        if let Some(dp) = dp {
            debug_assert!(do_);
            dp.to = kto;
            dp.remove_pc = rook;
            dp.add_pc = rook;
            dp.remove_sq = rfrom;
            dp.add_sq = rto;
        }

        // Remove both pieces first: in Chess960 the squares can overlap.
        self.remove_piece_dts(if do_ { from } else { kto }, dts.as_deref_mut());
        self.remove_piece_dts(if do_ { rfrom } else { rto }, dts.as_deref_mut());
        self.put_piece_dts(
            Piece::new(us, PieceType::KING),
            if do_ { kto } else { from },
            dts.as_deref_mut(),
        );
        self.put_piece_dts(rook, if do_ { rto } else { rfrom }, dts);

        (kto, rfrom, rto)
    }

    /// Passes the turn without moving (for null-move pruning). Not allowed in check.
    pub fn do_null_move(&mut self) {
        debug_assert!(self.checkers().is_empty());
        let z = zobrist();

        self.history.push(self.st);
        let st = &mut self.st;
        if st.ep_square != Square::NONE {
            st.key ^= z.enpassant[st.ep_square.file().index()];
            st.ep_square = Square::NONE;
        }
        st.key ^= z.side;
        st.plies_from_null = 0;
        st.captured_piece = Piece::NONE;
        st.repetition = 0;

        self.side_to_move = !self.side_to_move;
        self.set_check_info();

        debug_assert_eq!(self.pos_is_ok(), Ok(()));
    }

    pub fn undo_null_move(&mut self) {
        debug_assert!(self.checkers().is_empty());
        self.st = self
            .history
            .pop()
            .expect("undo_null_move without a matching do_null_move");
        self.side_to_move = !self.side_to_move;
    }

    // ---- static exchange evaluation ---------------------------------------

    /// Whether the Static Exchange Evaluation of `m` is at least `threshold`, using an
    /// alpha-beta-like null-window search over the capture sequence on the target square.
    pub fn see_ge(&self, m: Move, threshold: Value) -> bool {
        debug_assert!(m.is_ok());

        // Only normal moves are evaluated; others are assumed to pass a simple SEE.
        if m.type_of() != MoveType::Normal {
            return VALUE_ZERO >= threshold;
        }

        let from = m.from_sq();
        let to = m.to_sq();
        debug_assert!(self.piece_on(from) != Piece::NONE);

        let mut swap = PIECE_VALUE[self.piece_on(to).index()] - threshold;
        if swap < 0 {
            return false;
        }

        swap = PIECE_VALUE[self.piece_on(from).index()] - swap;
        if swap <= 0 {
            return true;
        }

        debug_assert_eq!(self.piece_on(from).color(), self.side_to_move);
        // Removing `to` too matters for the pinned-piece logic.
        let mut occupied = self.pieces() ^ from ^ to;
        let mut stm = self.side_to_move;
        let mut attackers = self.attackers_to_occ(to, occupied);
        let mut res = 1;

        let bq = self.by_types(PieceType::BISHOP, PieceType::QUEEN);
        let rq = self.by_types(PieceType::ROOK, PieceType::QUEEN);

        loop {
            stm = !stm;
            attackers &= occupied;

            // If stm has no more attackers, stm loses.
            let mut stm_attackers = attackers & self.by_color(stm);
            if stm_attackers.is_empty() {
                break;
            }

            // Pinned pieces can't attack while their pinners are still on the board.
            if (self.pinners(!stm) & occupied).any() {
                stm_attackers &= !self.blockers_for_king(stm);
                if stm_attackers.is_empty() {
                    break;
                }
            }

            res ^= 1;

            // Remove the least valuable attacker and add any X-ray attackers behind it.
            let lva = |pt| stm_attackers & self.by_type(pt);
            let (bb, value) = if let bb @ Bitboard(1..) = lva(PieceType::PAWN) {
                (bb, PAWN_VALUE)
            } else if let bb @ Bitboard(1..) = lva(PieceType::KNIGHT) {
                (bb, KNIGHT_VALUE)
            } else if let bb @ Bitboard(1..) = lva(PieceType::BISHOP) {
                (bb, BISHOP_VALUE)
            } else if let bb @ Bitboard(1..) = lva(PieceType::ROOK) {
                (bb, ROOK_VALUE)
            } else if let bb @ Bitboard(1..) = lva(PieceType::QUEEN) {
                (bb, QUEEN_VALUE)
            } else {
                // King: "capturing" with the king fails if the opponent still has attackers.
                let opponent_attacks = (attackers & !self.by_color(stm)).any();
                return (res ^ i32::from(opponent_attacks)) != 0;
            };

            swap = value - swap;
            if value == QUEEN_VALUE {
                // The previous recapture was by a piece worth more than a queen (not the king).
                debug_assert!(swap >= res);
            } else if swap < res {
                break;
            }
            occupied ^= bb.least_significant_square_bb();

            // X-rays: pawns and bishops reveal diagonal attackers, rooks orthogonal ones,
            // queens both. Knights reveal nothing.
            if value == PAWN_VALUE || value == BISHOP_VALUE {
                attackers |= bishop_attacks(to, occupied) & bq;
            } else if value == ROOK_VALUE {
                attackers |= rook_attacks(to, occupied) & rq;
            } else if value == QUEEN_VALUE {
                let (bishop, rook) = bishop_rook_attacks(to, occupied);
                attackers |= (bishop & bq) | (rook & rq);
            }
        }

        res != 0
    }

    // ---- keys and draws ---------------------------------------------------

    /// Position hash key, perturbed once the 50-move counter gets high so that TT
    /// entries from different rule-50 phases don't mix.
    #[inline]
    pub fn key(&self) -> Key {
        self.adjust_key50(self.st().key)
    }

    #[inline]
    fn adjust_key50(&self, k: Key) -> Key {
        let rule50 = self.st().rule50;
        if rule50 < 14 {
            k
        } else {
            k ^ make_key(((rule50 - 14) / 8) as u64)
        }
    }

    #[inline]
    pub fn material_key(&self) -> Key {
        self.st().material_key
    }

    #[inline]
    pub fn pawn_key(&self) -> Key {
        self.st().pawn_key
    }

    #[inline]
    pub fn minor_piece_key(&self) -> Key {
        self.st().minor_piece_key
    }

    #[inline]
    pub fn non_pawn_key(&self, c: Color) -> Key {
        self.st().non_pawn_key[c.index()]
    }

    #[inline]
    pub fn game_ply(&self) -> i32 {
        self.game_ply
    }

    #[inline]
    pub fn is_chess960(&self) -> bool {
        self.chess960
    }

    #[inline]
    pub fn rule50_count(&self) -> i32 {
        self.st().rule50
    }

    #[inline]
    pub fn non_pawn_material(&self, c: Color) -> Value {
        self.st().non_pawn_material[c.index()]
    }

    #[inline]
    pub fn non_pawn_material_both(&self) -> Value {
        self.non_pawn_material(Color::WHITE) + self.non_pawn_material(Color::BLACK)
    }

    /// Pawnless with 3 pieces, or 4 pieces none of which is a queen or rook.
    pub fn dtz_is_dtm(&self) -> bool {
        let total = self.count_both(PieceType::ALL);
        self.count_both(PieceType::PAWN) == 0
            && (total == 3
                || (total == 4 && self.by_types(PieceType::QUEEN, PieceType::ROOK).is_empty()))
    }

    /// Draw by the 50-move rule or by repetition. Stalemate is not detected.
    pub fn is_draw(&self, ply: i32) -> bool {
        if self.st().rule50 > 99
            && (self.checkers().is_empty() || !MoveList::new(self, GenType::Legal).is_empty())
        {
            return true;
        }
        self.is_repetition(ply)
    }

    /// The position repeats once strictly after the root (`ply` plies from the search
    /// root), or twice before or at the root.
    #[inline]
    pub fn is_repetition(&self, ply: i32) -> bool {
        let r = self.st().repetition;
        r != 0 && r < ply
    }

    /// Whether any position has repeated since the last capture or pawn move.
    pub fn has_repeated(&self) -> bool {
        let mut end = self.st().rule50.min(self.st().plies_from_null);
        let mut back = 0;
        while end >= 4 {
            if self.st_back(back).repetition != 0 {
                return true;
            }
            end -= 1;
            back += 1;
        }
        false
    }

    /// Whether the side to move has a move that draws by repetition. Matches the
    /// outcome of `is_draw()` over all legal moves.
    pub fn upcoming_repetition(&self, ply: i32) -> bool {
        let end = self.st().rule50.min(self.st().plies_from_null);
        if end < 3 {
            return false;
        }

        let z = zobrist();
        let cuckoo = &*CUCKOO;
        let original_key = self.st().key;
        let mut back = 1;
        let mut other = original_key ^ self.st_back(back).key ^ z.side;

        for i in (3..=end).step_by(2) {
            back += 1;
            other ^= self.st_back(back).key ^ self.st_back(back + 1).key ^ z.side;
            back += 1;

            if other != 0 {
                continue;
            }

            let move_key = original_key ^ self.st_back(back).key;
            let slot = [h1(move_key), h2(move_key)]
                .into_iter()
                .find(|&j| cuckoo.keys[j] == move_key);

            if let Some(j) = slot {
                let mv = cuckoo.moves[j];
                let (s1, s2) = (mv.from_sq(), mv.to_sq());

                if ((between_bb(s1, s2) ^ s2) & self.pieces()).is_empty() {
                    if ply > i {
                        return true;
                    }
                    // Before or at the root, check that the move is a repetition
                    // rather than a move to the current position.
                    if self.st_back(back).repetition != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    // ---- debugging --------------------------------------------------------

    /// The position with colors swapped and the board mirrored. Useful for finding
    /// evaluation symmetry bugs. Move history is not kept.
    pub fn flip(&self) -> Result<Position, PositionSetError> {
        let fen = self.fen();
        let fields: Vec<&str> = fen.split(' ').collect();

        let mut ranks: Vec<&str> = fields[0].split('/').collect();
        ranks.reverse();
        let swap_case = |s: &str| -> String {
            s.chars()
                .map(|c| {
                    if c.is_ascii_lowercase() {
                        c.to_ascii_uppercase()
                    } else {
                        c.to_ascii_lowercase()
                    }
                })
                .collect()
        };

        let placement = swap_case(&ranks.join("/"));
        let stm = if fields[1] == "w" { "b" } else { "w" };
        let castling = swap_case(fields[2]);
        let ep = match fields[3] {
            "-" => "-".to_string(),
            sq => {
                let (f, r) = sq.split_at(1);
                format!("{f}{}", if r == "3" { "6" } else { "3" })
            }
        };

        let flipped = format!(
            "{placement} {stm} {castling} {ep} {}",
            fields[4..].join(" ")
        );
        Position::from_fen(&flipped, self.chess960)
    }

    /// Consistency checks, for debugging. Returns which check failed.
    pub fn pos_is_ok(&self) -> Result<(), &'static str> {
        let stm = self.side_to_move;

        if self.count(Color::WHITE, PieceType::KING) != 1
            || self.count(Color::BLACK, PieceType::KING) != 1
            || self.attackers_to_exist(self.king_square(!stm), self.pieces(), stm)
        {
            return Err("Kings");
        }

        if self.piece_on(self.king_square(Color::WHITE)) != Piece::W_KING
            || self.piece_on(self.king_square(Color::BLACK)) != Piece::B_KING
            || (self.ep_square() != Square::NONE && self.ep_square().relative_rank(stm) != Rank::R6)
        {
            return Err("Default");
        }

        if (self.by_type(PieceType::PAWN) & (Bitboard::RANK_1 | Bitboard::RANK_8)).any()
            || self.count(Color::WHITE, PieceType::PAWN) > 8
            || self.count(Color::BLACK, PieceType::PAWN) > 8
        {
            return Err("Pawns");
        }

        let ep = self.ep_square();
        if ep != Square::NONE {
            let ksq = self.king_square(stm);
            let captured =
                (ep + (!stm).pawn_push()).bb() & self.by_color_type(!stm, PieceType::PAWN);
            let pawns = pawn_attacks(!stm, ep) & self.by_color_type(stm, PieceType::PAWN);
            let potential_checkers = self.by_color(!stm) ^ captured;

            let checked_after = |p: Square| {
                (self.attackers_to_occ(ksq, self.pieces() ^ captured ^ ep ^ p) & potential_checkers)
                    .any()
            };
            if captured.is_empty()
                || pawns.is_empty()
                || (checked_after(pawns.lsb()) && checked_after(pawns.msb()))
            {
                return Err("En passant square");
            }
        }

        let (w, b) = (self.by_color(Color::WHITE), self.by_color(Color::BLACK));
        if (w & b).any() || (w | b) != self.pieces() || w.count() > 16 || b.count() > 16 {
            return Err("Bitboards");
        }

        for p1 in PieceType::PAWN.0..=PieceType::KING.0 {
            for p2 in PieceType::PAWN.0..=PieceType::KING.0 {
                if p1 != p2 && (self.by_type(PieceType(p1)) & self.by_type(PieceType(p2))).any() {
                    return Err("Bitboards");
                }
            }
        }

        for pc in PIECES {
            let n = self.piece_count[pc.index()];
            if n != self.by_color_type(pc.color(), pc.type_of()).count() as i32
                || n != self.board.iter().filter(|&&p| p == pc).count() as i32
            {
                return Err("Pieces");
            }
        }

        for c in [Color::WHITE, Color::BLACK] {
            for side in [CastlingRights::KING_SIDE, CastlingRights::QUEEN_SIDE] {
                let cr = side.for_color(c);
                if !self.can_castle(cr) {
                    continue;
                }
                let rsq = self.castling_rook_square(cr);
                if self.piece_on(rsq) != Piece::new(c, PieceType::ROOK)
                    || self.castling_rights_mask[rsq.index()] != cr
                    || (self.castling_rights_mask[self.king_square(c).index()] & cr) != cr
                {
                    return Err("Castling");
                }
            }
        }

        if self.compute_material_key() != self.st().material_key {
            return Err("materialKey");
        }

        Ok(())
    }
}

impl fmt::Display for Position {
    /// ASCII board, FEN, hash key and checkers (C++ `operator<<`, minus tablebase info).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const SEP: &str = " +---+---+---+---+---+---+---+---+";
        writeln!(f, "\n{SEP}")?;
        for r in Rank::iter().rev() {
            for file in File::iter() {
                let pc = self.piece_on(Square::new(file, r));
                write!(f, " | {}", PIECE_TO_CHAR[pc.index()] as char)?;
            }
            writeln!(f, " | {}\n{SEP}", r.0 + 1)?;
        }
        writeln!(f, "   a   b   c   d   e   f   g   h")?;
        write!(
            f,
            "\nFen: {}\nKey: {:016X}\nCheckers: ",
            self.fen(),
            self.key()
        )?;
        for s in self.checkers() {
            write!(f, "{} ", notation::square(s))?;
        }
        Ok(())
    }
}

impl fmt::Debug for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Position({})", self.fen())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{GenType, MoveList};

    const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

    fn find_move(pos: &Position, uci_move: &str) -> Move {
        MoveList::new(pos, GenType::Legal)
            .iter()
            .copied()
            .find(|&m| notation::uci_move(m, pos.is_chess960()).to_string() == uci_move)
            .unwrap_or_else(|| panic!("{uci_move} is not legal in {}", pos.fen()))
    }

    fn play(pos: &mut Position, moves: &str) {
        for mv in moves.split_whitespace() {
            let m = find_move(pos, mv);
            pos.do_move(m);
        }
    }

    #[test]
    fn const_zobrist_matches_runtime_prng() {
        // Same generation as C++ Position::init, done with the runtime PRNG.
        let mut rng = crate::misc::Prng::new(1070372);
        for pc in PIECES {
            for s in Square::iter() {
                let mut expected = rng.rand();
                let promotes = (pc == Piece::W_PAWN && s.rank() == Rank::R8)
                    || (pc == Piece::B_PAWN && s.rank() == Rank::R1);
                if promotes {
                    expected = 0;
                }
                assert_eq!(psq(pc, s), expected, "{pc:?} {s:?}");
            }
        }
        for &key in ZOBRIST.enpassant.iter().chain(&ZOBRIST.castling) {
            assert_eq!(key, rng.rand());
        }
        assert_eq!(ZOBRIST.side, rng.rand());
        assert_eq!(ZOBRIST.no_pawns, rng.rand());
    }

    #[test]
    fn fen_whitespace_matches_c_isspace() {
        // C isspace includes vertical tab; Rust's is_ascii_whitespace doesn't.
        let pos = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w\x0B- -\x0B3\t7", false).unwrap();
        assert_eq!(pos.fen(), "4k3/8/8/8/8/8/8/4K3 w - - 3 7");
    }

    #[test]
    fn cuckoo_table_matches_cpp() {
        // C++ asserts 3668 reversible moves; each occupies one slot.
        assert_eq!(CUCKOO.keys.iter().filter(|&&k| k != 0).count(), 3668);
        assert_eq!(
            CUCKOO.moves.iter().filter(|&&m| m != Move::NONE).count(),
            3668
        );
    }

    #[test]
    fn fen_round_trips() {
        for fen in [
            START_FEN,
            KIWIPETE,
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ] {
            assert_eq!(Position::from_fen(fen, false).unwrap().fen(), fen);
        }
        // Chess960 uses Shredder-FEN castling.
        let fen960 = "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9";
        assert_eq!(Position::from_fen(fen960, true).unwrap().fen(), fen960);
        // Standard castling letters are normalised to rook files in Chess960 output.
        let pos = Position::from_fen(START_FEN, true).unwrap();
        assert_eq!(pos.fen(), START_FEN.replace("KQkq", "HAha"));
    }

    #[test]
    fn invalid_fens_are_rejected() {
        let cases = [
            ("", "Invalid FEN. Unexpected end of stream."),
            (
                "rnbqkbnr/pppppppp/9/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
                "Invalid number of squares",
            ),
            (
                "rnbqkbnr/pppppppp/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
                "cursor not at end",
            ),
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNX w - - 0 1",
                "Invalid piece: X",
            ),
            (
                "4k3/8/8/8/8/8/8/4K2K w - - 0 1",
                "Incorrect number of kings",
            ),
            (
                "P3k3/8/8/8/8/8/8/4K3 w - - 0 1",
                "Pawns on the first or eighth rank",
            ),
            ("4k3/8/8/8/8/8/8/4K3 x - - 0 1", "Invalid side to move: x"),
            (
                "4k3/8/8/8/8/8/8/4K3 w",
                "Expected whitespace after side to move",
            ),
            (
                "4k3/8/8/8/8/8/8/4K3 w Z - 0 1",
                "Expected castling rights. Got: Z",
            ),
            (
                "4k3/8/8/8/8/8/8/4K3 w - e4 0 1",
                "Invalid en-passant square",
            ),
            (
                "4k3/8/8/8/8/8/8/4K3 w - - 40000 1",
                "Rule50 counter out of range",
            ),
            (
                "4k3/8/8/8/8/8/8/4R1K1 w - - 0 1",
                "Unsupported position. King can be captured.",
            ),
        ];
        for (fen, msg) in cases {
            let e = Position::from_fen(fen, false).expect_err(fen);
            assert!(e.0.contains(msg), "{fen}: got {e:?}, expected {msg:?}");
        }
    }

    #[test]
    fn fen_sanitizes_castling_and_en_passant() {
        // Castling rights without the rook/king in place are dropped.
        let pos = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1", false).unwrap();
        assert_eq!(pos.fen(), "4k3/8/8/8/8/8/8/4K3 w - - 0 1");
        // An en passant square with no capturing pawn is dropped.
        let pos = Position::from_fen(
            "rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 2",
            false,
        )
        .unwrap();
        assert_eq!(pos.ep_square(), Square::NONE);
        // ...and one where the only capture would expose the king.
        let pos = Position::from_fen("8/8/8/KPp4r/8/8/8/7k w - c6 0 2", false).unwrap();
        assert_eq!(pos.ep_square(), Square::NONE);
        // Missing move counters default to 0.
        let pos = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - -", false).unwrap();
        assert_eq!(pos.rule50_count(), 0);
    }

    #[test]
    fn do_undo_restores_everything_and_keys_match_scratch() {
        fn walk(pos: &mut Position, depth: i32) {
            if depth == 0 {
                return;
            }
            for &m in &MoveList::new(pos, GenType::Legal) {
                let before_fen = pos.fen();
                let before_st = *pos.st();

                pos.do_move(m);

                // Incrementally updated state must equal a from-scratch setup.
                let scratch = Position::from_fen(&pos.fen(), pos.is_chess960()).unwrap();
                let (a, b) = (pos.st(), scratch.st());
                assert_eq!(a.key, b.key, "key after {m:?} in {before_fen}");
                assert_eq!(a.pawn_key, b.pawn_key);
                assert_eq!(a.material_key, b.material_key);
                assert_eq!(a.minor_piece_key, b.minor_piece_key);
                assert_eq!(a.non_pawn_key, b.non_pawn_key);
                assert_eq!(a.non_pawn_material, b.non_pawn_material);
                assert_eq!(a.checkers, b.checkers);
                assert_eq!(a.ep_square, b.ep_square);
                assert_eq!(a.blockers_for_king, b.blockers_for_king);
                assert_eq!(a.pinners, b.pinners);

                walk(pos, depth - 1);
                pos.undo_move(m);

                assert_eq!(pos.fen(), before_fen);
                assert_eq!(pos.st().key, before_st.key);
            }
        }

        for (fen, chess960) in [
            (KIWIPETE, false),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", false),
            (
                "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                false,
            ),
            (
                "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
                true,
            ),
        ] {
            let mut pos = Position::from_fen(fen, chess960).unwrap();
            walk(&mut pos, 2);
        }
    }

    #[test]
    fn gives_check_matches_resulting_checkers() {
        for fen in [
            KIWIPETE,
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ] {
            let mut pos = Position::from_fen(fen, false).unwrap();
            for &m in &MoveList::new(&pos, GenType::Legal) {
                let predicted = pos.gives_check(m);
                pos.do_move_with_check(m, false);
                let actual = (pos.attackers_to(pos.king_square(pos.side_to_move()))
                    & pos.by_color(!pos.side_to_move()))
                .any();
                pos.undo_move(m);
                assert_eq!(predicted, actual, "{m:?} in {fen}");
            }
        }
    }

    #[test]
    fn pseudo_legal_accepts_generated_and_rejects_others() {
        let pos = Position::from_fen(KIWIPETE, false).unwrap();
        let legal = MoveList::new(&pos, GenType::Legal);
        for &m in &legal {
            assert!(pos.pseudo_legal(m), "{m:?}");
        }
        assert!(!pos.pseudo_legal(Move::new(Square::A1, Square::A8))); // blocked
        assert!(!pos.pseudo_legal(Move::new(Square::A7, Square::A6))); // not our piece
        assert!(!pos.pseudo_legal(Move::new(Square::A2, Square::A5))); // bad pawn move
    }

    #[test]
    fn static_exchange() {
        // Pawn takes an undefended knight: clearly winning.
        let pos = Position::from_fen("4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1", false).unwrap();
        let exd5 = find_move(&pos, "e4d5");
        assert!(pos.see_ge(exd5, KNIGHT_VALUE));
        assert!(!pos.see_ge(exd5, KNIGHT_VALUE + 1));

        // Queen takes a pawn defended by a pawn: loses the queen for a pawn.
        let pos = Position::from_fen("4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1", false).unwrap();
        let qxd5 = find_move(&pos, "d2d5");
        assert!(pos.see_ge(qxd5, PAWN_VALUE - QUEEN_VALUE));
        assert!(!pos.see_ge(qxd5, 0));

        // Rook takes a rook-defended rook, backed by a second rook (x-ray): wins a rook.
        let pos = Position::from_fen("3rk3/3r4/8/8/8/8/3R4/3RK3 w - - 0 1", false).unwrap();
        let rxd7 = find_move(&pos, "d2d7");
        assert!(pos.see_ge(rxd7, 0));
        assert!(!pos.see_ge(rxd7, ROOK_VALUE + 1));

        // Quiet move to an attacked square loses the piece.
        let pos = Position::from_fen("4k3/8/8/2p5/8/3N4/8/4K3 w - - 0 1", false).unwrap();
        let nb4 = find_move(&pos, "d3b4");
        assert!(!pos.see_ge(nb4, 0));
        assert!(pos.see_ge(nb4, -KNIGHT_VALUE));
    }

    #[test]
    fn repetition_detection() {
        let mut pos = Position::startpos();
        play(&mut pos, "g1f3 g8f6 f3g1");
        assert!(!pos.has_repeated());
        // Black can repeat with f6g8.
        assert!(pos.upcoming_repetition(10));
        play(&mut pos, "f6g8");
        assert_eq!(pos.st().repetition, 4);
        assert!(pos.is_repetition(5));
        assert!(!pos.is_repetition(4));
        assert!(pos.has_repeated());
        assert!(pos.is_draw(5));

        play(&mut pos, "g1f3 g8f6 f3g1 f6g8");
        assert_eq!(pos.st().repetition, -4, "third occurrence");

        // An irreversible move clears the history.
        play(&mut pos, "e2e4");
        assert!(!pos.has_repeated());
        assert!(!pos.upcoming_repetition(10));
    }

    #[test]
    fn null_move_round_trip() {
        let mut pos = Position::from_fen(
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            false,
        )
        .unwrap();
        let (fen, key) = (pos.fen(), pos.key());
        pos.do_null_move();
        assert_eq!(pos.side_to_move(), Color::BLACK);
        assert_eq!(pos.ep_square(), Square::NONE);
        assert_ne!(pos.key(), key);
        pos.undo_null_move();
        assert_eq!((pos.fen(), pos.key()), (fen, key));
    }

    #[test]
    fn flip_twice_is_identity() {
        for fen in [
            KIWIPETE,
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ] {
            let pos = Position::from_fen(fen, false).unwrap();
            let flipped = pos.flip().unwrap();
            assert_ne!(flipped.fen(), fen);
            assert_eq!(flipped.flip().unwrap().fen(), fen);
        }
    }

    #[test]
    fn display_and_key50() {
        let pos = Position::startpos();
        let text = pos.to_string();
        assert!(text.contains(&format!("Fen: {START_FEN}")));
        assert!(text.contains(" | r | n | b | q | k | b | n | r | 8"));

        let a = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 13 1", false).unwrap();
        let b = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 14 1", false).unwrap();
        let c = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 21 1", false).unwrap();
        assert_eq!(a.st().key, b.st().key);
        assert_ne!(a.key(), b.key(), "key changes once rule50 reaches 14");
        assert_eq!(b.key(), c.key(), "and then only every 8 plies");
    }
}
