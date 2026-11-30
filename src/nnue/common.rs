// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! Constants and little-endian / LEB128 serialization shared by the NNUE network.
//! Port of Stockfish `nnue/nnue_common.h`.
//!
//! Reading works on an in-memory byte slice rather than a stream; every read returns
//! `None` on truncated or malformed input (the C++ sets the stream's failbit).

/// Version of the evaluation file.
pub const VERSION: u32 = 0x6A44_8AFA;

/// Constants used in the evaluation value calculation.
pub const OUTPUT_SCALE: i32 = 16;
pub const WEIGHT_SCALE_BITS: u32 = 6;
pub const FT_MAX_VAL: i32 = 255;
pub const HIDDEN_ONE_VAL: i32 = 128;

/// Layer inputs are padded to a multiple of the widest SIMD register (32 bytes).
pub const MAX_SIMD_WIDTH: usize = 32;

const LEB128_MAGIC: &[u8] = b"COMPRESSED_LEB128";

/// Rounds `n` up to a multiple of `base`.
pub const fn ceil_to_multiple(n: usize, base: usize) -> usize {
    n.div_ceil(base) * base
}

/// A signed integer type that can be stored LEB128-compressed.
pub trait LebInt: Copy + Default {
    /// Truncating conversion from the decoder's 32-bit accumulator (C++ `IntType(u32)`).
    fn from_u32_bits(v: u32) -> Self;
    fn to_i64(self) -> i64;
}

impl LebInt for i16 {
    fn from_u32_bits(v: u32) -> Self {
        v as i16
    }
    fn to_i64(self) -> i64 {
        self.into()
    }
}

impl LebInt for i32 {
    fn from_u32_bits(v: u32) -> Self {
        v as i32
    }
    fn to_i64(self) -> i64 {
        self.into()
    }
}

/// Little-endian reader over a byte slice.
pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Reader<'a> {
        Reader { data, pos: 0 }
    }

    pub fn at_end(&self) -> bool {
        self.pos == self.data.len()
    }

    pub fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    pub fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.bytes(4)?.try_into().ok()?))
    }

    pub fn i8_slice(&mut self, out: &mut [i8]) -> Option<()> {
        let src = self.bytes(out.len())?;
        for (o, &b) in out.iter_mut().zip(src) {
            *o = b as i8;
        }
        Some(())
    }

    pub fn i32_slice(&mut self, out: &mut [i32]) -> Option<()> {
        let src = self.bytes(out.len() * 4)?;
        let (chunks, _) = src.as_chunks::<4>();
        for (o, c) in out.iter_mut().zip(chunks) {
            *o = i32::from_le_bytes(*c);
        }
        Some(())
    }

    /// Reads one LEB128 block (magic string, byte count, values) into `out`. The block
    /// must decode exactly `out.len()` values using exactly its declared byte count.
    pub fn leb128<T: LebInt>(&mut self, out: &mut [T]) -> Option<()> {
        if self.bytes(LEB128_MAGIC.len())? != LEB128_MAGIC {
            return None;
        }
        let byte_count = self.u32()? as usize;
        let block = self.bytes(byte_count)?;
        let mut bytes = block.iter();

        for o in out.iter_mut() {
            let mut result: u32 = 0;
            let mut shift: u32 = 0;
            loop {
                let byte = *bytes.next()?;
                result |= u32::from(byte & 0x7f) << (shift % 32);
                shift += 7;
                if byte & 0x80 == 0 {
                    let value = if shift >= 32 || byte & 0x40 == 0 {
                        result
                    } else {
                        result | !((1u32 << shift) - 1)
                    };
                    *o = T::from_u32_bits(value);
                    break;
                }
            }
        }
        // Every declared byte must have been consumed.
        bytes.next().is_none().then_some(())
    }
}

/// Little-endian writer into a byte buffer.
#[derive(Default)]
pub struct Writer {
    pub data: Vec<u8>,
}

impl Writer {
    pub fn u32(&mut self, v: u32) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    pub fn bytes(&mut self, b: &[u8]) {
        self.data.extend_from_slice(b);
    }

    pub fn i8_slice(&mut self, values: &[i8]) {
        self.data.extend(values.iter().map(|&v| v as u8));
    }

    pub fn i32_slice(&mut self, values: &[i32]) {
        for v in values {
            self.data.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// Writes one LEB128 block in exactly the C++ encoding.
    pub fn leb128<T: LebInt>(&mut self, values: &[T]) {
        fn encode(mut value: i64, mut emit: impl FnMut(u8)) {
            loop {
                let byte = (value & 0x7f) as u8;
                value >>= 7;
                let done = if byte & 0x40 == 0 {
                    value == 0
                } else {
                    value == -1
                };
                if done {
                    emit(byte);
                    break;
                }
                emit(byte | 0x80);
            }
        }

        let mut byte_count: u32 = 0;
        for v in values {
            encode(v.to_i64(), |_| byte_count += 1);
        }
        self.bytes(LEB128_MAGIC);
        self.u32(byte_count);
        for v in values {
            encode(v.to_i64(), |b| self.data.push(b));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128_round_trip_edge_values() {
        let v16: Vec<i16> = vec![0, 1, -1, 63, 64, -64, -65, 8191, -8192, i16::MAX, i16::MIN];
        let v32: Vec<i32> = vec![0, -1, 1 << 20, -(1 << 20), i32::MAX, i32::MIN, 123_456_789];
        let mut w = Writer::default();
        w.leb128(&v16);
        w.leb128(&v32);

        let mut r = Reader::new(&w.data);
        let (mut o16, mut o32) = (vec![0i16; v16.len()], vec![0i32; v32.len()]);
        r.leb128(&mut o16).unwrap();
        r.leb128(&mut o32).unwrap();
        assert_eq!((o16, o32), (v16, v32));
        assert!(r.at_end());
    }

    #[test]
    fn leb128_known_encodings() {
        let mut w = Writer::default();
        w.leb128(&[0i16, -1, 64, -129]);
        let payload = &w.data[LEB128_MAGIC.len() + 4..];
        assert_eq!(payload, [0x00, 0x7f, 0xc0, 0x00, 0xff, 0x7e]);
        assert_eq!(
            &w.data[LEB128_MAGIC.len()..LEB128_MAGIC.len() + 4],
            &6u32.to_le_bytes()
        );
    }

    #[test]
    fn leb128_rejects_malformed_blocks() {
        let mut w = Writer::default();
        w.leb128(&[5i16, 6, 7]);

        // Fewer values requested than encoded: leftover bytes.
        assert!(Reader::new(&w.data).leb128(&mut [0i16; 2]).is_none());
        // More values requested than encoded: runs out of bytes.
        assert!(Reader::new(&w.data).leb128(&mut [0i16; 4]).is_none());
        // Bad magic.
        let mut bad = w.data.clone();
        bad[0] = b'X';
        assert!(Reader::new(&bad).leb128(&mut [0i16; 3]).is_none());
        // Truncated.
        assert!(
            Reader::new(&w.data[..w.data.len() - 1])
                .leb128(&mut [0i16; 3])
                .is_none()
        );
    }
}
