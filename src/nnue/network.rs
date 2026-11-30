// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! The complete NNUE network and its file format. Port of Stockfish
//! `nnue/network.h/.cpp` (loading and saving; evaluation comes later).
//!
//! File layout (little-endian): `VERSION`, network hash, description length and
//! bytes; then the feature transformer (its hash, then parameters); then each of the
//! 8 layer stacks (architecture hash, then parameters). The file must end exactly
//! after the last stack.

use super::architecture::{LAYER_STACKS, NetworkArchitecture};
use super::common::{Reader, VERSION, Writer};
use super::feature_transformer::FeatureTransformer;

/// Default network file name: `nn-` + the first 12 hex digits of its SHA-256.
pub const EVAL_FILE_DEFAULT_NAME: &str = "nn-1a298aa575a0.nnue";

pub struct Network {
    pub feature_transformer: FeatureTransformer,
    pub stacks: Vec<NetworkArchitecture>,
}

impl Network {
    /// Hash of the whole network structure, stored in the file header.
    pub const HASH: u32 = FeatureTransformer::hash_value() ^ NetworkArchitecture::hash_value();

    pub fn zeroed() -> Network {
        Network {
            feature_transformer: FeatureTransformer::zeroed(),
            stacks: (0..LAYER_STACKS)
                .map(|_| NetworkArchitecture::zeroed())
                .collect(),
        }
    }

    /// Parses a network file. Returns the network and its description, or `None` if
    /// the data is truncated, has the wrong version or hashes, or has trailing bytes.
    pub fn from_bytes(data: &[u8]) -> Option<(Network, Vec<u8>)> {
        let mut r = Reader::new(data);

        if r.u32()? != VERSION {
            return None;
        }
        let hash = r.u32()?;
        let description_len = r.u32()? as usize;
        let description = r.bytes(description_len)?.to_vec();
        if hash != Self::HASH {
            return None;
        }

        let mut net = Network::zeroed();
        if r.u32()? != FeatureTransformer::hash_value() {
            return None;
        }
        net.feature_transformer.read_parameters(&mut r)?;
        for stack in &mut net.stacks {
            if r.u32()? != NetworkArchitecture::hash_value() {
                return None;
            }
            stack.read_parameters(&mut r)?;
        }
        r.at_end().then_some((net, description))
    }

    /// Serializes the network in Stockfish's file format.
    pub fn to_bytes(&self, description: &[u8]) -> Vec<u8> {
        let mut w = Writer::default();
        w.u32(VERSION);
        w.u32(Self::HASH);
        w.u32(description.len() as u32);
        w.bytes(description);

        w.u32(FeatureTransformer::hash_value());
        self.feature_transformer.write_parameters(&mut w);
        for stack in &self.stacks {
            w.u32(NetworkArchitecture::hash_value());
            stack.write_parameters(&mut w);
        }
        w.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The real network, if it's present in the repo root (it's gitignored).
    fn default_net_bytes() -> Option<Vec<u8>> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(EVAL_FILE_DEFAULT_NAME);
        match std::fs::read(&path) {
            Ok(bytes) => Some(bytes),
            Err(_) => {
                eprintln!(
                    "skipping: {} not found (see CLAUDE.md to download it)",
                    path.display()
                );
                None
            }
        }
    }

    #[test]
    fn hashes_match_cpp_constants() {
        // From the C++ definitions; see the explorer notes in CLAUDE.md.
        assert_eq!(FeatureTransformer::hash_value(), {
            let mut h = 0u32;
            for x in [0x2e6b_9d04u32, 0x86f2_b1dd, 0x7f23_4cb8] {
                h = h.rotate_left(1) ^ x;
            }
            h ^ 2048
        });
        assert_eq!(
            Network::HASH,
            FeatureTransformer::hash_value() ^ NetworkArchitecture::hash_value()
        );
    }

    #[test]
    fn synthetic_round_trip_and_rejections() {
        let mut net = Network::zeroed();
        net.feature_transformer.biases[3] = -300;
        net.feature_transformer.weights[12345] = i16::MIN;
        net.feature_transformer.threat_and_pp_weights[7] = -128;
        net.stacks[5].fc_1.biases[2] = 1 << 20;
        net.stacks[7].fc_2.weights[100] = 127;

        let bytes = net.to_bytes(b"test net");
        let (back, desc) = Network::from_bytes(&bytes).expect("round trip");
        assert_eq!(desc, b"test net");
        assert_eq!(back.to_bytes(b"test net"), bytes);

        // Trailing garbage, truncation and a corrupted hash are all rejected.
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(Network::from_bytes(&longer).is_none());
        assert!(Network::from_bytes(&bytes[..bytes.len() - 1]).is_none());
        let mut bad_hash = bytes.clone();
        bad_hash[4] ^= 1;
        assert!(Network::from_bytes(&bad_hash).is_none());
    }

    #[test]
    fn real_network_loads_and_round_trips_byte_identically() {
        let Some(bytes) = default_net_bytes() else {
            return;
        };
        let (net, description) = Network::from_bytes(&bytes).expect("default network parses");
        assert!(!description.is_empty());
        assert_eq!(
            net.to_bytes(&description),
            bytes,
            "export must be byte-identical"
        );
    }
}
