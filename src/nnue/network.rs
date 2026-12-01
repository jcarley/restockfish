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

use super::accumulator::{AccumulatorCaches, AccumulatorStack};
use super::architecture::{FC_0_OUTPUTS, FC_1_OUTPUTS, LAYER_STACKS, NetworkArchitecture};
use super::common::{OUTPUT_SCALE, Reader, VERSION, Writer};
use super::feature_transformer::{
    Accumulator, FeatureTransformer, HALF_DIMENSIONS, INPUT_DIMENSIONS,
};
use super::layers::NonZeroChunks;
use crate::position::Position;
use crate::types::{Color, PieceType, Value};

/// A network loaded from a file, with the description from its header.
pub struct LoadedNetwork {
    pub network: Network,
    pub description: Vec<u8>,
}

/// Loads and parses a network file, sharing the result process-wide: a file that is
/// unchanged on disk (same path, size and modification time) is parsed only once.
/// Returns `None` if the file can't be read or isn't a valid network.
pub fn load_file(path: &std::path::Path) -> Option<std::sync::Arc<LoadedNetwork>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    type Key = (std::path::PathBuf, u64, Option<std::time::SystemTime>);
    static CACHE: OnceLock<Mutex<HashMap<Key, Arc<LoadedNetwork>>>> = OnceLock::new();

    let meta = std::fs::metadata(path).ok()?;
    let key = (path.canonicalize().ok()?, meta.len(), meta.modified().ok());
    let cache = CACHE.get_or_init(Default::default);
    if let Some(net) = cache.lock().unwrap().get(&key) {
        return Some(Arc::clone(net));
    }

    let bytes = std::fs::read(path).ok()?;
    let (network, description) = Network::from_bytes(&bytes)?;
    let loaded = Arc::new(LoadedNetwork {
        network,
        description,
    });
    cache.lock().unwrap().insert(key, Arc::clone(&loaded));
    Some(loaded)
}

/// The default network embedded in the binary (C++ `gEmbeddedNNUEData`), set by
/// [`register_embedded`].
static EMBEDDED_BYTES: std::sync::OnceLock<&'static [u8]> = std::sync::OnceLock::new();

/// Registers the bytes of the default network embedded in the executable. The
/// `restockfish` binary calls this at startup when built with the `embedded-net`
/// feature; the library itself embeds nothing, so tests stay small. Only the first
/// call has an effect.
pub fn register_embedded(bytes: &'static [u8]) {
    let _ = EMBEDDED_BYTES.set(bytes);
}

/// The embedded default network, parsed once (C++ `Network::load_internal`).
/// `None` if no network was embedded or it isn't valid.
pub fn embedded() -> Option<std::sync::Arc<LoadedNetwork>> {
    use std::sync::{Arc, OnceLock};
    static PARSED: OnceLock<Option<Arc<LoadedNetwork>>> = OnceLock::new();

    let bytes = *EMBEDDED_BYTES.get()?;
    PARSED
        .get_or_init(|| {
            let (network, description) = Network::from_bytes(bytes)?;
            Some(Arc::new(LoadedNetwork {
                network,
                description,
            }))
        })
        .clone()
}

/// Default network file name: `nn-` + the first 12 hex digits of its SHA-256.
pub const EVAL_FILE_DEFAULT_NAME: &str = "nn-1a298aa575a0.nnue";

/// Per-bucket network outputs, for the `eval` trace.
pub struct NnueEvalTrace {
    pub psqt: [Value; LAYER_STACKS],
    pub positional: [Value; LAYER_STACKS],
    pub correct_bucket: usize,
}

/// Layer stack / PSQT bucket for a position: by total piece count.
pub fn bucket(pos: &Position) -> usize {
    ((pos.count_both(PieceType::ALL) - 1) / 4) as usize
}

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

    /// Size in MiB as reported by C++ `verify` (sum of the parameter arrays).
    pub fn size_mib(&self) -> usize {
        let ft = &self.feature_transformer;
        let ft_bytes = ft.biases.len() * 2
            + ft.weights.len() * 2
            + ft.psqt_weights.len() * 4
            + ft.threat_and_pp_weights.len()
            + ft.threat_and_pp_psqt_weights.len() * 4;
        let stack_bytes: usize = self
            .stacks
            .iter()
            .map(|s| {
                (s.fc_0.biases.len() + s.fc_1.biases.len() + s.fc_2.biases.len()) * 4
                    + s.fc_0.weights.len()
                    + s.fc_1.weights.len()
                    + s.fc_2.weights.len()
            })
            .sum();
        (ft_bytes + stack_bytes) / (1024 * 1024)
    }

    /// The architecture string from C++ `verify`, e.g. `(86896, 1024, 32, 32, 1)`.
    pub fn architecture_string() -> String {
        format!("({INPUT_DIMENSIONS}, {HALF_DIMENSIONS}, {FC_0_OUTPUTS}, {FC_1_OUTPUTS}, 1)")
    }

    /// Both perspectives' accumulators computed from scratch (the reference for the
    /// incremental paths).
    pub fn refreshed_accumulator(&self, pos: &Position) -> Box<Accumulator> {
        let mut acc = Accumulator::new_boxed();
        for c in [Color::WHITE, Color::BLACK] {
            self.feature_transformer.refresh(pos, c, &mut acc);
        }
        acc
    }

    /// `(psqt, positional)` for one bucket, given an up-to-date accumulator.
    pub fn evaluate_bucket(
        &self,
        pos: &Position,
        acc: &Accumulator,
        bucket: usize,
    ) -> (Value, Value) {
        let mut transformed = [0u8; HALF_DIMENSIONS];
        let mut nnz = NonZeroChunks::new();
        let psqt = self.feature_transformer.transform(
            acc,
            pos.side_to_move(),
            &mut transformed,
            bucket,
            &mut nnz,
        );
        let positional = self.stacks[bucket].propagate(&transformed, &nnz);
        (psqt / OUTPUT_SCALE, positional / OUTPUT_SCALE)
    }

    /// `(psqt, positional)` network outputs for the side to move. `stack`'s latest
    /// state must correspond to `pos`; it is brought up to date lazily.
    pub fn evaluate(
        &self,
        pos: &Position,
        stack: &mut AccumulatorStack,
        caches: &mut AccumulatorCaches,
    ) -> (Value, Value) {
        stack.evaluate(pos, &self.feature_transformer, caches);
        self.evaluate_bucket(pos, &stack.latest().acc, bucket(pos))
    }

    /// Outputs of every bucket's layer stack, for the trace.
    pub fn trace_evaluate(
        &self,
        pos: &Position,
        stack: &mut AccumulatorStack,
        caches: &mut AccumulatorCaches,
    ) -> NnueEvalTrace {
        stack.evaluate(pos, &self.feature_transformer, caches);
        let acc = &stack.latest().acc;
        let mut t = NnueEvalTrace {
            psqt: [0; LAYER_STACKS],
            positional: [0; LAYER_STACKS],
            correct_bucket: bucket(pos),
        };
        for b in 0..LAYER_STACKS {
            (t.psqt[b], t.positional[b]) = self.evaluate_bucket(pos, acc, b);
        }
        t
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

    #[test]
    fn build_script_embeds_the_default_network() {
        // build.rs can't import the constant, so it repeats the name.
        let build = include_str!("../../build.rs");
        assert!(build.contains(&format!(
            "const EVAL_FILE_DEFAULT_NAME: &str = \"{EVAL_FILE_DEFAULT_NAME}\";"
        )));
    }

    #[test]
    fn registered_embedded_network_is_parsed_once() {
        let Some(bytes) = default_net_bytes() else {
            return;
        };
        // The same network the engine would load from disk, so registering it here
        // doesn't change other tests in this process.
        register_embedded(Box::leak(bytes.into_boxed_slice()));
        let a = embedded().expect("valid network");
        let b = embedded().unwrap();
        assert!(std::sync::Arc::ptr_eq(&a, &b));
        let from_disk = load_file(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(EVAL_FILE_DEFAULT_NAME),
        )
        .unwrap();
        assert_eq!(a.description, from_disk.description);
        assert_eq!(
            a.network.to_bytes(&a.description),
            from_disk.network.to_bytes(&from_disk.description)
        );
    }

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
