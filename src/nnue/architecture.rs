// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! One layer stack: 1024 transformed features -> 32 -> 32 -> 1, with squared and plain
//! clipped ReLUs concatenated between layers. Port of Stockfish
//! `nnue/nnue_architecture.h`.

use super::common::{Reader, Writer};
use super::feature_transformer::HALF_DIMENSIONS;
use super::layers::{AffineTransform, ClippedRelu};

/// Hidden layer sizes (C++ `L2`, `L3`).
pub const FC_0_OUTPUTS: usize = 32;
pub const FC_1_OUTPUTS: usize = 32;

/// Number of layer stacks (and PSQT buckets), selected by piece count.
pub const LAYER_STACKS: usize = 8;

pub type Fc0 = AffineTransform<HALF_DIMENSIONS, FC_0_OUTPUTS>;
pub type Fc1 = AffineTransform<{ FC_0_OUTPUTS * 2 }, FC_1_OUTPUTS>;
pub type Fc2 = AffineTransform<{ FC_0_OUTPUTS * 2 + FC_1_OUTPUTS * 2 }, 1>;

#[derive(Clone)]
pub struct NetworkArchitecture {
    pub fc_0: Fc0,
    pub fc_1: Fc1,
    pub fc_2: Fc2,
}

impl NetworkArchitecture {
    pub fn zeroed() -> Self {
        NetworkArchitecture {
            fc_0: Fc0::zeroed(),
            fc_1: Fc1::zeroed(),
            fc_2: Fc2::zeroed(),
        }
    }

    /// Hash value embedded in the network file. The squared clipped ReLUs are
    /// deliberately left out, as in the C++ (the trainer doesn't write them).
    pub const fn hash_value() -> u32 {
        let mut h = 0xEC42_E90Du32 ^ (HALF_DIMENSIONS as u32 * 2);
        h = Fc0::hash_value(h);
        h = ClippedRelu::hash_value(h);
        h = Fc1::hash_value(h);
        h = ClippedRelu::hash_value(h);
        Fc2::hash_value(h)
    }

    /// Activation layers have no parameters, so only the affine layers are serialized.
    pub fn read_parameters(&mut self, r: &mut Reader) -> Option<()> {
        self.fc_0.read_parameters(r)?;
        self.fc_1.read_parameters(r)?;
        self.fc_2.read_parameters(r)
    }

    pub fn write_parameters(&self, w: &mut Writer) {
        self.fc_0.write_parameters(w);
        self.fc_1.write_parameters(w);
        self.fc_2.write_parameters(w);
    }
}
