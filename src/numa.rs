// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! NUMA configuration for the `NumaPolicy` option. Port of the configuration and
//! reporting parts of Stockfish `numa.h` (`NumaConfig`).
//!
//! The machine is treated as a single NUMA node and threads are never bound to
//! processors: system detection gives one node with every processor, like C++ on
//! systems without NUMA support (macOS). Custom CPU lists still define nodes, and
//! the engine reports them, and its would-be thread distribution, exactly as C++
//! does.

use std::collections::BTreeSet;
use std::fmt;

/// Processors grouped into NUMA nodes (C++ `NumaConfig`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumaConfig {
    nodes: Vec<BTreeSet<usize>>,
    /// The nodes come from a user-given CPU list rather than the system.
    custom_affinity: bool,
}

/// Number of processors the system reports (C++ `SYSTEM_THREADS_NB`).
pub fn system_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

impl NumaConfig {
    /// One node with every processor (C++ `from_system` without NUMA support, and
    /// the default constructor used for `none`).
    pub fn system() -> NumaConfig {
        NumaConfig {
            nodes: vec![(0..system_threads()).collect()],
            custom_affinity: false,
        }
    }

    /// The configuration for a `NumaPolicy` value: `auto`, `system`, `hardware` and
    /// `none` give the system's single node; anything else must be a CPU list like
    /// `0-3,8:4-7` (nodes separated by `:`). `None` if the list is invalid (C++
    /// `Engine::set_numa_config_from_option`).
    pub fn from_option(value: &str) -> Option<NumaConfig> {
        match value {
            "auto" | "system" | "hardware" | "none" => Some(NumaConfig::system()),
            custom => NumaConfig::from_string(custom),
        }
    }

    /// Parses a CPU list (C++ `NumaConfig::from_string`). A processor may appear only
    /// once; empty nodes are skipped; at least one node is required.
    fn from_string(s: &str) -> Option<NumaConfig> {
        let mut cfg = NumaConfig {
            nodes: Vec::new(),
            custom_affinity: true,
        };
        let mut assigned = BTreeSet::new();
        for node_str in s.split(':') {
            let indices = indices_from_shortened_string(node_str);
            if indices.is_empty() {
                continue;
            }
            let mut node = BTreeSet::new();
            for c in indices {
                if !assigned.insert(c) {
                    return None; // Already assigned
                }
                node.insert(c);
            }
            cfg.nodes.push(node);
        }
        if cfg.nodes.is_empty() {
            return None;
        }
        Some(cfg)
    }

    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Whether threads should be spread over the nodes and bound (C++
    /// `suggests_binding_threads`): always for custom lists, never for one thread,
    /// otherwise when the threads can't reasonably stay within the first node.
    pub fn suggests_binding_threads(&self, num_threads: usize) -> bool {
        if self.custom_affinity {
            return true;
        }
        if num_threads <= 1 {
            return false;
        }
        let largest = self.nodes.iter().map(BTreeSet::len).max().unwrap_or(0);
        // Small nodes (at most 60% of the largest) don't count.
        let not_small = self
            .nodes
            .iter()
            .filter(|n| n.len() as f64 / largest as f64 > 0.6)
            .count();
        (num_threads > largest / 2 || num_threads >= not_small * 4) && self.nodes.len() > 1
    }

    /// The node for each thread, filling the nodes evenly by occupation (C++
    /// `distribute_threads_among_numa_nodes`).
    pub fn distribute_threads(&self, num_threads: usize) -> Vec<usize> {
        if self.nodes.len() == 1 {
            return vec![0; num_threads];
        }
        let mut occupation = vec![0usize; self.nodes.len()];
        let mut ns = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let mut best = 0;
            let mut best_fill = f32::MAX;
            for (n, cpus) in self.nodes.iter().enumerate() {
                let fill = (occupation[n] + 1) as f32 / cpus.len() as f32;
                if fill < best_fill {
                    best = n;
                    best_fill = fill;
                }
            }
            ns.push(best);
            occupation[best] += 1;
        }
        ns
    }

    /// The nodes threads would be bound to under `policy` (C++ `ThreadPool::set`):
    /// none for `none`, as suggested for `auto`, and always for anything else
    /// (including a value that failed to parse, which C++ keeps as the option's
    /// value). Empty means unbound.
    pub fn bound_nodes(&self, policy: &str, num_threads: usize) -> Vec<usize> {
        let bind = match policy {
            "none" => false,
            "auto" => self.suggests_binding_threads(num_threads),
            _ => true,
        };
        if bind {
            self.distribute_threads(num_threads)
        } else {
            Vec::new()
        }
    }

    /// The binding report, e.g. `2/4:2/4`: threads bound to each node over its
    /// processors, or empty if unbound (C++ `thread_binding_information_as_string`).
    pub fn binding_information(&self, bound: &[usize]) -> String {
        let Some(&highest) = bound.iter().max() else {
            return String::new();
        };
        let mut counts = vec![0usize; highest + 1];
        for &n in bound {
            counts[n] += 1;
        }
        // Nodes beyond the highest bound one report 0 threads.
        counts.resize(counts.len().max(self.nodes.len()), 0);
        counts
            .iter()
            .enumerate()
            .map(|(n, c)| format!("{c}/{}", self.nodes.get(n).map_or(0, BTreeSet::len)))
            .collect::<Vec<_>>()
            .join(":")
    }
}

/// Like C++: nodes separated by `:`, ranges merged, e.g. `0-3,8:4-7`.
impl fmt::Display for NumaConfig {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for (i, cpus) in self.nodes.iter().enumerate() {
            if i > 0 {
                f.write_str(":")?;
            }
            let mut first_set = true;
            let mut iter = cpus.iter().peekable();
            while let Some(&start) = iter.next() {
                let mut last = start;
                while iter.peek() == Some(&&(last + 1)) {
                    last += 1;
                    iter.next();
                }
                if !first_set {
                    f.write_str(",")?;
                }
                if last != start {
                    write!(f, "{start}-{last}")?;
                } else {
                    write!(f, "{last}")?;
                }
                first_set = false;
            }
        }
        Ok(())
    }
}

/// The processors in a node's list like `0-3,8` (C++
/// `indices_from_shortened_string`). Invalid parts are skipped.
fn indices_from_shortened_string(s: &str) -> Vec<usize> {
    const MAX_INDICES: usize = 1 << 20; // Prevents running out of memory
    let mut indices = Vec::new();
    if s.is_empty() {
        return indices;
    }
    for part in s.split(',') {
        if part.is_empty() {
            continue;
        }
        let bounds: Vec<&str> = part.split('-').collect();
        match bounds[..] {
            [single] => indices.extend(str_to_size_t(single)),
            [first, last] => {
                if let (Some(first), Some(last)) = (str_to_size_t(first), str_to_size_t(last))
                    && last.wrapping_sub(first) < MAX_INDICES
                {
                    indices.extend(first..=last);
                }
            }
            _ => {}
        }
    }
    indices
}

/// C++ `str_to_size_t`: `strtoull` in base 10 (leading whitespace and a sign are
/// accepted, with wraparound for negatives), rejecting a string that starts with
/// `-` or whose first character after the number is neither the end nor whitespace.
fn str_to_size_t(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.is_empty() || b[0] == b'-' {
        return None;
    }
    let is_space = |c: u8| matches!(c, b' ' | b'\t' | b'\n' | b'\x0B' | b'\x0C' | b'\r');
    let mut i = 0;
    while i < b.len() && is_space(b[i]) {
        i += 1;
    }
    let mut negative = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        negative = b[i] == b'-';
        i += 1;
    }
    let digits_start = i;
    let mut value: u64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        value = value.checked_mul(10)?.checked_add(u64::from(b[i] - b'0'))?; // ERANGE
        i += 1;
    }
    // Without digits, strtoull consumes nothing: the end pointer is the start.
    let end = if i == digits_start { 0 } else { i };
    if end < b.len() && !is_space(b[end]) {
        return None;
    }
    let value = if negative && i != digits_start {
        value.wrapping_neg()
    } else {
        value
    };
    usize::try_from(value).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(s: &str) -> NumaConfig {
        NumaConfig::from_option(s).unwrap()
    }

    #[test]
    fn parses_and_formats_like_cpp() {
        // Observed from the C++ engine.
        assert_eq!(cfg("0-3:4-7").to_string(), "0-3:4-7");
        assert_eq!(cfg("0,2,4").to_string(), "0,2,4");
        assert_eq!(cfg("0-3:").to_string(), "0-3");
        assert_eq!(cfg("0-99").to_string(), "0-99");
        assert_eq!(cfg("3,1,2,7-8").to_string(), "1-3,7-8");
        assert!(NumaConfig::from_option("5-1").is_none());
        assert!(NumaConfig::from_option("abc").is_none());
        assert!(
            NumaConfig::from_option("0-3:2").is_none(),
            "CPU 2 assigned twice"
        );
        assert!(NumaConfig::from_option(":").is_none());
        let n = system_threads();
        let sys = if n > 1 {
            format!("0-{}", n - 1)
        } else {
            "0".to_string()
        };
        for v in ["auto", "system", "hardware", "none"] {
            assert_eq!(cfg(v).to_string(), sys);
        }
    }

    #[test]
    fn strtoull_quirks() {
        assert_eq!(str_to_size_t("12"), Some(12));
        assert_eq!(str_to_size_t(" 12"), Some(12));
        assert_eq!(str_to_size_t("+7"), Some(7));
        assert_eq!(str_to_size_t("12 x"), Some(12)); // Only the next char is checked
        assert_eq!(str_to_size_t(" "), Some(0)); // No digits, but whitespace at start
        assert_eq!(str_to_size_t("-1"), None);
        assert_eq!(str_to_size_t("1x"), None);
        assert_eq!(str_to_size_t("x"), None);
        assert_eq!(str_to_size_t("99999999999999999999999"), None);
    }

    #[test]
    fn binding_reports_like_cpp() {
        // Observed from the C++ engine with 1 and 4 threads.
        let two = cfg("0-3:4-7");
        assert_eq!(
            two.binding_information(&two.bound_nodes("0-3:4-7", 1)),
            "1/4:0/4"
        );
        assert_eq!(
            two.binding_information(&two.bound_nodes("0-3:4-7", 4)),
            "2/4:2/4"
        );
        let three = cfg("0,2,4");
        assert_eq!(
            three.binding_information(&three.bound_nodes("0,2,4", 4)),
            "4/3"
        );

        let sys = NumaConfig::system();
        assert!(sys.bound_nodes("auto", 4).is_empty());
        assert!(sys.bound_nodes("none", 4).is_empty());
        let n = system_threads();
        assert_eq!(
            sys.binding_information(&sys.bound_nodes("system", 4)),
            format!("4/{n}")
        );
        assert_eq!(sys.binding_information(&[]), "");
    }
}
