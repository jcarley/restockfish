// Restockfish, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
// SPDX-License-Identifier: GPL-3.0-or-later

//! UCI options. Port of Stockfish `ucioption.h` / `ucioption.cpp`.
//!
//! Difference from the C++: options don't carry `on_change` closures (they would need
//! to capture the engine). Instead [`OptionsMap::set`] reports whether the value was
//! accepted and the caller reacts by option name.

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptionKind {
    Check,
    Spin {
        min: i32,
        max: i32,
    },
    /// `choices` is the UCI combo definition, e.g. `"a var a var b"`.
    Combo {
        choices: String,
    },
    Button,
    String,
}

impl OptionKind {
    fn name(&self) -> &'static str {
        match self {
            OptionKind::Check => "check",
            OptionKind::Spin { .. } => "spin",
            OptionKind::Combo { .. } => "combo",
            OptionKind::Button => "button",
            OptionKind::String => "string",
        }
    }
}

#[derive(Clone, Debug)]
pub struct UciOption {
    kind: OptionKind,
    default_value: String,
    current_value: String,
}

impl UciOption {
    pub fn check(v: bool) -> UciOption {
        let s = if v { "true" } else { "false" };
        UciOption {
            kind: OptionKind::Check,
            default_value: s.into(),
            current_value: s.into(),
        }
    }

    pub fn spin(v: i32, min: i32, max: i32) -> UciOption {
        UciOption {
            kind: OptionKind::Spin { min, max },
            default_value: v.to_string(),
            current_value: v.to_string(),
        }
    }

    pub fn string(v: &str) -> UciOption {
        UciOption {
            kind: OptionKind::String,
            default_value: v.into(),
            current_value: v.into(),
        }
    }

    pub fn button() -> UciOption {
        UciOption {
            kind: OptionKind::Button,
            default_value: String::new(),
            current_value: String::new(),
        }
    }

    /// `choices` is the UCI combo definition (e.g. `"a var a var b"`), `current` the
    /// initial value.
    pub fn combo(choices: &str, current: &str) -> UciOption {
        UciOption {
            kind: OptionKind::Combo {
                choices: choices.into(),
            },
            default_value: current.into(),
            current_value: current.into(),
        }
    }

    pub fn kind(&self) -> &OptionKind {
        &self.kind
    }

    /// Value of a `spin` or `check` option (C++ `operator int`).
    pub fn as_int(&self) -> i32 {
        match self.kind {
            OptionKind::Spin { .. } => self.current_value.parse().unwrap_or(0),
            OptionKind::Check => i32::from(self.current_value == "true"),
            _ => panic!("as_int on a {} option", self.kind.name()),
        }
    }

    pub fn as_bool(&self) -> bool {
        self.as_int() != 0
    }

    /// Value of a `string` option (C++ `operator std::string`).
    pub fn as_str(&self) -> &str {
        debug_assert!(self.kind == OptionKind::String);
        &self.current_value
    }

    /// Case-insensitive comparison for `combo` options (C++ `operator==`).
    pub fn combo_is(&self, s: &str) -> bool {
        debug_assert!(matches!(self.kind, OptionKind::Combo { .. }));
        self.current_value.eq_ignore_ascii_case(s)
    }

    /// Validates and stores `v`. Returns false (leaving the option unchanged) if `v`
    /// is invalid for this option's type. Buttons accept anything and store nothing.
    fn assign(&mut self, v: &str) -> bool {
        let invalid = match &self.kind {
            OptionKind::Button | OptionKind::String => false,
            _ if v.is_empty() => true,
            OptionKind::Check => v != "true" && v != "false",
            OptionKind::Spin { min, max } => !value_in_range(v, *min, *max),
            OptionKind::Combo { choices } => {
                v == "var"
                    || !choices
                        .split_whitespace()
                        .any(|t| t.eq_ignore_ascii_case(v))
            }
        };
        if invalid {
            return false;
        }

        match self.kind {
            OptionKind::String => {
                self.current_value = if v == "<empty>" {
                    String::new()
                } else {
                    v.into()
                };
            }
            OptionKind::Button => {}
            _ => self.current_value = v.into(),
        }
        true
    }
}

/// Like C++ `strtoll` with full-string and range checks.
fn value_in_range(v: &str, min: i32, max: i32) -> bool {
    v.parse::<i64>()
        .is_ok_and(|n| n >= i64::from(min) && n <= i64::from(max))
}

/// Outcome of [`OptionsMap::setoption`].
#[derive(Debug, PartialEq, Eq)]
pub enum SetOutcome {
    /// The option exists and the value was accepted; the caller should apply it.
    Changed(String),
    /// The option exists but the value was invalid; nothing changed (C++ is silent).
    Rejected,
    /// No option by that name.
    NoSuchOption(String),
}

/// UCI options, matched case-insensitively and listed in registration order.
#[derive(Default)]
pub struct OptionsMap {
    options: Vec<(String, UciOption)>,
}

impl OptionsMap {
    pub fn new() -> OptionsMap {
        OptionsMap::default()
    }

    /// Registers an option. Panics on a duplicate name (C++ exits).
    pub fn add(&mut self, name: &str, option: UciOption) {
        assert!(
            self.find(name).is_none(),
            "Option \"{name}\" was already added!"
        );
        self.options.push((name.to_string(), option));
    }

    fn find(&self, name: &str) -> Option<usize> {
        self.options
            .iter()
            .position(|(n, _)| n.eq_ignore_ascii_case(name))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.find(name).is_some()
    }

    /// The option called `name`. Panics if it doesn't exist (C++ asserts).
    pub fn get(&self, name: &str) -> &UciOption {
        let i = self
            .find(name)
            .unwrap_or_else(|| panic!("no option named {name:?}"));
        &self.options[i].1
    }

    /// Sets an option by name. On success returns the option's canonical name.
    pub fn set(&mut self, name: &str, value: &str) -> SetOutcome {
        let Some(i) = self.find(name) else {
            return SetOutcome::NoSuchOption(name.to_string());
        };
        let (canonical, option) = &mut self.options[i];
        if option.assign(value) {
            SetOutcome::Changed(canonical.clone())
        } else {
            SetOutcome::Rejected
        }
    }

    /// Parses the arguments of a UCI `setoption` command: `name <id> [value <x>]`,
    /// where both the name and value may contain spaces.
    pub fn setoption(&mut self, args: &str) -> SetOutcome {
        let mut tokens = args.split_whitespace();
        tokens.next(); // the "name" token

        let mut name = Vec::new();
        for t in tokens.by_ref() {
            if t == "value" {
                break;
            }
            name.push(t);
        }
        let value: Vec<&str> = tokens.collect();
        self.set(&name.join(" "), &value.join(" "))
    }
}

impl fmt::Display for OptionsMap {
    /// The option list printed in response to `uci`, each line preceded by a newline.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (name, o) in &self.options {
            write!(f, "\noption name {name} type {}", o.kind.name())?;
            match &o.kind {
                OptionKind::Check => write!(f, " default {}", o.default_value)?,
                // Like C++, a combo's "default" field carries its whole definition.
                OptionKind::Combo { choices } => write!(f, " default {choices}")?,
                OptionKind::String => {
                    let d = if o.default_value.is_empty() {
                        "<empty>"
                    } else {
                        &o.default_value
                    };
                    write!(f, " default {d}")?;
                }
                OptionKind::Spin { min, max } => {
                    write!(f, " default {} min {min} max {max}", o.default_value)?;
                }
                OptionKind::Button => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> OptionsMap {
        let mut m = OptionsMap::new();
        m.add("Hash", UciOption::spin(16, 1, 1024));
        m.add("Ponder", UciOption::check(false));
        m.add("Debug Log File", UciOption::string(""));
        m.add("Clear Hash", UciOption::button());
        m.add(
            "Style",
            UciOption::combo("Normal var Solid var Normal var Risky", "Normal"),
        );
        m
    }

    #[test]
    fn display_matches_uci_format() {
        assert_eq!(
            sample().to_string(),
            "\noption name Hash type spin default 16 min 1 max 1024\
             \noption name Ponder type check default false\
             \noption name Debug Log File type string default <empty>\
             \noption name Clear Hash type button\
             \noption name Style type combo default Normal var Solid var Normal var Risky"
        );
    }

    #[test]
    fn setoption_parsing_and_validation() {
        let mut m = sample();
        assert_eq!(
            m.setoption("name hash value 64"),
            SetOutcome::Changed("Hash".into())
        );
        assert_eq!(m.get("Hash").as_int(), 64);

        for bad in ["0", "1025", "abc", "64x", ""] {
            assert_eq!(m.set("Hash", bad), SetOutcome::Rejected, "{bad:?}");
        }
        assert_eq!(m.get("Hash").as_int(), 64);

        assert_eq!(m.set("Ponder", "yes"), SetOutcome::Rejected);
        assert_eq!(
            m.set("Ponder", "true"),
            SetOutcome::Changed("Ponder".into())
        );
        assert!(m.get("ponder").as_bool());

        // Names and values with spaces.
        m.setoption("name Debug Log File value /tmp/my log.txt");
        assert_eq!(m.get("Debug Log File").as_str(), "/tmp/my log.txt");
        m.set("Debug Log File", "<empty>");
        assert_eq!(m.get("Debug Log File").as_str(), "");

        // Buttons need no value.
        assert_eq!(
            m.setoption("name Clear Hash"),
            SetOutcome::Changed("Clear Hash".into())
        );

        // Combos accept listed choices case-insensitively, but never "var".
        assert_eq!(m.set("Style", "risky"), SetOutcome::Changed("Style".into()));
        assert!(m.get("Style").combo_is("Risky"));
        assert_eq!(m.set("Style", "var"), SetOutcome::Rejected);
        assert_eq!(m.set("Style", "Wild"), SetOutcome::Rejected);

        assert_eq!(
            m.setoption("name Nope value 1"),
            SetOutcome::NoSuchOption("Nope".into())
        );
    }

    #[test]
    #[should_panic(expected = "already added")]
    fn duplicate_names_panic() {
        let mut m = sample();
        m.add("HASH", UciOption::check(true));
    }
}
