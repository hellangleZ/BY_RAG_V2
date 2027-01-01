//! Tier / scope / memory-kind enumerations shared by every BY_RAG crate.
//!
//! The wire values are frozen by the AMF memory contract:
//!
//! | tier          | default `memory_kind` | expected `target` |
//! |---------------|-----------------------|-------------------|
//! | `preferences` | `preference`          | `preferences`     |
//! | `stm`         | `stm_summary`         | `stm`             |
//! | `wm`          | `working_state`       | `wm`              |
//! | `semantic`    | `semantic_fact`       | `daily`           |
//! | `graph`       | `kg_relation`         | `graph`           |

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Error returned when a wire string does not name a known enum variant.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unsupported {kind}: {value}")]
pub struct ParseEnumError {
    /// Name of the enum being parsed (`tier`, `scope`, `memory_kind`).
    pub kind: &'static str,
    /// The rejected wire value.
    pub value: String,
}

macro_rules! wire_enum {
    (
        $(#[$meta:meta])*
        $name:ident { $( $(#[$vmeta:meta])* $variant:ident => $wire:literal ),+ $(,)? }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum $name {
            $( $(#[$vmeta])* $variant, )+
        }

        impl $name {
            /// All variants, in declaration order.
            pub const ALL: &'static [$name] = &[ $( $name::$variant, )+ ];

            /// The frozen wire representation.
            pub const fn as_str(self) -> &'static str {
                match self { $( $name::$variant => $wire, )+ }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl FromStr for $name {
            type Err = ParseEnumError;

            fn from_str(value: &str) -> Result<Self, Self::Err> {
                let trimmed = value.trim();
                $( if trimmed.eq_ignore_ascii_case($wire) { return Ok($name::$variant); } )+
                Err(ParseEnumError {
                    kind: stringify!($name),
                    value: value.to_string(),
                })
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(self.as_str())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let raw = String::deserialize(deserializer)?;
                raw.parse().map_err(serde::de::Error::custom)
            }
        }
    };
}

wire_enum! {
    /// Memory tier. Private tiers are owner-scoped; shared tiers are workspace-wide.
    Tier {
        /// Long-term user preferences (private, upsert by `(actor, key)`).
        Preferences => "preferences",
        /// Short-term conversation memory (private, append per conversation).
        Stm => "stm",
        /// Working memory / task state (private, overwrite per task).
        Wm => "wm",
        /// Semantic facts (shared, append to the daily file).
        Semantic => "semantic",
        /// Relation triples — shared text memory appended to the daily relations
        /// file (`subject -[relation]-> obj`); lexical/vector recall only, not a
        /// graph database (no traversal).
        Graph => "graph",
    }
}

wire_enum! {
    /// Visibility scope recorded on every entry. Defaults to `project`.
    #[derive(Default)]
    Scope {
        /// Personal scope.
        User => "user",
        /// Project scope (default).
        #[default]
        Project => "project",
        /// Workspace scope.
        Workspace => "workspace",
    }
}

wire_enum! {
    /// Fixed `memory_kind` values. Derived from the tier; callers cannot override them.
    MemoryKind {
        /// `stm` entries.
        StmSummary => "stm_summary",
        /// `wm` entries.
        WorkingState => "working_state",
        /// `preferences` entries.
        Preference => "preference",
        /// `semantic` entries.
        SemanticFact => "semantic_fact",
        /// `graph` entries.
        KgRelation => "kg_relation",
    }
}

impl Tier {
    /// `true` for tiers that are only visible to their owner (or an admin/owner actor).
    pub const fn is_private(self) -> bool {
        matches!(self, Tier::Stm | Tier::Wm | Tier::Preferences)
    }

    /// The only `memory_kind` value this tier may carry.
    pub const fn memory_kind(self) -> MemoryKind {
        match self {
            Tier::Stm => MemoryKind::StmSummary,
            Tier::Wm => MemoryKind::WorkingState,
            Tier::Preferences => MemoryKind::Preference,
            Tier::Semantic => MemoryKind::SemanticFact,
            Tier::Graph => MemoryKind::KgRelation,
        }
    }

    /// The only accepted `target` value for this tier.
    pub const fn target(self) -> &'static str {
        match self {
            Tier::Stm => "stm",
            Tier::Wm => "wm",
            Tier::Preferences => "preferences",
            Tier::Semantic => "daily",
            Tier::Graph => "graph",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_values_round_trip() {
        for tier in Tier::ALL {
            assert_eq!(tier.as_str().parse::<Tier>().unwrap(), *tier);
            assert_eq!(
                serde_json::to_string(tier).unwrap(),
                format!("\"{}\"", tier.as_str())
            );
        }
        assert_eq!(Tier::Stm.memory_kind(), MemoryKind::StmSummary);
        assert_eq!(Tier::Graph.memory_kind().as_str(), "kg_relation");
        assert!(Tier::Wm.is_private());
        assert!(!Tier::Semantic.is_private());
    }

    #[test]
    fn unknown_values_are_rejected() {
        let err = "nope".parse::<Tier>().unwrap_err();
        assert_eq!(err.kind, "Tier");
        assert!(serde_json::from_str::<Tier>("\"nope\"").is_err());
    }

    #[test]
    fn parsing_is_case_insensitive_and_trimmed() {
        assert_eq!(" STM ".parse::<Tier>().unwrap(), Tier::Stm);
        assert_eq!("Project".parse::<Scope>().unwrap(), Scope::Project);
    }
}
