//! The single tool table.
//!
//! [`TOOLS`] is the only place a tool is declared. `tools/list` renders it as
//! JSON Schema ([`ToolSpec::input_schema`]) and argument validation
//! ([`crate::validate`]) walks the very same rows, so a tool can never be
//! advertised with one contract and validated against another.

use serde_json::{json, Map, Value};

/// The JSON type of one tool argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A JSON string.
    String,
    /// A JSON integer, optionally bounded by [`Param::min`] / [`Param::max`].
    Integer,
    /// A JSON boolean.
    Boolean,
    /// An array whose every element is a string.
    StringArray,
    /// A JSON object.
    Object,
    /// Any JSON value.
    Any,
    /// A non-empty array of `{name, text}` objects.
    Documents,
    /// A comma-separated string or an array of positive integers.
    ChunkSizes,
}

impl Kind {
    /// What a value of this kind looks like, for validation messages.
    pub fn expectation(self) -> &'static str {
        match self {
            Self::String => "a string",
            Self::Integer => "an integer",
            Self::Boolean => "a boolean",
            Self::StringArray => "an array of strings",
            Self::Object => "an object",
            Self::Any => "any JSON value",
            Self::Documents => "a non-empty array of objects with string `name` and `text`",
            Self::ChunkSizes => "a comma-separated string or an array of positive integers",
        }
    }

    /// The JSON Schema fragment of a value of this kind.
    fn schema(self) -> Value {
        match self {
            Self::String => json!({ "type": "string" }),
            Self::Integer => json!({ "type": "integer" }),
            Self::Boolean => json!({ "type": "boolean" }),
            Self::StringArray => json!({ "type": "array", "items": { "type": "string" } }),
            Self::Object => json!({ "type": "object" }),
            Self::Any => json!({}),
            Self::Documents => json!({
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "text": { "type": "string" }
                    },
                    "required": ["name", "text"],
                    "additionalProperties": false
                }
            }),
            Self::ChunkSizes => json!({
                "oneOf": [
                    { "type": "string" },
                    { "type": "array", "items": { "type": "integer", "minimum": 1 } }
                ]
            }),
        }
    }
}

/// One tool argument.
#[derive(Debug, Clone, Copy)]
pub struct Param {
    /// Wire name.
    pub name: &'static str,
    /// JSON type.
    pub kind: Kind,
    /// What the argument means; shown to the model.
    pub description: &'static str,
    /// Smallest accepted integer (`integer` only).
    pub min: Option<i64>,
    /// Largest accepted integer (`integer` only).
    pub max: Option<i64>,
}

impl Param {
    /// A parameter of any kind.
    pub const fn new(name: &'static str, kind: Kind, description: &'static str) -> Self {
        Self {
            name,
            kind,
            description,
            min: None,
            max: None,
        }
    }

    /// A string parameter.
    pub const fn string(name: &'static str, description: &'static str) -> Self {
        Self::new(name, Kind::String, description)
    }

    /// An integer parameter.
    pub const fn integer(name: &'static str, description: &'static str) -> Self {
        Self::new(name, Kind::Integer, description)
    }

    /// A boolean parameter.
    pub const fn boolean(name: &'static str, description: &'static str) -> Self {
        Self::new(name, Kind::Boolean, description)
    }

    /// An array-of-strings parameter.
    pub const fn string_array(name: &'static str, description: &'static str) -> Self {
        Self::new(name, Kind::StringArray, description)
    }

    /// An object parameter.
    pub const fn object(name: &'static str, description: &'static str) -> Self {
        Self::new(name, Kind::Object, description)
    }

    /// An unconstrained parameter.
    pub const fn any(name: &'static str, description: &'static str) -> Self {
        Self::new(name, Kind::Any, description)
    }

    /// The smallest accepted value (`integer` only).
    pub const fn min(mut self, min: i64) -> Self {
        self.min = Some(min);
        self
    }

    /// The largest accepted value (`integer` only).
    pub const fn max(mut self, max: i64) -> Self {
        self.max = Some(max);
        self
    }

    /// The JSON Schema fragment of this parameter.
    pub fn schema(&self) -> Value {
        let mut schema = match self.kind.schema() {
            Value::Object(map) => map,
            other => {
                let mut map = Map::new();
                map.insert("schema".to_string(), other);
                map
            }
        };
        schema.insert("description".to_string(), json!(self.description));
        if self.kind == Kind::Integer {
            if let Some(min) = self.min {
                schema.insert("minimum".to_string(), json!(min));
            }
            if let Some(max) = self.max {
                schema.insert("maximum".to_string(), json!(max));
            }
        }
        Value::Object(schema)
    }
}

/// A rule that spans several arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Constraint {
    /// `rag_build` needs `documents`, or both `name` and `text`.
    RagBuildSource,
    /// `graph_search` needs `query` or `name`.
    GraphSearchTarget,
    /// `context_pack` needs a non-blank `query`.
    ContextPackNonEmptyQuery,
}

/// One tool.
#[derive(Debug, Clone, Copy)]
pub struct ToolSpec {
    /// Wire name.
    pub name: &'static str,
    /// What the tool does; shown to the model.
    pub description: &'static str,
    /// Every accepted argument.
    pub params: &'static [Param],
    /// The arguments that must be present.
    pub required: &'static [&'static str],
    /// An optional cross-argument rule.
    pub constraint: Option<Constraint>,
}

impl ToolSpec {
    /// The MCP `inputSchema` of this tool.
    pub fn input_schema(&self) -> Value {
        let mut properties = Map::new();
        for param in self.params {
            properties.insert(param.name.to_string(), param.schema());
        }
        let mut schema = Map::new();
        schema.insert("type".to_string(), json!("object"));
        schema.insert("properties".to_string(), Value::Object(properties));
        schema.insert("required".to_string(), json!(self.required));
        schema.insert("additionalProperties".to_string(), json!(false));
        Value::Object(schema)
    }

    /// The `tools/list` entry of this tool.
    pub fn descriptor(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema()
        })
    }

    /// The parameter called `name`, if the tool has one.
    pub fn param(&self, name: &str) -> Option<&'static Param> {
        self.params.iter().find(|param| param.name == name)
    }
}

const TENANT: Param = Param::string(
    "tenant_id",
    "Tenant to act on; defaults to BYRAG_MCP_TENANT_ID. The server still enforces its allow-list.",
);
const WORKSPACE: Param = Param::string(
    "workspace_id",
    "Workspace to act on; defaults to BYRAG_MCP_WORKSPACE_ID.",
);
const USER: Param = Param::string(
    "user_id",
    "Owner of the memory to address. The server still checks that the configured actor may reach it.",
);
const ACTOR_USER: Param = Param::string(
    "actor_user_id",
    "Caller identity for this memory call; defaults to BYRAG_MCP_ACTOR_USER_ID. Authorization is still enforced by the server.",
);
const ACTOR_ROLE: Param = Param::string(
    "actor_role",
    "Caller role for this memory call (user by default); defaults to BYRAG_MCP_ACTOR_ROLE.",
);
const RAG_TENANT: Param = Param::string(
    "tenant_id",
    "Accepted for symmetry; byrag-rag-server derives the tenant from the Bearer JWT.",
);

/// Every tool the adapter exposes.
pub static TOOLS: &[ToolSpec] = &[
    ToolSpec {
        name: "context_pack",
        description: "Fused context pack combining agent memory (byrag-mem /v1/memory/retrieve: preferences, stm, wm, semantic facts, graph relation triples) AND BY_RAG document evidence (/api/retrieve) concurrently in one non-LLM call. NEVER calls /api/query or any LLM generation. Both backends share the same tenant scope (verified per HTTP request via X-Byrag-Tenant-Key or Bearer JWT, else configured BYRAG_MCP_TENANT_ID; caller tool args cannot set tenant_id). Degrades gracefully on non-auth outages/timeouts/unbuilt corpus (degraded=true and warnings); fails closed with isError=true and NO partial results on 401/403 from either backend (including a lightweight GET /api/me authorization probe on byrag-rag when include_documents=false under projection auth).",
        params: &[
            Param::string("query", "Search query for both memory retrieval and BY_RAG document retrieval (non-empty, 1–4000 characters)."),
            Param::integer("top_k", "Maximum memory items per lane / preferences count (default 8, clamped to 1–50)."),
            Param::integer("doc_top_k", "Requested document chunks (default 5, clamped to 1–50; sent to /api/retrieve as 1–20)."),
            Param::string_array("tiers", "Optional memory tiers to include (subset of preferences, stm, wm, semantic, graph); default searches all supported tiers."),
            Param::boolean("include_memory", "Include memory retrieval from byrag-mem /v1/memory/retrieve (default true)."),
            Param::boolean("include_documents", "Include BY_RAG document retrieval from /api/retrieve (default true)."),
            Param::integer("timeout_ms", "Overall retrieval budget per backend in milliseconds (default 2000, clamped to 50–10000)."),
            Param::string("workspace_id", "Optional workspace_id passed to byrag-mem and projected BY_RAG documents (defaults to BYRAG_MCP_WORKSPACE_ID; never changes tenant_id)."),
            Param::string("conversation_id", "Optional conversation id for an stm read lane; without it stm is searched lexically/vectorially."),
            Param::integer("max_chars", "Maximum characters of the rendered text block (default 12000, minimum 200)."),
            Param::boolean("use_bm25", "Optional pass-through to /api/retrieve: enable BM25 lexical channel."),
            Param::boolean("use_graph", "Optional pass-through to /api/retrieve: enable Neo4j document-graph context."),
            Param::boolean("use_rerank", "Optional pass-through to /api/retrieve: enable cross-encoder reranking."),
            Param::boolean("auto_route", "Optional /api/retrieve channel auto-routing (default false so the remote Decision router is not called)."),
        ],
        required: &["query"],
        constraint: Some(Constraint::ContextPackNonEmptyQuery),
    },
    ToolSpec {
        name: "memory_context",
        description: "Assemble the memory context of a turn: preferences, short-term conversation memory, semantic facts and relation triples (memory graph tier). Pure retrieval — never calls an LLM.",
        params: &[
            Param::string("query", "What the user is talking about; drives the semantic and relation-triple lanes."),
            Param::string("conversation_id", "Conversation whose short-term memory (stm lane) to include."),
            Param::string("user_id", "Owner of the preferences and stm lanes; defaults to the configured actor."),
            Param::integer("max_chars", "Maximum length of the returned context in characters (default 6000).").min(1),
            TENANT,
            WORKSPACE,
            Param::integer("top_k", "Search breadth, forwarded to BYRAG_MCP_CONTEXT_URL when set (ignored in retrieve mode)."),
            Param::string_array("tiers", "Tier filter forwarded to BYRAG_MCP_CONTEXT_URL when set."),
            Param::string_array("scopes", "Scope filter forwarded to BYRAG_MCP_CONTEXT_URL when set."),
            Param::string_array("memory_kinds", "memory_kind filter forwarded to BYRAG_MCP_CONTEXT_URL when set."),
            Param::string_array("path_prefixes", "Path-prefix filter forwarded to BYRAG_MCP_CONTEXT_URL when set."),
            ACTOR_USER,
            ACTOR_ROLE,
        ],
        required: &["query"],
        constraint: None,
    },
    ToolSpec {
        name: "memory_write",
        description: "Write one memory entry to a tier (preferences, stm, wm, semantic, or graph — relation triples, text memory only).",
        params: &[
            Param::string("tier", "One of preferences | stm | wm | semantic | graph."),
            Param::string("content", "Entry body (Markdown, plain text or a JSON code block)."),
            Param::string("key", "Preference key (preferences tier)."),
            Param::any("value", "Preference value (preferences tier)."),
            Param::string("subject", "Relation-triple subject (memory graph tier, text only; not a graph database)."),
            Param::string("relation", "Relation-triple predicate (memory graph tier)."),
            Param::string("obj", "Relation-triple object (memory graph tier)."),
            Param::string("conversation_id", "Conversation the entry belongs to (stm tier)."),
            Param::string("task_id", "Task the entry belongs to (wm tier)."),
            Param::string("scope", "user | project | workspace; defaults to project."),
            Param::object("metadata", "Free-form entry metadata; its keys win over the fields above."),
            TENANT,
            WORKSPACE,
            USER,
            ACTOR_USER,
            ACTOR_ROLE,
        ],
        required: &["tier", "content"],
        constraint: None,
    },
    ToolSpec {
        name: "memory_search",
        description: "Search stored memory (lexical, plus vector recall when the service has it). Pure retrieval — never calls an LLM.",
        params: &[
            Param::string("query", "Free-text query (Chinese and English)."),
            Param::integer("top_k", "Maximum hits; the service defaults to 5 and clamps to 1..100."),
            Param::string_array("tiers", "Restrict to these tiers."),
            Param::string_array("scopes", "Restrict to these scopes (user, project, workspace)."),
            Param::string_array("memory_kinds", "Restrict to these memory_kind values."),
            Param::string_array("path_prefixes", "Restrict to entries whose path starts with one of these prefixes."),
            Param::string("conversation_id", "Conversation filter (AMF-compatible; ignored by servers that do not use it)."),
            Param::string("task_id", "Task filter (AMF-compatible; ignored by servers that do not use it)."),
            TENANT,
            WORKSPACE,
            USER,
            ACTOR_USER,
            ACTOR_ROLE,
        ],
        required: &["query"],
        constraint: None,
    },
    ToolSpec {
        name: "memory_read",
        description: "Read one tier: preferences map, stm items, wm state, or graph relation-triple hits.",
        params: &[
            Param::string("tier", "One of preferences | stm | wm | graph."),
            Param::string("key", "Preference key (preferences tier)."),
            Param::string("conversation_id", "Conversation to read (stm tier)."),
            Param::string("task_id", "Task to read (wm tier)."),
            USER,
            Param::string("query", "Query text (memory graph tier: relation triples)."),
            Param::integer("limit", "Item cap (stm: default 15; preferences: default 50)."),
            Param::integer("top_k", "Alternative cap for stm and graph."),
            TENANT,
            WORKSPACE,
            ACTOR_USER,
            ACTOR_ROLE,
        ],
        required: &["tier"],
        constraint: None,
    },
    ToolSpec {
        name: "memory_get",
        description: "Read a workspace-relative Markdown memory file, optionally a window of lines.",
        params: &[
            Param::string("path", "Workspace-relative Markdown path."),
            Param::integer("start_line", "1-based first line to return."),
            Param::integer("max_lines", "Maximum number of lines to return."),
            TENANT,
            WORKSPACE,
            USER,
            ACTOR_USER,
            ACTOR_ROLE,
        ],
        required: &["path"],
        constraint: None,
    },
    ToolSpec {
        name: "memory_delete",
        description: "Delete memory entries by path (optionally one preference key) or by entry id. `path` may be an empty string or omitted when `entry_id` is given.",
        params: &[
            Param::string("path", "Workspace-relative Markdown path; send \"\" (or omit) when deleting by `entry_id`."),
            Param::string("key", "Preference key to delete inside `path`."),
            Param::string("entry_id", "Single entry id to delete."),
            TENANT,
            WORKSPACE,
            USER,
            ACTOR_USER,
            ACTOR_ROLE,
        ],
        required: &[],
        constraint: None,
    },
    ToolSpec {
        name: "memory_stats",
        description: "Entry counts of a workspace by tier, scope and memory kind.",
        params: &[TENANT, WORKSPACE, ACTOR_USER, ACTOR_ROLE],
        required: &[],
        constraint: None,
    },
    ToolSpec {
        name: "memory_status",
        description: "Capabilities and configuration of the memory service (never a secret). Takes no required arguments.",
        params: &[TENANT, WORKSPACE, ACTOR_USER, ACTOR_ROLE],
        required: &[],
        constraint: None,
    },
    ToolSpec {
        name: "rag_query",
        description: "Ask the BY_RAG document corpus. Unlike the memory tools this calls an LLM to write the final answer.",
        params: &[
            Param::string("question", "The question, 1–4000 characters."),
            Param::integer("top_k", "Number of chunks passed to the LLM, 1–20 (default 5).").min(1).max(20),
            Param::boolean("use_bm25", "Enable the lexical channel."),
            Param::boolean("use_graph", "Enable knowledge-graph context (BY_RAG document graph, Neo4j; not the memory graph tier)."),
            Param::boolean("use_rerank", "Enable the reranker; omitted means the server decides."),
            Param::boolean("auto_route", "Let the decision model pick the channels."),
            Param::boolean("check_groundedness", "Ask the decision model whether the answer is grounded."),
            RAG_TENANT,
        ],
        required: &["question"],
        constraint: None,
    },
    ToolSpec {
        name: "rag_build",
        description: "Ingest documents into the BY_RAG corpus (chunking, embedding, optional question generation).",
        params: &[
            Param::new("documents", Kind::Documents, "Documents to ingest: [{name, text}]."),
            Param::string("name", "File name of a single document (used with `text`)."),
            Param::string("text", "Content of a single document (used with `name`)."),
            Param::new("chunk_sizes", Kind::ChunkSizes, "Chunk sizes: \"500,1000\" or [500, 1000]."),
            Param::boolean("generate_questions", "Generate and index questions per chunk."),
        ],
        required: &[],
        constraint: Some(Constraint::RagBuildSource),
    },
    ToolSpec {
        name: "graph_search",
        description: "Search knowledge-graph entities of the BY_RAG document graph (Neo4j) by keyword, or list the relations of one entity when `name` is given. This is the document graph, not the memory graph tier (relation triples).",
        params: &[
            Param::string("query", "Keyword to search entities for."),
            Param::string("name", "Entity whose relations to list (takes precedence over `query`)."),
            RAG_TENANT,
        ],
        required: &[],
        constraint: Some(Constraint::GraphSearchTarget),
    },
    ToolSpec {
        name: "graph_neighbors",
        description: "Neighbourhood of a knowledge-graph entity in the BY_RAG document graph (Neo4j).",
        params: &[
            Param::string("name", "Entity name."),
            RAG_TENANT,
            Param::integer("depth", "Hop count, 1–4 (default 1)."),
        ],
        required: &["name"],
        constraint: None,
    },
    ToolSpec {
        name: "graph_path",
        description: "Shortest path between two knowledge-graph entities in the BY_RAG document graph (Neo4j).",
        params: &[
            Param::string("from", "Start entity."),
            Param::string("to", "End entity."),
            Param::integer("max_depth", "Maximum path length, 1–6 (default 4)."),
            RAG_TENANT,
        ],
        required: &["from", "to"],
        constraint: None,
    },
];

/// The tool called `name`.
pub fn find(name: &str) -> Option<&'static ToolSpec> {
    TOOLS.iter().find(|tool| tool.name == name)
}

/// The names of every tool, in table order.
pub fn names() -> Vec<&'static str> {
    TOOLS.iter().map(|tool| tool.name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_declares_the_fourteen_documented_tools() {
        assert_eq!(
            names(),
            vec![
                "context_pack",
                "memory_context",
                "memory_write",
                "memory_search",
                "memory_read",
                "memory_get",
                "memory_delete",
                "memory_stats",
                "memory_status",
                "rag_query",
                "rag_build",
                "graph_search",
                "graph_neighbors",
                "graph_path",
            ]
        );
        assert_eq!(
            find("memory_search").map(|tool| tool.name),
            Some("memory_search")
        );
        assert!(find("nope").is_none());
    }

    #[test]
    fn every_required_argument_is_declared_and_names_are_unique() {
        for tool in TOOLS {
            for name in tool.required {
                assert!(
                    tool.param(name).is_some(),
                    "{} requires undeclared {name}",
                    tool.name
                );
            }
            for (index, param) in tool.params.iter().enumerate() {
                assert!(
                    tool.params[..index]
                        .iter()
                        .all(|other| other.name != param.name),
                    "{} declares {} twice",
                    tool.name,
                    param.name
                );
            }
        }
    }

    #[test]
    fn every_scoped_memory_tool_accepts_tenant_and_workspace() {
        for tool in TOOLS.iter().filter(|tool| tool.name.starts_with("memory_")) {
            assert!(tool.param("tenant_id").is_some(), "{}", tool.name);
            assert!(tool.param("workspace_id").is_some(), "{}", tool.name);
            assert!(tool.param("actor_user_id").is_some(), "{}", tool.name);
            assert!(tool.param("actor_role").is_some(), "{}", tool.name);
            assert_eq!(
                tool.param("actor_user_id").map(|p| p.kind),
                Some(Kind::String),
                "{}",
                tool.name
            );
            assert_eq!(
                tool.param("actor_role").map(|p| p.kind),
                Some(Kind::String),
                "{}",
                tool.name
            );
        }
    }

    #[test]
    fn the_eight_memory_tools_match_the_amf_union_schema() {
        let expected_params: &[(&str, usize, &[&str])] = &[
            ("memory_context", 13, &["query"]),
            ("memory_write", 16, &["tier", "content"]),
            ("memory_search", 13, &["query"]),
            ("memory_read", 12, &["tier"]),
            ("memory_get", 8, &["path"]),
            ("memory_delete", 8, &[]),
            ("memory_stats", 4, &[]),
            ("memory_status", 4, &[]),
        ];
        for (name, count, required) in expected_params {
            let tool = find(name).expect(name);
            assert_eq!(tool.params.len(), *count, "{name} parameter count");
            assert_eq!(tool.required, *required, "{name} required");
            let schema = tool.input_schema();
            assert_eq!(
                schema["properties"].as_object().unwrap().len(),
                *count,
                "{name} schema properties"
            );
            assert_eq!(
                schema["required"],
                json!(required),
                "{name} schema required"
            );
        }
    }

    #[test]
    fn schemas_describe_the_declared_arguments() {
        let search = find("memory_search").unwrap().input_schema();
        assert_eq!(search["type"], json!("object"));
        assert_eq!(search["additionalProperties"], json!(false));
        assert_eq!(search["required"], json!(["query"]));
        assert_eq!(search["properties"]["query"]["type"], json!("string"));
        assert_eq!(
            search["properties"]["tiers"]["items"]["type"],
            json!("string")
        );
        assert!(search["properties"]["query"]["description"].is_string());

        let query = find("rag_query").unwrap().input_schema();
        assert_eq!(query["properties"]["top_k"]["minimum"], json!(1));
        assert_eq!(query["properties"]["top_k"]["maximum"], json!(20));
        assert_eq!(query["properties"]["use_bm25"]["type"], json!("boolean"));

        let build = find("rag_build").unwrap().input_schema();
        assert_eq!(
            build["properties"]["documents"]["items"]["required"],
            json!(["name", "text"])
        );
        assert_eq!(
            build["properties"]["chunk_sizes"]["oneOf"][0]["type"],
            json!("string")
        );
        assert_eq!(build["required"], json!([]));

        let status = find("memory_status").unwrap().input_schema();
        assert_eq!(status["properties"].as_object().unwrap().len(), 4);
        assert_eq!(status["required"], json!([]));
    }

    #[test]
    fn descriptors_carry_name_description_and_schema() {
        for tool in TOOLS {
            let descriptor = tool.descriptor();
            assert_eq!(descriptor["name"], json!(tool.name));
            assert!(descriptor["description"]
                .as_str()
                .is_some_and(|text| !text.is_empty()));
            assert_eq!(descriptor["inputSchema"], tool.input_schema());
        }
    }
}
