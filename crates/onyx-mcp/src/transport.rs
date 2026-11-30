//! The `rmcp` transport: maps MCP protocol calls onto the [`ControlPlane`]
//! (`docs/PRD.md` §16).
//!
//! The plane is `Send + Sync`, so one [`PlaneServer`] behind a
//! [`std::sync::Mutex`] serves it from the tokio runtime. The mapping is
//! one-to-one:
//!
//! - MCP `tools/list` → the self-describing registry plus the four
//!   control tools (`history_undo`, `history_redo`, `world_state`,
//!   `activity_log`),
//! - MCP `tools/call` → one atomic [`ControlPlane::batch_execute`] command
//!   (one shared undo unit) or the matching control operation,
//! - MCP `resources/read` → the live [`WORLD_STATE_URI`] and
//!   [`ACTIVITY_LOG_URI`] snapshots.
//!
//! Tool failures surface MCP-honestly (per the SDK's own guidance):
//! protocol mistakes — an unknown tool, an unknown resource — are JSON-RPC
//! errors, while engine refusals (duplicate id, missing entity) return a
//! completed call with `isError: true` carrying the per-command reasons.

use std::sync::Mutex;

use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ErrorCode,
    ListResourcesResult, ListToolsResult, PaginatedRequestParams, ReadResourceRequestParams,
    ReadResourceResponse, ReadResourceResult, Resource, ResourceContents, ServerCapabilities,
    ServerConfig, Tool,
};
use rmcp::service::{RequestContext, RoleServer};
use rmcp::{ErrorData as McpError, ServiceExt};

use serde_json::{json, Value};

use crate::plane::{batch_json, ControlPlane};
use crate::tools::{BatchCommand, ToolSpec};

/// Resource URI for the live world-state snapshot.
pub const WORLD_STATE_URI: &str = "onyx://world/state";
/// Resource URI for the live activity log (every AI/agent call).
pub const ACTIVITY_LOG_URI: &str = "onyx://activity/log";

/// `history_undo` control-tool spec (MCP-exposed shared Ctrl+Z).
pub const TOOL_HISTORY_UNDO: ToolSpec = ToolSpec {
    name: "history_undo",
    description: "Shared undo: revert the last history unit (one command or one committed batch)",
    input_schema: r#"{"type":"object","properties":{},"additionalProperties":false}"#,
};

/// `history_redo` control-tool spec.
pub const TOOL_HISTORY_REDO: ToolSpec = ToolSpec {
    name: "history_redo",
    description: "Shared redo: reapply the last undone history unit",
    input_schema: r#"{"type":"object","properties":{},"additionalProperties":false}"#,
};

/// `world_state` control-tool spec (also readable as [`WORLD_STATE_URI`]).
pub const TOOL_WORLD_STATE: ToolSpec = ToolSpec {
    name: "world_state",
    description: "Read the live scene state: scene name and every entity's id and components",
    input_schema: r#"{"type":"object","properties":{},"additionalProperties":false}"#,
};

/// `activity_log` control-tool spec (also readable as [`ACTIVITY_LOG_URI`]).
pub const TOOL_ACTIVITY_LOG: ToolSpec = ToolSpec {
    name: "activity_log",
    description: "Read the live activity log of every control-plane call, oldest first",
    input_schema: r#"{"type":"object","properties":{"limit":{"type":"integer","minimum":1}},"additionalProperties":false}"#,
};

/// The control tools exposed by the transport itself (not engine commands).
pub const CONTROL_TOOLS: [ToolSpec; 4] = [
    TOOL_HISTORY_UNDO,
    TOOL_HISTORY_REDO,
    TOOL_WORLD_STATE,
    TOOL_ACTIVITY_LOG,
];

/// The MCP server over one [`ControlPlane`].
///
/// A manual [`Debug`] impl: the plane's command bus holds opaque commands,
/// so only the tool count is shown.
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for PlaneServer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PlaneServer")
            .field("tools", &self.tool_specs().len())
            .finish()
    }
}

/// The MCP server over one [`ControlPlane`].
pub struct PlaneServer {
    plane: Mutex<ControlPlane>,
}

impl PlaneServer {
    /// A server over `plane`.
    #[must_use]
    pub fn new(plane: ControlPlane) -> Self {
        Self {
            plane: Mutex::new(plane),
        }
    }

    /// A server with a fresh scene and the built-in scene tools — the
    /// quickest way to attach an MCP client to a working engine.
    #[must_use]
    pub fn with_scene_tools() -> Self {
        let mut plane = ControlPlane::with_scene("main");
        plane.register_scene_tools();
        Self::new(plane)
    }

    /// Every exposed tool: the engine registry (registration order) plus
    /// [`CONTROL_TOOLS`].
    #[must_use]
    pub fn tool_specs(&self) -> Vec<ToolSpec> {
        let plane = self.plane.lock().expect("plane");
        plane
            .registry()
            .list()
            .iter()
            .cloned()
            .chain(CONTROL_TOOLS)
            .collect()
    }

    /// Serve MCP over stdio: the transport an editor or agent host attaches
    /// to (`cargo run -p onyx-mcp --bin onyx-mcp-stdio`).
    ///
    /// # Errors
    /// Transport or protocol failures while serving.
    pub async fn serve_stdio(self) -> Result<(), Box<dyn std::error::Error>> {
        let running = self.serve(rmcp::transport::io::stdio()).await?;
        running.waiting().await?;
        Ok(())
    }

    fn tool(&self, spec: &ToolSpec) -> Tool {
        let schema: rmcp::model::JsonObject =
            serde_json::from_str(spec.input_schema).expect("schemas validated at registration");
        Tool::new(spec.name, spec.description, schema)
    }

    fn text_result(&self, payload: Value) -> CallToolResult {
        CallToolResult::success(vec![ContentBlock::text(payload.to_string())])
    }

    fn refusal_result(&self, payload: Value) -> CallToolResult {
        CallToolResult::error(vec![ContentBlock::text(payload.to_string())])
    }
}

impl ServerHandler for PlaneServer {
    fn get_info(&self) -> ServerConfig {
        let capabilities = ServerCapabilities::builder()
            .enable_tools()
            .enable_resources()
            .build();
        ServerConfig::new(capabilities).with_instructions(
            "Onyx engine control plane: spawn/despawn entities and set components \
             through atomic tool calls; undo/redo is shared with the human editor.",
        )
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult {
            tools: self
                .tool_specs()
                .iter()
                .map(|spec| self.tool(spec))
                .collect(),
            ..ListToolsResult::default()
        })
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let mut plane = self.plane.lock().expect("plane");
        let arguments = request.arguments.clone().unwrap_or_default();
        let result = match request.name.as_ref() {
            tool if tool == TOOL_HISTORY_UNDO.name => {
                let changed = plane.undo();
                self.text_result(json!({ "changed": changed }))
            }
            tool if tool == TOOL_HISTORY_REDO.name => {
                let changed = plane.redo();
                self.text_result(json!({ "changed": changed }))
            }
            tool if tool == TOOL_WORLD_STATE.name => self.text_result(plane.world_state()),
            tool if tool == TOOL_ACTIVITY_LOG.name => {
                let limit = arguments
                    .get("limit")
                    .and_then(Value::as_u64)
                    .map(|limit| usize::try_from(limit).unwrap_or(usize::MAX));
                self.text_result(activity_json(&plane, limit))
            }
            name => {
                if plane.registry().get(name).is_none() {
                    return Err(McpError::new(
                        ErrorCode::METHOD_NOT_FOUND,
                        format!("unknown tool '{name}'"),
                        None,
                    ));
                }
                let args_json = serde_json::to_string(&arguments)
                    .map_err(|error| McpError::internal_error(error.to_string(), None))?;
                let (result, outcomes) = plane.batch_execute(
                    &[BatchCommand {
                        tool: name.to_owned(),
                        args_json,
                    }],
                    true,
                );
                if result.fully_applied() {
                    self.text_result(batch_json(&result, &outcomes))
                } else {
                    self.refusal_result(batch_json(&result, &outcomes))
                }
            }
        };
        Ok(result.into())
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        let world_state = Resource::new(WORLD_STATE_URI, "world_state")
            .with_description("The live scene: name and every entity's components")
            .with_mime_type("application/json");
        let activity_log = Resource::new(ACTIVITY_LOG_URI, "activity_log")
            .with_description("Every control-plane call, oldest first")
            .with_mime_type("application/json");
        Ok(ListResourcesResult {
            resources: vec![world_state, activity_log],
            ..ListResourcesResult::default()
        })
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        let plane = self.plane.lock().expect("plane");
        let text = match request.uri.as_str() {
            WORLD_STATE_URI => plane.world_state().to_string(),
            ACTIVITY_LOG_URI => activity_json(&plane, None).to_string(),
            other => {
                return Err(McpError::invalid_params(
                    format!("unknown resource '{other}'"),
                    None,
                ));
            }
        };
        Ok(
            ReadResourceResult::new(vec![ResourceContents::TextResourceContents {
                uri: request.uri.clone(),
                mime_type: Some("application/json".to_owned()),
                text,
                meta: None,
            }])
            .into(),
        )
    }
}

/// The activity log (optionally truncated to the last `limit` entries) as
/// JSON, matching the in-process `activity/log` shape.
#[must_use]
fn activity_json(plane: &ControlPlane, limit: Option<usize>) -> Value {
    let entries: Vec<Value> = plane
        .activity()
        .iter()
        .map(|entry| {
            json!({
                "seq": entry.seq,
                "method": entry.method,
                "ok": entry.ok,
                "summary": entry.summary,
            })
        })
        .collect();
    let entries = match limit {
        Some(limit) => entries
            .into_iter()
            .rev()
            .take(limit)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect(),
        None => entries,
    };
    json!({ "entries": entries })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene_tools::TOOL_SPAWN_ENTITY;
    use rmcp::service::serve_client;
    use serde_json::json;

    /// Extract the payload JSON from a completed tool call result.
    fn payload_of(result: CallToolResult) -> (Value, Option<bool>) {
        let is_error = result.is_error;
        let text = match &result.content[0] {
            ContentBlock::Text(text) => text.text.as_str(),
            other => panic!("expected text content, got {other:?}"),
        };
        let payload: Value = serde_json::from_str(text).expect("payload json");
        (payload, is_error)
    }

    #[tokio::test]
    async fn an_mcp_client_discovers_and_drives_the_plane() {
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);

        let server_task = tokio::spawn(async move {
            let running = PlaneServer::with_scene_tools()
                .serve(server_io)
                .await
                .expect("server running");
            running.waiting().await.expect("server finished");
        });

        let client = serve_client((), client_io).await.expect("client running");

        // tools/list: the engine registry plus the control tools.
        let tools = client.list_tools(None).await.expect("list tools");
        let names: Vec<String> = tools
            .tools
            .iter()
            .map(|tool| tool.name.to_string())
            .collect();
        assert!(
            names.contains(&TOOL_SPAWN_ENTITY.name.to_string()),
            "{names:?}"
        );
        assert!(names.contains(&"history_undo".to_string()), "{names:?}");
        assert!(names.contains(&"world_state".to_string()), "{names:?}");

        // tools/call → one atomic command → one shared undo unit.
        let spawn = client
            .call_tool(
                CallToolRequestParams::new(TOOL_SPAWN_ENTITY.name).with_arguments(
                    json!({ "id": "hero", "components": { "hp": 42 } })
                        .as_object()
                        .expect("object")
                        .to_owned(),
                ),
            )
            .await
            .expect("spawn call");
        let (payload, is_error) = payload_of(spawn);
        assert_eq!(is_error, Some(false));
        assert_eq!(payload["applied"], 1);

        // Engine refusals are error RESULTS, protocol mistakes are errors.
        let duplicate = client
            .call_tool(
                CallToolRequestParams::new(TOOL_SPAWN_ENTITY.name)
                    .with_arguments(json!({ "id": "hero" }).as_object().expect("obj").to_owned()),
            )
            .await
            .expect("duplicate spawn still completes");
        let (_, is_error) = payload_of(duplicate);
        assert_eq!(is_error, Some(true));
        let unknown = client
            .call_tool(CallToolRequestParams::new("mystery"))
            .await;
        assert!(unknown.is_err(), "unknown tool is a protocol error");

        // resources/read → the live world state.
        let resources = client.list_resources(None).await.expect("list resources");
        assert_eq!(resources.resources.len(), 2);
        let world = client
            .read_resource(ReadResourceRequestParams::new(WORLD_STATE_URI))
            .await
            .expect("read world state");
        match &world.contents[0] {
            ResourceContents::TextResourceContents { text, .. } => {
                let state: Value = serde_json::from_str(text).expect("json");
                assert_eq!(state["name"], "main");
                assert_eq!(
                    state["entities"][0]["id"], "hero",
                    "the spawned entity is live"
                );
                assert_eq!(state["entities"][0]["components"]["hp"], 42.0);
            }
            other => panic!("unexpected contents {other:?}"),
        }

        // Shared undo through a control tool — one call, one unit, gone.
        let undo = client
            .call_tool(CallToolRequestParams::new("history_undo"))
            .await
            .expect("undo call");
        let (payload, _) = payload_of(undo);
        assert_eq!(payload["changed"], true);
        let world = client
            .read_resource(ReadResourceRequestParams::new(WORLD_STATE_URI))
            .await
            .expect("read world state after undo");
        match &world.contents[0] {
            ResourceContents::TextResourceContents { text, .. } => {
                let state: Value = serde_json::from_str(text).expect("json");
                assert_eq!(
                    state["entities"].as_array().expect("entities").len(),
                    0,
                    "the undo removed the spawned entity"
                );
            }
            other => panic!("unexpected contents {other:?}"),
        }

        // Close the client transport; the server finishes.
        drop(client);
        server_task.await.expect("server task");
    }
}
