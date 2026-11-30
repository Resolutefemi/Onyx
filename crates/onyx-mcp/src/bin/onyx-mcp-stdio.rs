//! The Onyx MCP stdio server: the transport an editor or agent host
//! attaches to (`docs/PRD.md` §16).
//!
//! ```text
//! cargo run -p onyx-mcp --bin onyx-mcp-stdio
//! ```
//!
//! Speaks MCP over stdin/stdout: `tools/list` (scene tools + control
//! tools), `tools/call` (atomic commands and undo/redo), `resources/read`
//! (`onyx://world/state`, `onyx://activity/log`).

use onyx_mcp::transport::PlaneServer;
use onyx_mcp::ControlPlane;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut plane = ControlPlane::with_scene("main");
    plane.register_scene_tools();
    PlaneServer::new(plane).serve_stdio().await
}
