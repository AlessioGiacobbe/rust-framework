//! `mcp:list`, `mcp:start`, and `mcp:inspector`.

use crate::Result;
use crate::console::{Commands, Console, clap};

use super::server::{Registry, serve_stdio, summary};

#[doc(hidden)]
pub fn register(commands: &mut Commands) {
    commands.add::<List>().add::<Start>().add::<Inspector>();
}

/// List the MCP servers with their tools, prompts, resources, apps, and skills.
#[derive(clap::Parser)]
#[command(name = "mcp:list")]
struct List;

#[crate::console::command]
impl List {
    async fn handle(self, console: &mut Console) -> Result<u8> {
        let registry = Registry::current("mcp:list");
        let servers = registry.servers();
        if servers.is_empty() {
            console.info("No MCP servers are registered. Register them in `src/routes/mcp.rs`.");
            return Ok(0);
        }
        let config = crate::config();
        let mut status = 0;
        for (handle, server, web) in servers {
            let transport = if web {
                format!("POST {handle}")
            } else {
                format!("mcp:start {handle}")
            };
            match summary(&registry, server, &config) {
                Ok(summary) => {
                    console.info(format!("{} ({transport}) — {server}", summary.name));
                    let rows = [
                        ("Tools", summary.tools),
                        ("Prompts", summary.prompts),
                        ("Resources", summary.resources),
                        ("Apps", summary.apps),
                        ("Skills", summary.skills),
                    ]
                    .into_iter()
                    .filter(|(_, names)| !names.is_empty())
                    .map(|(kind, names)| [kind.to_owned(), names.join(", ")]);
                    console.table(["Kind", "Names"], rows);
                    if summary.dynamic {
                        console.line("Some primitives are added for each request, so they aren't listed.");
                    }
                }
                Err(problems) => {
                    console.error(format!("{server} ({transport}) is invalid:\n{problems}"));
                    status = 1;
                }
            }
        }

        Ok(status)
    }
}

/// Serve a local MCP server over stdio.
#[derive(clap::Parser)]
#[command(name = "mcp:start")]
struct Start {
    /// The server's name in `servers.local(..)`.
    handle: String,
}

#[crate::console::command(long_running)]
impl Start {
    async fn handle(self) -> Result<()> {
        let server = Registry::current("mcp:start")
            .servers()
            .into_iter()
            .find(|(name, _, web)| !web && *name == self.handle)
            .map(|(_, server, _)| server)
            .ok_or_else(|| crate::error::fail(format!("no local MCP server is named `{}`", self.handle)))?;

        serve_stdio(server).await
    }
}

/// Open the MCP Inspector for a server, by its local name or its web path.
#[derive(clap::Parser)]
#[command(name = "mcp:inspector")]
struct Inspector {
    /// A local server's name or a web server's path. Optional when there is one server.
    handle: Option<String>,
}

#[crate::console::command(long_running)]
impl Inspector {
    async fn handle(self, console: &mut Console) -> Result<u8> {
        let servers = Registry::current("mcp:inspector").servers();
        let (handle, _, web) = match &self.handle {
            Some(handle) => servers
                .into_iter()
                .find(|(registered, _, _)| registered == handle)
                .ok_or_else(|| crate::error::fail(format!("no MCP server is registered as `{handle}`")))?,
            None if servers.len() == 1 => servers.into_iter().next().expect("one server"),
            None => {
                return Err(crate::error::fail(
                    "name the server to inspect, by its local name or its web path",
                ));
            }
        };
        let server = if web {
            let url = format!("{}{handle}", crate::config().app.url.trim_end_matches('/'));
            serde_json::json!({ "type": "streamable-http", "url": url })
        } else {
            let program = std::env::current_exe()?;
            serde_json::json!({ "command": program, "args": ["mcp:start", handle] })
        };
        let mut file = tempfile::Builder::new()
            .prefix("laravel-mcp-inspector-")
            .suffix(".json")
            .tempfile()?;
        std::io::Write::write_all(
            &mut file,
            &serde_json::to_vec_pretty(&serde_json::json!({ "mcpServers": { "laravel": server } }))?,
        )?;
        console.info(format!("Starting the MCP Inspector for `{handle}`..."));
        let status = tokio::process::Command::new("npx")
            .args(["@modelcontextprotocol/inspector", "--config"])
            .arg(file.path())
            .args(["--server", "laravel"])
            .status()
            .await;
        let status = status.map_err(|error| crate::error::fail(format!("`npx` couldn't run: {error}")))?;

        Ok(u8::try_from(status.code().unwrap_or(1)).unwrap_or(1))
    }
}
