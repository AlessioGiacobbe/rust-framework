//! Model Context Protocol servers, which let AI clients such as Claude, Cursor, and ChatGPT call
//! your application's tools, read its resources, and use its prompts.
//!
//! A server is a module. Its `#[mcp::server]` function configures it, and it owns every
//! `#[mcp::tool]`, `#[mcp::prompt]`, `#[mcp::resource]`, and `#[mcp::app]` function in that module
//! and the modules below it. A tool's parameters are its input, and doc comments are the
//! descriptions the model reads:
//!
//! ```no_run
//! use laravel::mcp::{self, Server};
//!
//! /// This server provides weather information and forecasts.
//! #[mcp::server]
//! pub fn server(server: &mut Server) {
//!     server.version("1.0.0");
//! }
//!
//! /// Fetches the current weather for a location.
//! #[mcp::tool(read_only)]
//! pub async fn current_weather(
//!     /// The location to get the weather for.
//!     #[validate(max_length(100))]
//!     location: String,
//! ) -> String {
//!     format!("It's sunny in {location}.")
//! }
//! ```
//!
//! Register servers in `src/routes/mcp.rs` with [`Servers`], through
//! [`McpRoutes::mcp`]. The [MCP guide](https://github.com/laravel/rust-framework/blob/0.x/docs/mcp.md)
//! covers resources, prompts, apps, skills, authentication, and testing.
//!
//! This module needs the `mcp` feature.

#[doc(inline)]
pub use laravel_mcp::mcp::*;
