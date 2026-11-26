//! Model Context Protocol servers, which let AI clients such as Claude, Cursor, and ChatGPT call
//! your application's tools, read its resources, and use its prompts.

mod app;
mod commands;
mod extract;
mod primitives;
mod registry;
mod request;
mod response;
mod schema;
mod server;
mod skills;

use std::sync::Arc;

pub use laravel_rust_mcp_macros::{app, input, prompt, resource, server, tool};
pub use rmcp::schemars;

pub use self::app::{AppMeta, Library, Permission, Visibility};
#[doc(hidden)]
pub use self::commands::register as __register_commands;
#[doc(hidden)]
pub use self::extract::{__App, __Bind, __BindModel, __BindValue, __extract, __input, __valid};
pub use self::extract::{Completes, Extracts, IntoOutcome};
pub use self::primitives::{Prompt, Resource, Tool};
#[doc(hidden)]
pub use self::registry::{__Primitive, __ServerRegistration};
pub use self::request::{Completion, Progress, Request};
#[doc(hidden)]
pub use self::response::__Read;
pub use self::response::{Blob, IntoContents, IntoMessages, IntoToolResult, Messages, Response, Structured};
#[doc(hidden)]
pub use self::schema::of as __schema;
#[doc(hidden)]
pub use self::server::{__TestServer, __Value, __check, __registry};
pub use self::server::{CacheScope, Icon, IntoPrompt, IntoResource, IntoTool, McpRoutes, Server, Servers, SkillEntry};

/// A function that identifies a server or a primitive, such as `weather::server` or
/// `weather::current_weather`.
pub trait Function<M>: Copy + Send + Sync + 'static {}

impl<F: Copy + Send + Sync + 'static> Function<()> for F {}

/// The path of a function item, such as `app::mcp::weather::server`, which identifies it.
pub(crate) fn path_of<F>(_: &F) -> &'static str {
    std::any::type_name::<F>()
}

pub(crate) fn module_of(path: &str) -> &str {
    path.rsplit_once("::").map_or("", |(module, _)| module)
}

pub(crate) fn within(module: &str, parent: &str) -> bool {
    module == parent || module.strip_prefix(parent).is_some_and(|rest| rest.starts_with("::"))
}

pub(crate) type Shared = Arc<server::Built>;
