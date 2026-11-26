//! The servers and primitives that the `#[mcp::..]` attributes register, and which server each
//! primitive belongs to.

use std::sync::OnceLock;

use super::primitives::{Prompt, Resource, Tool};
use super::server::Server;
use super::{module_of, within};
use crate::config::Config;

#[doc(hidden)]
#[derive(Debug)]
pub struct __ServerRegistration {
    pub path: fn() -> &'static str,
    pub instructions: &'static str,
    pub version: &'static str,
    pub configure: fn(&mut Server, &Config),
}
inventory::collect!(__ServerRegistration);

/// A function marked `#[mcp::tool]`, `#[mcp::prompt]`, `#[mcp::resource]`, or `#[mcp::app]`.
#[doc(hidden)]
#[derive(Debug)]
pub enum __Primitive {
    Tool(fn() -> Tool),
    Prompt(fn() -> Prompt),
    Resource(fn() -> Resource),
}
inventory::collect!(__Primitive);

#[derive(Debug, Clone)]
pub(crate) enum Discovered {
    Tool(Tool),
    Prompt(Prompt),
    Resource(Resource),
}

impl Discovered {
    pub(crate) fn path(&self) -> &'static str {
        match self {
            Self::Tool(tool) => tool.path,
            Self::Prompt(prompt) => prompt.path,
            Self::Resource(resource) => resource.path,
        }
        .expect("a discovered primitive knows its function")
    }
}

fn discovered() -> &'static [Discovered] {
    static DISCOVERED: OnceLock<Vec<Discovered>> = OnceLock::new();

    DISCOVERED.get_or_init(|| {
        let mut primitives: Vec<Discovered> = inventory::iter::<__Primitive>
            .into_iter()
            .map(|primitive| match primitive {
                __Primitive::Tool(build) => Discovered::Tool(build()),
                __Primitive::Prompt(build) => Discovered::Prompt(build()),
                __Primitive::Resource(build) => Discovered::Resource(build()),
            })
            .collect();
        primitives.sort_by_key(Discovered::path);
        primitives
    })
}

pub(crate) fn server(path: &str) -> Option<&'static __ServerRegistration> {
    inventory::iter::<__ServerRegistration>
        .into_iter()
        .find(|server| (server.path)() == path)
}

pub(crate) fn primitive(path: &str) -> Option<&'static Discovered> {
    discovered().iter().find(|primitive| primitive.path() == path)
}

pub(crate) fn tool(path: &str) -> Option<Tool> {
    match primitive(path)? {
        Discovered::Tool(tool) => Some(tool.clone()),
        _ => None,
    }
}

pub(crate) fn prompt(path: &str) -> Option<Prompt> {
    match primitive(path)? {
        Discovered::Prompt(prompt) => Some(prompt.clone()),
        _ => None,
    }
}

pub(crate) fn resource(path: &str) -> Option<Resource> {
    match primitive(path)? {
        Discovered::Resource(resource) => Some(resource.clone()),
        _ => None,
    }
}

/// The module of the server that owns a primitive in `module`: the server module that is the
/// longest prefix of it.
fn owner(module: &str) -> Option<&'static str> {
    inventory::iter::<__ServerRegistration>
        .into_iter()
        .map(|server| module_of((server.path)()))
        .filter(|server| within(module, server))
        .max_by_key(|server| server.len())
}

pub(crate) fn owned_by(module: &str) -> impl Iterator<Item = &'static Discovered> {
    discovered()
        .iter()
        .filter(move |primitive| owner(module_of(primitive.path())) == Some(module))
}

/// The primitives whose module has no server above it.
pub(crate) fn orphans() -> impl Iterator<Item = &'static Discovered> {
    discovered()
        .iter()
        .filter(|primitive| owner(module_of(primitive.path())).is_none())
}
