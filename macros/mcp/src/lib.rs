//! Laravel for Rust's procedural macros for MCP servers.
//!
//! Use these macros through the `laravel` crate, which re-exports and documents them:
//! `#[laravel::mcp::server]`, `tool`, `prompt`, `resource`, `app`, and `input`.

mod input;
mod primitive;
mod server;

use laravel_rust_macro_support::{NoArguments, attribute};
use proc_macro::TokenStream;
use syn::{Attribute, Expr, ExprLit, Lit, Meta};

#[proc_macro_attribute]
pub fn server(args: TokenStream, input: TokenStream) -> TokenStream {
    attribute(
        args,
        input,
        "`#[mcp::server]` goes on a function such as `fn server(server: &mut Server)`",
        |NoArguments, function| server::expand(function),
    )
}

#[proc_macro_attribute]
pub fn tool(args: TokenStream, input: TokenStream) -> TokenStream {
    attribute(
        args,
        input,
        "`#[mcp::tool]` goes on an async function",
        |options, function| primitive::expand(primitive::Kind::Tool, options, function),
    )
}

#[proc_macro_attribute]
pub fn prompt(args: TokenStream, input: TokenStream) -> TokenStream {
    attribute(
        args,
        input,
        "`#[mcp::prompt]` goes on an async function",
        |options, function| primitive::expand(primitive::Kind::Prompt, options, function),
    )
}

#[proc_macro_attribute]
pub fn resource(args: TokenStream, input: TokenStream) -> TokenStream {
    attribute(
        args,
        input,
        "`#[mcp::resource(\"uri\")]` goes on an async function",
        |options, function| primitive::expand(primitive::Kind::Resource, options, function),
    )
}

#[proc_macro_attribute]
pub fn app(args: TokenStream, input: TokenStream) -> TokenStream {
    attribute(
        args,
        input,
        "`#[mcp::app(\"ui://..\")]` goes on an async function",
        |options, function| primitive::expand(primitive::Kind::App, options, function),
    )
}

#[proc_macro_attribute]
pub fn input(args: TokenStream, input: TokenStream) -> TokenStream {
    attribute(
        args,
        input,
        "`#[mcp::input]` goes on a struct with named fields",
        |NoArguments, item| input::expand(item),
    )
}

/// The doc comment's text, one line per `///`, trimmed.
pub(crate) fn documentation(attrs: &[Attribute]) -> String {
    let lines: Vec<String> = attrs
        .iter()
        .filter(|attribute| attribute.path().is_ident("doc"))
        .filter_map(|attribute| match &attribute.meta {
            Meta::NameValue(value) => match &value.value {
                Expr::Lit(ExprLit {
                    lit: Lit::Str(text), ..
                }) => Some(text.value().trim().to_owned()),
                _ => None,
            },
            _ => None,
        })
        .collect();

    lines.join("\n").trim().to_owned()
}

pub(crate) fn conditions(attrs: &[Attribute]) -> Vec<&Attribute> {
    attrs
        .iter()
        .filter(|attribute| attribute.path().is_ident("cfg"))
        .collect()
}
