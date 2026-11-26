//! Part of Laravel for Rust: Model Context Protocol servers.
//!
//! This crate is internal. The `laravel-rust` package re-exports all of it, and applications depend
//! on that package. Its library is named `laravel`, as every crate of the framework is, so type
//! names and compiler errors read `laravel::…`.

extern crate self as laravel;

pub mod mcp;

#[doc(hidden)]
pub use laravel_console::console;
#[doc(hidden)]
pub use laravel_core::*;
#[doc(hidden)]
pub use laravel_http::auth;
#[doc(hidden)]
pub use laravel_http::axum;
#[doc(hidden)]
pub use laravel_http::broadcast;
#[doc(hidden)]
pub use laravel_http::cookie;
#[doc(hidden)]
pub use laravel_http::errors;
#[doc(hidden)]
pub use laravel_http::head;
#[doc(hidden)]
pub use laravel_http::http;
#[cfg(feature = "inertia")]
#[doc(hidden)]
pub use laravel_http::inertia;
#[doc(hidden)]
pub use laravel_http::routing;
#[doc(hidden)]
pub use laravel_http::session;
#[doc(hidden)]
pub use laravel_http::storage;
#[doc(hidden)]
pub use laravel_http::url;
#[doc(hidden)]
pub use laravel_http::validation;
#[doc(hidden)]
pub use laravel_http::view;
