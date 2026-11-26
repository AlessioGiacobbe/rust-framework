# MCP

- [Introduction](#introduction)
- [Installation](#installation)
- [Defining servers](#defining-servers)
- [Registering servers](#registering-servers)
    - [Authentication](#authentication)
- [Tools](#tools)
    - [Input](#tool-input)
    - [Results](#tool-results)
    - [Progress](#progress)
    - [Conditional tools](#conditional-tools)
    - [Dynamic tools](#dynamic-tools)
- [Prompts](#prompts)
- [Resources](#resources)
- [Completion](#completion)
- [Apps](#apps)
- [Skills](#skills)
- [Request data](#request-data)
- [Checks at boot](#checks-at-boot)
- [Console commands](#console-commands)
- [Testing](#testing)

<a name="introduction"></a>
## Introduction

The [Model Context Protocol](https://modelcontextprotocol.io) lets AI clients such as Claude, Cursor, and ChatGPT call your application's tools, read its resources, and use its prompts. Laravel serves MCP servers over Streamable HTTP and stdio, built on the official Rust SDK, `rmcp`.

A server is a module. Its `#[mcp::server]` function configures it, and it owns every tool, prompt, resource, and app in that module and the modules below it. A tool is an async function: its parameters are its input, and its doc comments are the descriptions the model reads.

<a name="installation"></a>
## Installation

Enable the `mcp` feature:

```toml
laravel-rust = { version = "0.1", features = ["mcp"] }
```

<a name="defining-servers"></a>
## Defining servers

Put each server in its own module under `src/mcp/`:

```rust
// src/mcp/weather.rs
use laravel::mcp::{self, Server};

/// This server provides weather information and forecasts.
#[mcp::server]
pub fn server(server: &mut Server) {
    server.name("Weather Server").version("1.0.0");
}

/// Fetches the current weather for a location.
#[mcp::tool(read_only)]
pub async fn current_weather(
    /// The location to get the weather for.
    #[validate(max_length(100))]
    location: String,
) -> String {
    format!("It's sunny in {location}.")
}
```

The server function's doc comment is the server's instructions. The name defaults to the module's name in words, and the version defaults to the crate's version. The server function may also take `&Config`.

| Method | Purpose |
| --- | --- |
| `name`, `title`, `version`, `instructions` | What clients see about the server |
| `tool(f)`, `prompt(f)`, `resource(f)` | Add a primitive from another module, or one built at runtime |
| `without(f)` | Remove a primitive that discovery found |
| `per_page(15)` | Page size of the list methods |
| `cache("tools/list", 30.seconds(), CacheScope::Public)` | Cache hints for clients |
| `icon(Icon::new("mcp/server.png"))` | An icon |
| `method("custom/method", handler)` | Answer a custom JSON-RPC method |

<a name="registering-servers"></a>
## Registering servers

Primitives are discovered, but servers are exposed only where you say. Register them in `src/routes/mcp.rs`:

```rust
// src/routes/mcp.rs
use laravel::mcp::Servers;

use crate::mcp::weather;

pub fn routes(servers: &mut Servers) {
    servers.web("/mcp/weather", weather::server);
    servers.local("weather", weather::server); // laravel mcp:start weather
}
```

```rust
// src/app.rs
use laravel::mcp::McpRoutes;

.with_routing(|routing, _| {
    routing.web(routes::web::routes).mcp(routes::mcp::routes);
})
```

`servers.web` adds `POST`, `GET`, and `DELETE` routes without a middleware group, so no session or CSRF protection runs. Servers are stateless and answer with JSON, upgrading to Server-Sent Events when a tool reports progress. A browser may call a server only from the application's own origin or localhost, and a request's `Host` must be the application's or localhost's, which stops DNS rebinding attacks. The `mcp` config section allows more:

| Variable | Default | Allows |
| --- | --- | --- |
| `MCP_ALLOWED_ORIGINS` | | More origins, separated by commas, or `*` for any. An origin without a port gets its scheme's default |
| `MCP_ALLOWED_HOSTS` | | More `Host` values, separated by commas, or `*` for any |

<a name="authentication"></a>
### Authentication

Add a guard to the route `servers.web` returns. API tokens are supported. OAuth isn't.

```rust
servers
    .web("/mcp/weather", weather::server)
    .middleware(Authenticate::via::<ApiTokens>());
```

A `401` response carries `WWW-Authenticate: Bearer realm="mcp"`. Tools take `Auth<User>` and `Authenticated<User>` as route handlers do.

<a name="tools"></a>
## Tools

<a name="tool-input"></a>
### Input

A tool's plain parameters become its input. Their doc comments describe them, and `#[validate(..)]` and `#[serde(..)]` work as they do on a form's fields. An `Option` is optional, and an enum that derives `JsonSchema` and [`Enum`](validation.md) limits the argument to its variants. Extractors, such as `Inject<T>`, `Section<T>`, `Auth<User>`, `Authenticated<User>`, `Progress`, and `mcp::Request`, and an `Option` of one, aren't part of the input. Take owned types, such as `String` instead of `&str`. Mark any other extractor, such as your own or a type alias, with `#[extract]`:

```rust
#[mcp::tool]
pub async fn usage(#[extract] tenant: CurrentTenant, month: u8) -> String {
    tenant.usage(month).await
}
```

The name is the function's name in kebab case, such as `current-weather`. The attribute takes `name`, `title`, `read_only`, `destructive`, `idempotent`, `open_world`, `meta`, `when`, `renders`, and `visible_to`.

For larger input, take one `Valid<T>` of an `#[mcp::input]` struct, which derives `Deserialize`, `Validate`, and `JsonSchema`:

```rust
#[mcp::input]
pub struct Import {
    /// The files to import.
    #[validate(required)]
    pub files: Vec<String>,
}

/// Imports weather reports.
#[mcp::tool]
pub async fn import(Valid(input): Valid<Import>) -> laravel::Result<String> {
    // ...
}
```

A tool takes plain parameters or one `Valid<T>`, not both. Invalid input returns an `isError` result that lists the errors. Other errors return "An internal server error occurred.", or the real message when `APP_DEBUG` is on.

<a name="tool-results"></a>
### Results

| Return type | Result |
| --- | --- |
| `String`, `&'static str` | Text |
| `mcp::Response::error(..)` | An `isError` result |
| `Structured<T>` | Structured content, with the `outputSchema` from `T: JsonSchema` |
| `mcp::Response::image(..)`, `audio(..)`, `from_storage(..)` | Images and audio |
| `mcp::Response::resource_link(city, &paris)` | A link to a resource of the server |
| `Vec<mcp::Response>` | Several pieces of content |

Any of them may be wrapped in `laravel::Result`. `.meta(..)` sets a content item's `_meta`, and `.structured(..)` adds structured content beside text.

<a name="progress"></a>
### Progress

```rust
#[mcp::tool]
pub async fn import(files: Vec<String>, progress: Progress) -> laravel::Result<String> {
    for (index, file) in files.iter().enumerate() {
        progress.report(index + 1, files.len(), format!("Importing {file}...")).await?;
    }
    Ok("Imported.".to_owned())
}
```

`progress.notify(method, params)` sends any other notification. `report` does nothing when the client sent no progress token. When the client cancels, the tool's future is dropped.

<a name="conditional-tools"></a>
### Conditional tools

`when` names an async function whose arguments are extractors. A hidden tool isn't listed, and calling it returns `-32602`.

```rust
#[mcp::tool(when = subscribed)]
pub async fn historical_weather(location: String) -> String { /* ... */ }

async fn subscribed(auth: Auth<User>) -> laravel::Result<bool> {
    Ok(auth.user().await?.is_some_and(|user| user.subscribed))
}
```

At boot, use `server.without(f)` and `server.tool(f)` in the server function. At compile time, use `#[cfg(..)]`.

<a name="dynamic-tools"></a>
### Dynamic tools

Build tools at runtime with `Tool::new`. Add them in the server function, or return them for each request from a provider:

```rust
#[mcp::server]
pub fn server(server: &mut Server) {
    server.tools_from(saved_reports);
}

async fn saved_reports(Authenticated(user): Authenticated<User>) -> laravel::Result<Vec<Tool>> {
    Ok(user.reports().await?.into_iter().map(|report| {
        Tool::new(format!("run-report-{}", report.id))
            .description(format!("Runs the report \"{}\".", report.name))
            .input(report.input_schema.clone())
            .handle(move |input: Value| run_report(report.id, input))
    }).collect())
}
```

`Prompt::new`, `Resource::new`, `prompts_from`, and `resources_from` work the same way.

<a name="prompts"></a>
## Prompts

```rust
/// Explains the weather in a chosen tone.
#[mcp::prompt]
pub async fn describe_weather(
    /// The tone to use.
    tone: String,
) -> Messages {
    Messages::new()
        .assistant(format!("You are a weather assistant. Use a {tone} tone."))
        .user("What is the weather like in New York City?")
}
```

The parameters are the prompt's arguments, and they're validated. A failure returns `-32602`.

<a name="resources"></a>
## Resources

```rust
/// Our house rules for describing weather.
#[mcp::resource("weather://guidelines", mime_type = "text/markdown", audience = [User], priority = 0.9)]
pub async fn guidelines(weather: Inject<WeatherRepository>) -> laravel::Result<String> {
    weather.guidelines().await
}

/// What we know about one city.
#[mcp::resource("weather://cities/{city}")]
pub async fn city(city: City) -> Json<City> {
    Json(city)
}
```

The URI is required. A `{variable}` makes the resource a template, and binds the parameter of the same name: a `RouteModel` is found by its key, or by another column with `{post:slug}`, and other types are parsed. A resource returns `String`, `Json<T>`, `Blob`, or `mcp::Response`. An unknown URI returns `-32602`, or `-32002` to a client older than protocol version 2026-07-28.

<a name="completion"></a>
## Completion

An enum argument of a prompt completes with its variants. For other arguments, name a function with `#[complete(..)]`:

```rust
#[mcp::prompt]
pub async fn translate(#[complete(languages)] language: String) -> Messages { /* ... */ }

async fn languages(value: String) -> Completion {
    Completion::matching(["french", "german", "hindi"], &value)
}
```

The `completions` capability is advertised when any primitive completes.

<a name="apps"></a>
## Apps

An app is an HTML page that the client renders in a sandboxed frame:

```rust
/// An interactive weather dashboard.
#[mcp::app("ui://weather/dashboard", connect_domains = ["https://api.weather.com"], libraries = [Tailwind])]
pub async fn dashboard() -> View {
    view("mcp.weather-dashboard", data! { title => "Weather" })
}

/// Shows the weather dashboard.
#[mcp::tool(renders = dashboard)]
pub async fn show_dashboard() -> &'static str {
    "Weather dashboard loaded."
}
```

A view extends the `laravel::mcp.app` layout, which loads the client SDK and the app's libraries from the `mcp_head` variable, and has `head` and `body` blocks. The page calls `createMcpApp(async (app) => ..)` and `app.callServerTool(..)`. `visible_to = [App]` hides a tool from the model. `renders` must name an app, or the tool doesn't compile.

The attribute also takes `resource_domains`, `frame_domains`, `base_uri_domains`, `permissions`, `prefers_border`, and `domain`.

<a name="skills"></a>
## Skills

A skill is a directory with a `SKILL.md`. Register skills in the server function, relative to `resources/`:

```rust
#[mcp::server]
pub fn server(server: &mut Server) {
    server.skills("skills/weather");
    server.skill("skills/release-checklist").when(can_prepare_releases);
}
```

Skills are served through `skills/list`, `skills/get`, `resources/read`, and `resources/directory/read`. A skill that doesn't load stops the application at boot. When `APP_DEBUG` is on, each request reads the skill directories again, so edits show without a restart.

<a name="request-data"></a>
## Request data

Take `mcp::Request` for the request's `_meta`, the URI being read, the HTTP headers, and `client_supports("sampling.tools")`.

<a name="checks-at-boot"></a>
## Checks at boot

A server advertises only the capabilities of the primitives it registers. The application doesn't start when a primitive's name is empty, two primitives of a server share a name or URI, a primitive belongs to no server, a tool's input isn't an object, a tool renders an app outside its server, or a skill doesn't load.

<a name="console-commands"></a>
## Console commands

```shell
laravel mcp:list                 # every server with its tools, prompts, resources, apps, and skills
laravel mcp:start weather        # serve a local server over stdio
laravel mcp:inspector weather    # open the MCP Inspector
```

<a name="testing"></a>
## Testing

Tests call a server in memory through rmcp, as a client would over stdio, naming primitives by their function:

```rust
use laravel::testing::prelude::*;

#[laravel::test]
async fn reports_the_weather(app: Application) {
    let server = app.mcp(weather::server);

    server
        .tool(weather::current_weather, json!({ "location": "NYC" }))
        .await
        .assert_ok()
        .assert_see("NYC");
    server.tool(weather::current_weather, json!({})).await.assert_has_errors(["location"]);
    server.tools().await.assert_registered(weather::current_weather);
    server.resource(weather::city, "paris").await.assert_see("paris");
    server.completion(weather::translate, "language", "fr").await.assert_completions(["french"]);
}
```

`acting_as(&user)`, `header(name, value)`, and `with_client_capabilities(..)` set up the caller. `tools()`, `prompts()`, `resources()`, and `skills()` gather every page. Responses also have `assert_structured_json`, `assert_sent_progress`, `assert_sent_notification`, `assert_error_code`, `assert_listed`, and `assert_renders`.
