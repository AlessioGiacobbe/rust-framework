//! Calling an MCP server's tools, prompts, and resources in tests, through rmcp in memory.

use std::panic::Location;

use serde::Serialize;
use serde_json::{Value, json};

use super::json::{Match, difference, pretty};
use crate::Application;
use crate::mcp::{__TestServer, Function};
use crate::url::RouteParams;

/// Calls an application's MCP servers in tests.
///
/// ```no_run
/// use laravel::testing::prelude::*;
/// # mod weather {
/// #     use laravel::mcp;
/// #     #[mcp::server] pub fn server(server: &mut mcp::Server) {}
/// #     /// Weather.
/// #     #[mcp::tool] pub async fn current_weather(location: String) -> String { location }
/// # }
///
/// # async fn test(app: Application) {
/// app.mcp(weather::server)
///     .tool(weather::current_weather, json!({ "location": "NYC" }))
///     .await
///     .assert_ok()
///     .assert_see("NYC");
/// # }
/// ```
pub trait InteractsWithMcp {
    /// A client of the server whose `#[mcp::server]` function is `server`.
    fn mcp<F: Function<M>, M>(&self, server: F) -> TestMcp;
}

impl InteractsWithMcp for Application {
    fn mcp<F: Function<M>, M>(&self, server: F) -> TestMcp {
        TestMcp {
            app: self.clone(),
            server: __TestServer::path_of(server),
            extensions: http::Extensions::new(),
            headers: http::HeaderMap::new(),
            capabilities: json!({}),
        }
    }
}

/// A test client of one MCP server. Each call is a JSON-RPC message that rmcp answers in memory,
/// as it answers a real client, with a `progressToken`, so progress notifications are recorded.
#[derive(Debug, Clone)]
pub struct TestMcp {
    app: Application,
    server: &'static str,
    extensions: http::Extensions,
    headers: http::HeaderMap,
    capabilities: Value,
}

impl TestMcp {
    /// Calls the server as `user`, as an authentication guard would have signed them in.
    #[must_use]
    pub fn acting_as<U: crate::auth::Authenticatable>(mut self, user: &U) -> Self {
        crate::auth::RequestUser::insert(&mut self.extensions, user.clone());
        self
    }

    /// Sends `name: value` with each request, as an HTTP client would.
    ///
    /// # Panics
    ///
    /// Panics when the name or value isn't a valid header.
    #[must_use]
    pub fn header(mut self, name: &str, value: impl AsRef<str>) -> Self {
        let value = value.as_ref();
        let name = http::HeaderName::try_from(name)
            .unwrap_or_else(|error| panic!("the MCP test header name `{name}` is invalid: {error}"));
        let value = http::HeaderValue::try_from(value)
            .unwrap_or_else(|error| panic!("the MCP test header `{name}` value `{value}` is invalid: {error}"));
        self.headers.insert(name, value);
        self
    }

    /// Calls the server as a client that declares these capabilities, such as
    /// `json!({ "sampling": { "tools": {} } })`.
    #[must_use]
    pub fn with_client_capabilities(mut self, capabilities: Value) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// Sends `tools/call` for `tool`.
    ///
    /// # Panics
    ///
    /// Panics when `tool` isn't an `#[mcp::tool]` function of the server.
    #[track_caller]
    pub fn tool<F: Function<M>, M>(&self, tool: F, arguments: Value) -> impl Future<Output = TestMcpResponse> + '_ {
        let path = __TestServer::path_of(tool);
        let location = Location::caller();
        async move {
            let server = self.server(location).await;
            let name = server
                .tool_name(path)
                .unwrap_or_else(|| panic!("`{path}` isn't an `#[mcp::tool]` function\n\nat {location}"));
            self.call_on(
                server,
                "tools/call",
                json!({ "name": name, "arguments": arguments }),
                location,
            )
            .await
        }
    }

    /// Calls the tool named `name`, such as a dynamic tool.
    #[track_caller]
    #[expect(clippy::needless_pass_by_value, reason = "takes its arguments as `tool` does")]
    pub fn tool_named(&self, name: &str, arguments: Value) -> impl Future<Output = TestMcpResponse> + '_ {
        self.call("tools/call", json!({ "name": name, "arguments": arguments }))
    }

    /// Sends `prompts/get` for `prompt`.
    ///
    /// # Panics
    ///
    /// Panics when `prompt` isn't an `#[mcp::prompt]` function of the server.
    #[track_caller]
    pub fn prompt<F: Function<M>, M>(&self, prompt: F, arguments: Value) -> impl Future<Output = TestMcpResponse> + '_ {
        let path = __TestServer::path_of(prompt);
        let location = Location::caller();
        async move {
            let server = self.server(location).await;
            let name = server
                .prompt_name(path)
                .unwrap_or_else(|| panic!("`{path}` isn't an `#[mcp::prompt]` function\n\nat {location}"));
            self.call_on(
                server,
                "prompts/get",
                json!({ "name": name, "arguments": arguments }),
                location,
            )
            .await
        }
    }

    /// Reads the `#[mcp::resource]` or `#[mcp::app]` function `resource`, with `params` filling
    /// its URI template as [`url::route`](crate::url::route) fills a route's parameters.
    ///
    /// # Panics
    ///
    /// Panics when `resource` isn't a resource of the server, or `params` don't fill its URI template.
    #[track_caller]
    pub fn resource<'a, F: Function<M>, M>(
        &'a self,
        resource: F,
        params: impl RouteParams + 'a,
    ) -> impl Future<Output = TestMcpResponse> + 'a {
        let path = __TestServer::path_of(resource);
        let location = Location::caller();
        async move {
            let server = self.server(location).await;
            let uri = server
                .resource_uri(path, params)
                .unwrap_or_else(|error| panic!("{error}\n\nat {location}"));
            self.call_on(server, "resources/read", json!({ "uri": uri }), location)
                .await
        }
    }

    /// Sends `resources/read` for `uri`, such as a dynamic resource's.
    #[track_caller]
    pub fn read(&self, uri: &str) -> impl Future<Output = TestMcpResponse> + '_ {
        self.call("resources/read", json!({ "uri": uri }))
    }

    /// Completes `argument` of the `#[mcp::prompt]` function `prompt`, as typed so far.
    ///
    /// # Panics
    ///
    /// Panics when `prompt` isn't an `#[mcp::prompt]` function of the server.
    #[track_caller]
    pub fn completion<F: Function<M>, M>(
        &self,
        prompt: F,
        argument: &str,
        value: &str,
    ) -> impl Future<Output = TestMcpResponse> + '_ {
        let path = __TestServer::path_of(prompt);
        let location = Location::caller();
        let params = json!({ "name": argument, "value": value });
        async move {
            let server = self.server(location).await;
            let name = server
                .prompt_name(path)
                .unwrap_or_else(|| panic!("`{path}` isn't an `#[mcp::prompt]` function\n\nat {location}"));
            let request = json!({ "ref": { "type": "ref/prompt", "name": name }, "argument": params });
            self.call_on(server, "completion/complete", request, location).await
        }
    }

    /// Lists the tools this caller sees, on every page.
    #[track_caller]
    pub fn tools(&self) -> impl Future<Output = TestMcpResponse> + '_ {
        self.list("tools/list", "tools", Location::caller())
    }

    /// Lists the prompts this caller sees, on every page.
    #[track_caller]
    pub fn prompts(&self) -> impl Future<Output = TestMcpResponse> + '_ {
        self.list("prompts/list", "prompts", Location::caller())
    }

    /// Lists the resources this caller sees, on every page.
    #[track_caller]
    pub fn resources(&self) -> impl Future<Output = TestMcpResponse> + '_ {
        self.list("resources/list", "resources", Location::caller())
    }

    /// Lists the skills this caller sees, on every page.
    #[track_caller]
    pub fn skills(&self) -> impl Future<Output = TestMcpResponse> + '_ {
        self.list("skills/list", "skills", Location::caller())
    }

    /// Reads the `SKILL.md` of the skill at `path`, such as `release-checklist`.
    #[track_caller]
    pub fn skill(&self, path: &str) -> impl Future<Output = TestMcpResponse> + '_ {
        self.call("resources/read", json!({ "uri": format!("skill://{path}/SKILL.md") }))
    }

    /// Sends any request, such as a custom method.
    #[track_caller]
    pub fn call(&self, method: &str, params: Value) -> impl Future<Output = TestMcpResponse> + '_ {
        let location = Location::caller();
        let method = method.to_owned();
        async move { self.call_at(&method, params, location).await }
    }

    async fn server(&self, location: &Location<'_>) -> __TestServer {
        if let Err(error) = self.app.boot().await {
            panic!("the application failed to boot: {error}\n\nat {location}");
        }
        let path = self.server;
        self.app
            .scope(async move || __TestServer::of(path))
            .await
            .unwrap_or_else(|problems| panic!("the MCP server `{path}` is invalid:\n{problems}\n\nat {location}"))
    }

    /// Follows `nextCursor` and gathers every page's `key` into the first page.
    async fn list(&self, method: &str, key: &str, location: &'static Location<'static>) -> TestMcpResponse {
        let server = self.server(location).await;
        let mut response = self.call_on(server.clone(), method, json!({}), location).await;
        let mut cursor = next_cursor(&mut response.result);
        while let Some(next) = cursor {
            let mut page = self
                .call_on(server.clone(), method, json!({ "cursor": next }), location)
                .await;
            cursor = next_cursor(&mut page.result);
            match (&mut response.result, page.result) {
                (Ok(all), Ok(page)) => {
                    if let (Some(all), Some(items)) = (all[key].as_array_mut(), page[key].as_array()) {
                        all.extend(items.iter().cloned());
                    }
                }
                (all, Err(error)) => *all = Err(error),
                (Err(_), Ok(_)) => break,
            }
        }

        response
    }

    async fn call_at(&self, method: &str, params: Value, location: &'static Location<'static>) -> TestMcpResponse {
        let server = self.server(location).await;
        self.call_on(server, method, params, location).await
    }

    async fn call_on(
        &self,
        server: __TestServer,
        method: &str,
        params: Value,
        location: &'static Location<'static>,
    ) -> TestMcpResponse {
        let (mut parts, ()) = http::Request::new(()).into_parts();
        parts.extensions.extend(self.extensions.clone());
        parts.headers.clone_from(&self.headers);
        let meta = json!({
            "progressToken": "test",
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": self.capabilities,
        });
        let handler = server.clone();
        let method_name = method.to_owned();
        let (result, notifications) = self
            .app
            .scope(async move || handler.call(&method_name, params, meta, parts).await)
            .await;

        TestMcpResponse {
            server,
            method: method.to_owned(),
            result,
            notifications,
            location,
        }
    }
}

fn next_cursor(result: &mut Result<Value, Value>) -> Option<Value> {
    result.as_mut().ok()?.as_object_mut()?.remove("nextCursor")
}

/// The answer to one MCP request, with assertions.
#[derive(Debug)]
pub struct TestMcpResponse {
    server: __TestServer,
    method: String,
    /// The JSON-RPC result, or the JSON-RPC error object.
    result: Result<Value, Value>,
    notifications: Vec<Value>,
    location: &'static Location<'static>,
}

impl TestMcpResponse {
    /// The JSON result, or `None` when the server answered with a JSON-RPC error.
    #[must_use]
    pub fn result(&self) -> Option<&Value> {
        self.result.as_ref().ok()
    }

    /// The notifications the handler sent, each with its `method` and `params`.
    #[must_use]
    pub fn notifications(&self) -> &[Value] {
        &self.notifications
    }

    #[track_caller]
    fn value(&self) -> &Value {
        match &self.result {
            Ok(value) => value,
            Err(error) => panic!("`{}` failed with {error}\n\nat {}", self.method, self.location),
        }
    }

    /// Every piece of text in the result: tool content, resource contents, and prompt messages.
    fn texts(&self) -> Vec<String> {
        let Ok(value) = &self.result else {
            return Vec::new();
        };
        let mut texts = Vec::new();
        for block in value["content"].as_array().into_iter().flatten() {
            texts.extend(block["text"].as_str().map(str::to_owned));
            texts.extend(block["resource"]["text"].as_str().map(str::to_owned));
        }
        for contents in value["contents"].as_array().into_iter().flatten() {
            texts.extend(contents["text"].as_str().map(str::to_owned));
        }
        for message in value["messages"].as_array().into_iter().flatten() {
            texts.extend(message["content"]["text"].as_str().map(str::to_owned));
            texts.extend(message["content"]["resource"]["text"].as_str().map(str::to_owned));
        }

        texts
    }

    fn is_error(&self) -> bool {
        self.result
            .as_ref()
            .map_or(true, |value| value["isError"] == json!(true))
    }

    /// Asserts that the request succeeded and, for a tool, that the result isn't an error.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_ok(&self) -> &Self {
        if self.is_error() {
            panic!(
                "expected `{}` to succeed, but it failed: {}\n\nat {}",
                self.method,
                self.describe(),
                self.location
            );
        }
        self
    }

    /// Asserts that the result's text contains `text`.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_see(&self, text: &str) -> &Self {
        if !self.texts().iter().any(|candidate| candidate.contains(text)) {
            panic!(
                "expected the result to contain `{text}`, but it's {}\n\nat {}",
                self.describe(),
                self.location
            );
        }
        self
    }

    /// Asserts that the result's text doesn't contain `text`.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_dont_see(&self, text: &str) -> &Self {
        if self.texts().iter().any(|candidate| candidate.contains(text)) {
            panic!(
                "expected the result not to contain `{text}`, but it's {}\n\nat {}",
                self.describe(),
                self.location
            );
        }
        self
    }

    /// Asserts that the request failed, as a tool error or a JSON-RPC error, with a message that
    /// names each of `fields`.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_has_errors<'a>(&self, fields: impl IntoIterator<Item = &'a str>) -> &Self {
        if !self.is_error() {
            panic!(
                "expected `{}` to fail, but it succeeded: {}\n\nat {}",
                self.method,
                self.describe(),
                self.location
            );
        }
        let message = match &self.result {
            Ok(_) => self.texts().join("\n"),
            Err(error) => error["message"].as_str().unwrap_or_default().to_owned(),
        };
        for field in fields {
            let words = field.replace('_', " ");
            if !message.contains(field) && !message.contains(&words) {
                panic!(
                    "expected the errors to name `{field}`, but they're:\n{message}\n\nat {}",
                    self.location
                );
            }
        }
        self
    }

    /// Asserts that the server answered with the JSON-RPC error `code`, such as `-32602`.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_error_code(&self, code: i32) -> &Self {
        match &self.result {
            Err(error) if error["code"] == code => self,
            _ => panic!(
                "expected the error code {code}, but the answer is {}\n\nat {}",
                self.describe(),
                self.location
            ),
        }
    }

    /// Asserts that the tool's structured content contains `expected`, as
    /// [`assert_json`](super::TestResponse::assert_json) matches a body.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_structured_json(&self, expected: impl Serialize) -> &Self {
        let expected = serde_json::to_value(expected).expect("the expected JSON should serialize");
        let actual = &self.value()["structuredContent"];
        if let Some(problem) = difference(actual, &expected, "", Match::Contains) {
            panic!(
                "expected the structured content to contain:\n{}\n\nbut {problem}, in:\n{}\n\nat {}",
                pretty(&expected),
                pretty(actual),
                self.location
            );
        }
        self
    }

    /// Asserts that the handler sent a notification with `method`.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_sent_notification(&self, method: &str) -> &Self {
        if !self
            .notifications
            .iter()
            .any(|notification| notification["method"] == method)
        {
            panic!(
                "expected a `{method}` notification, but the handler sent:\n{}\n\nat {}",
                pretty(&self.notifications),
                self.location
            );
        }
        self
    }

    /// Asserts that the handler reported `progress` of `total`, with `message`.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_sent_progress(&self, progress: usize, total: usize, message: &str) -> &Self {
        let sent = self.notifications.iter().any(|notification| {
            let params = &notification["params"];
            notification["method"] == "notifications/progress"
                && params["progress"].as_f64() == Some(progress as f64)
                && params["total"].as_f64() == Some(total as f64)
                && params["message"] == message
        });
        if !sent {
            panic!(
                "expected progress {progress}/{total} \"{message}\", but the handler sent:\n{}\n\nat {}",
                pretty(&self.notifications),
                self.location
            );
        }
        self
    }

    fn listed(&self) -> Vec<String> {
        let value = self.value();
        ["tools", "prompts", "resources", "skills"]
            .iter()
            .flat_map(|key| value[*key].as_array().into_iter().flatten())
            .filter_map(|item| {
                item["name"]
                    .as_str()
                    .or_else(|| item["frontmatter"]["name"].as_str())
                    .or_else(|| item["uri"].as_str())
                    .map(str::to_owned)
            })
            .collect()
    }

    fn name_of(&self, path: &str) -> String {
        self.server
            .tool_name(path)
            .or_else(|| self.server.prompt_name(path))
            .unwrap_or_else(|| {
                panic!(
                    "`{path}` isn't an `#[mcp::tool]` or `#[mcp::prompt]` function\n\nat {}",
                    self.location
                )
            })
    }

    /// Asserts that a list holds the tool or prompt whose function is `function`.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_registered<F: Function<M>, M>(&self, function: F) -> &Self {
        let name = self.name_of(__TestServer::path_of(function));
        self.assert_listed(&name)
    }

    /// Asserts that a list doesn't hold the tool or prompt whose function is `function`.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_not_registered<F: Function<M>, M>(&self, function: F) -> &Self {
        let name = self.name_of(__TestServer::path_of(function));
        if self.listed().contains(&name) {
            panic!("expected `{name}` not to be listed, but it is\n\nat {}", self.location);
        }
        self
    }

    /// Asserts that a list holds an item with this name or URI, such as a dynamic tool or a
    /// skill.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_listed(&self, name: &str) -> &Self {
        let listed = self.listed();
        if !listed.iter().any(|item| item == name) {
            panic!(
                "expected `{name}` to be listed, but the list is {listed:?}\n\nat {}",
                self.location
            );
        }
        self
    }

    /// Asserts that a tools list links the tool `tool` to the app `app`.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_renders<T: Function<M>, A: Function<N>, M, N>(&self, tool: T, app: A) -> &Self {
        let name = self.name_of(__TestServer::path_of(tool));
        let uri = self
            .server
            .resource_uri(__TestServer::path_of(app), ())
            .unwrap_or_else(|error| panic!("{error}\n\nat {}", self.location));
        let tools = self.value()["tools"].as_array().cloned().unwrap_or_default();
        let linked = tools
            .iter()
            .find(|listed| listed["name"] == name.as_str())
            .map(|listed| listed["_meta"]["ui"]["resourceUri"].clone());
        if linked != Some(json!(uri)) {
            panic!(
                "expected `{name}` to render `{uri}`, but it renders {linked:?}\n\nat {}",
                self.location
            );
        }
        self
    }

    /// Asserts that a completion suggests exactly `values`, in order.
    ///
    /// # Panics
    ///
    /// Panics when the assertion fails.
    #[track_caller]
    pub fn assert_completions<'a>(&self, values: impl IntoIterator<Item = &'a str>) -> &Self {
        let expected: Vec<&str> = values.into_iter().collect();
        let actual = &self.value()["completion"]["values"];
        if actual != &json!(expected) {
            panic!(
                "expected the completions {expected:?}, but they're {actual}\n\nat {}",
                self.location
            );
        }
        self
    }

    fn describe(&self) -> String {
        match &self.result {
            Ok(value) => pretty(value),
            Err(error) => format!("the error {error}"),
        }
    }
}
