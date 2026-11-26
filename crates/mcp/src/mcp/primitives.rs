//! Tools, prompts, and resources as values. The `#[mcp::tool]`, `#[mcp::prompt]`, and
//! `#[mcp::resource]` attributes build them from functions, and a server function may build them
//! at runtime for primitives that aren't known when the code is written.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::request::Parts;
use rmcp::model::{
    CallToolResult, JsonObject, MetaObject, PromptArgument, PromptMessage, ResourceContents, ResourceTemplate, Role,
    ToolAnnotations,
};
use serde_json::{Map, Value, json};

use super::app::{AppMeta, Visibility};
use super::extract::{Completes, Extracts};
use super::request::Completion;
use super::response::{__Read, IntoContents, IntoMessages, IntoToolResult};
use super::server::{Icon, icons};
use super::{Function, path_of};
use crate::Result;
use crate::url::RouteParams;

pub(crate) type When = Arc<dyn Fn(Parts) -> BoxFuture<'static, Result<bool>> + Send + Sync>;
pub(crate) type ToolHandler = Arc<dyn Fn(Parts, Value) -> BoxFuture<'static, Result<CallToolResult>> + Send + Sync>;
pub(crate) type PromptHandler =
    Arc<dyn Fn(Parts, Value) -> BoxFuture<'static, Result<Vec<PromptMessage>>> + Send + Sync>;
pub(crate) type ResourceHandler = Arc<
    dyn Fn(Parts, __Read, Vec<(String, String)>) -> BoxFuture<'static, Result<Vec<ResourceContents>>> + Send + Sync,
>;
pub(crate) type Completer = Arc<dyn Fn(Parts, String) -> BoxFuture<'static, Result<Completion>> + Send + Sync>;

fn when<T, F: Extracts<T, bool>>(condition: F) -> When {
    Arc::new(move |parts| condition.__call(parts))
}

fn completer<T, F: Completes<T>>(complete: F) -> Completer {
    Arc::new(move |parts, value| complete.__call(parts, value))
}

fn object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(object) => object,
        other => panic!("metadata must be a JSON object, not `{other}`"),
    }
}

/// A schema as an rmcp object. The server checks at boot that a tool's input is an object.
fn schema_object(schema: Value) -> Arc<JsonObject> {
    Arc::new(match schema {
        Value::Object(object) => object,
        _ => JsonObject::new(),
    })
}

/// A tool built at runtime, such as one per configured region.
///
/// ```
/// use laravel::mcp::Tool;
/// use serde_json::{Value, json};
///
/// let tool = Tool::new("forecast-eu")
///     .description("Fetches the forecast for Europe.")
///     .input(json!({ "type": "object", "properties": { "days": { "type": "integer" } } }))
///     .read_only()
///     .handle(|input: Value| async move { format!("{} days of sun", input["days"]) });
/// ```
#[derive(Clone)]
pub struct Tool {
    pub(crate) spec: rmcp::model::Tool,
    pub(crate) when: Option<When>,
    pub(crate) handler: Option<ToolHandler>,
    pub(crate) path: Option<&'static str>,
    pub(crate) renders: Option<&'static str>,
    pub(crate) visibility: Vec<Visibility>,
    pub(crate) icons: Vec<Icon>,
}

impl fmt::Debug for Tool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tool")
            .field("name", &self.spec.name)
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl Tool {
    /// A tool named `name`, which takes an empty object until [`input`](Self::input) says
    /// otherwise.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            spec: rmcp::model::Tool::new_with_raw(name.into(), None, schema_object(super::schema::empty())),
            when: None,
            handler: None,
            path: None,
            renders: None,
            visibility: Vec::new(),
            icons: Vec::new(),
        }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.spec.name
    }

    /// A title for people to read.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.spec.title = Some(title.into());
        self
    }

    /// What the tool does, for the model to read.
    #[must_use]
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.spec.description = Some(description.into().into());
        self
    }

    /// The tool's `inputSchema`, a JSON Schema for an object.
    #[must_use]
    pub fn input(mut self, schema: Value) -> Self {
        self.spec.input_schema = schema_object(schema);
        self
    }

    /// The tool's `outputSchema`, for a tool that returns structured content.
    #[must_use]
    pub fn output(mut self, schema: Value) -> Self {
        self.spec.output_schema = Some(schema_object(schema));
        self
    }

    /// Tells the client the tool doesn't change anything.
    #[must_use]
    pub fn read_only(mut self) -> Self {
        self.annotations().read_only_hint = Some(true);
        self
    }

    /// Tells the client the tool may destroy data. Pass `false` for a tool that only adds.
    #[must_use]
    pub fn destructive(mut self, destructive: bool) -> Self {
        self.annotations().destructive_hint = Some(destructive);
        self
    }

    /// Tells the client that calling the tool again with the same input changes nothing more.
    #[must_use]
    pub fn idempotent(mut self) -> Self {
        self.annotations().idempotent_hint = Some(true);
        self
    }

    /// Tells the client whether the tool reaches outside systems, such as the web.
    #[must_use]
    pub fn open_world(mut self, open_world: bool) -> Self {
        self.annotations().open_world_hint = Some(open_world);
        self
    }

    fn annotations(&mut self) -> &mut ToolAnnotations {
        self.spec.annotations.get_or_insert_with(ToolAnnotations::new)
    }

    /// The tool's `_meta`. Pass a JSON object.
    #[must_use]
    pub fn meta(mut self, meta: Value) -> Self {
        self.spec.meta = Some(MetaObject(object(meta)));
        self
    }

    /// Shows the tool only to callers for whom `condition` returns `true`. The condition is an
    /// async function whose arguments are extractors, such as `Auth<User>`.
    #[must_use]
    pub fn when<T, F: Extracts<T, bool>>(mut self, condition: F) -> Self {
        self.when = Some(when(condition));
        self
    }

    #[must_use]
    pub fn icon(mut self, icon: Icon) -> Self {
        self.icons.push(icon);
        self
    }

    /// Links the tool to an `#[mcp::app]`, which the client renders with the tool's result.
    #[must_use]
    pub fn renders<F: Function<M>, M>(mut self, app: F) -> Self {
        self.renders = Some(path_of(&app));
        self
    }

    /// Who may call the tool: the model, the app's page, or both, which is the default.
    #[must_use]
    pub fn visible_to(mut self, visibility: impl IntoIterator<Item = Visibility>) -> Self {
        self.visibility = visibility.into_iter().collect();
        self
    }

    /// Runs `handler` when the tool is called. It takes the input as JSON and returns anything a
    /// tool function may return.
    #[must_use]
    pub fn handle<F, Fut>(mut self, handler: F) -> Self
    where
        F: Fn(Value) -> Fut + Send + Sync + 'static,
        Fut: Future + Send + 'static,
        Fut::Output: IntoToolResult,
    {
        let handler = Arc::new(handler);
        self.handler = Some(Arc::new(move |_, input| {
            let future = handler(input);
            Box::pin(async move { future.await.__into_tool_result() })
        }));
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __function(mut self, path: &'static str) -> Self {
        self.path = Some(path);
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __named(mut self, name: impl Into<String>) -> Self {
        self.spec.name = name.into().into();
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __handle(
        mut self,
        handler: impl Fn(Parts, Value) -> BoxFuture<'static, Result<CallToolResult>> + Send + Sync + 'static,
    ) -> Self {
        self.handler = Some(Arc::new(handler));
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __output(mut self, schema: Option<Value>) -> Self {
        self.spec.output_schema = schema.map(schema_object);
        self
    }

    pub(crate) fn listing(&self, app: Option<&str>) -> rmcp::model::Tool {
        let mut tool = self.spec.clone();
        if let Some(title) = &tool.title {
            tool.annotations.get_or_insert_with(ToolAnnotations::new).title = Some(title.clone());
        }
        let mut meta = tool.meta.take().unwrap_or_default().0;
        if let Some(uri) = app {
            let visibility = if self.visibility.is_empty() {
                vec![Visibility::Model, Visibility::App]
            } else {
                self.visibility.clone()
            };
            meta.insert(
                "ui".into(),
                json!({ "resourceUri": uri, "visibility": visibility.iter().map(Visibility::as_str).collect::<Vec<_>>() }),
            );
        }
        tool.meta = (!meta.is_empty()).then_some(MetaObject(meta));
        tool.icons = icons(&self.icons);

        tool
    }
}

/// A prompt built at runtime.
///
/// ```
/// use laravel::mcp::{Messages, Prompt};
///
/// let prompt = Prompt::new("greet")
///     .description("Greets someone.")
///     .argument("name", "Who to greet.", true)
///     .handle(|arguments| async move {
///         Messages::new().user(format!("Say hello to {}.", arguments["name"]))
///     });
/// ```
#[derive(Clone)]
pub struct Prompt {
    pub(crate) spec: rmcp::model::Prompt,
    pub(crate) input: Option<Value>,
    pub(crate) when: Option<When>,
    pub(crate) handler: Option<PromptHandler>,
    pub(crate) path: Option<&'static str>,
    pub(crate) completions: HashMap<String, Completer>,
    pub(crate) icons: Vec<Icon>,
}

impl fmt::Debug for Prompt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Prompt")
            .field("name", &self.spec.name)
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl Prompt {
    /// A prompt named `name`, with no arguments.
    pub fn new(name: impl Into<String>) -> Self {
        let mut spec = rmcp::model::Prompt::default();
        spec.name = name.into();
        Self {
            spec,
            input: None,
            when: None,
            handler: None,
            path: None,
            completions: HashMap::new(),
            icons: Vec::new(),
        }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.spec.name
    }

    /// A title for people to read.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.spec.title = Some(title.into());
        self
    }

    /// What the prompt is for.
    #[must_use]
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.spec.description = Some(description.into());
        self
    }

    #[must_use]
    pub fn argument(mut self, name: &str, description: &str, required: bool) -> Self {
        let argument = PromptArgument::new(name).with_required(required);
        self.spec.arguments.get_or_insert_default().push(match description {
            "" => argument,
            description => argument.with_description(description),
        });
        self
    }

    /// The prompt's `_meta`. Pass a JSON object.
    #[must_use]
    pub fn meta(mut self, meta: Value) -> Self {
        self.spec.meta = Some(MetaObject(object(meta)));
        self
    }

    /// Shows the prompt only to callers for whom `condition` returns `true`.
    #[must_use]
    pub fn when<T, F: Extracts<T, bool>>(mut self, condition: F) -> Self {
        self.when = Some(when(condition));
        self
    }

    /// Completes `argument` with `function`, which takes the value typed so far, then
    /// extractors.
    #[must_use]
    pub fn complete<T, F: Completes<T>>(mut self, argument: &str, function: F) -> Self {
        self.completions.insert(argument.to_owned(), completer(function));
        self
    }

    #[must_use]
    pub fn icon(mut self, icon: Icon) -> Self {
        self.icons.push(icon);
        self
    }

    /// Runs `handler` for `prompts/get`. It takes the arguments as a JSON object.
    #[must_use]
    pub fn handle<F, Fut>(mut self, handler: F) -> Self
    where
        F: Fn(Map<String, Value>) -> Fut + Send + Sync + 'static,
        Fut: Future + Send + 'static,
        Fut::Output: IntoMessages,
    {
        let handler = Arc::new(handler);
        self.handler = Some(Arc::new(move |_, arguments| {
            let future = handler(match arguments {
                Value::Object(arguments) => arguments,
                _ => Map::new(),
            });
            Box::pin(async move { future.await.__into_messages() })
        }));
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __function(mut self, path: &'static str, input: Value) -> Self {
        self.path = Some(path);
        let arguments: Vec<PromptArgument> = super::schema::properties(&input)
            .map(|(name, property)| {
                let argument = PromptArgument::new(name).with_required(super::schema::requires(&input, name));
                match property.get("description").and_then(Value::as_str) {
                    Some(description) => argument.with_description(description),
                    None => argument,
                }
            })
            .collect();
        self.spec.arguments = (!arguments.is_empty()).then_some(arguments);
        self.input = Some(input);
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __named(mut self, name: impl Into<String>) -> Self {
        self.spec.name = name.into();
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __handle(
        mut self,
        handler: impl Fn(Parts, Value) -> BoxFuture<'static, Result<Vec<PromptMessage>>> + Send + Sync + 'static,
    ) -> Self {
        self.handler = Some(Arc::new(handler));
        self
    }

    pub(crate) fn listing(&self) -> rmcp::model::Prompt {
        let mut prompt = self.spec.clone();
        prompt.icons = icons(&self.icons);

        prompt
    }
}

/// A resource built at runtime. A URI with `{variables}` makes it a template.
///
/// ```
/// use laravel::mcp::Resource;
///
/// let resource = Resource::new("docs://changelog")
///     .description("What changed in each release.")
///     .mime_type("text/markdown")
///     .handle(|_uri| async { "# Changelog".to_owned() });
/// ```
#[derive(Clone)]
pub struct Resource {
    pub(crate) spec: rmcp::model::Resource,
    pub(crate) when: Option<When>,
    pub(crate) handler: Option<ResourceHandler>,
    pub(crate) path: Option<&'static str>,
    pub(crate) completions: HashMap<String, Completer>,
    pub(crate) app: Option<AppMeta>,
    pub(crate) icons: Vec<Icon>,
}

impl fmt::Debug for Resource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Resource")
            .field("uri", &self.spec.uri)
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl Resource {
    /// A resource at `uri`, named after its last segment.
    pub fn new(uri: impl Into<String>) -> Self {
        let uri = uri.into();
        let name = uri
            .trim_end_matches('/')
            .rsplit(['/', ':'])
            .find(|segment| !segment.is_empty())
            .unwrap_or(&uri)
            .to_owned();
        Self {
            spec: rmcp::model::Resource::new(uri, name),
            when: None,
            handler: None,
            path: None,
            completions: HashMap::new(),
            app: None,
            icons: Vec::new(),
        }
    }

    /// The resource's URI, or URI template.
    #[must_use]
    pub fn uri(&self) -> &str {
        &self.spec.uri
    }

    #[must_use]
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.spec.name = name.into();
        self
    }

    /// A title for people to read.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.spec.title = Some(title.into());
        self
    }

    /// What the resource holds.
    #[must_use]
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.spec.description = Some(description.into());
        self
    }

    /// The contents' MIME type, such as `text/markdown`.
    #[must_use]
    pub fn mime_type(mut self, mime_type: impl Into<String>) -> Self {
        self.spec.mime_type = Some(mime_type.into());
        self
    }

    /// Who the contents are for: `"user"`, `"assistant"`, or both.
    ///
    /// # Panics
    ///
    /// Panics when an audience is neither `"user"` nor `"assistant"`.
    #[must_use]
    #[track_caller]
    pub fn audience<'a>(mut self, audience: impl IntoIterator<Item = &'a str>) -> Self {
        let audience = audience
            .into_iter()
            .map(|audience| match audience {
                "user" => Role::User,
                "assistant" => Role::Assistant,
                other => panic!("a resource's audience is `user` or `assistant`, not `{other}`"),
            })
            .collect();
        self.spec.annotations.get_or_insert_default().audience = Some(audience);
        self
    }

    /// How important the resource is, from `0.0` to `1.0`.
    ///
    /// # Panics
    ///
    /// Panics when `priority` is outside that range.
    #[must_use]
    #[track_caller]
    pub fn priority(mut self, priority: f64) -> Self {
        assert!(
            (0.0..=1.0).contains(&priority),
            "a resource's priority is from 0.0 to 1.0, not {priority}"
        );
        #[expect(clippy::cast_possible_truncation, reason = "a priority is from 0.0 to 1.0")]
        let priority = priority as f32;
        self.spec.annotations.get_or_insert_default().priority = Some(priority);
        self
    }

    /// When the contents last changed, as an ISO 8601 timestamp.
    #[must_use]
    pub fn last_modified(mut self, timestamp: impl Into<String>) -> Self {
        self.spec.annotations.get_or_insert_default().last_modified = Some(timestamp.into());
        self
    }

    /// The resource's `_meta`. Pass a JSON object.
    #[must_use]
    pub fn meta(mut self, meta: Value) -> Self {
        self.spec.meta = Some(MetaObject(object(meta)));
        self
    }

    /// Shows the resource only to callers for whom `condition` returns `true`.
    #[must_use]
    pub fn when<T, F: Extracts<T, bool>>(mut self, condition: F) -> Self {
        self.when = Some(when(condition));
        self
    }

    #[must_use]
    pub fn complete<T, F: Completes<T>>(mut self, variable: &str, function: F) -> Self {
        self.completions.insert(variable.to_owned(), completer(function));
        self
    }

    #[must_use]
    pub fn icon(mut self, icon: Icon) -> Self {
        self.icons.push(icon);
        self
    }

    /// Makes the resource an MCP app: an HTML page that the client renders. Its URI must start
    /// with `ui://`.
    #[must_use]
    pub fn app(mut self, meta: AppMeta) -> Self {
        self.spec.mime_type = Some(super::app::MIME_TYPE.to_owned());
        self.app = Some(meta);
        self
    }

    /// Runs `handler` for `resources/read`. It takes the URI being read.
    #[must_use]
    pub fn handle<F, Fut>(mut self, handler: F) -> Self
    where
        F: Fn(String) -> Fut + Send + Sync + 'static,
        Fut: Future + Send + 'static,
        Fut::Output: IntoContents,
    {
        let handler = Arc::new(handler);
        self.handler = Some(Arc::new(move |_, read: __Read, _| {
            let future = handler(read.uri.clone());
            Box::pin(async move { future.await.__into_contents(&read) })
        }));
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __function(mut self, path: &'static str) -> Self {
        self.path = Some(path);
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __handle(
        mut self,
        handler: impl Fn(Parts, __Read, Vec<(String, String)>) -> BoxFuture<'static, Result<Vec<ResourceContents>>>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.handler = Some(Arc::new(handler));
        self
    }

    pub(crate) fn is_template(&self) -> bool {
        self.spec.uri.contains('{')
    }

    /// The variables that `uri` fills, when it matches the template.
    pub(crate) fn matches(&self, uri: &str) -> Option<Vec<(String, String)>> {
        if !self.is_template() {
            return (self.spec.uri == uri).then(Vec::new);
        }
        let segments = segments(&self.spec.uri);
        let mut rest = uri;
        let mut captures = Vec::new();
        for (index, segment) in segments.iter().enumerate() {
            match segment {
                Segment::Literal(literal) => rest = rest.strip_prefix(literal)?,
                Segment::Variable(name) => {
                    let end = match segments.get(index + 1) {
                        Some(Segment::Literal(next)) => rest.find(next)?,
                        _ => rest.len(),
                    };
                    let value = &rest[..end];
                    if value.is_empty() || value.contains('/') {
                        return None;
                    }
                    captures.push((
                        (*name).to_owned(),
                        percent_encoding::percent_decode_str(value)
                            .decode_utf8_lossy()
                            .into_owned(),
                    ));
                    rest = &rest[end..];
                }
            }
        }

        rest.is_empty().then_some(captures)
    }

    pub(crate) fn expand(&self, params: impl RouteParams) -> std::result::Result<String, String> {
        let mut params = params.into_params();
        let mut uri = String::new();
        for segment in segments(&self.spec.uri) {
            match segment {
                Segment::Literal(literal) => uri.push_str(literal),
                Segment::Variable(name) => {
                    let value = params
                        .__take(name)
                        .filter(|value| !value.is_empty())
                        .ok_or_else(|| format!("no value for the `{name}` variable of `{}`", self.spec.uri))?;
                    uri.push_str(&crate::routing::url::encode_segment(&value));
                }
            }
        }

        Ok(uri)
    }

    pub(crate) fn listing(&self) -> rmcp::model::Resource {
        let mut resource = self.spec.clone();
        resource.meta = self.full_meta().map(MetaObject);
        resource.icons = icons(&self.icons);

        resource
    }

    pub(crate) fn template(&self) -> ResourceTemplate {
        let mut template = ResourceTemplate::new(self.spec.uri.clone(), self.spec.name.clone());
        template.title.clone_from(&self.spec.title);
        template.description.clone_from(&self.spec.description);
        template.mime_type.clone_from(&self.spec.mime_type);
        template.annotations.clone_from(&self.spec.annotations);
        template.meta = self.full_meta().map(MetaObject);
        template.icons = icons(&self.icons);

        template
    }

    /// The `_meta` of the resource and its contents, with an app's `ui` settings.
    pub(crate) fn full_meta(&self) -> Option<Map<String, Value>> {
        let mut meta = self.spec.meta.clone().unwrap_or_default().0;
        if let Some(app) = &self.app {
            meta.insert("ui".into(), app.to_json());
        }

        (!meta.is_empty()).then_some(meta)
    }

    pub(crate) fn link(&self, uri: &str) -> rmcp::model::Resource {
        let mut link = self.spec.clone();
        uri.clone_into(&mut link.uri);
        link.meta = None;
        link.icons = None;

        link
    }
}

enum Segment<'a> {
    Literal(&'a str),
    Variable(&'a str),
}

fn segments(template: &str) -> Vec<Segment<'_>> {
    let mut segments = Vec::new();
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        let Some(length) = rest[start..].find('}') else {
            break;
        };
        if start > 0 {
            segments.push(Segment::Literal(&rest[..start]));
        }
        segments.push(Segment::Variable(&rest[start + 1..start + length]));
        rest = &rest[start + length + 1..];
    }
    if !rest.is_empty() {
        segments.push(Segment::Literal(rest));
    }

    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_template_matches_only_uris_that_fill_every_variable() {
        let resource = Resource::new("weather://users/{user}/radar/{image}.png");

        assert_eq!(
            resource.matches("weather://users/7/radar/a%20b.png"),
            Some(vec![("user".into(), "7".into()), ("image".into(), "a b".into())])
        );
        assert_eq!(resource.matches("weather://users//radar/x.png"), None);
        assert_eq!(resource.matches("weather://users/7/8/radar/x.png"), None);
        assert_eq!(resource.matches("weather://users/7/radar/x.jpg"), None);
    }

    #[test]
    fn a_template_expands_from_route_params() {
        let resource = Resource::new("weather://cities/{city}/{day}");

        assert_eq!(
            resource.expand([("day", "mon"), ("city", "new york")]).unwrap(),
            "weather://cities/new%20york/mon"
        );
        assert!(resource.expand("paris").unwrap_err().contains("`day`"));
    }
}
