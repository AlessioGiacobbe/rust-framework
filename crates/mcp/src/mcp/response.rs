//! What tools, prompts, and resources return.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use rmcp::model::{CallToolResult, ContentBlock, MetaObject, PromptMessage, ResourceContents, Role};
use rmcp::schemars::JsonSchema;
use serde::Serialize;
use serde_json::{Map, Value};

use super::Function;
use crate::Result;
use crate::http::Json;
use crate::url::RouteParams;
use crate::view::Html;
use crate::view::View;

/// One piece of content: text, an image, audio, or a link to a resource. A tool may also return
/// an error.
///
/// A tool, prompt, or resource can usually return a `String` instead. Build a `Response` for any
/// other content, for metadata, or for structured content beside text.
///
/// ```
/// use laravel::mcp;
///
/// # fn example(bytes: Vec<u8>) {
/// let response = mcp::Response::text("Sunny, 22°C").meta(serde_json::json!({ "source": "noaa" }));
/// let radar = mcp::Response::image(bytes, "image/png");
/// let failure = mcp::Response::error("The weather service is down.");
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Response {
    content: Content,
    meta: Option<Map<String, Value>>,
    structured: Option<Value>,
    result_meta: Option<Map<String, Value>>,
    error: bool,
}

#[derive(Debug, Clone)]
enum Content {
    Text(String),
    Image { data: Vec<u8>, mime_type: String },
    Audio { data: Vec<u8>, mime_type: String },
    Link(rmcp::model::Resource),
    Embedded(ResourceContents),
}

impl Response {
    fn new(content: Content) -> Self {
        Self {
            content,
            meta: None,
            structured: None,
            result_meta: None,
            error: false,
        }
    }

    pub fn text(text: impl Into<String>) -> Self {
        Self::new(Content::Text(text.into()))
    }

    /// A tool result that reports a failure to the model, with `isError: true`. The model reads
    /// the message, so say what went wrong and what would fix it.
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            error: true,
            ..Self::text(message)
        }
    }

    /// An image, such as `image/png`. It's sent base64-encoded.
    pub fn image(data: impl Into<Vec<u8>>, mime_type: impl Into<String>) -> Self {
        Self::new(Content::Image {
            data: data.into(),
            mime_type: mime_type.into(),
        })
    }

    /// Audio, such as `audio/wav`. It's sent base64-encoded.
    pub fn audio(data: impl Into<Vec<u8>>, mime_type: impl Into<String>) -> Self {
        Self::new(Content::Audio {
            data: data.into(),
            mime_type: mime_type.into(),
        })
    }

    /// An image or audio file from a storage disk. Its MIME type comes from the disk, or else from
    /// its extension.
    ///
    /// # Errors
    ///
    /// Fails when the disk isn't configured, the file can't be read, or the file is neither an
    /// image nor audio.
    pub async fn from_storage(disk: &str, path: &str) -> Result<Self> {
        let disk = crate::storage::disk(disk)?;
        let bytes = disk.get(path).await?;
        // A disk that stores no content type, or a generic one, leaves the extension to tell...
        let mime_type = disk
            .mime_type(path)
            .await?
            .filter(|mime_type| mime_type.starts_with("image/") || mime_type.starts_with("audio/"))
            .unwrap_or_else(|| mime_type_of(path));
        if mime_type.starts_with("image/") {
            Ok(Self::image(bytes.to_vec(), mime_type))
        } else if mime_type.starts_with("audio/") {
            Ok(Self::audio(bytes.to_vec(), mime_type))
        } else {
            Err(crate::error::fail(format!(
                "`{path}` is `{mime_type}`, but MCP content from storage must be an image or audio"
            )))
        }
    }

    /// A link to one of the server's resources, which the client may read later. The URI comes
    /// from the resource's URI, with `params` filling its template variables, as
    /// [`url::route`](crate::url::route) fills a route's parameters.
    ///
    /// ```no_run
    /// use laravel::mcp;
    ///
    /// /// What we know about one city.
    /// #[mcp::resource("weather://cities/{city}")]
    /// pub async fn city(city: String) -> String {
    ///     city
    /// }
    ///
    /// /// Finds a city.
    /// #[mcp::tool]
    /// pub async fn find_city(name: String) -> mcp::Response {
    ///     mcp::Response::resource_link(city, name)
    /// }
    /// ```
    ///
    /// # Panics
    ///
    /// Panics when `resource` isn't an `#[mcp::resource]` function, or `params` doesn't fill
    /// its template.
    #[track_caller]
    pub fn resource_link<F: Function<M>, M>(resource: F, params: impl RouteParams) -> Self {
        let path = super::path_of(&resource);
        let resource =
            super::registry::resource(path).unwrap_or_else(|| panic!("`{path}` isn't an `#[mcp::resource]` function"));
        let uri = resource.expand(params).unwrap_or_else(|error| panic!("{error}"));

        Self::new(Content::Link(resource.link(&uri)))
    }

    /// A link to a resource by its URI, such as one outside this server.
    pub fn link(uri: impl Into<String>, name: impl Into<String>) -> Self {
        Self::new(Content::Link(rmcp::model::Resource::new(uri, name)))
    }

    /// A resource's text, embedded in the result, so the client needn't read it.
    pub fn embedded(uri: impl Into<String>, mime_type: impl Into<String>, text: impl Into<String>) -> Self {
        Self::new(Content::Embedded(
            ResourceContents::text(text, uri).with_mime_type(mime_type),
        ))
    }

    /// Metadata for this content, sent as its `_meta`. Pass a JSON object.
    #[must_use]
    pub fn meta(mut self, meta: Value) -> Self {
        self.meta = Some(object(meta));
        self
    }

    /// Metadata for the whole tool result, sent as the result's `_meta`. Pass a JSON object.
    #[must_use]
    pub fn result_meta(mut self, meta: Value) -> Self {
        self.result_meta = Some(object(meta));
        self
    }

    /// Structured content for a tool result, beside this content.
    ///
    /// # Panics
    ///
    /// Panics when the value doesn't serialize to JSON.
    #[must_use]
    pub fn structured(mut self, value: impl Serialize) -> Self {
        self.structured = Some(serde_json::to_value(value).expect("structured content serializes to JSON"));
        self
    }

    pub(crate) fn block(&self) -> ContentBlock {
        let mut block = match &self.content {
            Content::Text(text) => ContentBlock::text(text.clone()),
            Content::Image { data, mime_type } => ContentBlock::image(BASE64.encode(data), mime_type.clone()),
            Content::Audio { data, mime_type } => ContentBlock::audio(BASE64.encode(data), mime_type.clone()),
            Content::Link(link) => ContentBlock::ResourceLink(link.clone()),
            Content::Embedded(contents) => ContentBlock::resource(contents.clone()),
        };
        let meta = self.meta.clone().map(MetaObject);
        match &mut block {
            ContentBlock::Text(content) => content.meta = meta,
            ContentBlock::Image(content) => content.meta = meta,
            ContentBlock::Audio(content) => content.meta = meta,
            ContentBlock::Resource(content) => content.meta = meta,
            ContentBlock::ResourceLink(content) => content.meta = meta,
            _ => {}
        }

        block
    }

    fn resource_contents(&self, read: &__Read) -> Result<ResourceContents> {
        let (uri, mime_type) = (&read.uri, read.mime_type.as_deref());
        let contents = match &self.content {
            Content::Text(text) => ResourceContents::text(text, uri).with_mime_type(mime_type.unwrap_or("text/plain")),
            Content::Image { data, mime_type } | Content::Audio { data, mime_type } => {
                ResourceContents::blob(BASE64.encode(data), uri).with_mime_type(mime_type)
            }
            Content::Link(_) | Content::Embedded(_) => {
                return Err(crate::error::fail(
                    "a resource link or an embedded resource can't be the contents of a resource",
                ));
            }
        };
        if self.error {
            return Err(crate::abort_with(500, self.text_or_empty()));
        }

        let mut meta = read.meta.clone().unwrap_or_default();
        meta.extend(self.meta.clone().unwrap_or_default());

        Ok(with_meta(contents, (!meta.is_empty()).then_some(&meta)))
    }

    fn text_or_empty(&self) -> String {
        match &self.content {
            Content::Text(text) => text.clone(),
            _ => String::new(),
        }
    }
}

impl From<&str> for Response {
    fn from(text: &str) -> Self {
        Self::text(text)
    }
}

impl From<String> for Response {
    fn from(text: String) -> Self {
        Self::text(text)
    }
}

fn object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(object) => object,
        other => panic!("metadata must be a JSON object, not `{other}`"),
    }
}

fn with_meta(contents: ResourceContents, meta: Option<&Map<String, Value>>) -> ResourceContents {
    match meta {
        Some(meta) => contents.with_meta(MetaObject(meta.clone())),
        None => contents,
    }
}

pub(crate) fn mime_type_of(path: &str) -> String {
    mime_guess::from_path(path)
        .first_or_octet_stream()
        .essence_str()
        .to_owned()
}

/// A tool result with structured content, whose `outputSchema` comes from `T`.
///
/// The result also holds the value as JSON text, for clients that don't read structured
/// content. `T` derives `Serialize` and `JsonSchema`.
///
/// ```
/// use laravel::mcp::{self, Structured};
/// use laravel::mcp::schemars::JsonSchema;
///
/// #[derive(serde::Serialize, JsonSchema)]
/// #[schemars(crate = "laravel::mcp::schemars")]
/// pub struct Reading {
///     /// Degrees Celsius.
///     pub temperature: f64,
/// }
///
/// /// The current temperature.
/// #[mcp::tool(read_only)]
/// pub async fn temperature() -> Structured<Reading> {
///     Structured(Reading { temperature: 22.5 })
/// }
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Structured<T>(pub T);

/// A resource's binary contents, sent base64-encoded with the resource's MIME type.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Blob(pub Vec<u8>);

impl Blob {
    pub fn new(bytes: impl Into<Vec<u8>>) -> Self {
        Self(bytes.into())
    }
}

fn text_result(text: impl Into<String>) -> CallToolResult {
    CallToolResult::success(vec![ContentBlock::text(text)])
}

/// A value a tool may return: a `String`, a [`Response`], a `Vec<Response>`, a [`Structured`]
/// value, `()`, or a `laravel::Result` of one of them.
pub trait IntoToolResult {
    #[doc(hidden)]
    fn __into_tool_result(self) -> Result<CallToolResult>;

    /// The tool's `outputSchema`, which only [`Structured`] results have.
    #[doc(hidden)]
    fn __output_schema() -> Option<Value> {
        None
    }
}

impl IntoToolResult for () {
    fn __into_tool_result(self) -> Result<CallToolResult> {
        Ok(CallToolResult::success(Vec::new()))
    }
}

impl IntoToolResult for String {
    fn __into_tool_result(self) -> Result<CallToolResult> {
        Ok(text_result(self))
    }
}

impl IntoToolResult for &'static str {
    fn __into_tool_result(self) -> Result<CallToolResult> {
        Ok(text_result(self))
    }
}

impl IntoToolResult for Response {
    fn __into_tool_result(self) -> Result<CallToolResult> {
        vec![self].__into_tool_result()
    }
}

impl IntoToolResult for Vec<Response> {
    fn __into_tool_result(self) -> Result<CallToolResult> {
        let mut result = CallToolResult::success(Vec::new());
        for response in self {
            result.content.push(response.block());
            if response.error {
                result.is_error = Some(true);
            }
            if let Some(structured) = response.structured {
                result.structured_content = Some(structured);
            }
            if let Some(meta) = response.result_meta {
                result.meta.get_or_insert_with(MetaObject::new).extend(MetaObject(meta));
            }
        }

        Ok(result)
    }
}

impl<T: Serialize + JsonSchema> IntoToolResult for Structured<T> {
    fn __into_tool_result(self) -> Result<CallToolResult> {
        Ok(CallToolResult::structured(serde_json::to_value(&self.0)?))
    }

    fn __output_schema() -> Option<Value> {
        Some(super::schema::output::<T>())
    }
}

impl<T: IntoToolResult> IntoToolResult for Result<T> {
    fn __into_tool_result(self) -> Result<CallToolResult> {
        self?.__into_tool_result()
    }

    fn __output_schema() -> Option<Value> {
        T::__output_schema()
    }
}

/// How a resource's contents are sent: its URI and MIME type, and, for an app, the markup to add
/// to its page.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct __Read {
    pub(crate) uri: String,
    pub(crate) mime_type: Option<String>,
    pub(crate) head: Option<Html>,
    pub(crate) meta: Option<Map<String, Value>>,
}

/// A value a resource may return: a `String`, [`Json<T>`](crate::http::Json), a [`Blob`], a
/// [`Response`], a [`View`] or [`Html`] for an app, or a `laravel::Result` of one of them.
pub trait IntoContents {
    #[doc(hidden)]
    fn __into_contents(self, read: &__Read) -> Result<Vec<ResourceContents>>;
}

fn text_contents(read: &__Read, text: &str, default_mime_type: &str) -> Vec<ResourceContents> {
    let contents =
        ResourceContents::text(text, &read.uri).with_mime_type(read.mime_type.as_deref().unwrap_or(default_mime_type));

    vec![with_meta(contents, read.meta.as_ref())]
}

impl IntoContents for String {
    fn __into_contents(self, read: &__Read) -> Result<Vec<ResourceContents>> {
        Ok(text_contents(read, &self, "text/plain"))
    }
}

impl IntoContents for &'static str {
    fn __into_contents(self, read: &__Read) -> Result<Vec<ResourceContents>> {
        Ok(text_contents(read, self, "text/plain"))
    }
}

impl<T: Serialize> IntoContents for Json<T> {
    fn __into_contents(self, read: &__Read) -> Result<Vec<ResourceContents>> {
        let read = __Read {
            mime_type: Some(read.mime_type.clone().unwrap_or_else(|| "application/json".to_owned())),
            ..read.clone()
        };

        Ok(text_contents(
            &read,
            &serde_json::to_string_pretty(&self.0)?,
            "application/json",
        ))
    }
}

impl IntoContents for Blob {
    fn __into_contents(self, read: &__Read) -> Result<Vec<ResourceContents>> {
        let contents = ResourceContents::blob(BASE64.encode(self.0), &read.uri)
            .with_mime_type(read.mime_type.as_deref().unwrap_or("application/octet-stream"));

        Ok(vec![with_meta(contents, read.meta.as_ref())])
    }
}

impl IntoContents for Response {
    fn __into_contents(self, read: &__Read) -> Result<Vec<ResourceContents>> {
        Ok(vec![self.resource_contents(read)?])
    }
}

impl IntoContents for Vec<Response> {
    fn __into_contents(self, read: &__Read) -> Result<Vec<ResourceContents>> {
        self.iter().map(|response| response.resource_contents(read)).collect()
    }
}

impl IntoContents for Html {
    fn __into_contents(self, read: &__Read) -> Result<Vec<ResourceContents>> {
        Ok(text_contents(read, self.as_str(), "text/html"))
    }
}

impl IntoContents for View {
    fn __into_contents(self, read: &__Read) -> Result<Vec<ResourceContents>> {
        let view = match &read.head {
            Some(head) => self.with_html("mcp_head", head.clone()),
            None => self,
        };

        view.render()?.__into_contents(read)
    }
}

impl<T: IntoContents> IntoContents for Result<T> {
    fn __into_contents(self, read: &__Read) -> Result<Vec<ResourceContents>> {
        self?.__into_contents(read)
    }
}

/// The messages a prompt returns, in order.
///
/// ```
/// use laravel::mcp::Messages;
///
/// let messages = Messages::new()
///     .assistant("You are a weather assistant. Use a casual tone.")
///     .user("What is the weather like in Paris?");
/// ```
#[derive(Debug, Clone, Default)]
pub struct Messages(Vec<(Role, Response)>);

impl Messages {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a message from the user: text, or a [`Response`] holding an image, audio, or a
    /// resource link.
    #[must_use]
    pub fn user(mut self, content: impl Into<Response>) -> Self {
        self.0.push((Role::User, content.into()));
        self
    }

    #[must_use]
    pub fn assistant(mut self, content: impl Into<Response>) -> Self {
        self.0.push((Role::Assistant, content.into()));
        self
    }
}

/// A value a prompt may return: [`Messages`], a `String` that becomes one user message, or a
/// `laravel::Result` of either.
pub trait IntoMessages {
    #[doc(hidden)]
    fn __into_messages(self) -> Result<Vec<PromptMessage>>;
}

impl IntoMessages for Messages {
    fn __into_messages(self) -> Result<Vec<PromptMessage>> {
        Ok(self
            .0
            .into_iter()
            .map(|(role, content)| PromptMessage::new(role, content.block()))
            .collect())
    }
}

impl IntoMessages for String {
    fn __into_messages(self) -> Result<Vec<PromptMessage>> {
        Messages::new().user(self).__into_messages()
    }
}

impl IntoMessages for &'static str {
    fn __into_messages(self) -> Result<Vec<PromptMessage>> {
        Messages::new().user(self).__into_messages()
    }
}

impl<T: IntoMessages> IntoMessages for Result<T> {
    fn __into_messages(self) -> Result<Vec<PromptMessage>> {
        self?.__into_messages()
    }
}
