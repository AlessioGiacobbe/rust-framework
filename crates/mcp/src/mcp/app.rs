//! MCP apps: HTML pages that a client renders in a sandboxed frame, through the
//! `io.modelcontextprotocol/ui` extension.

use serde_json::{Map, Value, json};

use crate::view::Html;

pub(crate) const MIME_TYPE: &str = "text/html;profile=mcp-app";

pub(crate) const EXTENSION: &str = "io.modelcontextprotocol/ui";

/// The client SDK that gives a page `createMcpApp`, the same file laravel/mcp ships.
const SDK: &str = include_str!("../../resources/mcp-sdk.min.js");

/// The domain suffix of Claude's sandbox for app pages.
const CLAUDE_DOMAIN_SUFFIX: &str = ".claudemcpcontent.com";

/// A browser permission an app's page asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Permission {
    Camera,
    Microphone,
    /// The device's location.
    Geolocation,
    /// Writing to the clipboard.
    ClipboardWrite,
}

impl Permission {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::Microphone => "microphone",
            Self::Geolocation => "geolocation",
            Self::ClipboardWrite => "clipboardWrite",
        }
    }
}

/// A front-end library that the `laravel::mcp.app` layout loads from its CDN. Its origin is added
/// to the page's allowed resource domains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Library {
    /// Tailwind CSS, with dark mode following the host's theme.
    Tailwind,
    Alpine,
}

impl Library {
    const fn domain(self) -> &'static str {
        match self {
            Self::Tailwind => "https://cdn.tailwindcss.com",
            Self::Alpine => "https://cdn.jsdelivr.net",
        }
    }

    const fn scripts(self) -> &'static str {
        match self {
            Self::Tailwind => {
                "<script src=\"https://cdn.tailwindcss.com\"></script>\n<script>tailwind.config = { darkMode: ['selector', '[data-theme=\"dark\"]'] }</script>"
            }
            Self::Alpine => {
                "<style>[x-cloak] { display: none !important; }</style>\n<script defer src=\"https://cdn.jsdelivr.net/npm/alpinejs@3/dist/cdn.min.js\"></script>"
            }
        }
    }
}

/// Who may call a tool that renders an app.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Visibility {
    Model,
    /// The app's page.
    App,
}

impl Visibility {
    pub(crate) const fn as_str(&self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::App => "app",
        }
    }
}

/// How the client renders an app's page: the domains it may reach, the permissions it asks for,
/// and the libraries the layout loads.
///
/// `#[mcp::app]` builds one from its arguments.
///
/// ```
/// use laravel::mcp::{AppMeta, Library, Permission};
///
/// let meta = AppMeta::new()
///     .connect_domains(["https://api.weather.com"])
///     .permissions([Permission::Geolocation])
///     .libraries([Library::Tailwind]);
/// ```
#[derive(Debug, Clone)]
pub struct AppMeta {
    connect_domains: Vec<String>,
    resource_domains: Vec<String>,
    frame_domains: Vec<String>,
    base_uri_domains: Vec<String>,
    permissions: Vec<Permission>,
    libraries: Vec<Library>,
    prefers_border: bool,
    domain: Domain,
}

#[derive(Debug, Clone)]
enum Domain {
    Derived,
    Given(String),
    None,
}

impl Default for AppMeta {
    fn default() -> Self {
        Self {
            connect_domains: Vec::new(),
            resource_domains: Vec::new(),
            frame_domains: Vec::new(),
            base_uri_domains: Vec::new(),
            permissions: Vec::new(),
            libraries: Vec::new(),
            prefers_border: true,
            domain: Domain::Derived,
        }
    }
}

fn strings<S: Into<String>>(values: impl IntoIterator<Item = S>) -> Vec<String> {
    values.into_iter().map(Into::into).collect()
}

impl AppMeta {
    /// Settings that allow no outside domains and ask for no permissions.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Origins the page may fetch from or open WebSockets to.
    #[must_use]
    pub fn connect_domains<S: Into<String>>(mut self, domains: impl IntoIterator<Item = S>) -> Self {
        self.connect_domains = strings(domains);
        self
    }

    /// Origins the page may load images, scripts, styles, and fonts from.
    #[must_use]
    pub fn resource_domains<S: Into<String>>(mut self, domains: impl IntoIterator<Item = S>) -> Self {
        self.resource_domains = strings(domains);
        self
    }

    /// Origins the page may embed in frames.
    #[must_use]
    pub fn frame_domains<S: Into<String>>(mut self, domains: impl IntoIterator<Item = S>) -> Self {
        self.frame_domains = strings(domains);
        self
    }

    /// Origins the page's `<base>` may point at.
    #[must_use]
    pub fn base_uri_domains<S: Into<String>>(mut self, domains: impl IntoIterator<Item = S>) -> Self {
        self.base_uri_domains = strings(domains);
        self
    }

    /// Browser permissions the page asks for.
    #[must_use]
    pub fn permissions(mut self, permissions: impl IntoIterator<Item = Permission>) -> Self {
        self.permissions = permissions.into_iter().collect();
        self
    }

    /// Libraries the `laravel::mcp.app` layout loads.
    #[must_use]
    pub fn libraries(mut self, libraries: impl IntoIterator<Item = Library>) -> Self {
        self.libraries = libraries.into_iter().collect();
        self
    }

    /// Whether the client should draw a border around the page. The default is `true`.
    #[must_use]
    pub fn prefers_border(mut self, prefers_border: bool) -> Self {
        self.prefers_border = prefers_border;
        self
    }

    /// The sandbox domain the client serves the page from. By default it's derived from the
    /// server's URL, as Claude expects.
    #[must_use]
    pub fn domain(mut self, domain: impl Into<String>) -> Self {
        self.domain = Domain::Given(domain.into());
        self
    }

    /// Leaves the sandbox domain out.
    #[must_use]
    pub fn without_domain(mut self) -> Self {
        self.domain = Domain::None;
        self
    }

    pub(crate) fn to_json(&self) -> Value {
        let mut resource_domains = self.resource_domains.clone();
        for library in &self.libraries {
            let domain = library.domain().to_owned();
            if !resource_domains.contains(&domain) {
                resource_domains.push(domain);
            }
        }
        let mut csp = Map::new();
        for (key, domains) in [
            ("connectDomains", &self.connect_domains),
            ("resourceDomains", &resource_domains),
            ("frameDomains", &self.frame_domains),
            ("baseUriDomains", &self.base_uri_domains),
        ] {
            if !domains.is_empty() {
                csp.insert(key.into(), json!(domains));
            }
        }
        let mut ui = json!({ "prefersBorder": self.prefers_border });
        if !csp.is_empty() {
            ui["csp"] = Value::Object(csp);
        }
        if !self.permissions.is_empty() {
            let permissions: Map<String, Value> = self
                .permissions
                .iter()
                .map(|permission| (permission.as_str().to_owned(), json!({})))
                .collect();
            ui["permissions"] = Value::Object(permissions);
        }
        match &self.domain {
            Domain::Given(domain) => ui["domain"] = json!(domain),
            Domain::Derived => {
                if let Some(url) = crate::context::Context::current().map(|_| crate::url::to("/")) {
                    ui["domain"] = json!(claude_domain(&url));
                }
            }
            Domain::None => {}
        }

        ui
    }

    /// The markup the `laravel::mcp.app` layout puts in the page's `<head>`: the client SDK and
    /// the libraries' scripts.
    pub(crate) fn head(&self) -> Html {
        let mut head = format!("<script>{SDK}</script>");
        for library in &self.libraries {
            head.push('\n');
            head.push_str(library.scripts());
        }

        Html::raw(head)
    }
}

/// Claude's sandbox domain for a server at `url`: the first 32 hex digits of its SHA-256.
fn claude_domain(url: &str) -> String {
    let digest = rmcp::model::sha256_digest(url.as_bytes());
    let hex = digest.trim_start_matches("sha256:");

    format!("{}{CLAUDE_DOMAIN_SUFFIX}", &hex[..32])
}
