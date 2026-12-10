//! The `ai` configuration section, which defines named AI providers, default models, and failover lists.

use std::collections::BTreeMap;
use std::fmt;

use crate::config::{__Builtin, Config, DriverSettings, Env};

/// Model selection for an agent or prompt: a concrete model ID, or a provider tier.
///
/// ```
/// use laravel::ai::Model;
///
/// let explicit: Model = "claude-sonnet-5-5".into();
/// let cheapest = Model::Cheapest;
/// let balanced = Model::Balanced;
/// let smartest = Model::Smartest;
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Model {
    /// A provider-specific model ID, such as `claude-sonnet-5-5` or `gpt-6.2-sol`.
    Named(String),
    /// The provider's configured cheapest text model.
    Cheapest,
    /// The provider's configured balanced (default) text model.
    Balanced,
    /// The provider's configured smartest text model.
    Smartest,
}

impl From<&str> for Model {
    fn from(value: &str) -> Self {
        Self::Named(value.to_owned())
    }
}

impl From<String> for Model {
    fn from(value: String) -> Self {
        Self::Named(value)
    }
}

/// Configured AI providers and the default provider used when an agent or prompt names none.
///
/// | Field | Variable | Default |
/// | --- | --- | --- |
/// | `default` | `AI_PROVIDER` | `"anthropic"` |
/// | `providers` | `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY`, `OLLAMA_URL` | `anthropic`, `openai`, `gemini`, `laravel-cloud`, `ollama` |
///
/// Read it as `laravel::config().section::<Ai>()`. To add providers or failover lists in code,
/// write a config file:
///
/// ```
/// use laravel::config::ai::{Ai, Anthropic, OpenAi, ProviderConfig};
/// use laravel::config::{self, Env};
///
/// #[config::section]
/// fn ai(env: &Env) -> Ai {
///     let mut ai = Ai::from_env(env);
///
///     ai.add_provider("anthropic", Anthropic::from_env(env));
///     ai.add_provider("openai", OpenAi::from_env(env));
///     ai.add_provider("failover", ProviderConfig::failover(["anthropic", "openai"]));
///
///     ai
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ai {
    /// The name of the default provider, read from `AI_PROVIDER`.
    pub default: String,
    /// Named providers, keyed by the name passed to `.provider(..)`.
    pub providers: BTreeMap<String, ProviderConfig>,
}

impl Default for Ai {
    fn default() -> Self {
        let mut providers = BTreeMap::new();
        providers.insert("anthropic".to_owned(), ProviderConfig::Anthropic(Anthropic::default()));
        providers.insert("openai".to_owned(), ProviderConfig::OpenAi(OpenAi::default()));
        providers.insert("gemini".to_owned(), ProviderConfig::Gemini(Gemini::default()));
        providers.insert(
            "laravel-cloud".to_owned(),
            ProviderConfig::LaravelCloud(LaravelCloud::default()),
        );
        providers.insert(
            "ollama".to_owned(),
            ProviderConfig::OpenAiCompatible(OpenAiCompatible::ollama()),
        );

        Self {
            default: "anthropic".to_owned(),
            providers,
        }
    }
}

impl Ai {
    /// Read `AI_PROVIDER` and each built-in provider's environment variables.
    #[must_use]
    pub fn from_env(env: &Env) -> Self {
        let default = env
            .get::<String>("AI_PROVIDER")
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| "anthropic".to_owned());

        let mut providers = BTreeMap::new();
        providers.insert(
            "anthropic".to_owned(),
            ProviderConfig::Anthropic(Anthropic::from_env(env)),
        );
        providers.insert("openai".to_owned(), ProviderConfig::OpenAi(OpenAi::from_env(env)));
        providers.insert("gemini".to_owned(), ProviderConfig::Gemini(Gemini::from_env(env)));
        providers.insert(
            "laravel-cloud".to_owned(),
            ProviderConfig::LaravelCloud(LaravelCloud::from_env(env)),
        );
        providers.insert(
            "ollama".to_owned(),
            ProviderConfig::OpenAiCompatible(OpenAiCompatible::ollama_from_env(env)),
        );

        Self { default, providers }
    }

    /// Add or replace a named provider.
    pub fn add_provider(&mut self, name: impl Into<String>, config: impl Into<ProviderConfig>) -> &mut Self {
        self.providers.insert(name.into(), config.into());
        self
    }

    /// Look up a provider by name.
    #[must_use]
    pub fn provider(&self, name: &str) -> Option<&ProviderConfig> {
        self.providers.get(name)
    }
}

impl __Builtin for Ai {
    fn __assign(self, config: &mut Config) {
        config.set(self);
    }
}

/// Settings for one named AI provider.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProviderConfig {
    /// Anthropic's Messages API.
    Anthropic(Anthropic),
    /// OpenAI's Responses API.
    OpenAi(OpenAi),
    /// Google Gemini's Interactions API.
    Gemini(Gemini),
    /// Laravel Cloud Model Gate (routes Claude models via Anthropic Messages and other models via Open Responses).
    LaravelCloud(LaravelCloud),
    /// Any OpenAI Chat Completions compatible endpoint (Ollama, Groq, DeepSeek, Mistral, OpenRouter, xAI).
    OpenAiCompatible(OpenAiCompatible),
    /// Tries the named providers in order when a call fails over (rate limit, overload, exhausted credits, connection error).
    Failover(Failover),
    /// A custom provider registered by driver name with `app.ai().extend(..)`.
    Custom(CustomProvider),
}

impl ProviderConfig {
    /// Google Gemini settings with default base URL and model tiers.
    #[must_use]
    pub fn gemini() -> Gemini {
        Gemini::default()
    }

    /// Laravel Cloud Model Gate settings with default URL and model tiers.
    #[must_use]
    pub fn laravel_cloud() -> LaravelCloud {
        LaravelCloud::default()
    }

    /// An OpenAI-compatible Chat Completions endpoint at `base_url`.
    #[must_use]
    pub fn openai_compatible(base_url: impl Into<String>) -> OpenAiCompatible {
        OpenAiCompatible::new(base_url)
    }

    /// A failover provider that tries `providers` in order.
    #[must_use]
    pub fn failover<I, S>(providers: I) -> Failover
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Failover {
            providers: providers.into_iter().map(Into::into).collect(),
        }
    }

    /// A custom provider whose driver is registered under `driver`.
    #[must_use]
    pub fn custom(driver: impl Into<String>) -> CustomProvider {
        CustomProvider::new(driver)
    }

    /// The driver's name, such as `anthropic`, `openai`, `gemini`, or `laravel-cloud`.
    #[must_use]
    pub fn driver(&self) -> &str {
        match self {
            Self::Anthropic(_) => "anthropic",
            Self::OpenAi(_) => "openai",
            Self::Gemini(_) => "gemini",
            Self::LaravelCloud(_) => "laravel-cloud",
            Self::OpenAiCompatible(_) => "openai_compatible",
            Self::Failover(_) => "failover",
            Self::Custom(custom) => &custom.driver,
        }
    }

    /// Resolve a [`Model`] (or `None` for the provider's default) into a model ID string.
    #[must_use]
    pub fn resolve_model(&self, model: Option<&Model>) -> Option<String> {
        match model {
            Some(Model::Named(name)) => Some(name.clone()),
            Some(Model::Cheapest) => self.cheapest_model().map(str::to_owned),
            Some(Model::Balanced) | None => self.balanced_model().map(str::to_owned),
            Some(Model::Smartest) => self.smartest_model().map(str::to_owned),
        }
    }

    /// The provider's default (balanced) text model, if it has one.
    #[must_use]
    pub fn default_model(&self) -> Option<&str> {
        match self {
            Self::Anthropic(c) => Some(&c.default_model),
            Self::OpenAi(c) => Some(&c.default_model),
            Self::Gemini(c) => Some(&c.default_model),
            Self::LaravelCloud(c) => Some(&c.default_model),
            Self::OpenAiCompatible(c) => Some(&c.default_model),
            Self::Custom(c) => c.default_model.as_deref(),
            Self::Failover(_) => None,
        }
    }

    /// The provider's balanced text model (matches [`Self::default_model`]).
    #[must_use]
    pub fn balanced_model(&self) -> Option<&str> {
        self.default_model()
    }

    /// The provider's cheapest text model, if it has one.
    #[must_use]
    pub fn cheapest_model(&self) -> Option<&str> {
        match self {
            Self::Anthropic(c) => Some(&c.cheapest_model),
            Self::OpenAi(c) => Some(&c.cheapest_model),
            Self::Gemini(c) => Some(&c.cheapest_model),
            Self::LaravelCloud(c) => Some(&c.cheapest_model),
            Self::OpenAiCompatible(c) => Some(c.cheapest_model.as_deref().unwrap_or(&c.default_model)),
            Self::Custom(c) => c.cheapest_model.as_deref().or(c.default_model.as_deref()),
            Self::Failover(_) => None,
        }
    }

    /// The provider's smartest text model, if it has one.
    #[must_use]
    pub fn smartest_model(&self) -> Option<&str> {
        match self {
            Self::Anthropic(c) => Some(&c.smartest_model),
            Self::OpenAi(c) => Some(&c.smartest_model),
            Self::Gemini(c) => Some(&c.smartest_model),
            Self::LaravelCloud(c) => Some(&c.smartest_model),
            Self::OpenAiCompatible(c) => Some(c.smartest_model.as_deref().unwrap_or(&c.default_model)),
            Self::Custom(c) => c.smartest_model.as_deref().or(c.default_model.as_deref()),
            Self::Failover(_) => None,
        }
    }
}

/// Settings for Anthropic's Messages API.
///
/// Reads `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL`, `ANTHROPIC_MODEL`, `ANTHROPIC_CHEAPEST_MODEL`,
/// `ANTHROPIC_SMARTEST_MODEL`, and `ANTHROPIC_VERSION`.
#[derive(Clone, PartialEq, Eq)]
pub struct Anthropic {
    /// API key sent in `x-api-key`.
    pub api_key: Option<String>,
    /// API base URL. Defaults to `https://api.anthropic.com/v1`.
    pub base_url: String,
    /// `anthropic-version` header. Defaults to `2023-06-01`.
    pub version: String,
    /// Default model when none is named.
    pub default_model: String,
    /// Model used for [`Model::Cheapest`].
    pub cheapest_model: String,
    /// Model used for [`Model::Smartest`].
    pub smartest_model: String,
}

impl Default for Anthropic {
    fn default() -> Self {
        Self {
            api_key: None,
            base_url: "https://api.anthropic.com/v1".to_owned(),
            version: "2023-06-01".to_owned(),
            default_model: "claude-sonnet-5-5".to_owned(),
            cheapest_model: "claude-haiku-5-5".to_owned(),
            smartest_model: "claude-fable-5-2".to_owned(),
        }
    }
}

impl Anthropic {
    /// Build Anthropic settings with `api_key` (useful for runtime / BYOK provider overrides).
    #[must_use]
    pub fn with_api_key(api_key: impl Into<String>) -> Self {
        Self::default().api_key(api_key)
    }

    /// Read Anthropic settings from `env`.
    #[must_use]
    pub fn from_env(env: &Env) -> Self {
        let defaults = Self::default();
        Self {
            api_key: env.get::<String>("ANTHROPIC_API_KEY").filter(|k| !k.is_empty()),
            base_url: env
                .get::<String>("ANTHROPIC_BASE_URL")
                .filter(|u| !u.is_empty())
                .unwrap_or(defaults.base_url),
            version: env
                .get::<String>("ANTHROPIC_VERSION")
                .filter(|v| !v.is_empty())
                .unwrap_or(defaults.version),
            default_model: env
                .get::<String>("ANTHROPIC_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.default_model),
            cheapest_model: env
                .get::<String>("ANTHROPIC_CHEAPEST_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.cheapest_model),
            smartest_model: env
                .get::<String>("ANTHROPIC_SMARTEST_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.smartest_model),
        }
    }

    /// Set the API key sent in `x-api-key`.
    #[must_use]
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Set the API base URL.
    #[must_use]
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Set the `anthropic-version` header.
    #[must_use]
    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.version = version.into();
        self
    }

    /// Set the default model ID.
    #[must_use]
    pub fn default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }

    /// Set the model used for [`Model::Cheapest`].
    #[must_use]
    pub fn cheapest_model(mut self, model: impl Into<String>) -> Self {
        self.cheapest_model = model.into();
        self
    }

    /// Set the model used for [`Model::Smartest`].
    #[must_use]
    pub fn smartest_model(mut self, model: impl Into<String>) -> Self {
        self.smartest_model = model.into();
        self
    }
}

impl fmt::Debug for Anthropic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Anthropic")
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .field("base_url", &self.base_url)
            .field("version", &self.version)
            .field("default_model", &self.default_model)
            .field("cheapest_model", &self.cheapest_model)
            .field("smartest_model", &self.smartest_model)
            .finish()
    }
}

impl From<Anthropic> for ProviderConfig {
    fn from(config: Anthropic) -> Self {
        Self::Anthropic(config)
    }
}

/// Settings for OpenAI's Responses API.
///
/// Reads `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_ORGANIZATION`, `OPENAI_PROJECT`,
/// `OPENAI_MODEL`, `OPENAI_CHEAPEST_MODEL`, and `OPENAI_SMARTEST_MODEL`.
#[derive(Clone, PartialEq, Eq)]
pub struct OpenAi {
    /// API key sent as a bearer token.
    pub api_key: Option<String>,
    /// API base URL. Defaults to `https://api.openai.com/v1`.
    pub base_url: String,
    /// Optional `OpenAI-Organization` header.
    pub organization: Option<String>,
    /// Optional `OpenAI-Project` header.
    pub project: Option<String>,
    /// Default model when none is named.
    pub default_model: String,
    /// Model used for [`Model::Cheapest`].
    pub cheapest_model: String,
    /// Model used for [`Model::Smartest`].
    pub smartest_model: String,
}

impl Default for OpenAi {
    fn default() -> Self {
        Self {
            api_key: None,
            base_url: "https://api.openai.com/v1".to_owned(),
            organization: None,
            project: None,
            default_model: "gpt-6.2-sol".to_owned(),
            cheapest_model: "gpt-6-luna".to_owned(),
            smartest_model: "gpt-6.2-astra".to_owned(),
        }
    }
}

impl OpenAi {
    /// Build OpenAI settings with `api_key` (useful for runtime / BYOK provider overrides).
    #[must_use]
    pub fn with_api_key(api_key: impl Into<String>) -> Self {
        Self::default().api_key(api_key)
    }

    /// Read OpenAI settings from `env`.
    #[must_use]
    pub fn from_env(env: &Env) -> Self {
        let defaults = Self::default();
        Self {
            api_key: env.get::<String>("OPENAI_API_KEY").filter(|k| !k.is_empty()),
            base_url: env
                .get::<String>("OPENAI_BASE_URL")
                .filter(|u| !u.is_empty())
                .unwrap_or(defaults.base_url),
            organization: env.get::<String>("OPENAI_ORGANIZATION").filter(|o| !o.is_empty()),
            project: env.get::<String>("OPENAI_PROJECT").filter(|p| !p.is_empty()),
            default_model: env
                .get::<String>("OPENAI_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.default_model),
            cheapest_model: env
                .get::<String>("OPENAI_CHEAPEST_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.cheapest_model),
            smartest_model: env
                .get::<String>("OPENAI_SMARTEST_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.smartest_model),
        }
    }

    /// Set the API key sent as a bearer token.
    #[must_use]
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Set the API base URL.
    #[must_use]
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Set the `OpenAI-Organization` header.
    #[must_use]
    pub fn organization(mut self, organization: impl Into<String>) -> Self {
        self.organization = Some(organization.into());
        self
    }

    /// Set the `OpenAI-Project` header.
    #[must_use]
    pub fn project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// Set the default model ID.
    #[must_use]
    pub fn default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }

    /// Set the model used for [`Model::Cheapest`].
    #[must_use]
    pub fn cheapest_model(mut self, model: impl Into<String>) -> Self {
        self.cheapest_model = model.into();
        self
    }

    /// Set the model used for [`Model::Smartest`].
    #[must_use]
    pub fn smartest_model(mut self, model: impl Into<String>) -> Self {
        self.smartest_model = model.into();
        self
    }
}

impl fmt::Debug for OpenAi {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAi")
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .field("base_url", &self.base_url)
            .field("organization", &self.organization)
            .field("project", &self.project)
            .field("default_model", &self.default_model)
            .field("cheapest_model", &self.cheapest_model)
            .field("smartest_model", &self.smartest_model)
            .finish()
    }
}

impl From<OpenAi> for ProviderConfig {
    fn from(config: OpenAi) -> Self {
        Self::OpenAi(config)
    }
}

/// Settings for Google Gemini's Interactions API (`gemini`).
///
/// Sends requests to `<base_url>/interactions` (and `<base_url>/interactions?alt=sse` when
/// streaming) with `x-goog-api-key`.
///
/// Reads `GEMINI_API_KEY`, `GEMINI_URL` (or `GEMINI_BASE_URL`), `GEMINI_MODEL`,
/// `GEMINI_CHEAPEST_MODEL`, and `GEMINI_SMARTEST_MODEL`.
#[derive(Clone, PartialEq, Eq)]
pub struct Gemini {
    /// API key sent in `x-goog-api-key`.
    pub api_key: Option<String>,
    /// API base URL. Defaults to `https://generativelanguage.googleapis.com/v1beta`.
    pub base_url: String,
    /// Extra HTTP headers sent on every request.
    pub headers: BTreeMap<String, String>,
    /// Default model when none is named.
    pub default_model: String,
    /// Model used for [`Model::Cheapest`].
    pub cheapest_model: String,
    /// Model used for [`Model::Smartest`].
    pub smartest_model: String,
}

impl Default for Gemini {
    fn default() -> Self {
        Self {
            api_key: None,
            base_url: "https://generativelanguage.googleapis.com/v1beta".to_owned(),
            headers: BTreeMap::new(),
            default_model: "gemini-4-hydrogen".to_owned(),
            cheapest_model: "gemini-3.5-flash-lite".to_owned(),
            smartest_model: "gemini-4-carbon".to_owned(),
        }
    }
}

impl Gemini {
    /// Build Gemini settings with `api_key` (useful for runtime / BYOK provider overrides).
    #[must_use]
    pub fn with_api_key(api_key: impl Into<String>) -> Self {
        Self::default().api_key(api_key)
    }

    /// Read Gemini settings from `env`.
    #[must_use]
    pub fn from_env(env: &Env) -> Self {
        let defaults = Self::default();
        Self {
            api_key: env.get::<String>("GEMINI_API_KEY").filter(|k| !k.is_empty()),
            base_url: env
                .get::<String>("GEMINI_URL")
                .or_else(|| env.get::<String>("GEMINI_BASE_URL"))
                .filter(|u| !u.is_empty())
                .unwrap_or(defaults.base_url),
            headers: BTreeMap::new(),
            default_model: env
                .get::<String>("GEMINI_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.default_model),
            cheapest_model: env
                .get::<String>("GEMINI_CHEAPEST_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.cheapest_model),
            smartest_model: env
                .get::<String>("GEMINI_SMARTEST_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.smartest_model),
        }
    }

    /// Set the API key sent in `x-goog-api-key`.
    #[must_use]
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Set the API base URL.
    #[must_use]
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Set the default model ID.
    #[must_use]
    pub fn default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }

    /// Set the model used for [`Model::Cheapest`].
    #[must_use]
    pub fn cheapest_model(mut self, model: impl Into<String>) -> Self {
        self.cheapest_model = model.into();
        self
    }

    /// Set the model used for [`Model::Smartest`].
    #[must_use]
    pub fn smartest_model(mut self, model: impl Into<String>) -> Self {
        self.smartest_model = model.into();
        self
    }

    /// Add an extra HTTP header sent with every request.
    #[must_use]
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }
}

impl fmt::Debug for Gemini {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Gemini")
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .field("base_url", &self.base_url)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("default_model", &self.default_model)
            .field("cheapest_model", &self.cheapest_model)
            .field("smartest_model", &self.smartest_model)
            .finish()
    }
}

impl From<Gemini> for ProviderConfig {
    fn from(config: Gemini) -> Self {
        Self::Gemini(config)
    }
}

/// Settings for Laravel Cloud's AI Model Gateway (`laravel-cloud`).
///
/// Routes Claude models (`anthropic/*` and `claude-*`) to `<url>/v1/anthropic/v1/messages` using
/// Anthropic's Messages protocol with bearer auth, and routes all other models to
/// `<url>/v1/openai/v1/responses` using stateless OpenAI Responses.
///
/// Reads `LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY`, `LARAVEL_CLOUD_MODEL_GATEWAY_URL`,
/// `LARAVEL_CLOUD_MODEL`, `LARAVEL_CLOUD_CHEAPEST_MODEL`, and `LARAVEL_CLOUD_SMARTEST_MODEL`.
#[derive(Clone, PartialEq, Eq)]
pub struct LaravelCloud {
    /// API key sent as `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
    /// Gateway root URL. Defaults to `https://gateway.laravel.cloud`.
    pub url: String,
    /// `anthropic-version` header sent to the Anthropic Messages endpoint. Defaults to `2023-06-01`.
    pub version: String,
    /// Optional `anthropic-beta` header sent to the Anthropic Messages endpoint.
    pub anthropic_beta: Option<String>,
    /// Extra HTTP headers sent on every gateway request.
    pub headers: BTreeMap<String, String>,
    /// Default model when none is named.
    pub default_model: String,
    /// Model used for [`Model::Cheapest`].
    pub cheapest_model: String,
    /// Model used for [`Model::Smartest`].
    pub smartest_model: String,
}

impl Default for LaravelCloud {
    fn default() -> Self {
        Self {
            api_key: None,
            url: "https://gateway.laravel.cloud".to_owned(),
            version: "2023-06-01".to_owned(),
            anthropic_beta: None,
            headers: BTreeMap::new(),
            default_model: "anthropic/claude-sonnet-5-5".to_owned(),
            cheapest_model: "anthropic/claude-haiku-5-5".to_owned(),
            smartest_model: "anthropic/claude-fable-5-2".to_owned(),
        }
    }
}

impl LaravelCloud {
    /// Build Laravel Cloud Model Gateway settings with `api_key` (useful for runtime / BYOK overrides).
    #[must_use]
    pub fn with_api_key(api_key: impl Into<String>) -> Self {
        Self::default().api_key(api_key)
    }

    /// Read Laravel Cloud Model Gateway settings from `env`.
    #[must_use]
    pub fn from_env(env: &Env) -> Self {
        let defaults = Self::default();
        Self {
            api_key: env
                .get::<String>("LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY")
                .filter(|k| !k.is_empty()),
            url: env
                .get::<String>("LARAVEL_CLOUD_MODEL_GATEWAY_URL")
                .filter(|u| !u.is_empty())
                .unwrap_or(defaults.url),
            version: defaults.version,
            anthropic_beta: None,
            headers: BTreeMap::new(),
            default_model: env
                .get::<String>("LARAVEL_CLOUD_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.default_model),
            cheapest_model: env
                .get::<String>("LARAVEL_CLOUD_CHEAPEST_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.cheapest_model),
            smartest_model: env
                .get::<String>("LARAVEL_CLOUD_SMARTEST_MODEL")
                .filter(|m| !m.is_empty())
                .unwrap_or(defaults.smartest_model),
        }
    }

    /// Set the API key sent as a bearer token.
    #[must_use]
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Set the gateway root URL.
    #[must_use]
    pub fn url(mut self, url: impl Into<String>) -> Self {
        self.url = url.into();
        self
    }

    /// Set the default model ID.
    #[must_use]
    pub fn default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }

    /// Set the model used for [`Model::Cheapest`].
    #[must_use]
    pub fn cheapest_model(mut self, model: impl Into<String>) -> Self {
        self.cheapest_model = model.into();
        self
    }

    /// Set the model used for [`Model::Smartest`].
    #[must_use]
    pub fn smartest_model(mut self, model: impl Into<String>) -> Self {
        self.smartest_model = model.into();
        self
    }

    /// Add an extra HTTP header sent with every gateway request.
    #[must_use]
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }
}

impl fmt::Debug for LaravelCloud {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LaravelCloud")
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .field("url", &self.url)
            .field("version", &self.version)
            .field("anthropic_beta", &self.anthropic_beta)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("default_model", &self.default_model)
            .field("cheapest_model", &self.cheapest_model)
            .field("smartest_model", &self.smartest_model)
            .finish()
    }
}

impl From<LaravelCloud> for ProviderConfig {
    fn from(config: LaravelCloud) -> Self {
        Self::LaravelCloud(config)
    }
}

/// Settings for an OpenAI Chat Completions compatible endpoint (Ollama, Groq, DeepSeek, Mistral,
/// OpenRouter, xAI, vLLM, LM Studio).
#[derive(Clone, PartialEq, Eq)]
pub struct OpenAiCompatible {
    /// API base URL, such as `http://localhost:11434/v1`.
    pub base_url: String,
    /// Optional API key sent as a bearer token.
    pub api_key: Option<String>,
    /// Default model when none is named.
    pub default_model: String,
    /// Optional model for [`Model::Cheapest`].
    pub cheapest_model: Option<String>,
    /// Optional model for [`Model::Smartest`].
    pub smartest_model: Option<String>,
    /// Extra HTTP headers sent on every request.
    pub headers: BTreeMap<String, String>,
}

impl OpenAiCompatible {
    /// Create settings targeting `base_url` with no API key.
    #[must_use]
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: None,
            default_model: "llama3.2".to_owned(),
            cheapest_model: None,
            smartest_model: None,
            headers: BTreeMap::new(),
        }
    }

    /// Default settings for a local Ollama server at `http://localhost:11434/v1`.
    #[must_use]
    pub fn ollama() -> Self {
        Self::new("http://localhost:11434/v1")
    }

    /// Read Ollama settings from `OLLAMA_URL`, `OLLAMA_API_KEY`, and `OLLAMA_MODEL`.
    #[must_use]
    pub fn ollama_from_env(env: &Env) -> Self {
        let mut config = Self::ollama();
        if let Some(url) = env.get::<String>("OLLAMA_URL").filter(|u| !u.is_empty()) {
            config.base_url = url;
        }
        config.api_key = env.get::<String>("OLLAMA_API_KEY").filter(|k| !k.is_empty());
        if let Some(model) = env.get::<String>("OLLAMA_MODEL").filter(|m| !m.is_empty()) {
            config.default_model = model;
        }
        config
    }

    /// Set the API key sent as a bearer token.
    #[must_use]
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Set the default model ID.
    #[must_use]
    pub fn default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }

    /// Set the model used for [`Model::Cheapest`].
    #[must_use]
    pub fn cheapest_model(mut self, model: impl Into<String>) -> Self {
        self.cheapest_model = Some(model.into());
        self
    }

    /// Set the model used for [`Model::Smartest`].
    #[must_use]
    pub fn smartest_model(mut self, model: impl Into<String>) -> Self {
        self.smartest_model = Some(model.into());
        self
    }

    /// Add an extra HTTP header sent with every request.
    #[must_use]
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }
}

impl fmt::Debug for OpenAiCompatible {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiCompatible")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .field("default_model", &self.default_model)
            .field("cheapest_model", &self.cheapest_model)
            .field("smartest_model", &self.smartest_model)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl From<OpenAiCompatible> for ProviderConfig {
    fn from(config: OpenAiCompatible) -> Self {
        Self::OpenAiCompatible(config)
    }
}

/// A failover list of configured provider names tried in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failover {
    /// Provider names to try in order.
    pub providers: Vec<String>,
}

impl From<Failover> for ProviderConfig {
    fn from(config: Failover) -> Self {
        Self::Failover(config)
    }
}

/// Settings for a custom provider driver registered via `app.ai().extend(..)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomProvider {
    /// Registered driver name.
    pub driver: String,
    /// Optional default model ID.
    pub default_model: Option<String>,
    /// Optional cheapest model ID.
    pub cheapest_model: Option<String>,
    /// Optional smartest model ID.
    pub smartest_model: Option<String>,
    /// Driver-specific typed settings.
    pub settings: Option<DriverSettings>,
}

impl CustomProvider {
    fn new(driver: impl Into<String>) -> Self {
        Self {
            driver: driver.into(),
            default_model: None,
            cheapest_model: None,
            smartest_model: None,
            settings: None,
        }
    }

    /// Set the default model ID.
    #[must_use]
    pub fn default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        self
    }

    /// Set the model used for [`Model::Cheapest`].
    #[must_use]
    pub fn cheapest_model(mut self, model: impl Into<String>) -> Self {
        self.cheapest_model = Some(model.into());
        self
    }

    /// Set the model used for [`Model::Smartest`].
    #[must_use]
    pub fn smartest_model(mut self, model: impl Into<String>) -> Self {
        self.smartest_model = Some(model.into());
        self
    }

    /// Attach typed settings read by the driver factory via [`ProviderDefinition::settings`](crate::ai::ProviderDefinition::settings).
    #[must_use]
    pub fn settings<T: fmt::Debug + Send + Sync + 'static>(mut self, settings: T) -> Self {
        self.settings = Some(crate::config::driver_settings(settings));
        self
    }
}

impl From<CustomProvider> for ProviderConfig {
    fn from(config: CustomProvider) -> Self {
        Self::Custom(config)
    }
}
