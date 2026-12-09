//! Single-step [`TextProvider`] contract, custom driver registration, and provider resolution.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::StreamExt;
use futures_util::future::BoxFuture;

use super::config::{
    Ai as Settings, Anthropic, CustomProvider, Failover, Gemini, LaravelCloud, Model, OpenAi, OpenAiCompatible,
    ProviderConfig,
};
use super::error::ProviderError;
use super::providers::{
    AnthropicProvider, GeminiProvider, LaravelCloudProvider, OpenAiCompatibleProvider, OpenAiProvider,
};
use super::step::{StepEvent, StepRequest, StepResponse, StepStream};
use crate::config::DriverSettings;
use crate::container::Container;
use crate::context::{Context, Internals as _};
use crate::{Error, Result};

/// A single-step text generation provider.
///
/// Implement [`stream_step`](Self::stream_step) to add a provider and register it by name with
/// `app.ai().extend(..)`. The framework owns the multi-step tool loop, middleware, retries, and
/// failover; [`generate_step`](Self::generate_step) defaults to collecting `stream_step` so
/// streamed and non-streamed runs agree by construction.
pub trait TextProvider: Send + Sync + 'static {
    /// Stream one generation step from the model.
    fn stream_step(&self, request: &StepRequest) -> impl Future<Output = Result<StepStream>> + Send;

    /// Run one generation step to completion. Defaults to collecting [`stream_step`](Self::stream_step).
    fn generate_step(&self, request: &StepRequest) -> impl Future<Output = Result<StepResponse>> + Send {
        async move {
            let mut stream = self.stream_step(request).await?;
            collect_step_stream(&mut stream, &request.provider, &request.model).await
        }
    }
}

pub(crate) async fn collect_step_stream(stream: &mut StepStream, provider: &str, model: &str) -> Result<StepResponse> {
    collect_step_stream_with_usage(stream, provider, model)
        .await
        .map_err(|(error, _)| error)
}

pub(crate) async fn collect_step_stream_with_usage(
    stream: &mut StepStream,
    provider: &str,
    model: &str,
) -> std::result::Result<StepResponse, (Error, Option<super::message::Usage>)> {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    let mut citations = Vec::new();
    let mut reported_usage = None;
    let mut finish = None;

    while let Some(event) = stream.next().await {
        let event = match event {
            Ok(event) => event,
            Err(error) => return Err((error, reported_usage)),
        };
        match event {
            StepEvent::TextDelta { delta, .. } => text.push_str(&delta),
            StepEvent::ReasoningDelta { delta, .. } => reasoning.push_str(&delta),
            StepEvent::ToolCall(call) => tool_calls.push(call),
            StepEvent::Citation(citation) => citations.push(citation),
            StepEvent::Usage(usage) => reported_usage = Some(usage),
            StepEvent::Finish(response) => finish = Some(response),
            StepEvent::TextStart { .. }
            | StepEvent::TextEnd { .. }
            | StepEvent::ReasoningStart { .. }
            | StepEvent::ReasoningEnd { .. }
            | StepEvent::ToolInputStart { .. }
            | StepEvent::ToolInputDelta { .. }
            | StepEvent::ProviderTool { .. } => {}
        }
    }

    if let Some(mut response) = finish {
        if response.text.is_empty() && !text.is_empty() {
            response.text = text;
        }
        if response.reasoning.is_empty() && !reasoning.is_empty() {
            response.reasoning = reasoning;
        }
        if response.tool_calls.is_empty() && !tool_calls.is_empty() {
            response.tool_calls = tool_calls;
        }
        if response.citations.is_empty() && !citations.is_empty() {
            response.citations = citations;
        }
        if response.provider.is_empty() {
            response.provider = provider.to_owned();
        }
        if response.model.is_empty() {
            response.model = model.to_owned();
        }
        return Ok(response);
    }

    Err((
        Error::from(ProviderError::new(
            provider,
            None,
            "provider stream ended without a finish event",
            true,
        )),
        reported_usage,
    ))
}

pub(crate) trait ErasedTextProvider: Send + Sync {
    fn stream_step<'a>(&'a self, request: &'a StepRequest) -> BoxFuture<'a, Result<StepStream>>;
    fn generate_step<'a>(&'a self, request: &'a StepRequest) -> BoxFuture<'a, Result<StepResponse>>;
}

impl<P: TextProvider> ErasedTextProvider for P {
    fn stream_step<'a>(&'a self, request: &'a StepRequest) -> BoxFuture<'a, Result<StepStream>> {
        Box::pin(TextProvider::stream_step(self, request))
    }

    fn generate_step<'a>(&'a self, request: &'a StepRequest) -> BoxFuture<'a, Result<StepResponse>> {
        Box::pin(TextProvider::generate_step(self, request))
    }
}

/// Definition handed to a custom provider factory registered via `app.ai().extend(..)`.
#[derive(Debug, Clone)]
pub struct ProviderDefinition {
    /// Configured provider name from `src/config/ai.rs`.
    pub name: String,
    /// Driver name.
    pub driver: String,
    settings: Option<DriverSettings>,
}

impl ProviderDefinition {
    /// Read the typed settings attached via [`CustomProvider::settings`].
    #[must_use]
    pub fn settings<T: Send + Sync + 'static>(&self) -> Option<&T> {
        DriverSettings::downcast(self.settings.as_ref(), &self.name).ok()
    }
}

type DriverFactory =
    Arc<dyn Fn(Container, ProviderDefinition) -> BoxFuture<'static, Result<Arc<dyn ErasedTextProvider>>> + Send + Sync>;

/// Custom AI provider drivers registered during application startup via `app.ai().extend(..)`.
#[derive(Default)]
pub struct Drivers {
    factories: HashMap<String, DriverFactory>,
}

impl fmt::Debug for Drivers {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Drivers")
            .field("drivers", &self.factories.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl Drivers {
    /// Register a custom [`TextProvider`] driver under `name` (matched case-insensitively).
    pub fn extend<P, F, Fut>(&mut self, name: impl Into<String>, factory: F) -> &mut Self
    where
        P: TextProvider,
        F: Fn(Container, ProviderDefinition) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<P>> + Send + 'static,
    {
        let factory = Arc::new(factory);
        self.factories.insert(
            name.into().to_ascii_lowercase(),
            Arc::new(move |app, definition| {
                let factory = Arc::clone(&factory);
                Box::pin(async move {
                    let provider = factory(app, definition).await?;
                    Ok(Arc::new(provider) as Arc<dyn ErasedTextProvider>)
                })
            }),
        );
        self
    }
}

/// Application-scoped AI runtime part stored in `App::parts`.
#[derive(Clone)]
pub struct Registry {
    inner: Arc<RegistryInner>,
}

struct RegistryInner {
    factories: HashMap<String, DriverFactory>,
    settings: Settings,
    instances: Mutex<HashMap<String, Arc<dyn ErasedTextProvider>>>,
    fakes: crate::testing::fake_stack::FakeStack<super::fake::Recording>,
}

impl fmt::Debug for Registry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Registry")
            .field("default_provider", &self.inner.settings.default)
            .field("providers", &self.inner.settings.providers.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

/// Validate configured AI providers and construct the [`Registry`] part during application boot.
///
/// # Errors
///
/// Fails when the default provider isn't defined, a custom provider names an unregistered driver,
/// or a failover list is empty or references an unknown provider.
pub fn registry(drivers: Drivers, settings: &Settings) -> Result<Registry> {
    if !settings.providers.contains_key(&settings.default) {
        return Err(Error::msg(format!(
            "default AI provider `{}` isn't defined in `config::ai::Ai`",
            settings.default
        )));
    }

    for (name, config) in &settings.providers {
        match config {
            ProviderConfig::Custom(custom) => {
                let key = custom.driver.to_ascii_lowercase();
                if !drivers.factories.contains_key(&key) {
                    return Err(Error::msg(format!(
                        "AI provider `{name}` uses driver `{}`, which isn't registered with `app.ai().extend(..)`",
                        custom.driver
                    )));
                }
            }
            ProviderConfig::Failover(failover) => {
                if failover.providers.is_empty() {
                    return Err(Error::msg(format!(
                        "failover AI provider `{name}` must list at least one provider"
                    )));
                }
                for target in &failover.providers {
                    if !settings.providers.contains_key(target) {
                        return Err(Error::msg(format!(
                            "failover AI provider `{name}` references unknown provider `{target}`"
                        )));
                    }
                    if matches!(settings.providers.get(target), Some(ProviderConfig::Failover(_))) {
                        return Err(Error::msg(format!(
                            "failover AI provider `{name}` can't nest another failover provider `{target}`"
                        )));
                    }
                }
            }
            ProviderConfig::Anthropic(_)
            | ProviderConfig::OpenAi(_)
            | ProviderConfig::Gemini(_)
            | ProviderConfig::LaravelCloud(_)
            | ProviderConfig::OpenAiCompatible(_) => {}
        }
    }

    Ok(Registry {
        inner: Arc::new(RegistryInner {
            factories: drivers.factories,
            settings: settings.clone(),
            instances: Mutex::new(HashMap::new()),
            fakes: crate::testing::fake_stack::FakeStack::default(),
        }),
    })
}

/// Provider target passed to [`PendingPrompt::provider`](super::PendingPrompt::provider),
/// [`PendingPrompt::fallback`](super::PendingPrompt::fallback), or
/// [`AgentOptions::provider`](super::AgentOptions::provider).
///
/// Accepts a configured provider name (`"anthropic"`, `"gemini"`, `"laravel-cloud"`), an on-demand
/// provider config built at runtime with a user's own API key (such as [`Anthropic::with_api_key`],
/// [`OpenAi::with_api_key`], [`Gemini::with_api_key`], [`LaravelCloud::with_api_key`], or
/// [`OpenAiCompatible::new`]), a runtime failover sequence ([`failover`]), or a direct
/// [`TextProvider`] instance ([`custom_provider`]).
#[derive(Clone)]
pub struct ProviderTarget(ProviderTargetKind);

#[derive(Clone)]
enum ProviderTargetKind {
    Named(String),
    Config {
        name: Option<String>,
        config: Box<ProviderConfig>,
    },
    Failover(Vec<ProviderTarget>),
    Instance {
        name: String,
        default_model: Option<String>,
        provider: Arc<dyn ErasedTextProvider>,
    },
}

impl fmt::Debug for ProviderTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            ProviderTargetKind::Named(name) => formatter.debug_tuple("Named").field(name).finish(),
            ProviderTargetKind::Config { name, config } => formatter
                .debug_struct("Config")
                .field("name", name)
                .field("config", config)
                .finish(),
            ProviderTargetKind::Failover(list) => formatter.debug_tuple("Failover").field(list).finish(),
            ProviderTargetKind::Instance {
                name, default_model, ..
            } => formatter
                .debug_struct("Instance")
                .field("name", name)
                .field("default_model", default_model)
                .finish_non_exhaustive(),
        }
    }
}

impl ProviderTarget {
    /// Build a runtime failover target that tries `targets` in order.
    #[must_use]
    pub fn failover<I, P>(targets: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: IntoProvider,
    {
        Self(ProviderTargetKind::Failover(
            targets.into_iter().map(IntoProvider::into_provider).collect(),
        ))
    }

    /// Chain a fallback provider after this target, forming or extending a runtime failover list.
    #[must_use]
    pub fn or(self, fallback: impl IntoProvider) -> Self {
        let next = fallback.into_provider();
        match self.0 {
            ProviderTargetKind::Failover(mut list) => {
                list.push(next);
                Self(ProviderTargetKind::Failover(list))
            }
            first => Self(ProviderTargetKind::Failover(vec![Self(first), next])),
        }
    }

    /// Wrap a runtime [`TextProvider`] instance directly without registering a named driver.
    #[must_use]
    pub fn custom<P: TextProvider>(provider: P) -> Self {
        Self::custom_named("custom", provider)
    }

    /// Wrap a runtime [`TextProvider`] instance under a custom display name.
    #[must_use]
    pub fn custom_named<P: TextProvider>(name: impl Into<String>, provider: P) -> Self {
        Self(ProviderTargetKind::Instance {
            name: name.into(),
            default_model: None,
            provider: Arc::new(provider),
        })
    }

    /// Override the display name reported in `Response.provider`, events, and tracing for a
    /// runtime provider config or custom instance.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        match &mut self.0 {
            ProviderTargetKind::Config { name: slot, .. } => *slot = Some(name.into()),
            ProviderTargetKind::Instance { name: slot, .. } => *slot = name.into(),
            ProviderTargetKind::Named(_) | ProviderTargetKind::Failover(_) => {}
        }
        self
    }

    /// Set a fallback model ID on a custom [`ProviderTarget`].
    #[must_use]
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        if let ProviderTargetKind::Instance { default_model, .. } = &mut self.0 {
            *default_model = Some(model.into());
        }
        self
    }

    pub(crate) fn display_name(&self) -> String {
        match &self.0 {
            ProviderTargetKind::Named(name) => name.clone(),
            ProviderTargetKind::Config { name, config } => name.clone().unwrap_or_else(|| config.driver().to_owned()),
            ProviderTargetKind::Failover(list) => {
                list.first().map_or_else(|| "failover".to_owned(), Self::display_name)
            }
            ProviderTargetKind::Instance { name, .. } => name.clone(),
        }
    }
}

/// Value accepted by `.provider(..)` and `.fallback(..)` on
/// [`PendingPrompt`](super::PendingPrompt) and [`AgentOptions`](super::AgentOptions).
pub trait IntoProvider {
    /// Convert this value into a [`ProviderTarget`].
    fn into_provider(self) -> ProviderTarget;
}

impl<T: Into<ProviderTarget>> IntoProvider for T {
    fn into_provider(self) -> ProviderTarget {
        self.into()
    }
}

impl From<&str> for ProviderTarget {
    fn from(name: &str) -> Self {
        Self(ProviderTargetKind::Named(name.to_owned()))
    }
}

impl From<String> for ProviderTarget {
    fn from(name: String) -> Self {
        Self(ProviderTargetKind::Named(name))
    }
}

impl From<&String> for ProviderTarget {
    fn from(name: &String) -> Self {
        Self(ProviderTargetKind::Named(name.clone()))
    }
}

impl From<ProviderConfig> for ProviderTarget {
    fn from(config: ProviderConfig) -> Self {
        Self(ProviderTargetKind::Config {
            name: None,
            config: Box::new(config),
        })
    }
}

impl From<Anthropic> for ProviderTarget {
    fn from(config: Anthropic) -> Self {
        Self::from(ProviderConfig::Anthropic(config))
    }
}

impl From<OpenAi> for ProviderTarget {
    fn from(config: OpenAi) -> Self {
        Self::from(ProviderConfig::OpenAi(config))
    }
}

impl From<Gemini> for ProviderTarget {
    fn from(config: Gemini) -> Self {
        Self::from(ProviderConfig::Gemini(config))
    }
}

impl From<LaravelCloud> for ProviderTarget {
    fn from(config: LaravelCloud) -> Self {
        Self::from(ProviderConfig::LaravelCloud(config))
    }
}

impl From<OpenAiCompatible> for ProviderTarget {
    fn from(config: OpenAiCompatible) -> Self {
        Self::from(ProviderConfig::OpenAiCompatible(config))
    }
}

impl From<Failover> for ProviderTarget {
    fn from(config: Failover) -> Self {
        Self::from(ProviderConfig::Failover(config))
    }
}

impl From<CustomProvider> for ProviderTarget {
    fn from(config: CustomProvider) -> Self {
        Self::from(ProviderConfig::Custom(config))
    }
}

/// Build a runtime failover [`ProviderTarget`] across configured or on-demand providers.
#[must_use]
pub fn failover<I, P>(targets: I) -> ProviderTarget
where
    I: IntoIterator<Item = P>,
    P: IntoProvider,
{
    ProviderTarget::failover(targets)
}

/// Wrap a runtime [`TextProvider`] instance directly for `.provider(ai::custom_provider(..))`.
#[must_use]
pub fn custom_provider<P: TextProvider>(provider: P) -> ProviderTarget {
    ProviderTarget::custom(provider)
}

pub(crate) struct ResolvedTarget {
    pub(crate) provider_name: String,
    pub(crate) model: String,
    pub(crate) provider: Arc<dyn ErasedTextProvider>,
}

impl Registry {
    pub(crate) fn current() -> Option<Self> {
        Context::current().map(|context| context.part::<Self>().clone())
    }

    pub(crate) fn expect(helper: &str) -> Self {
        let context = Context::expect(helper);
        context.part::<Self>().clone()
    }

    pub(crate) fn fakes(&self) -> &crate::testing::fake_stack::FakeStack<super::fake::Recording> {
        &self.inner.fakes
    }

    pub(crate) fn default_provider_name(&self) -> &str {
        &self.inner.settings.default
    }

    /// Resolve a [`ProviderTarget`] (configured name, on-demand config, runtime failover list, or
    /// custom runtime instance) and optional [`Model`] into concrete attempts.
    pub(crate) async fn resolve_target(
        &self,
        target: Option<&ProviderTarget>,
        model: Option<&Model>,
    ) -> Result<Vec<ResolvedTarget>> {
        match target.map(|t| &t.0) {
            None => self.resolve_named(&self.inner.settings.default, model).await,
            Some(ProviderTargetKind::Named(name)) => self.resolve_named(name, model).await,
            Some(ProviderTargetKind::Config { name, config }) => {
                self.resolve_ephemeral_config(name.as_deref(), config, model).await
            }
            Some(ProviderTargetKind::Failover(list)) => {
                if list.is_empty() {
                    return Err(Error::msg(
                        "runtime AI failover list must contain at least one provider",
                    ));
                }
                let mut resolved = Vec::with_capacity(list.len());
                for (index, item) in list.iter().enumerate() {
                    let item_model = match model {
                        Some(Model::Named(_)) if index > 0 => None,
                        other => other,
                    };
                    let mut nested = Box::pin(self.resolve_target(Some(item), item_model)).await?;
                    resolved.append(&mut nested);
                }
                Ok(resolved)
            }
            Some(ProviderTargetKind::Instance {
                name,
                default_model,
                provider,
            }) => {
                let resolved_model = match model {
                    Some(Model::Named(m)) => m.clone(),
                    _ => default_model.clone().unwrap_or_else(|| "default".to_owned()),
                };
                Ok(vec![ResolvedTarget {
                    provider_name: name.clone(),
                    model: resolved_model,
                    provider: Arc::clone(provider),
                }])
            }
        }
    }

    async fn resolve_named(&self, provider_name: &str, model: Option<&Model>) -> Result<Vec<ResolvedTarget>> {
        let config = self.inner.settings.provider(provider_name).ok_or_else(|| {
            Error::msg(format!(
                "AI provider `{provider_name}` isn't defined in `config::ai::Ai`"
            ))
        })?;

        match config {
            ProviderConfig::Failover(failover) => {
                let mut targets = Vec::with_capacity(failover.providers.len());
                for (index, target_name) in failover.providers.iter().enumerate() {
                    // A named model applies to the first provider; tiers (`Cheapest`/`Smartest`) apply across all...
                    let target_model = match model {
                        Some(Model::Named(_)) if index > 0 => None,
                        other => other,
                    };
                    targets.push(self.resolve_single(target_name, target_model).await?);
                }
                Ok(targets)
            }
            _ => Ok(vec![self.resolve_single(provider_name, model).await?]),
        }
    }

    async fn resolve_ephemeral_config(
        &self,
        name_override: Option<&str>,
        config: &ProviderConfig,
        model: Option<&Model>,
    ) -> Result<Vec<ResolvedTarget>> {
        if let ProviderConfig::Failover(failover) = config {
            if failover.providers.is_empty() {
                return Err(Error::msg(
                    "runtime AI failover list must contain at least one provider",
                ));
            }
            let mut targets = Vec::with_capacity(failover.providers.len());
            for (index, target_name) in failover.providers.iter().enumerate() {
                let target_model = match model {
                    Some(Model::Named(_)) if index > 0 => None,
                    other => other,
                };
                targets.push(self.resolve_single(target_name, target_model).await?);
            }
            return Ok(targets);
        }

        let name = name_override.unwrap_or_else(|| config.driver());
        let resolved_model = config.resolve_model(model).unwrap_or_else(|| "default".to_owned());
        let provider = self.build_provider(name, config).await?;
        Ok(vec![ResolvedTarget {
            provider_name: name.to_owned(),
            model: resolved_model,
            provider,
        }])
    }

    pub(crate) async fn resolve_single(&self, provider_name: &str, model: Option<&Model>) -> Result<ResolvedTarget> {
        let config = self.inner.settings.provider(provider_name).ok_or_else(|| {
            Error::msg(format!(
                "AI provider `{provider_name}` isn't defined in `config::ai::Ai`"
            ))
        })?;

        let resolved_model = config.resolve_model(model).unwrap_or_else(|| "default".to_owned());
        let provider = self.get_or_build(provider_name, config).await?;

        Ok(ResolvedTarget {
            provider_name: provider_name.to_owned(),
            model: resolved_model,
            provider,
        })
    }

    async fn get_or_build(&self, name: &str, config: &ProviderConfig) -> Result<Arc<dyn ErasedTextProvider>> {
        if let Some(existing) = self
            .inner
            .instances
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(name)
            .cloned()
        {
            return Ok(existing);
        }

        let built = self.build_provider(name, config).await?;

        let mut guard = self.inner.instances.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = guard.entry(name.to_owned()).or_insert_with(|| Arc::clone(&built));
        Ok(Arc::clone(entry))
    }

    async fn build_provider(&self, name: &str, config: &ProviderConfig) -> Result<Arc<dyn ErasedTextProvider>> {
        match config {
            ProviderConfig::Anthropic(settings) => Ok(Arc::new(AnthropicProvider::new(name, settings.clone()))),
            ProviderConfig::OpenAi(settings) => Ok(Arc::new(OpenAiProvider::new(name, settings.clone()))),
            ProviderConfig::Gemini(settings) => Ok(Arc::new(GeminiProvider::new(name, settings.clone()))),
            ProviderConfig::LaravelCloud(settings) => Ok(Arc::new(LaravelCloudProvider::new(name, settings.clone()))),
            ProviderConfig::OpenAiCompatible(settings) => {
                Ok(Arc::new(OpenAiCompatibleProvider::new(name, settings.clone())))
            }
            ProviderConfig::Custom(custom) => self.build_custom(name, custom).await,
            ProviderConfig::Failover(_) => Err(Error::msg(format!(
                "`{name}` is a failover list, not a concrete provider"
            ))),
        }
    }

    async fn build_custom(&self, name: &str, custom: &CustomProvider) -> Result<Arc<dyn ErasedTextProvider>> {
        let key = custom.driver.to_ascii_lowercase();
        let factory = self.inner.factories.get(&key).ok_or_else(|| {
            Error::msg(format!(
                "AI driver `{}` isn't registered with `app.ai().extend(..)`",
                custom.driver
            ))
        })?;

        let container = Context::expect("resolving custom AI provider").services().container();
        let definition = ProviderDefinition {
            name: name.to_owned(),
            driver: custom.driver.clone(),
            settings: custom.settings.clone(),
        };

        factory(container, definition).await
    }
}
