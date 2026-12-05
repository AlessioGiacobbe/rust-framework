//! Laravel Cloud AI Model Gateway provider (`laravel-cloud`).
//!
//! Routes Claude models (`anthropic/*` and `claude-*`) to `<url>/v1/anthropic/v1/messages` using
//! Anthropic's Messages protocol with bearer auth, and routes all other models to
//! `<url>/v1/openai/v1/responses` using stateless OpenAI Responses.

use futures_util::StreamExt;
use serde_json::Value;

use super::{AnthropicProvider, OpenAiProvider};
use crate::ai::config::{Anthropic, LaravelCloud, OpenAi};
use crate::ai::message::{AttachmentSource, ContentPart, Message, Role};
use crate::ai::provider::TextProvider;
use crate::ai::step::{ProviderOptions, StepEvent, StepRequest, StepResponse, StepStream};
use crate::{Error, Result};

pub(crate) struct LaravelCloudProvider {
    anthropic: AnthropicProvider,
    open_responses: OpenAiProvider,
}

impl LaravelCloudProvider {
    pub(crate) fn new(name: &str, config: LaravelCloud) -> Self {
        let root = gateway_root_url(&config.url);

        let anthropic_config = Anthropic {
            api_key: config.api_key.clone(),
            base_url: format!("{root}/v1/anthropic/v1"),
            version: config.version.clone(),
            default_model: config.default_model.clone(),
            cheapest_model: config.cheapest_model.clone(),
            smartest_model: config.smartest_model.clone(),
        };

        let openai_config = OpenAi {
            api_key: config.api_key,
            base_url: format!("{root}/v1/openai/v1"),
            organization: None,
            project: None,
            default_model: config.default_model,
            cheapest_model: config.cheapest_model,
            smartest_model: config.smartest_model,
        };

        let anthropic =
            AnthropicProvider::for_laravel_cloud(name, anthropic_config, config.anthropic_beta, config.headers.clone());
        let open_responses = OpenAiProvider::for_laravel_cloud(name, openai_config, config.headers);

        Self {
            anthropic,
            open_responses,
        }
    }
}

impl TextProvider for LaravelCloudProvider {
    async fn generate_step(&self, request: &StepRequest) -> Result<StepResponse> {
        validate_attachments(&request.messages)?;

        let requested_model = request.model.clone();
        if uses_anthropic(&requested_model) {
            let adapted = adapt_for_anthropic(request);
            let mut response = self.anthropic.generate_step(&adapted).await?;
            // Preserve the requested catalog model ID rather than an upstream ARN or unprefixed ID...
            response.model = requested_model;
            Ok(response)
        } else {
            let adapted = adapt_for_open_responses(request);
            let mut response = self.open_responses.generate_step(&adapted).await?;
            response.continuation_token = None;
            Ok(response)
        }
    }

    async fn stream_step(&self, request: &StepRequest) -> Result<StepStream> {
        validate_attachments(&request.messages)?;

        let requested_model = request.model.clone();
        if uses_anthropic(&requested_model) {
            let adapted = adapt_for_anthropic(request);
            let inner = self.anthropic.stream_step(&adapted).await?;
            let mapped = inner.map(move |item| {
                item.map(|event| match event {
                    StepEvent::Finish(mut response) => {
                        response.model = requested_model.clone();
                        StepEvent::Finish(response)
                    }
                    other => other,
                })
            });
            Ok(Box::pin(mapped))
        } else {
            let adapted = adapt_for_open_responses(request);
            let inner = self.open_responses.stream_step(&adapted).await?;
            let mapped = inner.map(|item| {
                item.map(|event| match event {
                    StepEvent::Finish(mut response) => {
                        response.continuation_token = None;
                        StepEvent::Finish(response)
                    }
                    other => other,
                })
            });
            Ok(Box::pin(mapped))
        }
    }
}

/// Normalize the gateway root URL by stripping trailing slashes and any API path suffixes.
pub(crate) fn gateway_root_url(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return "https://gateway.laravel.cloud".to_owned();
    }

    for suffix in ["/v1/anthropic/v1", "/v1/anthropic", "/v1/openai/v1", "/v1/openai"] {
        if let Some(stripped) = trimmed.strip_suffix(suffix) {
            return stripped.to_owned();
        }
    }

    trimmed.to_owned()
}

fn uses_anthropic(model: &str) -> bool {
    model.starts_with("anthropic/") || model.starts_with("claude-")
}

fn catalog_anthropic_model(model: &str) -> String {
    model.strip_prefix("anthropic/").unwrap_or(model).to_owned()
}

fn validate_attachments(messages: &[Message]) -> Result<()> {
    for message in messages {
        for part in &message.content {
            let ContentPart::Attachment(attachment) = part else {
                continue;
            };
            if matches!(attachment.source, AttachmentSource::Url { .. }) {
                return Err(Error::msg(
                    "The Laravel Cloud AI gateway does not support remote file URLs. Attach the file contents instead.",
                ));
            }
        }
    }
    Ok(())
}

/// Whether `block` is an Open Responses output item rather than an Anthropic content block.
fn is_open_responses_item(block: &Value) -> bool {
    let Some(obj) = block.as_object() else {
        return false;
    };
    if obj.contains_key("role") {
        return true;
    }
    let kind = obj.get("type").and_then(Value::as_str).unwrap_or_default();
    matches!(kind, "message" | "reasoning" | "function_call" | "function_call_output")
        || kind.ends_with("_call")
        || kind.contains(':')
}

fn adapt_for_anthropic(request: &StepRequest) -> StepRequest {
    let mut adapted = request.clone();
    adapted.model = catalog_anthropic_model(&request.model);
    adapted.continuation_token = None;

    for message in &mut adapted.messages {
        if message.role == Role::Assistant
            && message
                .replay_blocks
                .iter()
                .any(|block| is_open_responses_item(&block.data))
        {
            message.replay_blocks.clear();
        }
    }

    adapted.provider_options =
        merge_provider_options(&request.provider_options, &["anthropic", "laravel-cloud"], "anthropic");
    adapted
}

fn adapt_for_open_responses(request: &StepRequest) -> StepRequest {
    let mut adapted = request.clone();
    adapted.continuation_token = None;

    for message in &mut adapted.messages {
        if message.role == Role::Assistant
            && !message.replay_blocks.is_empty()
            && !message
                .replay_blocks
                .iter()
                .all(|block| is_open_responses_item(&block.data))
        {
            message.replay_blocks.clear();
        }
    }

    adapted.provider_options = merge_provider_options(
        &request.provider_options,
        &["openai", "open-responses", "laravel-cloud"],
        "openai",
    );
    adapted
}

fn merge_provider_options(source: &ProviderOptions, sources: &[&str], target: &str) -> ProviderOptions {
    let mut merged = ProviderOptions::new();
    for key in sources {
        if let Some(entries) = source.for_provider(key) {
            for (field, value) in entries {
                merged = merged.set(target, field.clone(), value.clone());
            }
        }
    }
    merged
}
