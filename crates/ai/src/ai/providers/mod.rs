//! Built-in text provider implementations using `laravel::http::client`.

mod anthropic;
mod gemini;
mod laravel_cloud;
mod openai;
mod openai_compatible;

pub(crate) use anthropic::AnthropicProvider;
pub(crate) use gemini::GeminiProvider;
pub(crate) use laravel_cloud::LaravelCloudProvider;
pub(crate) use openai::OpenAiProvider;
pub(crate) use openai_compatible::OpenAiCompatibleProvider;

/// Normalize a JSON Schema for OpenAI's `strict: true` mode: every `object` schema sets
/// `additionalProperties: false` and lists every property key in `required`, turning originally
/// optional properties into nullable types so `Option<T>` deserializes cleanly.
pub(crate) fn normalize_openai_strict_schema(schema: &Value) -> Value {
    let Some(obj) = schema.as_object() else {
        return schema.clone();
    };

    let mut out = obj.clone();

    if let Some(Value::Object(props)) = obj.get("properties") {
        let orig_required: std::collections::HashSet<&str> = obj
            .get("required")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();

        let mut new_props = serde_json::Map::new();
        let mut all_required = Vec::with_capacity(props.len());
        for (key, prop_schema) in props {
            let mut normalized = normalize_openai_strict_schema(prop_schema);
            if !orig_required.contains(key.as_str()) {
                normalized = make_nullable(normalized);
            }
            new_props.insert(key.clone(), normalized);
            all_required.push(Value::String(key.clone()));
        }

        out.insert("properties".into(), Value::Object(new_props));
        out.insert("required".into(), Value::Array(all_required));
        out.insert("additionalProperties".into(), Value::Bool(false));
    }

    if let Some(items) = obj.get("items") {
        out.insert("items".into(), normalize_openai_strict_schema(items));
    }

    for combinator in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(variants)) = obj.get(combinator) {
            out.insert(
                combinator.into(),
                Value::Array(variants.iter().map(normalize_openai_strict_schema).collect()),
            );
        }
    }

    Value::Object(out)
}

fn make_nullable(schema: Value) -> Value {
    if let Some(obj) = schema.as_object() {
        if let Some(Value::String(ty)) = obj.get("type") {
            if ty == "null" {
                return schema;
            }
            let mut updated = obj.clone();
            updated.insert("type".into(), serde_json::json!([ty, "null"]));
            return Value::Object(updated);
        }
        if let Some(Value::Array(types)) = obj.get("type") {
            if types.iter().any(|t| t.as_str() == Some("null")) {
                return schema;
            }
            let mut updated = obj.clone();
            let mut next = types.clone();
            next.push(serde_json::json!("null"));
            updated.insert("type".into(), Value::Array(next));
            return Value::Object(updated);
        }
    }
    serde_json::json!({ "anyOf": [schema, { "type": "null" }] })
}

use serde_json::Value;

use super::error::{InsufficientCredits, Overloaded, ProviderError, RateLimited, parse_retry_after};
use crate::Error;
use crate::http::client::Response;

/// Map an unsuccessful HTTP response from a provider into a typed AI error.
pub(crate) fn map_http_error(provider: &str, response: &Response) -> Error {
    let status = response.status().as_u16();
    let retry_after = parse_retry_after(response.header("retry-after"));
    let body = response.text();
    let parsed: Option<Value> = serde_json::from_str(&body).ok();
    let message = parsed
        .as_ref()
        .and_then(|v| {
            v.pointer("/error/message")
                .or_else(|| v.get("message"))
                .and_then(Value::as_str)
        })
        .unwrap_or_else(|| {
            if body.trim().is_empty() {
                response.status().canonical_reason().unwrap_or("request failed")
            } else {
                body.trim()
            }
        })
        .to_owned();

    let lower = message.to_ascii_lowercase();
    if status == 402
        || lower.contains("credit balance is too low")
        || lower.contains("insufficient_quota")
        || lower.contains("insufficient credits")
    {
        return Error::from(InsufficientCredits::new(provider, message));
    }

    if status == 429 {
        return Error::from(RateLimited::new(provider, message, retry_after));
    }

    if status == 503 || status == 529 || lower.contains("overloaded") {
        return Error::from(Overloaded::new(provider, message, retry_after));
    }

    let failoverable = status >= 500 || status == 408;
    let mut err = ProviderError::new(provider, Some(status), message, failoverable);
    if let Some(code) = parsed.as_ref().and_then(|v| {
        v.pointer("/error/type")
            .or_else(|| v.pointer("/error/code"))
            .and_then(Value::as_str)
    }) {
        err = err.with_code(code);
    }
    Error::from(err)
}

/// Map an unsuccessful HTTP response from the Laravel Cloud AI Model Gateway into a typed AI error.
///
/// Mirrors `HandlesLaravelCloudErrors`: treats `401`, `403`, and `429` (`error.code == "rate_limited"`
/// without a `Retry-After` header) as non-failoverable invalid API key errors, and treats
/// `[500, 502, 503, 504, 520, 522, 524, 529]` as transiently overloaded.
pub(crate) fn map_laravel_cloud_http_error(provider: &str, response: &Response) -> Error {
    let status = response.status().as_u16();
    let retry_after_header = response.header("retry-after").unwrap_or_default();
    let retry_after = parse_retry_after(Some(retry_after_header).filter(|h| !h.is_empty()));
    let body = response.text();
    let parsed: Option<Value> = serde_json::from_str(&body).ok();
    let error_code = parsed
        .as_ref()
        .and_then(|v| v.pointer("/error/code").and_then(Value::as_str));
    let message = parsed
        .as_ref()
        .and_then(|v| {
            v.pointer("/error/message")
                .or_else(|| v.get("message"))
                .and_then(Value::as_str)
        })
        .unwrap_or_else(|| {
            if body.trim().is_empty() {
                response.status().canonical_reason().unwrap_or("request failed")
            } else {
                body.trim()
            }
        })
        .to_owned();

    if status == 401
        || status == 403
        || (status == 429 && error_code == Some("rate_limited") && retry_after_header.is_empty())
    {
        return Error::from(ProviderError::new(provider, Some(status), message, false));
    }

    let lower = message.to_ascii_lowercase();
    if status == 402
        || lower.contains("credit balance is too low")
        || lower.contains("insufficient_quota")
        || lower.contains("insufficient credits")
    {
        return Error::from(InsufficientCredits::new(provider, message));
    }

    if status == 429 {
        return Error::from(RateLimited::new(provider, message, retry_after));
    }

    if matches!(status, 500 | 502 | 503 | 504 | 520 | 522 | 524 | 529) || lower.contains("overloaded") {
        return Error::from(Overloaded::new(provider, message, retry_after));
    }

    let failoverable = status >= 500 || status == 408;
    Error::from(ProviderError::new(provider, Some(status), message, failoverable))
}

/// Map an unsuccessful HTTP response from Google's Gemini Interactions API into a typed AI error.
///
/// Unwraps list-wrapped Gemini error payloads (`0.error`) and classifies `401`, `400` with
/// `API_KEY_INVALID`, and `403` unregistered/leaked-key responses as non-failoverable.
pub(crate) fn map_gemini_http_error(provider: &str, response: &Response) -> Error {
    let status = response.status().as_u16();
    let retry_after = parse_retry_after(response.header("retry-after"));
    let body = response.text();
    let parsed: Option<Value> = serde_json::from_str(&body).ok();
    let err_obj = parsed
        .as_ref()
        .and_then(|v| v.pointer("/0/error").or_else(|| v.get("error")));
    let message = err_obj
        .and_then(|e| e.get("message").and_then(Value::as_str))
        .unwrap_or_else(|| {
            if body.trim().is_empty() {
                response.status().canonical_reason().unwrap_or("request failed")
            } else {
                body.trim()
            }
        })
        .to_owned();

    let is_invalid_key = match status {
        401 => true,
        400 => err_obj
            .and_then(|e| e.get("details").and_then(Value::as_array))
            .is_some_and(|details| {
                details
                    .iter()
                    .any(|item| item.get("reason").and_then(Value::as_str) == Some("API_KEY_INVALID"))
            }),
        403 => message.contains("unregistered callers") || message.contains("reported as leaked"),
        _ => false,
    };

    if is_invalid_key {
        return Error::from(ProviderError::new(provider, Some(status), message, false));
    }

    let lower = message.to_ascii_lowercase();
    if status == 402 || lower.contains("insufficient_quota") || lower.contains("insufficient credits") {
        return Error::from(InsufficientCredits::new(provider, message));
    }

    if status == 429 {
        return Error::from(RateLimited::new(provider, message, retry_after));
    }

    if status == 503 || status == 529 || lower.contains("overloaded") {
        return Error::from(Overloaded::new(provider, message, retry_after));
    }

    let failoverable = status >= 500 || status == 408;
    Error::from(ProviderError::new(provider, Some(status), message, failoverable))
}
