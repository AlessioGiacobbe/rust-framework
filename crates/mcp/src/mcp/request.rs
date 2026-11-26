//! What a handler can learn about the MCP request it serves, and how it reports progress.

use axum::extract::FromRequestParts;
use http::HeaderMap;
use http::request::Parts;
use rmcp::model::{CompletionInfo, CustomNotification, ProgressNotificationParam, ProgressToken};
use rmcp::service::{Peer, RoleServer, ServiceError};
use serde::Serialize;
use serde_json::Value;

use crate::{Error, Result};

/// The MCP message a handler is serving, kept in the request's extensions.
#[derive(Clone)]
pub(crate) struct Call {
    pub(crate) meta: Value,
    /// What the client declared, in the request's `_meta` or else at `initialize`.
    pub(crate) capabilities: Value,
    pub(crate) uri: Option<String>,
    pub(crate) peer: Option<Peer<RoleServer>>,
}

impl Call {
    pub(crate) fn of(parts: &Parts) -> Option<&Self> {
        parts.extensions.get::<Self>()
    }
}

/// The MCP request a tool, prompt, or resource is serving. Take it as an argument.
///
/// ```
/// use laravel::mcp;
///
/// /// Says whether the client can sample.
/// #[mcp::tool]
/// pub async fn sampling(request: mcp::Request) -> String {
///     request.client_supports("sampling").to_string()
/// }
/// ```
#[derive(Debug, Clone)]
pub struct Request {
    meta: Value,
    capabilities: Value,
    uri: Option<String>,
    headers: HeaderMap,
}

impl Request {
    /// The request's `_meta`, or `null` when it has none.
    #[must_use]
    pub fn meta(&self) -> &Value {
        &self.meta
    }

    /// The URI being read, for a resource.
    #[must_use]
    pub fn uri(&self) -> Option<&str> {
        self.uri.as_deref()
    }

    /// The headers of the HTTP request that carried the message. A stdio server has none.
    #[must_use]
    pub fn headers(&self) -> &HeaderMap {
        &self.headers
    }

    /// Whether the client declared a capability, by its dot-separated path, such as
    /// `sampling.tools`. A capability that the client declares as an object counts as supported.
    #[must_use]
    pub fn client_supports(&self, capability: &str) -> bool {
        let found = capability
            .split('.')
            .try_fold(&self.capabilities, |value, key| value.get(key));

        match found {
            Some(Value::Bool(supported)) => *supported,
            Some(Value::Null) | None => false,
            Some(_) => true,
        }
    }
}

impl<S: Send + Sync> FromRequestParts<S> for Request {
    type Rejection = Error;

    async fn from_request_parts(parts: &mut Parts, _: &S) -> Result<Self> {
        let call = Call::of(parts).ok_or_else(|| crate::error::fail("`mcp::Request` only works in an MCP handler"))?;

        Ok(Self {
            meta: call.meta.clone(),
            capabilities: call.capabilities.clone(),
            uri: call.uri.clone(),
            headers: parts.headers.clone(),
        })
    }
}

/// Reports a tool's progress to the client while it runs. Take it as an argument.
///
/// When the client sent no `progressToken`, [`report`](Self::report) does nothing.
///
/// ```
/// use laravel::mcp::{self, Progress};
///
/// /// Imports the files.
/// #[mcp::tool]
/// pub async fn import(files: Vec<String>, progress: Progress) -> laravel::Result<String> {
///     for (index, file) in files.iter().enumerate() {
///         progress.report(index + 1, files.len(), format!("Importing {file}...")).await?;
///     }
///     Ok("Imported.".to_owned())
/// }
/// ```
#[derive(Clone)]
pub struct Progress {
    token: Option<ProgressToken>,
    peer: Option<Peer<RoleServer>>,
}

impl std::fmt::Debug for Progress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Progress")
            .field("token", &self.token)
            .finish_non_exhaustive()
    }
}

impl Progress {
    /// Sends a progress notification: `progress` of `total`, with a message.
    ///
    /// # Errors
    ///
    /// Fails when the notification can't be sent, such as when the client disconnected.
    pub async fn report(&self, progress: usize, total: usize, message: impl Into<String>) -> Result<()> {
        if let (Some(token), Some(peer)) = (&self.token, &self.peer) {
            let mut params = ProgressNotificationParam::new(token.clone(), progress as f64);
            params.total = Some(total as f64);
            params.message = Some(message.into());
            sent(peer.notify_progress(params).await);
        }

        Ok(())
    }

    /// Sends any notification, such as `processing/step`, with its params.
    ///
    /// # Errors
    ///
    /// Fails when `params` doesn't serialize.
    pub async fn notify(&self, method: &str, params: impl Serialize) -> Result<()> {
        if let Some(peer) = &self.peer {
            let notification = CustomNotification::new(method, Some(serde_json::to_value(params)?));
            sent(peer.send_notification(notification.into()).await);
        }

        Ok(())
    }
}

fn sent(result: std::result::Result<(), ServiceError>) {
    if let Err(error) = result {
        crate::foundation::telemetry::logging(&error, || {
            tracing::debug!(%error, "an MCP notification wasn't sent");
        });
    }
}

impl<S: Send + Sync> FromRequestParts<S> for Progress {
    type Rejection = Error;

    async fn from_request_parts(parts: &mut Parts, _: &S) -> Result<Self> {
        let call = Call::of(parts);

        Ok(Self {
            token: call
                .and_then(|call| call.meta.get("progressToken"))
                .and_then(|token| serde_json::from_value(token.clone()).ok()),
            peer: call.and_then(|call| call.peer.clone()),
        })
    }
}

/// The suggestions a completion function returns for an argument.
///
/// ```
/// use laravel::mcp::Completion;
///
/// async fn languages(value: String) -> Completion {
///     Completion::matching(["french", "german", "hindi"], &value)
/// }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Completion {
    values: Vec<String>,
    total: usize,
}

impl Completion {
    /// The most suggestions a completion sends.
    pub const LIMIT: usize = CompletionInfo::MAX_VALUES;

    /// The values that start with `value`, ignoring case.
    pub fn matching<I: IntoIterator<Item = S>, S: Into<String>>(values: I, value: &str) -> Self {
        let prefix = value.to_lowercase();
        Self::values(
            values
                .into_iter()
                .map(Into::into)
                .filter(|candidate: &String| candidate.to_lowercase().starts_with(&prefix)),
        )
    }

    /// These values, unfiltered.
    pub fn values<I: IntoIterator<Item = S>, S: Into<String>>(values: I) -> Self {
        let values: Vec<String> = values.into_iter().map(Into::into).collect();
        Self {
            total: values.len(),
            values,
        }
    }

    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    pub(crate) fn info(&self) -> CompletionInfo {
        let values: Vec<String> = self.values.iter().take(Self::LIMIT).cloned().collect();
        let has_more = self.total > values.len();
        CompletionInfo::with_pagination(values, u32::try_from(self.total).ok(), has_more)
            .expect("a completion sends at most `LIMIT` values")
    }
}
