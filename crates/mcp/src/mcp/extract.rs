//! Running the framework's extractors, such as `Inject<T>` and `Authenticated<User>`, for MCP
//! handlers. A handler gets the parts of the HTTP request that carried the MCP message, so
//! middleware's work, such as the signed-in user, reaches tools.

use std::future::Future;

use axum::extract::FromRequestParts;
use axum::response::IntoResponse;
use futures_util::future::BoxFuture;
use http::Method;
use http::request::Parts;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::errors::report::PendingError;
use crate::validation::{Valid, ValidatesRequest};
use crate::{Error, Result};

/// Turns an extractor's rejection into an error. A framework extractor rejects with an
/// [`Error`], which comes back as it was; other rejections keep their status.
pub(crate) fn rejected(rejection: impl IntoResponse) -> Error {
    let mut response = rejection.into_response();
    if let Some(PendingError(error)) = response.extensions_mut().remove::<PendingError>() {
        return error;
    }

    crate::abort(response.status())
}

#[doc(hidden)]
pub async fn __extract<T: FromRequestParts<()>>(parts: &mut Parts) -> Result<T> {
    T::from_request_parts(parts, &()).await.map_err(rejected)
}

/// Decodes and validates a primitive's arguments into `T`, as a form request would.
#[doc(hidden)]
pub async fn __input<T: DeserializeOwned + ValidatesRequest + Send>(parts: &Parts, arguments: Value) -> Result<T> {
    let request = request_with(parts, arguments)?;

    Ok(request.validate::<T>().await?)
}

/// Decodes and validates a tool's arguments into a [`Valid<T>`].
#[doc(hidden)]
pub async fn __valid<T: DeserializeOwned + ValidatesRequest + Send>(
    parts: &Parts,
    arguments: Value,
) -> Result<Valid<T>> {
    __input(parts, arguments).await.map(Valid)
}

/// A request whose input is `input`, with the headers and extensions of `parts`.
pub(crate) fn request_with(parts: &Parts, input: Value) -> Result<crate::http::Request> {
    let Value::Object(input) = input else {
        return Err(crate::abort_with(422, "The arguments must be a JSON object."));
    };
    let mut parts = parts.clone();
    parts.method = Method::POST;
    parts.uri = http::Uri::builder()
        .path_and_query(parts.uri.path())
        .build()
        .unwrap_or_default();

    Ok(crate::http::request::__with_input(parts, input))
}

/// A handler's return value: the value itself, or a `laravel::Result` of it.
pub trait IntoOutcome<O> {
    #[doc(hidden)]
    fn __into_outcome(self) -> Result<O>;
}

impl<O> IntoOutcome<O> for O {
    fn __into_outcome(self) -> Result<O> {
        Ok(self)
    }
}

impl<O> IntoOutcome<O> for Result<O> {
    fn __into_outcome(self) -> Result<O> {
        self
    }
}

/// An async function whose arguments are all extractors, such as `Inject<T>`, `Auth<User>`, and
/// [`mcp::Request`](super::Request), and which returns `O` or `laravel::Result<O>`.
///
/// `when` conditions, providers of dynamic primitives, and app metadata functions take this
/// shape.
pub trait Extracts<T, O>: Clone + Send + Sync + 'static {
    #[doc(hidden)]
    fn __call(&self, parts: Parts) -> BoxFuture<'static, Result<O>>;
}

/// An async completion function: the value typed so far, then extractors.
pub trait Completes<T>: Clone + Send + Sync + 'static {
    #[doc(hidden)]
    fn __call(&self, parts: Parts, value: String) -> BoxFuture<'static, Result<super::Completion>>;
}

macro_rules! extracts {
    ($($arg:ident),*) => {
        #[allow(non_snake_case, unused_mut, unused_variables, reason = "the zero-argument impl uses neither the parts nor the type names")]
        impl<F, Fut, O, $($arg,)*> Extracts<($($arg,)*), O> for F
        where
            F: Fn($($arg),*) -> Fut + Clone + Send + Sync + 'static,
            Fut: Future + Send + 'static,
            Fut::Output: IntoOutcome<O>,
            O: Send + 'static,
            $($arg: FromRequestParts<()> + Send + 'static,)*
        {
            fn __call(&self, mut parts: Parts) -> BoxFuture<'static, Result<O>> {
                let function = self.clone();
                Box::pin(async move {
                    $(let $arg = $arg::from_request_parts(&mut parts, &()).await.map_err(rejected)?;)*
                    function($($arg),*).await.__into_outcome()
                })
            }
        }

        #[allow(non_snake_case, unused_mut, unused_variables, reason = "the zero-argument impl uses neither the parts nor the type names")]
        impl<F, Fut, $($arg,)*> Completes<($($arg,)*)> for F
        where
            F: Fn(String, $($arg),*) -> Fut + Clone + Send + Sync + 'static,
            Fut: Future + Send + 'static,
            Fut::Output: IntoOutcome<super::Completion>,
            $($arg: FromRequestParts<()> + Send + 'static,)*
        {
            fn __call(&self, mut parts: Parts, value: String) -> BoxFuture<'static, Result<super::Completion>> {
                let function = self.clone();
                Box::pin(async move {
                    $(let $arg = $arg::from_request_parts(&mut parts, &()).await.map_err(rejected)?;)*
                    function(value, $($arg),*).await.__into_outcome()
                })
            }
        }
    };
}

extracts!();
extracts!(A1);
extracts!(A1, A2);
extracts!(A1, A2, A3);
extracts!(A1, A2, A3, A4);
extracts!(A1, A2, A3, A4, A5);
extracts!(A1, A2, A3, A4, A5, A6);
extracts!(A1, A2, A3, A4, A5, A6, A7);
extracts!(A1, A2, A3, A4, A5, A6, A7, A8);

/// Parses a URI template variable into a parameter's type: a [`RouteModel`] is found by its key,
/// and other types are deserialized from the text.
///
/// [`RouteModel`]: crate::routing::RouteModel
#[doc(hidden)]
pub struct __Bind<T>(std::marker::PhantomData<T>);

impl<T> __Bind<T> {
    #[must_use]
    pub const fn new() -> Self {
        Self(std::marker::PhantomData)
    }
}

impl<T> Default for __Bind<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> std::fmt::Debug for __Bind<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("__Bind")
    }
}

#[doc(hidden)]
pub trait __BindModel<T> {
    fn __bind(&self, name: &'static str, field: Option<&'static str>, value: String) -> BoxFuture<'static, Result<T>>;
}

impl<T: crate::routing::RouteModel> __BindModel<T> for &&__Bind<T> {
    fn __bind(&self, name: &'static str, field: Option<&'static str>, value: String) -> BoxFuture<'static, Result<T>> {
        Box::pin(async move {
            let parameter = crate::routing::__Parameter {
                name: name.to_owned(),
                value: value.clone(),
                field: field.map(str::to_owned),
            };
            T::__find_in_route(&parameter, &[])
                .await?
                .ok_or_else(|| super::server::not_found(&value))
        })
    }
}

#[doc(hidden)]
pub trait __BindValue<T> {
    fn __bind(&self, name: &'static str, field: Option<&'static str>, value: String) -> BoxFuture<'static, Result<T>>;
}

impl<T: DeserializeOwned + Send + 'static> __BindValue<T> for &__Bind<T> {
    fn __bind(&self, name: &'static str, field: Option<&'static str>, value: String) -> BoxFuture<'static, Result<T>> {
        Box::pin(async move {
            match field {
                Some(field) => Err(crate::error::fail(format!(
                    "the `{{{name}:{field}}}` variable names a field, which only a model is found by"
                ))),
                None => parse(name, &value),
            }
        })
    }
}

/// What `#[mcp::app]` defines beside its function, so `renders = page` fails to compile unless
/// `page` is an app.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct __App;

/// A template variable's text as `T`: as a string first, so `"007"` stays a string, then as JSON,
/// so `42` reads as a number.
pub(crate) fn parse<T: DeserializeOwned>(name: &str, value: &str) -> Result<T> {
    serde_json::from_value(Value::String(value.to_owned()))
        .or_else(|_| serde_json::from_str(value))
        .map_err(|error| crate::abort_with(422, format!("The `{name}` variable `{value}` is invalid: {error}")))
}

pub(crate) async fn allowed(when: Option<&super::primitives::When>, parts: &Parts) -> Result<bool> {
    match when {
        Some(when) => when(parts.clone()).await,
        None => Ok(true),
    }
}
