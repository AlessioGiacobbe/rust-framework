//! Cross-origin resource sharing (CORS).

use std::convert::Infallible;
use std::sync::OnceLock;

use http::{HeaderMap, HeaderValue, Method, header};
use tower::{Layer as _, ServiceExt};
use tower_http::cors::{AllowHeaders, AllowMethods, AllowOrigin, CorsLayer, ExposeHeaders};

use crate::config::cors::{Allowed, Cors, OriginPattern};
use crate::error::Result;
use crate::http::{Middleware, Next};
use crate::http::{Request, Response};

/// Adds CORS headers to the responses for the paths in the `cors`
/// [config section](crate::config::cors::Cors), which are `api/*` by default, and answers their
/// preflight requests. It leaves other paths alone.
///
/// `HandleCors` is global middleware, so it runs before routing and answers preflight requests
/// even though no route handles `OPTIONS`. A preflight is an `OPTIONS` request with an
/// `Access-Control-Request-Method` header. Any other `OPTIONS` request reaches its route.
///
/// When the config allows any method or header, the response allows the methods and headers that
/// the preflight asks for. With `credentials`, an allowed origin of "any" becomes the request's own
/// origin, because browsers refuse `*` with credentials.
#[derive(Debug, Default)]
pub struct HandleCors {
    prepared: OnceLock<PreparedCors>,
}

#[derive(Debug)]
struct PreparedCors {
    origin: OriginPolicy,
    allow_credentials: Option<HeaderValue>,
    expose_headers: Option<HeaderValue>,
    vary: Option<HeaderValue>,
    preflight: CorsLayer,
}

#[derive(Debug)]
enum OriginPolicy {
    Any,
    Mirror,
    List {
        exact: Vec<HeaderValue>,
        patterns: Vec<OriginPattern>,
    },
}

impl OriginPolicy {
    fn allow_origin(&self, origin: Option<&HeaderValue>) -> Option<HeaderValue> {
        match self {
            Self::Any => Some(HeaderValue::from_static("*")),
            Self::Mirror => origin.cloned(),
            Self::List { exact, patterns } => {
                let origin = origin?;
                if exact.contains(origin)
                    || origin
                        .to_str()
                        .is_ok_and(|value| patterns.iter().any(|pattern| pattern.matches(value)))
                {
                    Some(origin.clone())
                } else {
                    None
                }
            }
        }
    }
}

impl PreparedCors {
    fn new(config: &Cors) -> Self {
        let origin = match &config.origins {
            Allowed::Any if config.credentials => OriginPolicy::Mirror,
            Allowed::Any => OriginPolicy::Any,
            Allowed::Only(origins) => {
                let (wildcards, exact): (Vec<_>, Vec<_>) = origins
                    .iter()
                    .cloned()
                    .partition(|origin| origin.as_bytes().contains(&b'*'));
                let mut patterns = config.origin_patterns.clone();
                patterns.extend(
                    wildcards
                        .iter()
                        .filter_map(|origin| origin.to_str().ok())
                        .map(OriginPattern::wildcard),
                );
                OriginPolicy::List { exact, patterns }
            }
        };

        let vary_origin = !matches!(origin, OriginPolicy::Any);
        let vary_method = !matches!(&config.methods, Allowed::Only(methods) if !has_wildcard(methods));
        let vary_headers = !matches!(&config.headers, Allowed::Only(headers) if !has_wildcard(headers));
        let mut vary_names = Vec::with_capacity(3);
        if vary_origin {
            vary_names.push("origin");
        }
        if vary_method {
            vary_names.push("access-control-request-method");
        }
        if vary_headers {
            vary_names.push("access-control-request-headers");
        }
        let vary = (!vary_names.is_empty())
            .then(|| HeaderValue::from_str(&vary_names.join(", ")).expect("vary header names are ASCII"));

        let allow_credentials = config.credentials.then_some(HeaderValue::from_static("true"));

        let exposed: Vec<&str> = config
            .exposed_headers
            .iter()
            .filter(|name| !(config.credentials && name.as_str() == "*"))
            .map(http::HeaderName::as_str)
            .collect();
        let expose_headers =
            (!exposed.is_empty()).then(|| HeaderValue::from_str(&exposed.join(", ")).expect("header names are ASCII"));

        Self {
            origin,
            allow_credentials,
            expose_headers,
            vary,
            preflight: layer(config),
        }
    }

    fn apply_response_headers(&self, allow_origin: Option<HeaderValue>, headers: &mut HeaderMap) {
        if let Some(vary) = &self.vary {
            headers.append(header::VARY, vary.clone());
        }
        if let Some(credentials) = &self.allow_credentials {
            headers.insert(header::ACCESS_CONTROL_ALLOW_CREDENTIALS, credentials.clone());
        }
        if let Some(expose) = &self.expose_headers {
            headers.insert(header::ACCESS_CONTROL_EXPOSE_HEADERS, expose.clone());
        }
        if let Some(origin) = allow_origin {
            headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        }
    }
}

pub(crate) enum CorsSync {
    Skip,
    Apply(Option<HeaderValue>),
    Preflight,
}

impl HandleCors {
    fn prepared(&self, config: &Cors) -> &PreparedCors {
        self.prepared.get_or_init(|| PreparedCors::new(config))
    }

    pub(crate) fn check_http(&self, parts: &http::request::Parts) -> CorsSync {
        use crate::context::Internals as _;

        let check = |config: &Cors| {
            let path = parts
                .extensions
                .get::<axum::extract::OriginalUri>()
                .map_or(&parts.uri, |original| &original.0)
                .path()
                .trim_matches('/');
            if !config
                .paths
                .iter()
                .any(|pattern| crate::str::Str::resembles(path, pattern.trim_matches('/')))
            {
                return CorsSync::Skip;
            }
            if is_preflight(parts) {
                return CorsSync::Preflight;
            }
            let prepared = self.prepared(config);
            CorsSync::Apply(prepared.origin.allow_origin(parts.headers.get(header::ORIGIN)))
        };

        if let Some(sync) = crate::context::Context::with_current(|ctx| check(&ctx.config().cors)) {
            return sync;
        }
        let shared = crate::config::config_of(&parts.extensions);
        check(&shared.cors)
    }

    pub(crate) fn apply_after(&self, allow_origin: Option<HeaderValue>, headers: &mut HeaderMap) {
        if let Some(prepared) = self.prepared.get() {
            prepared.apply_response_headers(allow_origin, headers);
        }
    }
}

impl Middleware for HandleCors {
    async fn handle(&self, request: Request, next: Next) -> Result<Response> {
        let shared = request.shared_config();
        let config = &shared.cors;
        if !config.paths.iter().any(|path| request.resembles(path)) {
            return Ok(next.run(request).await);
        }

        let prepared = self.prepared(config);
        if !is_preflight(request.parts()) {
            let allow_origin = prepared.origin.allow_origin(request.headers().get(header::ORIGIN));
            let mut response = next.run(request).await;
            prepared.apply_response_headers(allow_origin, response.headers_mut());
            return Ok(response);
        }

        let request = request.into_http();
        let application = tower::service_fn(|_request: http::Request<_>| async move {
            #[expect(unreachable_code, reason = "CORS preflight never forwards to the inner service")]
            Ok::<axum::response::Response, Infallible>(unreachable!(
                "CORS preflight never forwards to the inner application"
            ))
        });
        let response = prepared.preflight.layer(application).oneshot(request).await;

        Ok(Response::from_http(response.unwrap_or_else(|never| match never {})))
    }
}

fn is_preflight(parts: &http::request::Parts) -> bool {
    parts.method == Method::OPTIONS && parts.headers.contains_key(header::ACCESS_CONTROL_REQUEST_METHOD)
}

/// The CORS layer for the configuration. When the configuration allows any method or header,
/// either as "any" or by listing `*`, the layer mirrors the methods or headers that the request
/// asks for. A wildcard never covers `Authorization`, so a request with a bearer token would
/// otherwise fail its preflight.
fn layer(config: &Cors) -> CorsLayer {
    let origins = allowed_origins(config);
    let methods = match &config.methods {
        Allowed::Only(methods) if !has_wildcard(methods) => AllowMethods::list(methods.iter().cloned()),
        _ => AllowMethods::mirror_request(),
    };
    let headers = match &config.headers {
        Allowed::Only(headers) if !has_wildcard(headers) => AllowHeaders::list(headers.iter().cloned()),
        _ => AllowHeaders::mirror_request(),
    };
    // With credentials, browsers read an exposed `*` as a literal header name, so drop it...
    let exposed_headers = ExposeHeaders::list(
        config
            .exposed_headers
            .iter()
            .filter(|header| !(config.credentials && header.as_str() == "*"))
            .cloned(),
    );

    let layer = CorsLayer::new()
        .allow_origin(origins)
        .allow_methods(methods)
        .allow_headers(headers)
        .expose_headers(exposed_headers)
        .allow_credentials(config.credentials);

    match config.max_age {
        Some(max_age) => layer.max_age(*max_age),
        None => layer,
    }
}

/// The origins the configuration allows. Browsers refuse a wildcard origin alongside credentials,
/// so with credentials, an allowed origin of "any" mirrors the request's origin.
fn allowed_origins(config: &Cors) -> AllowOrigin {
    let origins = match &config.origins {
        Allowed::Any if config.credentials => return AllowOrigin::mirror_request(),
        Allowed::Any => return AllowOrigin::any(),
        Allowed::Only(origins) => origins,
    };

    let (wildcards, exact): (Vec<_>, Vec<_>) = origins
        .iter()
        .cloned()
        .partition(|origin| origin.as_bytes().contains(&b'*'));
    let mut patterns = config.origin_patterns.clone();
    patterns.extend(
        wildcards
            .iter()
            .filter_map(|origin| origin.to_str().ok())
            .map(OriginPattern::wildcard),
    );

    if patterns.is_empty() {
        return AllowOrigin::list(exact);
    }

    AllowOrigin::predicate(move |origin, _| {
        exact.contains(origin)
            || origin
                .to_str()
                .is_ok_and(|origin| patterns.iter().any(|pattern| pattern.matches(origin)))
    })
}

fn has_wildcard<T: AsRef<str>>(values: &[T]) -> bool {
    values.iter().any(|value| value.as_ref() == "*")
}
