use std::collections::VecDeque;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::extract::ConnectInfo;
use http::{HeaderMap, Method, StatusCode, header};
use serde_json::{Map, Value, json};

use crate::http::{Middleware, Next, Request, Response};

const ENTRIES: &str = "/_inertia/devtools/entries/";
const ID: &str = "x-inertia-devtools-id";
const MAX_PAGE: usize = 64 * 1024;
const MAX_ENTRIES: usize = 128;
const MAX_AGE: Duration = Duration::from_secs(600);

/// In-memory recorder for the Inertia browser extension.
#[derive(Default)]
pub struct Recorder(Mutex<VecDeque<Entry>>);

impl std::fmt::Debug for Recorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DevToolsRecorder").finish_non_exhaustive()
    }
}

struct Entry {
    id: String,
    started: Instant,
    json: bytes::Bytes,
}

#[derive(Clone)]
pub(super) struct Capture {
    id: Arc<str>,
    data: Arc<Mutex<Captured>>,
}

#[derive(Default)]
struct Captured {
    route: Option<Value>,
    component: Option<String>,
    page: Option<Value>,
}

impl Capture {
    pub(super) fn mark(&self, request: &Request) {
        let route = request.current_route();
        let route = json!({
            "uri": route.map_or("", crate::routing::CurrentRoute::uri),
            "name": null,
            "action": route.map(crate::routing::CurrentRoute::handler),
        });
        self.data.lock().unwrap_or_else(PoisonError::into_inner).route = Some(route);
    }

    pub(super) fn page(&self, page: &::inertia::Page) {
        let body = capture_page(page);
        let mut captured = self.data.lock().unwrap_or_else(PoisonError::into_inner);
        captured.component = Some(page.component.clone());
        captured.page = body;
    }

    pub(super) fn discovery(&self) -> String {
        format!(
            r#"<script data-inertia-devtools-id type="application/json">"{}"</script>"#,
            self.id
        )
    }
}

impl Middleware for Recorder {
    async fn handle(&self, mut request: Request, next: Next) -> crate::Result<Response> {
        if !local(&request) {
            return Ok(next.run(request).await);
        }
        if let Some(id) = request.path().strip_prefix(ENTRIES) {
            let body = (request.method() == Method::GET && id.len() == 32)
                .then(|| self.read(id))
                .flatten();
            return Ok(match body {
                Some(body) => Response::new(body).with_header(header::CONTENT_TYPE, "application/json"),
                None => Response::default().with_status(StatusCode::NOT_FOUND),
            }
            .with_header(header::CACHE_CONTROL, "no-store"));
        }
        let mut random = [0; 16];
        if getrandom::fill(&mut random).is_err() {
            return Ok(next.run(request).await);
        }
        let id = hex::encode(random);
        let capture = Capture {
            id: Arc::from(id.as_str()),
            data: Arc::default(),
        };
        let started = Instant::now();
        let timestamp = jiff::Timestamp::now();
        let method = request.method().clone();
        let url = request.url();
        let incoming = request.headers().clone();
        request.extensions_mut().insert(capture.clone());
        let mut response = next.run(request).await;
        let Captured { route, component, page } =
            std::mem::take(&mut *capture.data.lock().unwrap_or_else(PoisonError::into_inner));
        let Some(route) = route else { return Ok(response) };

        let kind = request_type(&incoming, component.is_some());
        let batch = correlation(&incoming, "x-inertia-devtools-parent");
        let parent = if kind == "prefetch" { &id } else { batch.unwrap_or(&id) };
        response = response
            .with_header(ID, id.as_str())
            .with_header("x-inertia-devtools-parent-out", parent)
            .with_header(header::CACHE_CONTROL, "no-store");

        let redirect = ["x-inertia-location", "x-inertia-redirect", "location"]
            .into_iter()
            .find_map(|key| response.headers().get(key)?.to_str().ok())
            .map(safe_url);
        let values = page.as_ref().and_then(|page| page["props"].as_object());
        let props: Map<String, Value> = values
            .into_iter()
            .flatten()
            .map(|(key, _)| (key.clone(), json!({})))
            .collect();
        let request_body = if incoming.contains_key(header::TRANSFER_ENCODING)
            || incoming.get(header::CONTENT_LENGTH).is_some_and(|value| value != "0")
        {
            json!({ "status": "omitted", "reason": "not-captured" })
        } else {
            json!({ "status": "empty" })
        };
        let response_body = match &page {
            Some(page) => json!({ "status": "present", "value": page }),
            None => {
                json!({ "status": "omitted", "reason": if component.is_some() { "too-large" } else { "non-inertia-response" } })
            }
        };
        let entry = json!({
            "__meta": {
                "id": id, "tabUuid": correlation(&incoming, "x-inertia-devtools-tab"), "batchId": batch,
                "timestamp": timestamp.to_string(), "utime": timestamp.as_second() as f64 + f64::from(timestamp.subsec_nanosecond()) / 1e9,
                "method": method.as_str(), "url": url, "component": component, "requestType": kind,
                "status": response.status().as_u16(), "serverTimingMs": started.elapsed().as_secs_f64() * 1000.0,
                "redirectLocation": redirect, "visitId": correlation(&incoming, "x-inertia-devtools-visit"),
            },
            "http": {
                "requestHeaders": headers(&incoming), "responseHeaders": headers(response.headers()),
                "requestBody": request_body, "responseBody": response_body,
            },
            "props": props, "propValues": values, "route": route, "renderSource": null, "componentPath": null,
        });
        let json = bytes::Bytes::from(entry.to_string());
        let mut entries = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if entries.len() == MAX_ENTRIES {
            entries.pop_front();
        }
        entries.push_back(Entry { id, started, json });
        Ok(response)
    }
}

impl Recorder {
    fn read(&self, id: &str) -> Option<bytes::Bytes> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(|entry| entry.id == id && entry.started.elapsed() < MAX_AGE)
            .map(|entry| entry.json.clone())
    }
}

fn local(request: &Request) -> bool {
    let host = request.host();
    request
        .extension::<ConnectInfo<SocketAddr>>()
        .is_some_and(|peer| peer.0.ip().to_canonical().is_loopback())
        && request.ip().is_loopback()
        && (host.eq_ignore_ascii_case("localhost")
            || host
                .trim_matches(['[', ']'])
                .parse::<IpAddr>()
                .is_ok_and(|ip| ip.is_loopback()))
}

fn request_type(headers: &HeaderMap, page: bool) -> &'static str {
    if headers.contains_key("precognition") {
        "precognition"
    } else if !headers.contains_key("x-inertia") {
        if page { "initial" } else { "http" }
    } else if headers.contains_key("x-inertia-devtools-deferred") {
        "deferred"
    } else if headers.contains_key("x-inertia-devtools-poll") {
        "poll"
    } else if headers.contains_key("x-inertia-partial-component") {
        "partial"
    } else if headers.get("purpose").is_some_and(|value| value == "prefetch") {
        "prefetch"
    } else {
        "navigate"
    }
}

fn headers(source: &HeaderMap) -> Map<String, Value> {
    [
        "accept",
        "content-type",
        "x-inertia",
        "x-inertia-version",
        "x-inertia-partial-component",
        "x-inertia-partial-data",
        ID,
        "x-inertia-devtools-parent-out",
    ]
    .into_iter()
    .filter_map(|key| {
        let value = source.get(key)?.to_str().ok()?;
        (value.len() <= 1024).then(|| (key.to_owned(), json!(value)))
    })
    .collect()
}

fn correlation<'a>(headers: &'a HeaderMap, key: &str) -> Option<&'a str> {
    let value = headers.get(key)?.to_str().ok()?;
    (!value.is_empty()
        && value.len() <= 256
        && value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_: .".contains(&c) && c != b' '))
    .then_some(value)
}

fn safe_url(url: &str) -> &str {
    url.split(['?', '#']).next().unwrap_or_default()
}

fn capture_page(page: &::inertia::Page) -> Option<Value> {
    struct Limit(Vec<u8>);
    impl std::io::Write for Limit {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.0.len() + buf.len() > MAX_PAGE {
                return Err(std::io::Error::other("page exceeds the recorder limit"));
            }
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut encoded = Limit(Vec::new());
    serde_json::to_writer(&mut encoded, page).ok()?;
    let mut value: Value = serde_json::from_slice(&encoded.0).ok()?;
    redact(&mut value);
    if let Some(url) = value["url"].as_str() {
        value["url"] = json!(safe_url(url));
    }
    Some(value)
}

fn redact(value: &mut Value) {
    match value {
        Value::Object(values) => {
            for (key, value) in values {
                let normalized = key.to_ascii_lowercase().replace(['_', '-', '.'], "");
                if ["password", "secret", "token", "cookie", "authorization", "apikey"]
                    .iter()
                    .any(|key| normalized.contains(key))
                    || normalized == "head"
                {
                    *value = json!("[REDACTED]");
                } else {
                    redact(value);
                }
            }
        }
        Value::Array(values) => values.iter_mut().for_each(redact),
        _ => {}
    }
}
