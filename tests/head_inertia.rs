#![cfg(all(feature = "inertia", feature = "minijinja"))]

use axum::Json;
use axum::routing::post;
use laravel::Application;
use laravel::config::Env;
use laravel::config::session::Driver;
use laravel::crypt::{Cipher, Encrypter};
use laravel::foundation::ApplicationBuilder;
use laravel::head::{self, Head, Robots};
use laravel::http::Request;
use laravel::inertia::{self, Inertia, Props, props};
use laravel::routing::Router;
use laravel::testing::MakesHttpRequests;
use serde_json::json;

use crate::support::TempDir;

const ROOT_VIEW: &str = "<html><head>{{ inertia_head }}</head><body>{{ inertia }}</body></html>";

const DASHBOARD_HEAD: [&str; 3] = [
    r#"<title data-inertia="title">Dashboard · Laravel</title>"#,
    r#"<meta data-inertia="description" name="description" content="Your application overview.">"#,
    r#"<link data-inertia="canonical" rel="canonical" href="http://localhost/dashboard">"#,
];

struct HandleInertiaRequests;

impl inertia::Middleware for HandleInertiaRequests {
    async fn share(&self, request: &Request) -> laravel::Result<Props> {
        if request.uri().path() == "/shared-head" {
            return Ok(props! { "head" => ["<img src=x onerror=alert(1)>"] });
        }

        Ok(Props::new())
    }

    fn configure(&self, config: inertia::Config) -> inertia::Config {
        config.share(|request| {
            if request.path() == "/configured-head" {
                return props! { "head" => ["<img src=x onerror=alert(1)>"] };
            }

            Props::new()
        })
    }

    fn error_page(&self) -> Option<&str> {
        Some("Error")
    }
}

fn configure(root: &TempDir, debug: bool) -> ApplicationBuilder {
    Application::configure()
        .replace_env(Env::from_iter([
            ("APP_BASE_PATH", root.to_str().unwrap()),
            ("APP_NAME", "Laravel"),
            ("APP_DEBUG", if debug { "true" } else { "false" }),
        ]))
        .with_config(|config, _| {
            config.app.key = Some(Encrypter::generate_key(Cipher::Aes256Cbc));
            config.session.driver = Driver::Memory;
        })
        .with_head(|head, config| {
            let name = &config.app.name;

            head.defaults(
                Head::new()
                    .title(name)
                    .title_template(format!("%s · {name}"))
                    .canonical(),
            );
            head.errors(Head::new().robots([Robots::NoIndex, Robots::Follow]));
        })
        .with_routing(|routing, _| {
            routing.web(|route: &mut Router| {
                route.get("/dashboard", |inertia: Inertia| async move {
                    head::merge(Head::new().title("Dashboard").description("Your application overview."));

                    inertia.render("Dashboard", props! { "greeting" => "Hello" })
                });
                route.get("/table", |inertia: Inertia| async move {
                    inertia.render("Table", props! { "head" => ["Name", "<img src=x onerror=alert(1)>"] })
                });
                route.get("/columns", || async {
                    inertia::render("Table", props! {}).with("head.columns", ["Name"])
                });
                route.get("/shared-head", || async { inertia::render("Table", props! {}) });
                route.get("/handler-head", |inertia: Inertia| async move {
                    inertia.share("head", ["<img src=x onerror=alert(1)>"]);

                    inertia.render("Table", props! {})
                });
                route.get("/configured-head", || async { inertia::render("Table", props! {}) });
                route.get("/posts/{post}", || async {
                    head::merge(Head::new().title("Hello World"));

                    Err::<(), _>(laravel::abort(404))
                });
            });
        })
        .with_middleware(|middleware, _| {
            middleware.web(|web| {
                web.append(inertia::middleware(HandleInertiaRequests));
            });
        })
}

fn app(name: &str, root_view: &str) -> (TempDir, Application) {
    let root = TempDir::with_files(
        &format!("head-inertia-{name}"),
        &[("resources/views/app.html", root_view)],
    );
    let app = configure(&root, false).create();

    (root, app)
}

#[tokio::test]
async fn inertia_visits_carry_the_keyed_head_as_a_prop() {
    let (_root, app) = app("visit", ROOT_VIEW);

    app.get("/dashboard")
        .header("x-inertia", "true")
        .await
        .assert_ok()
        .assert_inertia()
        .equals("head", DASHBOARD_HEAD)
        .equals("greeting", "Hello");
}

#[tokio::test]
async fn a_prop_named_like_the_head_prop_fails_the_page() {
    let (_root, app) = app("collision", ROOT_VIEW);

    for (uri, prop) in [
        ("/table", "the page prop `head`"),
        ("/columns", "the page prop `head.columns`"),
        ("/shared-head", "the shared prop `head`"),
        ("/handler-head", "the shared prop `head`"),
        ("/configured-head", "the shared prop `head`"),
    ] {
        for inertia in [false, true] {
            let mut request = app.get(uri);
            if inertia {
                request = request.header("x-inertia", "true");
            }
            let response = request.await;

            response.assert_internal_server_error();
            assert!(!response.text().contains("<img"), "{uri}: {}", response.text());
            assert_eq!(
                response.error().map(ToString::to_string).as_deref(),
                Some(
                    format!(
                        "{prop} would replace the head that Laravel shares as the Inertia prop `head`: \
                         rename it, or give the head another prop name with `HeadConfig::inertia_prop`"
                    )
                    .as_str()
                ),
                "{uri}"
            );
        }
    }
}

#[tokio::test]
async fn head_assertions_read_inertia_visits_and_first_visits_alike() {
    let (_root, app) = app("assertions", ROOT_VIEW);

    for inertia in [true, false] {
        let mut request = app.get("/dashboard");
        if inertia {
            request = request.header("x-inertia", "true");
        }

        request
            .await
            .assert_ok()
            .assert_head()
            .title("Dashboard · Laravel")
            .meta("description", "Your application overview.")
            .link("canonical", "http://localhost/dashboard")
            .missing("robots");
    }
}

#[tokio::test]
async fn partial_reloads_leave_the_head_out_unless_they_ask_for_it() {
    let (_root, app) = app("partial", ROOT_VIEW);
    let partial = |only: &'static str| {
        app.get("/dashboard")
            .header("x-inertia", "true")
            .header("x-inertia-partial-component", "Dashboard")
            .header("x-inertia-partial-data", only)
    };

    partial("greeting")
        .await
        .assert_ok()
        .assert_inertia()
        .equals("greeting", "Hello")
        .missing("head");
    partial("head")
        .await
        .assert_ok()
        .assert_inertia()
        .equals("head", DASHBOARD_HEAD)
        .missing("greeting");
}

#[tokio::test]
async fn inertia_error_pages_carry_the_error_metadata() {
    let (_root, app) = app("errors", ROOT_VIEW);

    app.get("/posts/1")
        .header("x-inertia", "true")
        .await
        .assert_not_found()
        .assert_inertia()
        .component("Error")
        .equals(
            "head",
            [
                r#"<title data-inertia="title">Not Found · Laravel</title>"#,
                r#"<meta data-inertia="robots" name="robots" content="noindex, follow">"#,
            ],
        );
}

#[tokio::test]
async fn the_root_view_renders_the_keyed_head() {
    let (_root, app) = app("document", ROOT_VIEW);

    let html = app.get("/dashboard").await.assert_ok().text();

    assert!(
        html.starts_with(&format!("<html><head>{}</head>", DASHBOARD_HEAD.join("\n"))),
        "{html}"
    );
}

#[tokio::test]
async fn the_prop_can_be_renamed() {
    let root = TempDir::with_files("head-inertia-renamed", &[("resources/views/app.html", ROOT_VIEW)]);
    let app = configure(&root, false)
        .with_head(|head, _| {
            head.inertia_prop("_head");
        })
        .create();

    app.get("/dashboard")
        .header("x-inertia", "true")
        .await
        .assert_ok()
        .assert_inertia()
        .equals("_head", DASHBOARD_HEAD)
        .missing("head");
}

#[tokio::test]
async fn ssr_head_elements_the_head_owns_are_dropped() {
    let ssr = crate::http_client::serve(axum::Router::new().route(
        "/__inertia_ssr",
        post(|| async {
            Json(json!({
                "head": [
                    r#"<title data-inertia="title">Dashboard · Laravel · Laravel</title>"#,
                    r#"<meta name="author" content="Taylor">"#,
                ],
                "body": r#"<div id="app">Rendered on the server</div>"#,
            }))
        }),
    ))
    .await;
    let root = TempDir::with_files(
        "head-inertia-ssr",
        &[("resources/views/app.html", ROOT_VIEW), ("public/hot", &ssr)],
    );
    let app = configure(&root, false)
        .with_config(|config, _| config.inertia.ssr = true)
        .create();

    let html = app.get("/dashboard").await.assert_ok().text();

    let head = [DASHBOARD_HEAD.as_slice(), &[r#"<meta name="author" content="Taylor">"#]].concat();
    assert!(
        html.starts_with(&format!("<html><head>{}</head>", head.join("\n"))),
        "{html}"
    );
    assert!(html.contains("Rendered on the server"), "{html}");
    assert_eq!(html.matches("<title").count(), 1, "{html}");
}

#[tokio::test]
async fn ssr_renders_through_the_configured_server() {
    let ssr = crate::http_client::serve(axum::Router::new().route(
        "/render",
        post(|| async { Json(json!({ "body": r#"<div id="app">Rendered on the server</div>"# })) }),
    ))
    .await;
    let root = TempDir::with_files(
        "head-inertia-ssr-url",
        &[("resources/views/app.html", ROOT_VIEW), ("bootstrap/ssr/app.js", "")],
    );
    let app = configure(&root, false)
        .with_config(move |config, _| {
            config.inertia.ssr = true;
            config.inertia.ssr_url = ssr;
        })
        .create();

    let html = app.get("/dashboard").await.assert_ok().text();

    assert!(html.contains("Rendered on the server"), "{html}");
}

#[tokio::test]
async fn head_in_a_root_view_is_a_template_error() {
    let root = TempDir::with_files(
        "head-inertia-head-call",
        &[(
            "resources/views/app.html",
            "<html><head>{{ head() }}</head>{{ inertia }}</html>",
        )],
    );
    let app = configure(&root, true).create();

    let response = app.get("/dashboard").await;

    response.assert_internal_server_error().assert_see(
        "`head()` can't be used in an Inertia root view, because `{{ inertia_head }}` already renders the head",
    );
    assert!(
        response
            .error()
            .is_some_and(|error| error.is::<laravel::view::TemplateError>())
    );
}
