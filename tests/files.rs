use laravel::Application;
use laravel::config::Env;
use laravel::config::session::Driver;
use laravel::crypt::{Cipher, Encrypter};
use laravel::http::{File, HeaderValue, IntoResponse, Middleware, Next, Request, Response};
use laravel::routing::Router;
use laravel::testing::MakesHttpRequests;

use crate::support;

use support::{TempDir, WithDir};

fn reports() -> TempDir {
    TempDir::with_files("reports", &[("report.txt", "Revenue is up.")])
}

struct Tagged;

impl Middleware for Tagged {
    async fn handle(&self, request: Request, next: Next) -> laravel::Result<Response> {
        let mut response = next.run(request).await;
        response
            .headers_mut()
            .insert("x-tagged", HeaderValue::from_static("yes"));

        Ok(response)
    }
}

fn app() -> WithDir {
    let reports = reports();
    let report = reports.join("report.txt");

    let app = Application::configure()
        .replace_env(Env::default())
        .with_config(|config, _| {
            config.app.key = Some(Encrypter::generate_key(Cipher::Aes256Cbc));
            config.session.driver = Driver::Memory;
        })
        .with_routing(move |routing, _| {
            routing.web(move |route: &mut Router| {
                let shown = report.clone();
                route.get("/report", move || async move { File::new(shown) });

                let downloaded = report.clone();
                route
                    .get("/report/download", move || async move {
                        File::download(downloaded).name("Q3 Report.txt")
                    })
                    .middleware(Tagged);

                let exported = report.clone();
                route.post("/report/export", move || async move { File::download(exported) });

                let flashed = report;
                route.post("/report/flashed", move || async move {
                    File::download(flashed)
                        .into_response()
                        .with_header("content-type", "text/markdown")
                        .with_cookie(("exported", "yes"))
                        .with("status", "Exported")
                });

                route.get("/missing", || async { File::new("storage/does-not-exist.txt") });
            });
        })
        .create();

    WithDir::new(app, reports)
}

#[tokio::test]
async fn files_are_shown_in_the_browser() {
    let response = app().get("/report").await;

    response
        .assert_ok()
        .assert_header("content-type", "text/plain")
        .assert_header_missing("content-disposition")
        .assert_see("Revenue is up.");
}

#[tokio::test]
async fn files_are_downloaded_with_a_name() {
    app()
        .get("/report/download")
        .await
        .assert_ok()
        .assert_header("content-disposition", r#"attachment; filename="Q3 Report.txt""#)
        .assert_header("x-tagged", "yes")
        .assert_see("Revenue is up.");
}

#[tokio::test]
async fn headers_cookies_and_flash_added_to_a_file_response_are_kept() {
    let response = app().post("/report/flashed").await;

    response
        .assert_ok()
        .assert_header("content-type", "text/markdown")
        .assert_header("content-disposition", r#"attachment; filename="report.txt""#)
        .assert_session_has("status", "Exported")
        .assert_see("Revenue is up.");
    assert_eq!(response.cookie("exported").as_deref(), Some("yes"));
}

#[tokio::test]
async fn ranges_of_a_file_can_be_requested() {
    app()
        .get("/report")
        .header("range", "bytes=0-6")
        .await
        .assert_status(206)
        .assert_header("content-range", "bytes 0-6/14");
}

#[tokio::test]
async fn a_request_for_several_ranges_gets_the_whole_file() {
    app()
        .get("/report")
        .header("range", "bytes=0-1,4-5")
        .await
        .assert_ok()
        .assert_header("content-length", "14")
        .assert_header_missing("content-range")
        .assert_see("Revenue is up.");

    app()
        .get("/report")
        .header("range", "bytes=0-1,not-a-range")
        .await
        .assert_status(416)
        .assert_header("content-range", "bytes */14");
}

#[tokio::test]
async fn files_can_be_the_response_to_any_method() {
    app()
        .post("/report/export")
        .header("range", "bytes=0-6")
        .await
        .assert_ok()
        .assert_header("content-length", "14")
        .assert_see("Revenue is up.");
}

#[tokio::test]
async fn head_requests_get_a_files_headers() {
    app()
        .request(laravel::http::Method::HEAD, "/report")
        .await
        .assert_ok()
        .assert_header("content-length", "14")
        .assert_dont_see("Revenue");
}

#[tokio::test]
async fn files_that_dont_exist_are_not_found() {
    app().get("/missing").await.assert_not_found();
}

#[tokio::test]
async fn web_middleware_still_runs_around_files() {
    let response = app().get("/report").await;

    assert!(
        response.cookie("XSRF-TOKEN").is_some(),
        "the web group should set its cookies"
    );
}

fn downloads_app(directory: std::path::PathBuf) -> Application {
    Application::configure()
        .replace_env(Env::default())
        .with_routing(move |routing, _| {
            routing.api(move |route: &mut Router| {
                route.get("/invoice", || async {
                    laravel::http::Download::new("Invoice 1234.pdf", b"%PDF-1.7".to_vec())
                });
                route.get("/export", || async {
                    let rows = laravel::stream::iter(["name,email\n", "Taylor,taylor@laravel.com\n"]);
                    laravel::http::Download::stream("Utilisateurs été.csv", rows)
                });
                route.get("/report", || async {
                    laravel::http::Download::new("report", "plain").content_type("text/markdown")
                });
                route.get("/mistyped", || async {
                    laravel::http::Download::new("report", "plain").content_type("text/markdown\n")
                });
                let stored = directory.join("upload-without-extension");
                route.get("/stored", move || {
                    let stored = stored.clone();
                    async move { File::new(stored).content_type("image/png") }
                });
                let export = directory.join("export.csv");
                route.get("/once", move || {
                    let export = export.clone();
                    async move { File::download(export).delete_after_send() }
                });
            });
        })
        .create()
}

#[tokio::test]
async fn generated_content_is_downloaded_with_a_name_and_type() {
    let directory = TempDir::new("downloads");
    let app = downloads_app(directory.to_path_buf());

    app.get("/api/invoice")
        .await
        .assert_ok()
        .assert_header("content-type", "application/pdf")
        .assert_header("content-disposition", r#"attachment; filename="Invoice 1234.pdf""#)
        .assert_see("%PDF-1.7");

    let export = app.get("/api/export").await;
    export
        .assert_ok()
        .assert_header("content-type", "text/csv")
        .assert_header(
            "content-disposition",
            r#"attachment; filename="Utilisateurs ete.csv"; filename*=UTF-8''Utilisateurs%20%C3%A9t%C3%A9.csv"#,
        );
    assert_eq!(export.text(), "name,email\nTaylor,taylor@laravel.com\n");

    app.get("/api/report")
        .await
        .assert_header("content-type", "text/markdown");
}

#[tokio::test]
async fn files_may_say_their_content_type() {
    let directory = TempDir::with_files("typed", &[("upload-without-extension", "png")]);

    downloads_app(directory.to_path_buf())
        .get("/api/stored")
        .await
        .assert_ok()
        .assert_header("content-type", "image/png");
}

#[tokio::test]
async fn content_types_that_arent_headers_fail_the_response() {
    downloads_app(TempDir::new("mistyped").to_path_buf())
        .get("/api/mistyped")
        .await
        .assert_status(500);
}

#[tokio::test]
async fn files_may_be_deleted_once_theyre_sent() {
    let directory = TempDir::with_files("once", &[("export.csv", "a,b\n")]);
    let app = downloads_app(directory.to_path_buf());

    app.get("/api/once").await.assert_ok().assert_see("a,b");

    assert!(!directory.join("export.csv").exists());
    app.get("/api/once").await.assert_not_found();
}

#[tokio::test]
async fn checking_download_headers_doesnt_delete_the_file() {
    let directory = TempDir::with_files("once-head", &[("export.csv", "a,b\n")]);
    let app = downloads_app(directory.to_path_buf());

    app.request(laravel::http::Method::HEAD, "/api/once")
        .await
        .assert_ok()
        .assert_header("content-length", "4");

    assert!(directory.join("export.csv").exists());
    app.get("/api/once").await.assert_ok().assert_see("a,b");
    assert!(!directory.join("export.csv").exists());
}

#[tokio::test]
async fn conditional_responses_dont_delete_a_download() {
    let directory = TempDir::with_files("once-conditional", &[("export.csv", "a,b\n")]);
    let app = downloads_app(directory.to_path_buf());
    let modified = app
        .request(laravel::http::Method::HEAD, "/api/once")
        .await
        .header("last-modified")
        .unwrap()
        .to_owned();

    app.get("/api/once")
        .header("if-modified-since", &modified)
        .await
        .assert_status(304);
    assert!(directory.join("export.csv").exists());

    app.get("/api/once")
        .header("range", "bytes=99-")
        .await
        .assert_status(416);
    assert!(directory.join("export.csv").exists());
}
