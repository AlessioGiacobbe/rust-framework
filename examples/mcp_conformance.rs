//! The server that `scripts/mcp-conformance` runs the MCP conformance suite against. It serves the
//! suite's fixtures at `/mcp`, as its TypeScript reference server does.

use std::process::ExitCode;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use laravel::Application;
use laravel::mcp::{self, Blob, Completion, Messages, Progress, Response, Server};
use laravel::prelude::*;

/// A 1×1 red PNG.
const IMAGE: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==";
/// A minimal WAV file.
const AUDIO: &str = "UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAAB9AAACABAAZGF0YQIAAAA=";

fn decode(data: &str) -> Vec<u8> {
    BASE64.decode(data).expect("the fixture is base64")
}

mod conformance {
    use super::*;

    /// The MCP conformance suite's fixtures.
    #[mcp::server]
    pub fn server(server: &mut Server) {
        server.name("mcp-conformance-test-server").version("1.0.0");
    }

    /// Tests simple text content response.
    #[mcp::tool(name = "test_simple_text")]
    pub async fn simple_text() -> &'static str {
        "This is a simple text response for testing."
    }

    /// Tests image content response.
    #[mcp::tool(name = "test_image_content")]
    pub async fn image_content() -> Response {
        Response::image(decode(IMAGE), "image/png")
    }

    /// Tests audio content response.
    #[mcp::tool(name = "test_audio_content")]
    pub async fn audio_content() -> Response {
        Response::audio(decode(AUDIO), "audio/wav")
    }

    /// Tests embedded resource content response.
    #[mcp::tool(name = "test_embedded_resource")]
    pub async fn embedded_resource() -> Response {
        Response::embedded(
            "test://embedded-resource",
            "text/plain",
            "This is an embedded resource content.",
        )
    }

    /// Tests response with multiple content types (text, image, resource).
    #[mcp::tool(name = "test_multiple_content_types")]
    pub async fn multiple_content_types() -> Vec<Response> {
        vec![
            Response::text("Multiple content types test:"),
            Response::image(decode(IMAGE), "image/png"),
            Response::embedded(
                "test://mixed-content-resource",
                "application/json",
                r#"{"test":"data","value":123}"#,
            ),
        ]
    }

    /// Tests tool that reports progress notifications.
    #[mcp::tool(name = "test_tool_with_progress")]
    pub async fn tool_with_progress(progress: Progress) -> laravel::Result<String> {
        for step in [0, 50, 100] {
            progress
                .report(step, 100, format!("Completed step {step} of 100"))
                .await?;
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        Ok("Progress reported.".to_owned())
    }

    /// Tests error response handling.
    #[mcp::tool(name = "test_error_handling")]
    pub async fn error_handling() -> Response {
        Response::error("This tool intentionally returns an error for testing")
    }

    /// Diagnostic logging validator tool.
    #[mcp::tool(name = "test_logging_tool")]
    pub async fn logging_tool() -> &'static str {
        "Logging evaluated"
    }

    /// A static text resource for testing.
    #[mcp::resource("test://static-text", name = "static-text", title = "Static Text Resource")]
    pub async fn static_text() -> &'static str {
        "This is the content of the static text resource."
    }

    /// A static binary resource (image) for testing.
    #[mcp::resource(
        "test://static-binary",
        name = "static-binary",
        title = "Static Binary Resource",
        mime_type = "image/png"
    )]
    pub async fn static_binary() -> Blob {
        Blob::new(decode(IMAGE))
    }

    /// A resource template with parameter substitution.
    #[mcp::resource(
        "test://template/{id}/data",
        name = "template",
        title = "Resource Template",
        mime_type = "application/json"
    )]
    pub async fn template(id: String) -> String {
        serde_json::json!({ "id": id, "templateTest": true, "data": format!("Data for ID: {id}") }).to_string()
    }

    /// A resource that the suite watches.
    #[mcp::resource("test://watched-resource", name = "watched-resource", title = "Watched Resource")]
    pub async fn watched_resource() -> &'static str {
        "Watched resource content"
    }

    /// A simple prompt without arguments.
    #[mcp::prompt(name = "test_simple_prompt", title = "Simple Test Prompt")]
    pub async fn simple_prompt() -> &'static str {
        "This is a simple prompt for testing."
    }

    /// A prompt with required arguments.
    #[mcp::prompt(name = "test_prompt_with_arguments", title = "Prompt With Arguments")]
    pub async fn prompt_with_arguments(
        /// First test argument.
        #[complete(values)]
        arg1: String,
        /// Second test argument.
        arg2: String,
    ) -> String {
        format!("Prompt with arguments: arg1='{arg1}', arg2='{arg2}'")
    }

    async fn values(value: String) -> Completion {
        Completion::matching(["paris", "park", "party"], &value)
    }

    /// A prompt that includes an embedded resource.
    #[mcp::prompt(name = "test_prompt_with_embedded_resource", title = "Prompt With Embedded Resource")]
    pub async fn prompt_with_embedded_resource(
        /// URI of the resource to embed.
        #[serde(rename = "resourceUri")]
        resource_uri: String,
    ) -> Messages {
        Messages::new()
            .user(Response::embedded(
                resource_uri,
                "text/plain",
                "Embedded resource content for testing.",
            ))
            .user("Please process the embedded resource above.")
    }

    /// A prompt that includes image content.
    #[mcp::prompt(name = "test_prompt_with_image", title = "Prompt With Image")]
    pub async fn prompt_with_image() -> Messages {
        Messages::new()
            .user(Response::image(decode(IMAGE), "image/png"))
            .user("Please analyze the image above.")
    }
}

fn main() -> ExitCode {
    let port = std::env::var("PORT").unwrap_or_else(|_| "3000".to_owned());

    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("SERVER_PORT", port.clone()),
            ("APP_URL", format!("http://localhost:{port}")),
            ("APP_DEBUG", "false".to_owned()),
        ])
        .with_routing(|routing, _| {
            routing.mcp(|servers| {
                servers.web("/mcp", conformance::server);
            });
        })
        .run()
}
