//! MCP servers end to end: discovery, input, results, prompts, resources, completion, progress,
//! conditional and dynamic tools, apps, and skills.

use laravel::Application;
use laravel::testing::prelude::*;

mod weather {
    use laravel::container::Inject;
    use laravel::http::Json;
    use laravel::mcp::schemars::JsonSchema;
    use laravel::mcp::{self, Completion, Messages, Progress, Server, Structured, Tool};
    use serde_json::Value;

    /// This server provides weather information.
    #[mcp::server]
    pub fn server(server: &mut Server) {
        server.version("1.0.0").skill("skills/release-checklist");
        server.tool(
            Tool::new("forecast-eu")
                .description("Forecast for Europe.")
                .handle(|_: Value| async { "Rain in Europe." }),
        );
    }

    #[derive(Debug, Default, Clone, Copy, serde::Serialize, serde::Deserialize, JsonSchema, laravel::Enum)]
    #[schemars(crate = "laravel::mcp::schemars")]
    #[serde(rename_all = "lowercase")]
    pub enum Units {
        #[default]
        Celsius,
        Fahrenheit,
    }

    #[derive(serde::Serialize, JsonSchema)]
    #[schemars(crate = "laravel::mcp::schemars")]
    pub struct Reading {
        pub location: String,
        pub temperature: Option<f64>,
    }

    /// Fetches the current weather for a location.
    #[mcp::tool(read_only)]
    pub async fn current_weather(
        /// The location to get the weather for.
        #[validate(max_length(10))]
        location: String,
        units: Option<Units>,
    ) -> laravel::Result<Structured<Reading>> {
        let temperature = match units.unwrap_or_default() {
            Units::Celsius => 22.0,
            Units::Fahrenheit => 72.0,
        };
        Ok(Structured(Reading {
            location,
            temperature: Some(temperature),
        }))
    }

    pub struct Station(pub &'static str);

    /// Names the weather station.
    #[mcp::tool]
    pub async fn station(station: Inject<Station>) -> &'static str {
        station.0
    }

    /// Echoes the request's tenant header and whether the client can sample.
    #[mcp::tool]
    pub async fn inspect(request: mcp::Request) -> String {
        let tenant = request.headers().get("x-tenant").and_then(|value| value.to_str().ok());
        format!("{} {}", tenant.unwrap_or("none"), request.client_supports("sampling"))
    }

    /// Imports files.
    #[mcp::tool]
    pub async fn import(files: Vec<String>, progress: Progress) -> laravel::Result<String> {
        for (index, file) in files.iter().enumerate() {
            progress
                .report(index + 1, files.len(), format!("Importing {file}..."))
                .await?;
        }
        Ok("Imported.".to_owned())
    }

    /// Only for admins.
    #[mcp::tool(when = never)]
    pub async fn secret() -> &'static str {
        "secret"
    }

    async fn never() -> bool {
        false
    }

    /// Explains the weather in a tone.
    #[mcp::prompt]
    pub async fn describe(
        /// The tone to use.
        tone: String,
        #[complete(languages)] language: Option<String>,
        units: Option<Units>,
    ) -> Messages {
        let _ = (language, units);
        Messages::new()
            .assistant(format!("Use a {tone} tone."))
            .user("What's the weather?")
    }

    async fn languages(value: String) -> Completion {
        Completion::matching(["french", "german", "finnish"], &value)
    }

    /// One city.
    #[mcp::resource("weather://cities/{city}")]
    pub async fn city(city: String) -> Json<Value> {
        Json(serde_json::json!({ "city": city }))
    }

    /// The house rules.
    #[mcp::resource("weather://guidelines", mime_type = "text/markdown")]
    pub async fn guidelines() -> &'static str {
        "# Be accurate"
    }

    /// Links a city.
    #[mcp::tool]
    pub async fn link_city(name: String) -> mcp::Response {
        mcp::Response::resource_link(city, name)
    }

    /// The dashboard.
    #[mcp::app("ui://weather/dashboard", libraries = [Tailwind])]
    pub async fn dashboard() -> laravel::view::Html {
        laravel::view::Html::raw("<button>Refresh</button>")
    }

    /// A page rendered from a view.
    #[mcp::app("ui://weather/forecast", libraries = [Alpine])]
    pub async fn forecast() -> laravel::view::View {
        laravel::view("mcp.forecast", laravel::view::data! { title => "Forecast" })
    }

    /// Shows the dashboard.
    #[mcp::tool(renders = dashboard)]
    pub async fn show_dashboard() -> &'static str {
        "Loaded."
    }
}

/// A base path with the skill and the view the tests serve.
mod alerts {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use laravel::mcp::{self, Resource, Server, Tool};
    use serde_json::{Value, json};

    pub static PROVIDED: AtomicUsize = AtomicUsize::new(0);

    /// Weather alerts.
    #[mcp::server]
    pub fn server(server: &mut Server) {
        server
            .resources_from(provided)
            .tools_from(regions)
            .method("alerts/count", |_: Value| async { json!({ "count": 2 }) });
    }

    async fn provided() -> Vec<Resource> {
        PROVIDED.fetch_add(1, Ordering::SeqCst);
        vec![Resource::new("weather://alerts/{region}").handle(|uri| async move { uri })]
    }

    async fn regions() -> Vec<Tool> {
        (0..20)
            .map(|region| Tool::new(format!("alert-{region}")).handle(|_: Value| async { "None." }))
            .collect()
    }
}

fn base_path() -> &'static std::path::Path {
    static BASE: std::sync::LazyLock<tempfile::TempDir> = std::sync::LazyLock::new(|| {
        let base = tempfile::tempdir().unwrap();
        let skill = base.path().join("resources/skills/release-checklist");
        std::fs::create_dir_all(&skill).unwrap();
        std::fs::write(
            skill.join("SKILL.md"),
            "---\nname: release-checklist\ndescription: Prepare a release.\n---\n\n# Release Checklist\n",
        )
        .unwrap();
        let views = base.path().join("resources/views/mcp");
        std::fs::create_dir_all(&views).unwrap();
        std::fs::write(
            views.join("forecast.html"),
            r#"{% extends "laravel::mcp.app" %}{% block body %}<p id="forecast">Sunny</p>{% endblock %}"#,
        )
        .unwrap();
        base
    });

    BASE.path()
}

fn create() -> Application {
    Application::configure()
        .for_testing(base_path())
        .with_services(|services| {
            services.instance(weather::Station("Oslo Blindern"));
        })
        .with_routing(|routing, _| {
            use laravel::mcp::McpRoutes as _;
            routing.mcp(|servers| {
                servers.web("/mcp/weather", weather::server);
                servers.local("weather", weather::server);
            });
        })
        .create()
}

#[laravel::test(app = create)]
async fn a_tool_takes_its_parameters_as_input(app: Application) {
    let server = app.mcp(weather::server);
    server
        .tool(
            weather::current_weather,
            json!({ "location": "NYC", "units": "fahrenheit" }),
        )
        .await
        .assert_ok()
        .assert_structured_json(json!({ "location": "NYC", "temperature": 72.0 }));
    server
        .tool(weather::current_weather, json!({}))
        .await
        .assert_has_errors(["location"]);
    server
        .tool(weather::current_weather, json!({ "location": "Much too long a name" }))
        .await
        .assert_has_errors(["location"]);
    server
        .tool(weather::station, json!({}))
        .await
        .assert_see("Oslo Blindern");
    server
        .header("x-tenant", "acme")
        .with_client_capabilities(json!({ "sampling": {} }))
        .tool(weather::inspect, json!({}))
        .await
        .assert_see("acme true");
}

#[laravel::test(app = create)]
async fn tools_list_describes_input_annotations_and_apps(app: Application) {
    let server = app.mcp(weather::server);
    let tools = server.tools().await;
    tools
        .assert_registered(weather::current_weather)
        .assert_not_registered(weather::secret)
        .assert_listed("forecast-eu")
        .assert_renders(weather::show_dashboard, weather::dashboard);
    let listed = tools.result().unwrap()["tools"].as_array().unwrap().clone();
    let current = listed.iter().find(|tool| tool["name"] == "current-weather").unwrap();
    assert_eq!(current["description"], "Fetches the current weather for a location.");
    assert_eq!(current["annotations"]["readOnlyHint"], true);
    assert_eq!(current["inputSchema"]["required"], json!(["location"]));
    assert_eq!(
        current["inputSchema"]["properties"]["location"]["description"],
        "The location to get the weather for."
    );
    assert_eq!(current["outputSchema"]["required"], json!(["location", "temperature"]));

    server.tool_named("secret", json!({})).await.assert_error_code(-32602);
    server
        .tool_named("forecast-eu", json!({}))
        .await
        .assert_ok()
        .assert_see("Rain in Europe.");
}

#[laravel::test(app = create)]
async fn progress_is_reported(app: Application) {
    app.mcp(weather::server)
        .tool(weather::import, json!({ "files": ["a", "b"] }))
        .await
        .assert_ok()
        .assert_sent_progress(2, 2, "Importing b...");
}

#[laravel::test(app = create)]
async fn prompts_resources_and_completion(app: Application) {
    let server = app.mcp(weather::server);
    server
        .prompt(weather::describe, json!({ "tone": "casual" }))
        .await
        .assert_ok()
        .assert_see("Use a casual tone.");
    server
        .prompt(weather::describe, json!({}))
        .await
        .assert_error_code(-32602);
    server
        .completion(weather::describe, "language", "f")
        .await
        .assert_completions(["french", "finnish"]);
    server
        .completion(weather::describe, "units", "fa")
        .await
        .assert_completions(["fahrenheit"]);

    server
        .resource(weather::city, "paris")
        .await
        .assert_ok()
        .assert_see("paris");
    server.read("weather://guidelines").await.assert_see("# Be accurate");
    server.read("weather://nothing").await.assert_error_code(-32602);
    let link = server.tool(weather::link_city, json!({ "name": "rome" })).await;
    assert_eq!(link.result().unwrap()["content"][0]["uri"], "weather://cities/rome");

    let templates = server.call("resources/templates/list", json!({})).await;
    assert_eq!(
        templates.result().unwrap()["resourceTemplates"][0]["uriTemplate"],
        "weather://cities/{city}"
    );
}

#[laravel::test(app = create)]
async fn apps_and_skills(app: Application) {
    let server = app.mcp(weather::server);
    let page = server.resource(weather::dashboard, ()).await;
    page.assert_see("Refresh");
    let contents = &page.result().unwrap()["contents"][0];
    assert_eq!(contents["mimeType"], "text/html;profile=mcp-app");
    assert_eq!(
        contents["_meta"]["ui"]["csp"]["resourceDomains"],
        json!(["https://cdn.tailwindcss.com"])
    );

    let page = server.resource(weather::forecast, ()).await;
    page.assert_ok()
        .assert_see("<p id=\"forecast\">Sunny</p>")
        .assert_see("<title>Forecast</title>");
    page.assert_see("createMcpApp").assert_see("alpinejs@3");

    server.skills().await.assert_listed("release-checklist");
    server
        .skill("release-checklist")
        .await
        .assert_see("# Release Checklist");
}

#[laravel::test(app = create)]
async fn the_endpoint_answers_over_http(app: Application) {
    let response = app
        .post("/mcp/weather")
        .json(json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": { "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": { "name": "t", "version": "1" } }
        }))
        // `json` asks for JSON only, and Streamable HTTP clients accept both...
        .header("accept", "application/json, text/event-stream")
        .header("mcp-protocol-version", "2025-06-18")
        .await;
    response.assert_ok();
    let body = response.text();
    assert!(body.contains("\"name\":\"Weather\""), "{body}");
    assert!(body.contains("This server provides weather information."), "{body}");
}

#[laravel::test(app = create)]
async fn tools_run_in_the_application_over_http(app: Application) {
    let response = app
        .post("/mcp/weather")
        .json(json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": { "name": "current-weather", "arguments": { "location": "Oslo" } }
        }))
        .header("accept", "application/json, text/event-stream")
        .header("mcp-protocol-version", "2025-06-18")
        .await;
    response.assert_ok();
    let body = response.text();
    let message: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(message["result"]["structuredContent"]["location"], "Oslo", "{body}");
}

#[laravel::test(app = create)]
async fn providers_run_once_per_read_and_custom_results_are_verbatim(app: Application) {
    use std::sync::atomic::Ordering;

    let server = app.mcp(alerts::server);
    server
        .read("weather://alerts/north")
        .await
        .assert_see("weather://alerts/north");
    assert_eq!(alerts::PROVIDED.load(Ordering::SeqCst), 1);

    let count = server.call("alerts/count", json!({})).await;
    assert_eq!(count.result().unwrap(), &json!({ "count": 2 }));
}

#[laravel::test(app = create)]
async fn lists_gather_every_page(app: Application) {
    app.mcp(alerts::server)
        .tools()
        .await
        .assert_listed("alert-0")
        .assert_listed("alert-19");
}
