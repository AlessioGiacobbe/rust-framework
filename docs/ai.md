# AI

- [Introduction](#introduction)
- [Configuration](#configuration)
    - [Laravel Cloud](#laravel-cloud)
    - [Anthropic](#anthropic)
    - [OpenAI](#openai)
    - [Gemini](#gemini)
    - [Ollama](#ollama)
    - [Providers and failover](#providers-and-failover)
    - [Runtime providers and user keys](#runtime-providers-and-user-keys)
    - [Custom providers](#custom-providers)
- [Prompts and agents](#prompts-and-agents)
    - [One-off prompts](#one-off-prompts)
    - [Defining agents](#defining-agents)
    - [Invoking agents](#invoking-agents)
    - [Attachments](#attachments)
    - [Prompt caching](#prompt-caching)
- [Structured output](#structured-output)
- [Tools](#tools)
    - [Defining tools](#defining-tools)
    - [Concurrency and errors](#concurrency-and-errors)
    - [Dynamic, client, and provider tools](#dynamic-client-and-provider-tools)
    - [Tool choice and repair](#tool-choice-and-repair)
- [Controlling the step loop](#controlling-the-step-loop)
    - [Preparing steps and stop conditions](#preparing-steps-and-stop-conditions)
    - [Pruning conversation history](#pruning-conversation-history)
    - [Step middleware](#step-middleware)
    - [Live steering](#live-steering)
- [Tool approvals](#tool-approvals)
    - [Requiring approval](#requiring-approval)
    - [Resuming after approval](#resuming-after-approval)
    - [Combining approvals with workflows](#combining-approvals-with-workflows)
- [Streaming](#streaming)
    - [HTTP streams](#http-streams)
    - [Consuming streams in Rust](#consuming-streams-in-rust)
    - [Broadcasting streams](#broadcasting-streams)
- [Conversations](#conversations)
- [Events and tracing](#events-and-tracing)
- [Testing](#testing)

<a name="introduction"></a>
## Introduction

The `laravel::ai` module gives your application a unified interface for text generation, structured output, tool calling, streaming, and multi-step agents across AI providers like OpenAI, Anthropic, and Google Gemini. For example, a customer support application can define an agent with instructions and tools, then prompt it anywhere in your application:

```rust
use laravel::ai;

#[ai::agent(
    model = "claude-sonnet-5-5",
    instructions = "You are a concise customer support assistant.",
    tools = [lookup_order],
)]
pub struct SupportAgent;

#[ai::tool]
async fn lookup_order(order_id: u64) -> laravel::Result<String> {
    // Load the order from your database...
    Ok(format!("Order #{order_id} is out for delivery."))
}
```

Prompt the agent and inspect the returned `Response<T>` for its output, token usage, and step history:

```rust
use laravel::ai::Agent;

use crate::ai::agents::SupportAgent;

let response = SupportAgent.prompt("Where is order #42?").await?;

// response.output               -> "Order #42 is out for delivery."
// response.usage.total_tokens() -> total tokens used across all steps
// response.steps.len()          -> number of model steps taken
```

You can also return a `Response<T>` directly from a route handler, or call `.stream()` to stream server-sent events to the browser.

When the model calls `lookup_order`, Laravel validates the arguments, runs the function, feeds the tool's output back to the model, and continues until the model finishes answering. You may keep your agents under `src/ai/agents/` and their shared tools under `src/ai/tools/`, or colocate a tool next to the agent that uses it.

<a name="configuration"></a>
## Configuration

AI support is an optional Cargo feature so applications that do not use it pay zero compile time. Enable `ai` on `laravel-rust` in your `Cargo.toml`:

```toml
[dependencies]
laravel-rust = { version = "1", features = ["ai"] }
```

Laravel reads provider settings from your `.env` file. Set `AI_PROVIDER` to choose the default provider (`anthropic`, `openai`, `gemini`, `laravel-cloud`, `ollama`, or a custom name you register in configuration). When `AI_PROVIDER` isn't set, Laravel defaults to `anthropic`:

```ini
AI_PROVIDER=anthropic
```

<a name="laravel-cloud"></a>
### Laravel Cloud

The [Laravel Cloud Model Gateway](https://laravel.com/cloud/docs/model-gateway) lets your application call models across providers through a single managed gateway on [Laravel Cloud](https://laravel.com/cloud):

- **One API key across providers:** Access models from Anthropic, OpenAI, Google, Mistral, xAI, and more without managing separate accounts, keys, or billing cycles.
- **Unified balance and spending caps:** Draw from a single credit balance and set per-key monthly spending limits to prevent runaway AI or agent costs.
- **Automatic environment wiring:** Attaching the Model Gateway resource to an environment on Laravel Cloud injects `LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY` automatically, with usage tracking in the Cloud dashboard.

For local development, you can mint a gateway key from the Cloud dashboard or with the Cloud CLI and add it to `.env`:

```ini
AI_PROVIDER=laravel-cloud
LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY=your-gateway-key
```

Model IDs use a `provider/model` format, like `anthropic/claude-sonnet-5-5` or `openai/gpt-6.2-sol`. Laravel routes Claude models through the gateway's Anthropic Messages endpoint and other models through stateless Open Responses automatically.

Requests go to `https://gateway.laravel.cloud` by default (`LARAVEL_CLOUD_MODEL_GATEWAY_URL`), and you can override the default and tier models with `LARAVEL_CLOUD_MODEL`, `LARAVEL_CLOUD_CHEAPEST_MODEL`, and `LARAVEL_CLOUD_SMARTEST_MODEL`.

<a name="anthropic"></a>
### Anthropic

To use Anthropic's Messages API, set `ANTHROPIC_API_KEY` in your `.env` file. You can also configure the default model or tier models (`Model::Cheapest` and `Model::Smartest`) through environment variables:

```ini
AI_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-api-key
ANTHROPIC_MODEL=claude-sonnet-5-5
```

Override the tier models with `ANTHROPIC_CHEAPEST_MODEL` and `ANTHROPIC_SMARTEST_MODEL`, or point at a custom endpoint with `ANTHROPIC_BASE_URL`.

<a name="openai"></a>
### OpenAI

To use OpenAI's Responses API, set `OPENAI_API_KEY` and switch `AI_PROVIDER` to `openai`:

```ini
AI_PROVIDER=openai
OPENAI_API_KEY=your-api-key
OPENAI_MODEL=gpt-6.2-sol
```

Override the tier models with `OPENAI_CHEAPEST_MODEL` and `OPENAI_SMARTEST_MODEL`.

<a name="gemini"></a>
### Gemini

To use Google's Gemini Interactions API, set `GEMINI_API_KEY` and switch `AI_PROVIDER` to `gemini`:

```ini
AI_PROVIDER=gemini
GEMINI_API_KEY=your-api-key
GEMINI_MODEL=gemini-4-neon
```

Override the tier models with `GEMINI_CHEAPEST_MODEL` and `GEMINI_SMARTEST_MODEL`, or set `GEMINI_URL` to use a custom base URL.

<a name="ollama"></a>
### Ollama

To run local models with Ollama through its OpenAI-compatible Chat Completions API, set `AI_PROVIDER=ollama` and choose the model you want to run. Laravel connects to `http://localhost:11434/v1` by default:

```ini
AI_PROVIDER=ollama
OLLAMA_URL=http://localhost:11434/v1
OLLAMA_MODEL=llama3.2
```

<a name="providers-and-failover"></a>
### Providers and failover

When environment variables are not enough, such as when you want to register an OpenAI-compatible gateway or configure automatic failover across providers, customize `laravel::config::ai::Ai` in `src/app.rs`. Start from `Ai::from_env(env)` and add only the providers you need:

```rust
use laravel::config::ai::{Ai, OpenAiCompatible, ProviderConfig};

.with_config(|config, env| {
    let mut ai = Ai::from_env(env);

    ai.add_provider(
        "groq",
        OpenAiCompatible::new("https://api.groq.com/openai/v1")
            .api_key(env.get("GROQ_API_KEY").unwrap_or_default())
            .default_model("llama-3.3-70b-versatile"),
    );

    ai.add_provider(
        "resilient",
        ProviderConfig::failover(["anthropic", "openai", "groq"]),
    );

    ai.default = "resilient".into();

    config.set(ai);
})
```

A failover provider tries each target in order whenever a provider returns a transient failure, such as a rate limit (`429`), an overloaded error (`529`), a server error (`5xx`), or a connection failure. Failover never retries client validation errors (`400`) and never switches providers after a stream has already sent tokens to the caller.

Instead of hard-coding a model ID on an agent that runs across failover providers, pass a model tier such as `Model::Cheapest`, `Model::Balanced`, or `Model::Smartest`:

```rust
use laravel::ai::{self, Model};

let response = ai::prompt("Classify this ticket.")
    .provider("resilient")
    .model(Model::Cheapest)
    .await?;
```

Each provider in the failover list resolves `Model::Cheapest`, `Model::Balanced` (the provider's default model), and `Model::Smartest` to its own configured tier model.

<a name="runtime-providers-and-user-keys"></a>
### Runtime providers and user keys

Some multi-tenant applications let each workspace or user supply their own API key instead of sharing one key from the environment. Rather than registering a provider globally in `src/app.rs`, you may pass a built-in provider configuration directly to `provider` on any prompt or agent:

```rust
use laravel::ai;
use laravel::config::ai::Gemini;

pub async fn summarize(api_key: &str, text: &str) -> laravel::Result<String> {
    let response = ai::prompt(format!("Summarize this document:\n\n{text}"))
        .provider(Gemini::with_api_key(api_key))
        .await?;

    Ok(response.output)
}
```

Every built-in provider struct offers a `with_api_key` constructor (`Anthropic::with_api_key`, `OpenAi::with_api_key`, `Gemini::with_api_key`, and `LaravelCloud::with_api_key`) along with chainable setters such as `base_url` and `default_model`. For an OpenAI-compatible endpoint, pass `OpenAiCompatible::new("https://api.groq.com/openai/v1").api_key(key)` directly.

Laravel constructs these providers for that single run and never caches them in the application registry, so one tenant's credentials cannot leak to another request.

To fail over across different runtime or configured providers without matching array types, chain `fallback` after `provider`:

```rust
use laravel::ai::{self, Model};
use laravel::config::ai::{Anthropic, Gemini};

pub async fn answer(anthropic_key: &str, gemini_key: &str, question: &str) -> laravel::Result<String> {
    let response = ai::prompt(question)
        .provider(Anthropic::with_api_key(anthropic_key))
        .fallback(Gemini::with_api_key(gemini_key))
        .fallback("openai")
        .model(Model::Balanced)
        .await?;

    Ok(response.output)
}
```

When a reusable agent runs for a specific tenant, store the tenant's key on the agent struct and return it from `Agent::options`. Laravel reuses that provider across every step of the agent's tool loop:

```rust
use laravel::ai::{Agent, AgentOptions};
use laravel::config::ai::Anthropic;

pub struct WorkspaceAssistant {
    pub api_key: String,
}

impl Agent for WorkspaceAssistant {
    type Output = String;

    fn instructions(&self) -> String {
        "You answer questions about this workspace.".into()
    }

    fn options(&self) -> AgentOptions {
        AgentOptions::default()
            .provider(Anthropic::with_api_key(&self.api_key))
    }
}
```

If you have a custom `TextProvider` instance built at runtime, you may pass it directly to `provider` with `ai::custom_provider(instance)` or `ProviderTarget::custom_named("name", instance)`. In tests, `ai::fake()` still intercepts calls that pass a runtime provider, so your test suite never sends live HTTP requests.

<a name="custom-providers"></a>
### Custom providers

To integrate an internal gateway or another model vendor, implement `TextProvider` and register the driver on `app.ai()` in `src/app.rs` or a [service provider](packages.md#service-providers). A `TextProvider` handles one model step at a time, while Laravel's loop still runs tools, structured output retries, middleware, approvals, and streaming on top of it:

```rust
use laravel::ai::{StepEvent, StepRequest, StepResponse, StepStream, TextProvider};
use laravel::http::client;
use serde::Deserialize;
use serde_json::json;

struct InternalGateway {
    endpoint: String,
}

#[derive(Deserialize)]
struct GatewayReply {
    text: String,
}

impl TextProvider for InternalGateway {
    async fn stream_step(
        &self,
        request: &StepRequest,
    ) -> laravel::Result<StepStream> {
        let reply: GatewayReply = client::post(&self.endpoint)
            .json(json!({
                "model": request.model,
                "messages": request.messages,
            }))
            .await?
            .json()?;

        let response = StepResponse::text(
            &reply.text,
            &request.provider,
            &request.model,
        );

        let stream = futures_util::stream::iter([
            Ok(StepEvent::TextDelta {
                id: "0".into(),
                delta: reply.text,
            }),
            Ok(StepEvent::Finish(response)),
        ]);

        Ok(Box::pin(stream))
    }
}
```

`stream_step` returns a stream of `StepEvent` items (such as `StepEvent::TextDelta` for incremental text chunks) ending with `StepEvent::Finish(StepResponse)` containing the completed step's text, provider name, and model ID. You only need to implement `stream_step`; `TextProvider::generate_step` collects the stream automatically, though you may override it when your provider has a faster non-streaming endpoint.

Register the driver with `extend` in `src/app.rs` and point a named provider in `Ai` at it:

```rust
// src/app.rs
use laravel::config::ai::{Ai, ProviderConfig};

Application::configure()
    .with_config(|config, env| {
        let mut ai = Ai::from_env(env);

        ai.add_provider(
            "gateway",
            ProviderConfig::custom("internal-gateway")
                .default_model("internal-v1"),
        );

        config.set(ai);
    })
    .with_services(|app| {
        app.ai().extend("internal-gateway", async |_app, _definition| {
            Ok(InternalGateway {
                endpoint: "https://llm.internal".into(),
            })
        });
    })
```

Laravel invokes the factory lazily on first use, passing the [container](container.md) and the provider's `definition` so you can resolve shared singletons or read custom settings from the definition.

If you are shipping a custom provider in a package, register the driver by calling `app.ai().extend(...)` inside your [service provider's](packages.md#service-providers) `register` method so applications can reference it by name in their `Ai` configuration.

<a name="prompts-and-agents"></a>
## Prompts and agents

<a name="one-off-prompts"></a>
### One-off prompts

When you need a quick generation without defining a dedicated agent struct, call `ai::prompt` for plain text or `ai::agent` when you want system instructions, tools, or structured output. Both return a `PendingPrompt` that you configure with chained methods and then `.await` or `.stream()`:

```rust
use laravel::ai;

let summary = ai::prompt("Summarize this changelog in two bullets.")
    .model("claude-sonnet-5-5")
    .temperature(0.2)
    .await?
    .output;
```

Use `ai::agent` when the call needs system instructions:

```rust
use laravel::ai;

let response = ai::agent("You are a terse technical editor.")
    .provider("openai")
    .max_tokens(300)
    .prompt("Tighten this paragraph: ...")
    .await?;
```

<a name="defining-agents"></a>
### Defining agents

When an agent has fixed instructions and no per-invocation state, apply `#[ai::agent]` directly to a unit struct. You can declare its `instructions`, `output`, `tools`, `middleware`, and model options in the attribute:

```rust
use laravel::ai::{self, Agent};

#[ai::agent(
    provider = "anthropic",
    model = "claude-sonnet-5-5",
    instructions = "Summarize incoming support tickets in two concise sentences.",
    max_steps = 4,
)]
pub struct TicketSummarizer;
```

When an agent needs per-invocation state, dynamic instructions, or custom loop hooks, implement the `Agent` trait on your struct and place `#[ai::agent]` on the `impl` block instead:

```rust
use laravel::ai::{self, Agent};
use laravel::prelude::*;

pub struct BillingAgent {
    pub account_id: i64,
}

#[ai::agent(
    provider = "anthropic",
    model = "claude-sonnet-5-5",
    max_steps = 10,
    timeout = 60.seconds(),
)]
impl Agent for BillingAgent {
    fn instructions(&self) -> String {
        format!("You assist account #{} with invoices and refunds.", self.account_id)
    }
}
```

<a name="invoking-agents"></a>
### Invoking agents

Once you have defined an agent, call `.prompt(...)` on an instance of it and await the result anywhere in your application, such as a route handler, queued job, or console command:

```rust
use laravel::ai::Agent;

use crate::ai::agents::TicketSummarizer;

let response = TicketSummarizer
    .prompt(&ticket.body)
    .await?;

let summary = &response.output;
```

Any option declared in `#[ai::agent(...)]` can be overridden for a single call through the `PendingPrompt` builder before awaiting:

```rust
use laravel::ai::Agent;

use crate::ai::agents::BillingAgent;

let response = BillingAgent { account_id: 42 }
    .prompt("Why was my invoice higher this month?")
    .model("claude-opus-5-5")
    .max_steps(5)
    .await?;
```

#### Inspecting the response

`Response<T>` holds the parsed `output` (`String` for plain-text agents, or your [structured output](#structured-output) type) alongside the raw final-step `text`, any model `reasoning`, `citations` collected from web search tools, and the `provider` and `model` that answered:

```rust
let response = BillingAgent { account_id: 42 }
    .prompt("Why was my invoice higher this month?")
    .await?;

// Plain-text responses implement Display and AsRef<str>...
let reply = &response.output;

if !response.reasoning.is_empty() {
    tracing::debug!(reasoning = %response.reasoning, "Model reasoning");
}

for citation in &response.citations {
    tracing::info!(url = %citation.url, "Cited source");
}
```

#### Token usage and steps

Every response aggregates token counts across all steps in `response.usage`. `input_tokens` holds the total prompt tokens sent to the model (including any cached tokens), `output_tokens` holds the total completion tokens generated (including any reasoning tokens), and `total_tokens()` returns their sum:

```rust
tracing::info!(
    provider = %response.provider,
    model = %response.model,
    input_tokens = response.usage.input_tokens,
    output_tokens = response.usage.output_tokens,
    total_tokens = response.usage.total_tokens(),
    steps = response.steps.len(),
    stopped_by = ?response.stopped_by,
    "Agent run completed",
);
```

When a provider reports [prompt caching](#prompt-caching) or reasoning usage, `cache_read_input_tokens`, `cache_write_input_tokens`, and `reasoning_tokens` hold those optional counts. Call `uncached_input_tokens()` when you need the number of input tokens that were neither read from nor written to cache:

```rust
let cached = response.usage.cache_read_input_tokens.unwrap_or(0);
let uncached = response.usage.uncached_input_tokens();
```

`response.steps` records every completed model turn in order, while `response.stopped_by` tells you why the loop ended (for example, `StoppedBy::Model`, `StoppedBy::MaxSteps`, or `StoppedBy::Approval`).

#### Returning responses from handlers

`Response<T>` implements `IntoResponse`, so you can return an awaited prompt directly from a route handler:

```rust
use laravel::ai::{self, Agent};
use laravel::prelude::*;

use crate::ai::agents::TicketSummarizer;

#[laravel::input]
pub struct SummarizeTicket {
    #[validate(required)]
    pub ticket: String,
}

pub async fn summarize(
    Valid(input): Valid<SummarizeTicket>,
) -> laravel::Result<ai::Response<String>> {
    TicketSummarizer.prompt(&input.ticket).await
}
```

Awaiting `.prompt(...).await` waits for the full generation to finish before sending a single HTTP response; it does not stream. `Response<String>` returns `200 OK` plain text, a `Response<T>` with a structured output type returns `200 OK` JSON, and a response paused for tool approval returns `202 Accepted` JSON containing `pending_approvals`.

To stream tokens to the browser as they arrive, call `.stream()` instead as shown in [HTTP streams](#http-streams).

<a name="attachments"></a>
### Attachments

To send images, PDFs, or other documents alongside a prompt, pass an `ai::Attachment` to `.attach(...)` on any `PendingPrompt`.

Use `Attachment::from_bytes` when you already have the file's contents in memory, or `Attachment::from_url` to pass a remote image or document by URL:

```rust
use laravel::ai::{self, Attachment};

let response = ai::prompt("Extract the invoice total from this PDF.")
    .attach(Attachment::from_bytes(pdf_bytes, "application/pdf"))
    .await?;

let description = ai::prompt("Describe what is shown in this screenshot.")
    .attach(Attachment::from_url("https://example.com/screen.png", "image/png"))
    .await?;
```

To attach a file from your default [storage disk](filesystem.md), a named storage disk, or a local path relative to your application's base path, use `Attachment::from_storage`, `Attachment::from_storage_disk`, or `Attachment::from_path`. Each infers the MIME type and filename from the path and reads the file when the prompt runs:

```rust
use laravel::ai::{self, Attachment};

let response = ai::prompt("Summarize the line items on this invoice.")
    .attach(Attachment::from_storage("invoices/2026-04.pdf"))
    .await?;

let report = Attachment::from_storage_disk("s3", "reports/q1.pdf");
let terms = Attachment::from_path("resources/terms.pdf");
```

To attach an [uploaded file](requests.md#files) from a multipart form submission, pass a reference to the `UploadedFile` into `Attachment::from_upload`:

```rust
use laravel::ai::{self, Attachment};

let receipt = Attachment::from_upload(&input.receipt).await?;

let response = ai::prompt("Extract the merchant name and total from this receipt.")
    .attach(receipt)
    .await?;
```

When you need to customize the display filename or override the inferred MIME type on any attachment, chain `.name(...)` and `.content_type(...)`:

```rust
let invoice = Attachment::from_storage("exports/42.bin")
    .name("invoice-42.pdf")
    .content_type("application/pdf");
```

<a name="prompt-caching"></a>
### Prompt caching

When an agent sends long instructions or many tool definitions on every turn, enable prompt caching in `#[ai::agent(...)]` or on the call to mark those blocks for provider-side caching:

```rust
#[ai::agent(
    model = "claude-sonnet-5-5",
    cache_instructions,
    cache_tool_definitions,
)]
impl Agent for DocsAgent {
    fn instructions(&self) -> String {
        include_str!("../../docs/reference.md").into()
    }
}
```

Anthropic translates these flags into ephemeral `cache_control` breakpoints, and `response.usage` reports `cache_write_input_tokens` and `cache_read_input_tokens` when the provider returns them.

<a name="structured-output"></a>
## Structured output

Free-form text works well for chat replies, but many workflows need structured data your application can branch on or store in a database, like summarizing an incoming support ticket with a confidence score and an optional assignee. Parsing those values out of prose is brittle, so Laravel lets you ask the model for a typed Rust struct instead.

Derive `ai::Schema` on a `Serialize` and `Deserialize` struct and pass it to `output` in `#[ai::agent]`. Laravel generates a strict JSON Schema from your struct, sends it to the model, and parses the reply into your type:

```rust
use laravel::ai::{self, Schema};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, Schema)]
pub struct TicketTriage {
    pub summary: String,
    pub confidence: u8,
    pub assignee: Option<String>,
}

#[ai::agent(
    model = "claude-sonnet-5-5",
    instructions = "Classify incoming customer support tickets.",
    output = TicketTriage,
)]
pub struct TriageAgent;
```

Calling `TriageAgent.prompt(...)` returns `Response<TicketTriage>`, so `response.output` is already a typed `TicketTriage`:

```rust
let triage = TriageAgent
    .prompt("Checkout returns HTTP 500 for every card.")
    .await?
    .output;
```

#### Ad-hoc structured output

When you don't need a reusable agent struct, you can request structured output on a one-off `ai::agent` call with `output::<T>()`:

```rust
let triage = ai::agent("Classify incoming customer support tickets.")
    .output::<TicketTriage>()
    .prompt("How do I update my billing email?")
    .await?
    .output;
```

#### Enums and field descriptions

Enums deriving `ai::Schema` can be used as fields inside an output struct (or as the top-level output itself), respecting standard Serde attributes like `#[serde(rename_all = "snake_case")]`:

```rust
#[derive(Debug, Clone, Serialize, Deserialize, Schema)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    Low,
    Normal,
    Urgent,
}

#[derive(Debug, Clone, Serialize, Deserialize, Schema)]
pub struct TicketTriage {
    pub priority: Priority,
    pub summary: String,
}
```

When a field or enum variant needs extra guidance beyond its name and type, add a doc comment. Laravel includes doc comments as JSON Schema `description` fields for the model:

```rust
#[derive(Debug, Clone, Serialize, Deserialize, Schema)]
pub struct TicketTriage {
    /// Lowercase team handle without a leading `@`, like "billing" or "infra".
    pub assignee: Option<String>,
}
```

#### Validating model output

Your Rust types already enforce a strong baseline schema: non-optional fields are marked `required` (while `Option<T>` fields are optional), numbers and booleans must match their types, and enums are restricted to their declared variants.

When you need tighter bounds than the type system expresses, add `#[validate(..)]` attributes to your fields. Supported constraints are `min` (or `min_value`), `max` (or `max_value`), `min_length`, `max_length`, `min_items`, `max_items`, and `pattern`:

```rust
#[derive(Debug, Clone, Serialize, Deserialize, Schema)]
pub struct TicketTriage {
    #[validate(min_length = 5, max_length = 140)]
    pub summary: String,
    #[validate(min = 0, max = 100)]
    pub confidence: u8,
    pub assignee: Option<String>,
}
```

If the model returns malformed JSON or violates a `#[validate(..)]` constraint, Laravel automatically appends the validation error and retries once when step budget remains. If the retry also fails, the call returns an `ai::InvalidOutput` error.

<a name="tools"></a>
## Tools

<a name="defining-tools"></a>
### Defining tools

Tools let an agent read application data or take actions during a run. Every `#[ai::tool]` function runs inside the active Laravel application context, so it can query your database and models directly, read `cache` or `storage`, and inject services from the container.

Mark an `async fn` with `#[ai::tool]`, document the function and its parameters with doc comments, and attach it with `#[ai::agent(tools = [...])]` or `Agent::tools`:

```rust
use laravel::ai::{self, Agent, ToolContext};
use laravel::container::Inject;
use serde_json::{Value, json};

use crate::services::BillingClient;

pub struct SupportAgent {
    pub tenant_id: i64,
}

/// Look up an order for the current tenant.
#[ai::tool]
async fn lookup_order(
    agent: &SupportAgent,
    billing: Inject<BillingClient>,
    ctx: ToolContext,
    /// Numeric order ID to inspect.
    #[validate(min = 1)]
    order_id: u64,
) -> laravel::Result<Value> {
    ctx.emit_preliminary(ai::ToolOutput::text(format!("Looking up order #{order_id}...")));

    let status = billing.order_status(agent.tenant_id, order_id).await?;

    Ok(json!({ "order_id": order_id, "status": status }))
}

#[ai::agent(model = "claude-sonnet-5-5", tools = [lookup_order, ai::tools::web_search()])]
impl Agent for SupportAgent {
    fn instructions(&self) -> String {
        "Answer questions about customer orders.".into()
    }
}
```

Parameters are classified automatically:

- A leading `&MyAgent` parameter borrows the running agent instance. It must be a shared reference because tools may run concurrently.
- `Inject<T>` and `Section<T>` parameters resolve from the [service container](container.md) and never appear in the schema sent to the model.
- `ToolContext` carries `invocation_id`, `tool_call_id`, `step_number`, and `emit_preliminary` for streaming progress updates, and never appears in the schema.
- Every remaining parameter becomes a JSON Schema property using its type, doc comment, and `#[validate(..)]` rules.

Tools that cannot fail may omit `laravel::Result` and return any `Serialize` value or `ToolOutput` directly:

```rust
/// Return the current UTC timestamp.
#[ai::tool]
async fn current_time() -> String {
    laravel::now().to_string()
}
```

You can also mix `#[ai::tool]` functions with provider tools in `ai::tools![lookup_order, ai::tools::web_search()]`, or add a single tool on one prompt call with `.tool(lookup_order::tool())` or `.tool(ai::tools::web_search())`.

`#[ai::tool]` keeps your original `async fn` intact, so you can call `lookup_order(&agent, Inject::from(billing), ToolContext::default(), 42).await` directly in a unit test without involving a model.

<a name="concurrency-and-errors"></a>
### Concurrency and errors

When a model requests several tool calls in one step, Laravel runs them concurrently and returns their results in the order the model requested them. To cap concurrency on an agent or prompt, set `tool_call_concurrency`. To force a specific tool to run alone without overlapping other tool calls in the same step, mark it `sequential`:

```rust
/// Append an entry to the account ledger.
#[ai::tool(sequential)]
async fn record_ledger_entry(amount_cents: i64, memo: String) -> laravel::Result<String> {
    // Write the entry...
    Ok("Recorded.".into())
}
```

Tool errors follow a safe default so internal failures do not leak into model prompts. Errors with a `4xx` HTTP status, such as `laravel::abort_with(404, "Order #999 does not exist.")`, and argument validation errors are returned to the model as a failed tool result so the model can recover. Any `5xx` or unexpected error is reported through `laravel::report` and returned to the model as `"The tool call failed."`.

<a name="dynamic-client-and-provider-tools"></a>
### Dynamic, client, and provider tools

When a tool's schema is only known at runtime, such as an MCP tool or a database-defined webhook, build it with `Tool::dynamic`:

```rust
use laravel::ai::{Tool, ToolOutput, Tools};
use serde_json::json;

let ping = Tool::dynamic(
    "ping",
    "Check whether a service responds.",
    json!({
        "type": "object",
        "properties": { "host": { "type": "string" } },
        "required": ["host"],
    }),
    |_ctx, args| async move {
        let host = args["host"].as_str().unwrap_or_default();
        Ok(ToolOutput::text(format!("{host} is reachable.")))
    },
);

let tools = Tools::new().with(ping);
```

If a tool executes in the browser or a mobile client rather than on the server, register it with `Tool::client(name, description, schema)`. When the model invokes a client tool, the loop pauses with `StoppedBy::ToolWithoutExecute` so your application can return the pending tool call to the client.

Built-in provider tools and sub-agent delegation live in `laravel::ai::tools`:

```rust
use laravel::ai::{Tools, tools};

let tools = Tools::new()
    .with(tools::web_search().max_uses(3))
    .with(tools::web_fetch())
    .with(tools::agent(
        "research",
        "Delegate deep research questions to a specialist agent.",
        ResearchAgent::default,
    ));
```

`ai::tools` provides `web_search()`, `web_fetch()`, `code_execution()`, `file_search(store_ids)`, and `agent(name, description, factory)`.

<a name="tool-choice-and-repair"></a>
### Tool choice and repair

To force the model to call a tool on the first step, set `tool_choice(ToolChoice::Required)` or `tool_choice(ToolChoice::tool("lookup_order"))`. After step 0 completes, Laravel automatically releases a forced tool choice back to automatic selection so the model can write its final answer instead of looping forever.

If a model hallucinates a tool name or emits malformed arguments, you can enable `repair_unknown_tools(true)` so unknown tool names become a recoverable tool error listing the available tools. For custom repair logic, such as mapping an alias or fixing a JSON shape, attach `repair_tool_call`:

```rust
let response = SupportAgent { tenant_id: 7 }
    .prompt("Check order #42")
    .repair_tool_call(|failed| async move {
        if failed.tool_call.name == "get_order" {
            let mut fixed = failed.tool_call;
            fixed.name = "lookup_order".into();
            return Ok(Some(fixed));
        }

        Ok(None)
    })
    .await?;
```

<a name="controlling-the-step-loop"></a>
## Controlling the step loop

Laravel runs every multi-step generation through a single step loop for both `.await` and `.stream()`. You can customize that loop in two ways: lightweight `prepare_step` and `stop_when` hooks for per-agent decisions, and reusable `Middleware` for cross-cutting concerns such as caching, budgets, guardrails, and telemetry. Both operate on the same `PendingStep` pipeline and compose together.

<a name="preparing-steps-and-stop-conditions"></a>
### Preparing steps and stop conditions

Use `prepare_step` when you want to inspect completed steps and adjust the next step before it goes to the provider. For example, an agent might start on a cheaper model to gather facts with read-only tools and switch to a stronger model with no tools for the final answer:

```rust
use laravel::ai::{self, Agent, PendingStep, Stop};

#[derive(Default)]
pub struct ResearchAgent;

#[ai::agent(model = "claude-sonnet-5-5")]
impl Agent for ResearchAgent {
    fn instructions(&self) -> String {
        "Gather facts first, then synthesize a clear report.".into()
    }

    fn stop_when(&self) -> Vec<Stop> {
        vec![
            Stop::after_steps(8),
            Stop::on_token_budget(40_000),
        ]
    }

    async fn prepare_step(&self, step: PendingStep) -> laravel::Result<PendingStep> {
        if step.number >= 3 {
            return Ok(step.with_model("claude-opus-5-5").clear_tools());
        }

        Ok(step)
    }
}
```

You may also attach `prepare_step` and `stop_when` on a single `PendingPrompt`, passing either one `Stop` condition or a list such as `.stop_when(Stop::on_tool_call("finish"))`. Available `Stop` constructors include `Stop::after_steps(n)`, `Stop::on_tool_call("name")`, `Stop::on_any_tool_call(["a", "b"])`, `Stop::on_token_budget(max_tokens)`, and `Stop::when(|ctx| ...)`. Inspect `response.stopped_by` afterwards to see whether the loop ended because of `StoppedBy::Model`, `StoppedBy::MaxSteps`, `StoppedBy::StopCondition`, `StoppedBy::Middleware`, `StoppedBy::Approval`, or `StoppedBy::ToolWithoutExecute`.

<a name="pruning-conversation-history"></a>
### Pruning conversation history

Long tool-calling loops accumulate bulky tool outputs and reasoning blocks. Inside `prepare_step`, call `ai::prune_messages` to strip old reasoning or tool payloads while keeping every surviving tool call paired with its result, then pass those pruned messages to `with_messages` (for this step only) or `replace_history` (to carry the compacted history forward into later steps):

```rust
use laravel::ai::{self, Keep, PendingStep, Prune};

async fn prepare_step(&self, step: PendingStep) -> laravel::Result<PendingStep> {
    if step.messages().len() > 20 {
        let pruned = ai::prune_messages(
            step.messages(),
            &Prune::default()
                .reasoning(Keep::LastMessages(1))
                .tool_calls(Keep::LastMessages(4)),
        );

        return Ok(step.replace_history(pruned));
    }

    Ok(step)
}
```

<a name="step-middleware"></a>
### Step middleware

When you want to wrap the provider call itself, short-circuit it with a cached response, halt the loop early, or reuse one policy across several agents, implement `ai::Middleware`. Like HTTP middleware, each layer receives the `PendingStep` and a `Next` handle and returns a `StepResult`:

```rust
use laravel::ai::{Middleware, Next, PendingStep, StepResponse, StepResult};

pub struct EnforceTokenBudget {
    pub max_tokens: u64,
}

impl Middleware for EnforceTokenBudget {
    async fn handle(&self, step: PendingStep, next: Next) -> laravel::Result<StepResult> {
        if step.usage().total_tokens() >= self.max_tokens {
            return Ok(StepResult::stop());
        }

        let result = next.run(step).await?;

        Ok(result.on_complete(|response: &StepResponse| {
            tracing::info!(
                model = %response.model,
                tokens = response.usage.total_tokens(),
                "AI step completed"
            );
        }))
    }
}
```

Attach middleware on an agent through `#[ai::agent(middleware = [...])]` or `Agent::middleware`, or per call with `.middleware(EnforceTokenBudget { max_tokens: 50_000 })` (which accepts either a single middleware or `ai::middleware![...]`):

```rust
use laravel::ai::{self, Agent};

#[ai::agent(
    instructions = "You are a helpful support assistant.",
    middleware = [EnforceTokenBudget { max_tokens: 50_000 }],
)]
pub struct BudgetedSupportAgent;
```

A middleware can return `next.run(step).await?` to proceed, `StepResult::respond(response)` to short-circuit the provider with a cached or synthetic step response, or `StepResult::stop()` to end the loop cleanly with `StoppedBy::Middleware`. Use `prepare_step` and `stop_when` for rules specific to one agent; reach for `Middleware` when you need to wrap the provider call, cache responses, or reuse one policy across agents.

<a name="live-steering"></a>
### Live steering

To redirect an agent while it is still running (for example, when a user sends a follow-up message before a multi-step tool run finishes), create a steering pair with `ai::steering()` and attach the `Steering` receiver to the prompt:

```rust
use laravel::ai;

let (steering, handle) = ai::steering();

// Inject before the next step boundary, or queue after the current task finishes...
let followup = handle.queue("Keep the final answer under three sentences.");

let response = SupportAgent::default()
    .prompt("Audit my last five invoices.")
    .steering(steering)
    .await?;

let outcome = followup.await;
```

`handle.steer(message)` injects the message at the next step boundary once the current step's tools finish. `handle.queue(message)` waits until the model finishes its current task and then promotes the queued message into a new turn. Awaiting the returned future tells you whether the message was `SteeringOutcome::Delivered { step_number }` or `SteeringOutcome::NotDelivered` if the run ended first.

<a name="tool-approvals"></a>
## Tool approvals

<a name="requiring-approval"></a>
### Requiring approval

Some tools perform irreversible actions, such as issuing a refund or deleting a record, and should pause for human confirmation before running. Add `approve` to `#[ai::tool]` to always gate the tool, or `approve = predicate` to require approval only when the arguments meet a condition:

```rust
use laravel::ai::{self, Approval};

/// Issue a refund for an order.
#[ai::tool(approve = requires_manager_approval)]
async fn issue_refund(
    agent: &BillingAgent,
    order_id: u64,
    amount_cents: u64,
) -> laravel::Result<String> {
    // Process the refund...
    Ok(format!("Refunded {amount_cents} cents on order #{order_id}."))
}

fn requires_manager_approval(
    _agent: &BillingAgent,
    order_id: &u64,
    amount_cents: &u64,
) -> Option<Approval> {
    (*amount_cents > 5_000).then(|| {
        Approval::required(format!(
            "Refund of ${:.2} on order #{order_id} exceeds the $50 limit.",
            *amount_cents as f64 / 100.0
        ))
    })
}
```

Predicate parameters receive shared references (`&u64`, `&String`) so checking approval never clones arguments. Returning `None` executes the tool immediately; returning `Some(Approval::required(..))` pauses the step loop without running the tool.

<a name="resuming-after-approval"></a>
### Resuming after approval

When a gated tool is called, `prompt().await` resolves cleanly with `response.is_awaiting_approval() == true` and populates `response.pending_approvals`. Persist `response.messages` (or let [conversations](#conversations) persist them automatically), present the pending calls to your user, and resume the agent with `resume_approvals`:

```rust
use laravel::ai::Decisions;
use serde_json::json;

let paused = BillingAgent { account_id: 42 }
    .prompt("Refund $120 on order #99.")
    .await?;

if paused.is_awaiting_approval() {
    let call_id = &paused.pending_approvals[0].id;

    // Approve as-is, edit arguments, or reject with a reason...
    let decisions = Decisions::edit(call_id, json!({ "order_id": 99, "amount_cents": 5_000 }));

    let final_response = BillingAgent { account_id: 42 }
        .resume_approvals(paused.messages, decisions)
        .await?;
}
```

Use `Decisions::approve(id)`, `Decisions::approve_all()`, `Decisions::edit(id, args)`, `Decisions::reject(id, Some("reason".into()))`, or `Decisions::reject_all(None)`. A rejection with a reason continues the loop so the model can adjust its plan, while a bare rejection (`None`) stops cleanly without calling the model again. Submitting stale, missing, or unknown call IDs fails with a `409` `ApprovalMismatch` error.

<a name="combining-approvals-with-workflows"></a>
### Combining approvals with workflows

Text-layer approvals compose directly with durable [workflows](workflows.md). Because `Response` and `Message` are `Serialize` and `Deserialize`, a workflow can run an agent inside an activity, pause on a durable signal if `response.is_awaiting_approval()`, and resume the agent inside the next activity once a reviewer approves hours or days later:

```rust
use laravel::ai::Decisions;
use laravel::workflow::WorkflowContext;

let paused = ctx.activity("draft_refund", || async {
    BillingAgent { account_id }.prompt("Refund order #99").await
}).await?;

if paused.is_awaiting_approval() {
    let decisions: Decisions = ctx.wait_for_signal("refund_approval").await?;

    let final_response = ctx.activity("finish_refund", || async {
        BillingAgent { account_id }
            .resume_approvals(paused.messages, decisions)
            .await
    }).await?;
}
```

<a name="streaming"></a>
## Streaming

<a name="http-streams"></a>
### HTTP streams

`PendingPrompt::stream()` returns a `Stream<T>` that implements `IntoResponse`, so you can return it directly from any route handler as server-sent events:

```rust
use laravel::ai::{self, Stream};
use laravel::prelude::*;

pub async fn chat(message: String) -> Stream<String> {
    ai::agent("You are a helpful assistant.")
        .prompt(message)
        .stream()
}
```

By default, Laravel emits named SSE events (`stream_start`, `text_delta`, `tool_call`, `tool_result`, `step_finish`, `finished`). To integrate with a frontend SDK without writing a custom parser, switch the wire format with `.vercel()` or `.ag_ui()`:

```rust
// Compatible with Vercel AI SDK `useChat` (sets `x-vercel-ai-ui-message-stream: v1`)...
pub async fn vercel_chat(message: String) -> Stream<String> {
    ai::agent("You are a helpful assistant.")
        .prompt(message)
        .stream()
        .vercel()
}

// Compatible with AG-UI clients...
pub async fn ag_ui_chat(message: String) -> Stream<String> {
    ai::agent("You are a helpful assistant.")
        .prompt(message)
        .stream()
        .ag_ui()
}
```

When a browser disconnects mid-stream, Laravel drops the stream receiver and cancels the upstream provider request immediately so you stop paying for unused tokens.

<a name="consuming-streams-in-rust"></a>
### Consuming streams in Rust

`Stream<T>` implements `futures_util::Stream<Item = laravel::Result<Event<T>>>`, so you can iterate over events in Rust, attach `on_finish` or `on_abort` callbacks, or call `.finish().await` to collect the final `Response<T>`:

```rust
use futures_util::StreamExt;
use laravel::ai::{self, Event};

let mut stream = ai::prompt("Write a haiku about Rust.")
    .stream()
    .on_finish(|response| async move {
        tracing::info!(tokens = response.usage.total_tokens(), "stream finished");
        Ok(())
    });

while let Some(event) = stream.next().await {
    if let Event::TextDelta { delta, .. } = event? {
        print!("{delta}");
    }
}
```

<a name="broadcasting-streams"></a>
### Broadcasting streams

To stream an agent's output from a [queued job](queues.md) to connected browsers over WebSockets, call `broadcast` with a [broadcast channel](broadcasting.md):

```rust
use laravel::ai;
use laravel::broadcast::Channel;

let response = ai::prompt("Generate the quarterly summary.")
    .broadcast(Channel::private("reports.42")?)
    .await?;
```

Each stream event is published immediately to the channel under its event name (such as `text_delta` and `finished`), and `broadcast` resolves to the final `Response<T>` once generation completes.

<a name="conversations"></a>
## Conversations

To persist multi-turn chat history in your database automatically, create the `agent_conversations` and `agent_conversation_messages` tables by placing `laravel::ai::tables!()` in a [migration](migrations.md) file:

```rust
// database/migrations/0001_01_01_000004_create_agent_conversations_tables.rs
laravel::ai::tables!();
```

Scope an agent or prompt to an owner by passing a [model](models.md) reference (or a `(type, id)` tuple such as `("users", user_id)`) to `for_user`. The first turn creates a new conversation and returns its ID on `response.conversation_id`, and subsequent turns pass that ID to `resume` (or `continue_conversation` on a `PendingPrompt`):

```rust
use laravel::ai::Agent;

use crate::ai::agents::SupportAgent;
use crate::models::User;

pub async fn chat(user: &User) -> laravel::Result<String> {
    // Start a new conversation for this user...
    let first = SupportAgent::default()
        .for_user(user)
        .prompt("Hi, my name is Taylor.")
        .await?;

    let conversation_id = first.conversation_id.expect("conversation created");

    // Continue the same conversation later...
    let second = SupportAgent::default()
        .for_user(user)
        .resume(&conversation_id)
        .prompt("What is my name?")
        .await?;

    Ok(second.output)
}
```

Laravel verifies that the stored conversation's `(participant_type, participant_id)` matches the caller before loading any messages. If another user tries to resume someone else's conversation ID, Laravel aborts with `404 Not Found`.

> [!NOTE]
> Database-backed conversations require a database driver feature (such as `database-sqlite`, `database-postgres`, or `database-mysql`) alongside `ai`.

<a name="events-and-tracing"></a>
## Events and tracing

Laravel dispatches typed [events](events.md) in `laravel::ai::events` across every agent run so you can log usage, bill tokens, or alert on failovers without adding middleware to every agent:

- `AgentPrompted`: dispatched when an agent run finishes, carrying step count, total `Usage`, and `StoppedBy`.
- `StepCompleted` and `StepFailed`: dispatched after each provider step succeeds or fails.
- `ToolInvoked` and `ToolFailed`: dispatched after each tool finishes.
- `ToolApprovalRequested`: dispatched whenever a run pauses awaiting approval.
- `AgentFailedOver`: dispatched when a failover provider switches from one target to the next.

Every run also emits `tracing` spans (`ai.prompt`, `ai.step`, and `ai.tool`) tagged with OpenTelemetry semantic attributes (`gen_ai.agent.name`, `gen_ai.system`, `gen_ai.request.model`, and `gen_ai.tool.name`). To export them, see the [tracing guide](tracing.md).

<a name="testing"></a>
## Testing

Call `MyAgent::fake()` in your tests to replace real provider calls for that agent with deterministic replies and inspect what your application prompted. Multiple typed agent fakes can be active in the same test, and each stays active until its guard drops:

```rust
use laravel::ai::{Agent, Reply};
use laravel::testing::prelude::*;
use serde_json::json;

use crate::ai::agents::SupportAgent;

#[laravel::test]
async fn support_agent_looks_up_orders(_app: Application) {
    let fake = SupportAgent::fake()
        .script([
            Reply::call("lookup_order", json!({ "order_id": 42 })),
            Reply::text("Order #42 is out for delivery."),
        ])
        .prevent_stray_prompts();

    let response = SupportAgent::default()
        .prompt("Where is order #42?")
        .await
        .unwrap();

    assert_eq!(response.as_ref(), "Order #42 is out for delivery.");
    fake.assert_prompted(|prompt| prompt.text().contains("#42"));
    fake.assert_tool_called("lookup_order");
}
```

Use `.reply(value)` for a single typed reply (including structured `Output` types), `.reply_with(|prompt| ...)` to compute replies dynamically, and `.script([...])` for multi-step sequences with `Reply::call`, `Reply::calls`, `Reply::text`, and `Reply::output`. Calling `.prevent_stray_prompts()` fails any prompt that does not have a scripted reply, keeping tests offline.

When a test needs a single fake covering every agent in the application, call `ai::fake()` instead and pass the agent type to `.reply::<MyAgent>(...)`, `.script::<MyAgent>([...])`, and `.assert_prompted::<MyAgent>(...)`.
