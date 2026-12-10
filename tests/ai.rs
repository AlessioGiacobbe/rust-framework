//! End-to-end integration tests for `laravel::ai`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures_util::StreamExt;
use laravel::ai::{
    self, Agent, AgentOptions, AnonymousAgent, Approval, Decisions, Event, FailedToolCall, Keep, Message, Middleware,
    Model, Next, PendingStep, ProviderOptions, ProviderTarget, Prune, ReasoningEffort, Reply, Schema, StepEvent,
    StepRequest, StepResponse, StepResult, StepStream, Stop, StoppedBy, TextProvider, Tool, ToolChoice, ToolContext,
    ToolOutput, Tools, Usage,
};
use laravel::broadcast::Channel;
use laravel::config::ai::{Ai, Anthropic, Gemini, LaravelCloud, OpenAi, OpenAiCompatible, ProviderConfig};
use laravel::container::Inject;
use laravel::http::{StatusCode, client};
use laravel::testing::MakesHttpRequests;
use laravel::{Application, Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

fn test_app() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            config.set(Ai::default());
        })
        .create()
}

// ---------------------------------------------------------------------------
// 1. Prompts, agents, fakes, and structured output
// ---------------------------------------------------------------------------

#[derive(Default)]
struct SupportAgent {
    tenant_id: u64,
}

#[ai::agent(model = "claude-sonnet-4-5", max_steps = 8)]
impl Agent for SupportAgent {
    fn instructions(&self) -> String {
        format!("You help customers for tenant {}.", self.tenant_id)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Schema)]
struct TicketTriage {
    /// Priority bucket for the ticket.
    priority: Priority,
    /// Confidence score between 0 and 100.
    #[validate(min = 0, max = 100)]
    confidence: u8,
    /// Short human-readable summary.
    #[validate(min_length = 3, max_length = 120)]
    summary: String,
    /// Optional assignee handle.
    assignee: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Schema)]
#[serde(rename_all = "snake_case")]
enum Priority {
    Low,
    Normal,
    Urgent,
}

#[derive(Default)]
struct TriageAgent;

#[ai::agent]
impl Agent for TriageAgent {
    type Output = TicketTriage;

    fn instructions(&self) -> String {
        "Classify incoming support tickets.".into()
    }
}

#[tokio::test]
async fn one_off_prompt_and_agent_fake_assertions() {
    let app = test_app();
    app.scope(async || {
        let fake = ai::fake()
            .reply::<AnonymousAgent>("First reply.")
            .reply::<SupportAgent>("Order #42 ships tomorrow.");

        let one_off = ai::prompt("Say hi").await.unwrap();
        assert_eq!(one_off.output, "First reply.");

        let agent = SupportAgent { tenant_id: 7 };
        let reply = agent.prompt("Where is order #42?").await.unwrap();
        assert_eq!(reply.output, "Order #42 ships tomorrow.");
        assert_eq!(reply.model, "claude-sonnet-4-5");

        fake.assert_prompted_times::<AnonymousAgent>(1);
        fake.assert_prompted_times::<SupportAgent>(1);
        fake.assert_prompted::<SupportAgent>(|p| p.text().contains("#42"));
    })
    .await;
}

#[tokio::test]
async fn fake_prevent_stray_prompts_rejects_unscripted_agents() {
    let app = test_app();
    app.scope(async || {
        let _fake = ai::fake().prevent_stray_prompts();
        let err = SupportAgent::default().prompt("Unexpected").await.unwrap_err();
        assert!(err.to_string().contains("stray"), "unexpected error: {err}");
    })
    .await;
}

#[tokio::test]
async fn structured_output_schema_validation_and_retry_once() {
    // Verify generated JSON Schema shape first...
    let schema = TicketTriage::schema();
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["properties"]["confidence"]["minimum"], 0);
    assert_eq!(schema["properties"]["confidence"]["maximum"], 100);
    assert_eq!(schema["properties"]["summary"]["minLength"], 3);
    assert_eq!(
        schema["properties"]["priority"]["enum"],
        json!(["low", "normal", "urgent"])
    );
    let required = schema["required"].as_array().unwrap();
    assert!(required.contains(&json!("priority")));
    assert!(required.contains(&json!("confidence")));
    assert!(required.contains(&json!("summary")));
    assert!(!required.contains(&json!("assignee")));

    let app = test_app();
    app.scope(async || {
        // Step 0 returns invalid confidence (250 > max 100); loop retries once and succeeds on step 1...
        let _fake = ai::fake().script::<TriageAgent>([
            Reply::text(r#"{"priority":"urgent","confidence":250,"summary":"Outage"}"#),
            Reply::text(
                "```json\n{\"priority\":\"urgent\",\"confidence\":95,\"summary\":\"Database outage\",\"assignee\":\"oncall\"}\n```",
            ),
        ]);

        let response = TriageAgent.prompt("Prod DB is down").await.unwrap();
        assert_eq!(response.steps.len(), 2);
        assert_eq!(
            response.output,
            TicketTriage {
                priority: Priority::Urgent,
                confidence: 95,
                summary: "Database outage".into(),
                assignee: Some("oncall".into()),
            }
        );

        // When both initial and retry responses are invalid, returns `InvalidOutput`...
        let _fake2 = ai::fake().script::<TriageAgent>([
            Reply::text(r#"{"priority":"urgent","confidence":200,"summary":"x"}"#),
            Reply::text("still not json"),
        ]);
        let err = TriageAgent.prompt("Broken").await.unwrap_err();
        assert!(err.is::<ai::InvalidOutput>(), "expected InvalidOutput, got: {err}");
    })
    .await;
}

#[tokio::test]
async fn ad_hoc_agent_with_structured_output() {
    let app = test_app();
    app.scope(async || {
        let _fake = ai::fake().script::<AnonymousAgent<TicketTriage>>([Reply::output(TicketTriage {
            priority: Priority::Normal,
            confidence: 80,
            summary: "Billing question".into(),
            assignee: None,
        })]);

        let response = ai::agent("Classify tickets.")
            .output::<TicketTriage>()
            .prompt("How do I update my card?")
            .await
            .unwrap();
        assert_eq!(response.output.priority, Priority::Normal);
        assert_eq!(response.output.confidence, 80);
    })
    .await;
}

// ---------------------------------------------------------------------------
// 2. Tools: #[tool], agent binding, DI, concurrency, errors, repair, client tools
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct BillingService {
    prefix: String,
}

#[derive(Default)]
struct OpsAgent {
    tenant: String,
    counter: Arc<AtomicUsize>,
}

/// Look up an order by ID.
#[ai::tool]
async fn lookup_order(
    agent: &OpsAgent,
    billing: Inject<BillingService>,
    ctx: ToolContext,
    /// Order number to inspect.
    #[validate(min = 1)]
    order_id: u64,
    /// Optional note.
    note: Option<String>,
) -> Result<Value> {
    agent.counter.fetch_add(1, Ordering::SeqCst);
    ctx.emit_preliminary(ToolOutput::text(format!("Checking order {order_id}...")));
    Ok(json!({
        "tenant": agent.tenant,
        "prefix": billing.prefix,
        "order_id": order_id,
        "note": note,
        "step": ctx.step_number,
    }))
}

/// Fail with either a 404 (visible to model) or 500 (masked from model).
#[ai::tool]
async fn flaky_tool(mode: String) -> Result<String> {
    if mode == "client" {
        return Err(laravel::abort_with(404, "Order #999 does not exist."));
    }
    Err(Error::msg("internal postgres password leaked"))
}

/// Runs sequentially so concurrent calls cannot interleave.
#[ai::tool(sequential)]
async fn sequential_counter(agent: &OpsAgent, label: String) -> Result<String> {
    let n = agent.counter.fetch_add(1, Ordering::SeqCst);
    Ok(format!("{label}:{n}"))
}

#[ai::agent]
impl Agent for OpsAgent {
    fn instructions(&self) -> String {
        "Operate customer orders.".into()
    }

    fn tools(&self) -> Tools<Self> {
        ai::tools![lookup_order, flaky_tool, sequential_counter]
    }
}

#[tokio::test]
async fn tool_binding_injection_safe_errors_and_direct_call() {
    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            config.set(Ai::default());
        })
        .with_services(|app| {
            app.instance(BillingService { prefix: "INV".into() });
        })
        .create();

    app.scope(async || {
        let agent = OpsAgent {
            tenant: "acme".into(),
            counter: Arc::new(AtomicUsize::new(0)),
        };

        // Direct unit-test invocation of a `#[tool]` function without touching any model!
        let direct = lookup_order(
            &agent,
            Inject::from(Arc::new(BillingService {
                prefix: "DIRECT".into(),
            })),
            ToolContext::default(),
            42,
            Some("rush".into()),
        )
        .await
        .unwrap();
        assert_eq!(direct["tenant"], "acme");
        assert_eq!(direct["prefix"], "DIRECT");
        assert_eq!(direct["order_id"], 42);

        // Full multi-step tool loop with parallel calls + safe error handling...
        let fake = ai::fake().script::<OpsAgent>([
            Reply::calls(vec![
                ("lookup_order".into(), json!({ "order_id": 7 })),
                ("flaky_tool".into(), json!({ "mode": "client" })),
                ("flaky_tool".into(), json!({ "mode": "server" })),
            ]),
            Reply::text("Checked order 7 and handled errors."),
        ]);

        let response = agent.prompt("Check order 7").await.unwrap();
        assert_eq!(response.output, "Checked order 7 and handled errors.");
        assert_eq!(response.steps.len(), 2);

        let results = &response.steps[0].tool_results;
        assert_eq!(results.len(), 3);
        assert!(!results[0].failed);
        assert!(results[0].output.as_text().contains("\"prefix\":\"INV\""));
        // 4xx message is shown to the model...
        assert!(results[1].failed);
        assert_eq!(results[1].output.as_text(), "Order #999 does not exist.");
        // 5xx internal error is masked from the model...
        assert!(results[2].failed);
        assert_eq!(results[2].output.as_text(), "The tool call failed.");

        fake.assert_tool_called::<OpsAgent>("lookup_order");
        fake.assert_tool_called::<OpsAgent>("flaky_tool");
    })
    .await;
}

#[tokio::test]
async fn tool_choice_auto_releases_after_step_zero_and_repair_works() {
    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            config.set(Ai::default());
        })
        .with_services(|s| {
            s.instance(BillingService { prefix: "B".into() });
        })
        .create();

    app.scope(async || {
        let seen_choices = Arc::new(std::sync::Mutex::new(Vec::<Option<ToolChoice>>::new()));
        let seen_clone = Arc::clone(&seen_choices);

        let _fake = ai::fake().script::<OpsAgent>([
            Reply::call("lokuup_order", json!({ "order_id": 10 })),
            Reply::text("Repaired and done."),
        ]);

        let agent = OpsAgent {
            tenant: "acme".into(),
            counter: Arc::new(AtomicUsize::new(0)),
        };

        let response = agent
            .prompt("Check order 10")
            .tool_choice(ToolChoice::Required)
            .prepare_step(move |step| {
                seen_clone.lock().unwrap().push(step.tool_choice.clone());
                async move { Ok(step) }
            })
            .repair_tool_call(|failed: FailedToolCall| async move {
                if failed.tool_call.name == "lokuup_order" {
                    let mut fixed = failed.tool_call;
                    fixed.name = "lookup_order".into();
                    return Ok(Some(fixed));
                }
                Ok(None)
            })
            .await
            .unwrap();

        assert_eq!(response.output, "Repaired and done.");
        let recorded = seen_choices.lock().unwrap();
        assert_eq!(recorded.as_slice(), &[Some(ToolChoice::Required), None]);
    })
    .await;
}

#[tokio::test]
async fn client_tool_without_execute_pauses_loop() {
    let app = test_app();
    app.scope(async || {
        let _fake = ai::fake().script::<AnonymousAgent>([Reply::call("open_modal", json!({ "title": "Confirm" }))]);

        let client_tool = Tool::client(
            "open_modal",
            "Open a confirmation modal in the browser.",
            json!({ "type": "object", "properties": { "title": { "type": "string" } } }),
        );

        let response = ai::agent("Use client tools.")
            .tools(Tools::new().with(client_tool))
            .prompt("Ask user to confirm")
            .await
            .unwrap();

        assert_eq!(response.stopped_by, StoppedBy::ToolWithoutExecute);
        assert_eq!(response.steps.len(), 1);
        assert_eq!(response.steps[0].tool_calls[0].name, "open_modal");
    })
    .await;
}

// ---------------------------------------------------------------------------
// 3. Loop customization: prepare_step, StepMiddleware, Stop, prune_messages
// ---------------------------------------------------------------------------

struct ShortCircuitCache {
    cached_reply: String,
    completed: Arc<AtomicUsize>,
}

impl Middleware for ShortCircuitCache {
    async fn handle(&self, step: PendingStep, next: Next) -> Result<StepResult> {
        if step.number == 0 && !self.cached_reply.is_empty() {
            let mut resp = StepResponse::text(self.cached_reply.clone(), &step.provider, &step.model);
            resp.usage = Usage {
                input_tokens: 10,
                output_tokens: 5,
                ..Usage::default()
            };
            let completed = Arc::clone(&self.completed);
            return Ok(StepResult::respond(resp).on_complete(move |_| {
                completed.fetch_add(1, Ordering::SeqCst);
            }));
        }
        next.run(step).await
    }
}

struct HaltOnStepOne;

impl Middleware for HaltOnStepOne {
    async fn handle(&self, step: PendingStep, next: Next) -> Result<StepResult> {
        if step.number >= 1 {
            return Ok(StepResult::stop());
        }
        next.run(step).await
    }
}

#[tokio::test]
async fn step_middleware_respond_stop_and_prepare_step_replace_history() {
    let app = test_app();
    app.scope(async || {
        // 1. Short-circuit cache middleware avoids calling provider and fires on_complete...
        let completed = Arc::new(AtomicUsize::new(0));
        let _fake = ai::fake().script::<AnonymousAgent>([Reply::text("SHOULD NOT BE CALLED")]);
        let response = ai::prompt("Cached question")
            .middleware(ai::middleware![ShortCircuitCache {
                cached_reply: "From cache!".into(),
                completed: Arc::clone(&completed),
            }])
            .await
            .unwrap();
        assert_eq!(response.output, "From cache!");
        assert_eq!(completed.load(Ordering::SeqCst), 1);

        // 2. Halt middleware stops loop cleanly with `StoppedBy::Middleware`...
        let _fake = ai::fake().script::<AnonymousAgent>([
            Reply::call("echo", json!({ "text": "hi" })),
            Reply::text("Never reached"),
        ]);
        let echo = Tool::dynamic(
            "echo",
            "Echo text.",
            json!({ "type": "object", "properties": { "text": { "type": "string" } } }),
            |_ctx, args| async move { Ok(ToolOutput::Text(args["text"].as_str().unwrap_or("").into())) },
        );
        let halted = ai::agent("Test halting.")
            .tools(Tools::new().with(echo))
            .middleware(ai::middleware![HaltOnStepOne])
            .prompt("Run echo")
            .await
            .unwrap();
        assert_eq!(halted.stopped_by, StoppedBy::Middleware);
        assert_eq!(halted.steps.len(), 1);

        // 3. `prepare_step` dynamically swaps model and carries forward `replace_history`...
        let echo2 = Tool::dynamic(
            "echo",
            "Echo text.",
            json!({ "type": "object", "properties": { "text": { "type": "string" } } }),
            |_ctx, args| async move { Ok(ToolOutput::Text(args["text"].as_str().unwrap_or("").into())) },
        );
        let _fake = ai::fake().script::<AnonymousAgent>([
            Reply::call("echo", json!({ "text": "one" })),
            Reply::text("Done with upgraded model."),
        ]);
        let upgraded = ai::agent("Test prepare_step.")
            .tools(Tools::new().with(echo2))
            .prepare_step(|mut step| async move {
                if step.number >= 1 {
                    step = step.with_model("claude-opus-4-6");
                    let pruned = ai::prune_messages(&step.messages, &Prune::default().tool_calls(Keep::None));
                    step = step.replace_history(pruned);
                }
                Ok(step)
            })
            .prompt("Start")
            .await
            .unwrap();
        assert_eq!(upgraded.model, "claude-opus-4-6");
        assert_eq!(upgraded.output, "Done with upgraded model.");
        assert!(upgraded.messages.iter().all(|m| m.tool_calls().next().is_none()));
    })
    .await;
}

#[tokio::test]
async fn declarative_stop_conditions_set_stopped_by() {
    let app = test_app();
    app.scope(async || {
        let echo = Tool::dynamic(
            "done_tool",
            "Signal completion.",
            json!({ "type": "object" }),
            |_ctx, _args| async move { Ok(ToolOutput::Text("finished".into())) },
        );

        let _fake = ai::fake().script::<AnonymousAgent>([
            Reply::call("done_tool", json!({})),
            Reply::text("Should not run step 1"),
        ]);

        let response = ai::agent("Stop on tool.")
            .tools(Tools::new().with(echo))
            .stop_when([Stop::on_tool_call("done_tool")])
            .prompt("Go")
            .await
            .unwrap();

        assert_eq!(response.stopped_by, StoppedBy::StopCondition);
        assert_eq!(response.steps.len(), 1);
    })
    .await;
}

// ---------------------------------------------------------------------------
// 4. Tool approvals: pause, approve, edit, reject, mismatch 409
// ---------------------------------------------------------------------------

#[derive(Default)]
struct RefundAgent {
    threshold_cents: u64,
    refunded: Arc<std::sync::Mutex<Vec<(u64, u64)>>>,
}

/// Issue a customer refund.
#[ai::tool(approve = needs_refund_approval)]
async fn issue_refund(agent: &RefundAgent, order_id: u64, amount_cents: u64) -> Result<String> {
    agent.refunded.lock().unwrap().push((order_id, amount_cents));
    Ok(format!("Refunded {amount_cents} cents for order #{order_id}."))
}

fn needs_refund_approval(agent: &RefundAgent, order_id: &u64, amount_cents: &u64) -> Option<Approval> {
    (*amount_cents > agent.threshold_cents).then(|| {
        Approval::required(format!(
            "Refund of ${:.2} on order #{order_id} requires approval",
            *amount_cents as f64 / 100.0
        ))
    })
}

#[ai::agent]
impl Agent for RefundAgent {
    fn instructions(&self) -> String {
        "Handle refunds.".into()
    }

    fn tools(&self) -> Tools<Self> {
        ai::tools![issue_refund]
    }
}

#[tokio::test]
async fn tool_approvals_pause_edit_reject_and_mismatch() {
    let app = test_app();
    app.scope(async || {
        let refunded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let make_agent = || RefundAgent {
            threshold_cents: 5_000,
            refunded: Arc::clone(&refunded),
        };

        // Turn 1: model requests $120 refund -> pauses for approval!
        let _fake = ai::fake().script::<RefundAgent>([Reply::call(
            "issue_refund",
            json!({ "order_id": 42, "amount_cents": 12_000 }),
        )]);
        let paused = make_agent().prompt("Refund $120 on order #42").await.unwrap();
        assert_eq!(paused.stopped_by, StoppedBy::Approval);
        assert!(paused.is_awaiting_approval());
        assert_eq!(paused.pending_approvals.len(), 1);
        let call_id = paused.pending_approvals[0].id.clone();
        assert!(
            paused.pending_approvals[0]
                .reason
                .as_deref()
                .unwrap()
                .contains("$120.00")
        );
        assert!(refunded.lock().unwrap().is_empty());

        // Stale/wrong approval ID fails with 409 ApprovalMismatch...
        let err = make_agent()
            .resume_approvals(paused.messages.clone(), Decisions::approve("wrong_id"))
            .await
            .unwrap_err();
        assert!(err.is::<ai::ApprovalMismatch>());
        assert_eq!(err.status(), StatusCode::CONFLICT);

        // Turn 2: operator approves with EDITED amount ($50)...
        let _fake = ai::fake().script::<RefundAgent>([Reply::text("Issued the edited $50 refund.")]);
        let resumed = make_agent()
            .resume_approvals(
                paused.messages.clone(),
                Decisions::edit(&call_id, json!({ "order_id": 42, "amount_cents": 5_000 })),
            )
            .await
            .unwrap();
        assert_eq!(resumed.stopped_by, StoppedBy::Model);
        assert_eq!(resumed.output, "Issued the edited $50 refund.");
        assert_eq!(*refunded.lock().unwrap(), vec![(42, 5_000)]);

        // Bare rejection stops cleanly without invoking the model again...
        let _fake = ai::fake().prevent_stray_prompts();
        let rejected = make_agent()
            .resume_approvals(paused.messages, Decisions::reject_all(None))
            .await
            .unwrap();
        assert_eq!(rejected.stopped_by, StoppedBy::Model);
        assert!(
            rejected
                .messages
                .last()
                .unwrap()
                .tool_results_iter()
                .next()
                .unwrap()
                .denied
        );
    })
    .await;
}

// ---------------------------------------------------------------------------
// 5. Steering
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_steering_delivers_queued_followup_task() {
    let app = test_app();
    app.scope(async || {
        let (steering, handle) = ai::steering();
        let queued = handle.queue("Also summarize in French.");
        let _fake =
            ai::fake().script::<AnonymousAgent>([Reply::text("English summary."), Reply::text("Résumé en français.")]);

        let response = ai::prompt("Summarize this.").steering(steering).await.unwrap();

        assert_eq!(response.steps.len(), 2);
        assert_eq!(response.output, "Résumé en français.");
        assert_eq!(queued.await, ai::SteeringOutcome::Delivered { step_number: 1 });
    })
    .await;
}

// ---------------------------------------------------------------------------
// 6. Streaming: Event<T>, SSE, Vercel UI stream, AG-UI, and broadcast
// ---------------------------------------------------------------------------

#[tokio::test]
async fn streaming_events_sse_vercel_ag_ui_and_broadcast() {
    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            config.set(Ai::default());
        })
        .with_routing(|routing, _| {
            routing.web(|route| {
                route.get("/sse", async || ai::prompt("Hi").stream());
                route.get("/vercel", async || ai::prompt("Hi").stream().vercel());
                route.get("/agui", async || ai::prompt("Hi").stream().ag_ui());
            });
        })
        .create();

    app.scope(async || {
        // 1. Direct Rust stream consumption + `on_finish`...
        let finished_text = Arc::new(std::sync::Mutex::new(String::new()));
        let finished_clone = Arc::clone(&finished_text);

        let _fake = ai::fake().script::<AnonymousAgent>([Reply::text("Hello streamed world!")]);
        let mut stream = ai::prompt("Hi").stream().on_finish(move |resp| {
            let finished_clone = Arc::clone(&finished_clone);
            async move {
                *finished_clone.lock().unwrap() = resp.output;
                Ok(())
            }
        });

        let mut deltas = String::new();
        while let Some(event) = stream.next().await {
            if let Event::TextDelta { delta, .. } = event.unwrap() {
                deltas.push_str(&delta);
            }
        }
        assert_eq!(deltas, "Hello streamed world!");

        // 2. Broadcast stream events to a channel...
        let broadcast_fake = laravel::broadcast::fake();
        let _fake = ai::fake().script::<AnonymousAgent>([Reply::text("Live broadcast")]);
        let resp = ai::prompt("Go")
            .broadcast(Channel::private("chat.42").unwrap())
            .await
            .unwrap();
        assert_eq!(resp.output, "Live broadcast");
        assert!(!broadcast_fake.broadcast_named("text_delta").is_empty());
    })
    .await;

    // 3. HTTP SSE endpoints (Laravel default, Vercel AI SDK v1, AG-UI)...
    app.scope(async || {
        let _fake = ai::fake()
            .reply::<AnonymousAgent>("Laravel SSE")
            .reply::<AnonymousAgent>("Vercel stream")
            .reply::<AnonymousAgent>("AG-UI stream");

        let sse_res = app.get("/sse").await;
        sse_res.assert_ok();
        let sse_body = sse_res.text();
        assert!(sse_body.contains("event: text_delta"), "body: {sse_body}");
        assert!(sse_body.contains("Laravel SSE"), "body: {sse_body}");

        let vercel_res = app.get("/vercel").await;
        vercel_res.assert_ok();
        vercel_res.assert_header("x-vercel-ai-ui-message-stream", "v1");
        let vercel_body = vercel_res.text();
        assert!(vercel_body.contains("\"type\":\"text-delta\""), "body: {vercel_body}");
        assert!(vercel_body.contains("Vercel stream"), "body: {vercel_body}");
        assert!(vercel_body.contains("data: [DONE]"), "body: {vercel_body}");

        let agui_res = app.get("/agui").await;
        agui_res.assert_ok();
        let agui_body = agui_res.text();
        assert!(agui_body.contains("RUN_STARTED"), "body: {agui_body}");
        assert!(agui_body.contains("TEXT_MESSAGE_CONTENT"), "body: {agui_body}");
        assert!(agui_body.contains("AG-UI stream"), "body: {agui_body}");
        assert!(agui_body.contains("RUN_FINISHED"), "body: {agui_body}");
    })
    .await;
}

// ---------------------------------------------------------------------------
// 7. Wire-level provider adapters (Anthropic, OpenAI, OpenAI-compatible), failover & custom driver
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_wire_adapter_sends_expected_request_and_parses_json_and_sse() {
    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            let mut ai_cfg = Ai::default();
            let anthropic = Anthropic {
                api_key: Some("sk-ant-test".into()),
                base_url: "https://api.anthropic.test/v1".into(),
                ..Default::default()
            };
            ai_cfg.add_provider("anthropic", anthropic);
            config.set(ai_cfg);
        })
        .create();

    app.scope(async || {
        let json_payload = json!({
            "id": "msg_1",
            "model": "claude-sonnet-4-5",
            "content": [{ "type": "text", "text": "Hello from Anthropic JSON!" }],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 12, "output_tokens": 4 }
        });
        let sse_payload = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_2\",\"model\":\"claude-sonnet-4-5\",\"usage\":{\"input_tokens\":10}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello from Anthropic SSE!\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );

        let http_fake = client::fake()
            .with(
                "https://api.anthropic.test/v1/messages",
                client::sequence()
                    .push(client::response().json(&json_payload))
                    .push(client::response().body(sse_payload)),
            )
            .prevent_stray_requests();

        let response = ai::agent("Be helpful.")
            .provider("anthropic")
            .prompt("Say hi")
            .await
            .unwrap();
        assert_eq!(response.output, "Hello from Anthropic JSON!");
        assert_eq!(response.usage.input_tokens, 12);
        assert_eq!(response.usage.output_tokens, 4);

        let streamed = ai::agent("Be helpful.")
            .provider("anthropic")
            .prompt("Stream hi")
            .stream()
            .finish()
            .await
            .unwrap();
        assert_eq!(streamed.output, "Hello from Anthropic SSE!");
        assert_eq!(streamed.usage.input_tokens, 10);
        assert_eq!(streamed.usage.output_tokens, 5);

        let sent = http_fake.sent();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[0].header("x-api-key"), Some("sk-ant-test"));
        assert_eq!(sent[0].header("anthropic-version"), Some("2023-06-01"));
    })
    .await;
}

#[tokio::test]
async fn anthropic_sse_error_events_preserve_typed_errors_status_and_code() {
    use laravel::ai::{InsufficientCredits, Overloaded, ProviderError, RateLimited};

    let app = test_app();

    app.scope(async || {
        let sse_error = |err_type: &str, message: &str| {
            format!(
                "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"{err_type}\",\"message\":\"{message}\"}}}}\n\n"
            )
        };

        let _http_fake = client::fake()
            .with(
                "https://sse-errors.anthropic.test/v1/messages",
                client::sequence()
                    .push(client::response().body(sse_error("overloaded_error", "Overloaded")))
                    .push(client::response().body(sse_error("rate_limit_error", "Too many requests")))
                    .push(client::response().body(sse_error("billing_error", "Credit balance is too low")))
                    .push(client::response().body(sse_error("invalid_request_error", "Bad prompt")))
                    .push(client::response().body(sse_error("api_error", "Internal failure"))),
            )
            .prevent_stray_requests();

        let provider = || Anthropic::with_api_key("sk-ant-test").base_url("https://sse-errors.anthropic.test/v1");

        let overloaded = ai::prompt("Hi").provider(provider()).stream().finish().await.unwrap_err();
        assert!(overloaded.is::<Overloaded>(), "expected Overloaded, got: {overloaded:?}");

        let rate_limited = ai::prompt("Hi").provider(provider()).stream().finish().await.unwrap_err();
        assert!(
            rate_limited.is::<RateLimited>(),
            "expected RateLimited, got: {rate_limited:?}"
        );

        let billing = ai::prompt("Hi").provider(provider()).stream().finish().await.unwrap_err();
        assert!(
            billing.is::<InsufficientCredits>(),
            "expected InsufficientCredits, got: {billing:?}"
        );

        let invalid = ai::prompt("Hi").provider(provider()).stream().finish().await.unwrap_err();
        let invalid_err = invalid
            .downcast_ref::<ProviderError>()
            .expect("invalid_request_error should downcast to ProviderError");
        assert_eq!(invalid_err.status, Some(400));
        assert_eq!(invalid_err.code.as_deref(), Some("invalid_request_error"));
        assert!(!invalid_err.failoverable);

        let api_err = ai::prompt("Hi").provider(provider()).stream().finish().await.unwrap_err();
        let api_err = api_err
            .downcast_ref::<ProviderError>()
            .expect("api_error should downcast to ProviderError");
        assert_eq!(api_err.status, Some(500));
        assert_eq!(api_err.code.as_deref(), Some("api_error"));
        assert!(api_err.failoverable);
    })
    .await;
}

#[tokio::test]
async fn token_usage_reporting_matches_provider_and_protocol_contracts() {
    use laravel::ai::events::StepFailed;

    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            config.set(Ai::default());
        })
        .with_routing(|routing, _| {
            routing.web(|route| {
                route.get("/agui-usage", async || {
                    ai::prompt("Tell me")
                        .provider(Anthropic::with_api_key("sk-ant-test").base_url("https://usage.anthropic.test/v1"))
                        .stream()
                        .ag_ui()
                });
            });
        })
        .create();

    app.scope(async || {
        // 1. Anthropic non-streaming: exclusive cache buckets + thinking_tokens...
        let anthropic_json = json!({
            "id": "msg_u1",
            "model": "claude-sonnet-5-5",
            "content": [{ "type": "text", "text": "Hello" }],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 25,
                "output_tokens": 15,
                "cache_creation_input_tokens": 5,
                "cache_read_input_tokens": 3,
                "output_tokens_details": { "thinking_tokens": 9 }
            }
        });

        // 2a. Anthropic SSE: message_delta repeats input_tokens without repeating cache fields + adds thinking_tokens...
        let anthropic_sse_partial_delta = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_u2\",\"model\":\"claude-sonnet-5-5\",\"usage\":{\"input_tokens\":42,\"output_tokens\":0,\"cache_creation_input_tokens\":100,\"cache_read_input_tokens\":50}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":42,\"output_tokens\":10,\"output_tokens_details\":{\"thinking_tokens\":6}}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );

        // 2b. Anthropic SSE: message_delta overrides all cumulative counts...
        let anthropic_sse_cumulative_delta = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_u3\",\"model\":\"claude-sonnet-5-5\",\"usage\":{\"input_tokens\":2679,\"output_tokens\":3,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Done\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":10682,\"output_tokens\":510,\"cache_creation_input_tokens\":25,\"cache_read_input_tokens\":75}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );

        // 2c. Anthropic SSE errors: one after message_start (keeps usage), one before (none)...
        let anthropic_sse_err_with_usage = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_u4\",\"model\":\"claude-sonnet-5-5\",\"usage\":{\"input_tokens\":10,\"output_tokens\":0,\"cache_read_input_tokens\":5}}}\n\n",
            "event: error\n",
            "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Server overloaded\"}}\n\n",
        );
        let anthropic_sse_err_no_usage = concat!(
            "event: error\n",
            "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Server overloaded\"}}\n\n",
        );
        let anthropic_sse_agui_length = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_u5\",\"model\":\"claude-sonnet-5-5\",\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Truncated\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":5,\"output_tokens_details\":{\"thinking_tokens\":2}}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );

        // 3. OpenAI Responses: cache_write_tokens + response.failed with/without usage...
        let openai_sse_cache_write = concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_u1\",\"model\":\"gpt-6.2-sol\"}}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":\"Hello\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_u1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":8817,\"output_tokens\":120,\"input_tokens_details\":{\"cached_tokens\":0,\"cache_write_tokens\":8814},\"output_tokens_details\":{\"reasoning_tokens\":12}}}}\n\n",
        );
        let openai_sse_failed_with_usage = concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_u2\",\"model\":\"gpt-6.2-sol\"}}\n\n",
            "data: {\"type\":\"response.failed\",\"response\":{\"id\":\"resp_u2\",\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"Boom\"},\"usage\":{\"input_tokens\":42,\"output_tokens\":7,\"input_tokens_details\":{\"cached_tokens\":0},\"output_tokens_details\":{\"reasoning_tokens\":0}}}}\n\n",
        );
        let openai_sse_failed_null_usage = concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_u3\",\"model\":\"gpt-6.2-sol\"}}\n\n",
            "data: {\"type\":\"response.failed\",\"response\":{\"id\":\"resp_u3\",\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"Boom\"},\"usage\":null}}\n\n",
        );

        // 4. OpenAI-compatible: prompt_tokens_details.cache_write_tokens...
        let compat_json = json!({
            "id": "chatcmpl-u1",
            "model": "custom-model",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "Hi" },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "prompt_tokens_details": { "cached_tokens": 10, "cache_write_tokens": 40 },
                "completion_tokens_details": { "reasoning_tokens": 8 }
            }
        });

        let _http_fake = client::fake()
            .with(
                "https://usage.anthropic.test/v1/messages",
                client::sequence()
                    .push(client::response().json(&anthropic_json))
                    .push(client::response().body(anthropic_sse_partial_delta))
                    .push(client::response().body(anthropic_sse_cumulative_delta))
                    .push(client::response().body(anthropic_sse_err_with_usage))
                    .push(client::response().body(anthropic_sse_err_no_usage))
                    .push(client::response().body(anthropic_sse_agui_length)),
            )
            .with(
                "https://usage.openai.test/v1/responses",
                client::sequence()
                    .push(client::response().body(openai_sse_cache_write))
                    .push(client::response().body(openai_sse_failed_with_usage))
                    .push(client::response().body(openai_sse_failed_null_usage)),
            )
            .with(
                "https://usage.compat.test/v1/chat/completions",
                client::response().json(&compat_json),
            )
            .prevent_stray_requests();

        let ant = || Anthropic::with_api_key("sk-ant-test").base_url("https://usage.anthropic.test/v1");
        let oai = || OpenAi::with_api_key("sk-oai-test").base_url("https://usage.openai.test/v1");
        let compat = OpenAiCompatible::new("https://usage.compat.test/v1").default_model("custom-model");

        let r1 = ai::prompt("Hi").provider(ant()).await.unwrap();
        assert_eq!(r1.usage.input_tokens, 33);
        assert_eq!(r1.usage.uncached_input_tokens(), 25);
        assert_eq!(r1.usage.output_tokens, 15);
        assert_eq!(r1.usage.cache_write_input_tokens, Some(5));
        assert_eq!(r1.usage.cache_read_input_tokens, Some(3));
        assert_eq!(r1.usage.reasoning_tokens, Some(9));

        let r2 = ai::prompt("Hi").provider(ant()).stream().finish().await.unwrap();
        assert_eq!(r2.usage.input_tokens, 192);
        assert_eq!(r2.usage.uncached_input_tokens(), 42);
        assert_eq!(r2.usage.output_tokens, 10);
        assert_eq!(r2.usage.cache_write_input_tokens, Some(100));
        assert_eq!(r2.usage.cache_read_input_tokens, Some(50));
        assert_eq!(r2.usage.reasoning_tokens, Some(6));

        let r3 = ai::prompt("Hi").provider(ant()).stream().finish().await.unwrap();
        assert_eq!(r3.usage.input_tokens, 10782);
        assert_eq!(r3.usage.output_tokens, 510);
        assert_eq!(r3.usage.cache_write_input_tokens, Some(25));
        assert_eq!(r3.usage.cache_read_input_tokens, Some(75));

        let events = laravel::event::fake();
        let _ = ai::prompt("Hi").provider(ant()).stream().finish().await.unwrap_err();
        let _ = ai::prompt("Hi").provider(ant()).stream().finish().await.unwrap_err();

        let o1 = ai::prompt("Hi").provider(oai()).stream().finish().await.unwrap();
        assert_eq!(o1.usage.input_tokens, 8817);
        assert_eq!(o1.usage.uncached_input_tokens(), 3);
        assert_eq!(o1.usage.output_tokens, 120);
        assert_eq!(o1.usage.cache_read_input_tokens, Some(0));
        assert_eq!(o1.usage.cache_write_input_tokens, Some(8814));
        assert_eq!(o1.usage.reasoning_tokens, Some(12));

        let _ = ai::prompt("Hi").provider(oai()).stream().finish().await.unwrap_err();
        let _ = ai::prompt("Hi").provider(oai()).stream().finish().await.unwrap_err();

        let failed = events.dispatched::<StepFailed>();
        assert_eq!(failed.len(), 4);
        assert_eq!(
            failed[0].usage,
            Some(Usage {
                input_tokens: 15,
                output_tokens: 0,
                cache_read_input_tokens: Some(5),
                cache_write_input_tokens: None,
                reasoning_tokens: None,
            })
        );
        assert_eq!(failed[1].usage, None);
        assert_eq!(
            failed[2].usage,
            Some(Usage {
                input_tokens: 42,
                output_tokens: 7,
                cache_read_input_tokens: Some(0),
                cache_write_input_tokens: None,
                reasoning_tokens: Some(0),
            })
        );
        assert_eq!(failed[3].usage, None);

        let c1 = ai::prompt("Hi").provider(compat).await.unwrap();
        assert_eq!(c1.usage.input_tokens, 100);
        assert_eq!(c1.usage.uncached_input_tokens(), 50);
        assert_eq!(c1.usage.output_tokens, 50);
        assert_eq!(c1.usage.cache_read_input_tokens, Some(10));
        assert_eq!(c1.usage.cache_write_input_tokens, Some(40));
        assert_eq!(c1.usage.reasoning_tokens, Some(8));

        // 5. AG-UI RUN_FINISHED carries combined usage and finishReason metadata...
        let agui_res = app.get("/agui-usage").await;
        agui_res.assert_ok();
        let agui_body = agui_res.text();
        let finished_frame = agui_body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|raw| serde_json::from_str::<Value>(raw).ok())
            .find(|v| v.get("type").and_then(Value::as_str) == Some("RUN_FINISHED"))
            .expect("RUN_FINISHED frame");
        assert_eq!(finished_frame["usage"][0]["provider"], json!("anthropic"));
        assert_eq!(finished_frame["usage"][0]["model"], json!("claude-sonnet-5-5"));
        assert_eq!(finished_frame["usage"][0]["inputTokens"], json!(10));
        assert_eq!(finished_frame["usage"][0]["outputTokens"], json!(5));
        assert_eq!(finished_frame["usage"][0]["totalTokens"], json!(15));
        assert_eq!(finished_frame["usage"][0]["reasoningTokens"], json!(2));
        assert!(finished_frame["usage"][0].get("cachedInputTokens").is_none());
        assert_eq!(finished_frame["metadata"]["finishReason"], json!("length"));
    })
    .await;
}

#[tokio::test]
async fn openai_responses_wire_adapter_and_provider_failover() {
    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            let mut ai_cfg = Ai {
                default: "resilient".into(),
                ..Default::default()
            };
            let openai = OpenAi {
                api_key: Some("sk-openai-test".into()),
                base_url: "https://api.openai.test/v1".into(),
                ..Default::default()
            };
            ai_cfg.add_provider("openai", openai);
            ai_cfg.add_provider(
                "local",
                OpenAiCompatible::new("https://local.llm.test/v1").default_model("llama-3.3"),
            );
            ai_cfg.add_provider("resilient", ProviderConfig::failover(["openai", "local"]));
            config.set(ai_cfg);
        })
        .create();

    app.scope(async || {
        let local_json = json!({
            "id": "chatcmpl-1",
            "model": "llama-3.3",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "Fallback worked!" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 5, "completion_tokens": 3 }
        });

        let local_sse = concat!(
            "data: {\"id\":\"chatcmpl-2\",\"model\":\"llama-3.3\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Streamed fallback!\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-2\",\"model\":\"llama-3.3\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":6,\"completion_tokens\":4}}\n\n",
            "data: [DONE]\n\n",
        );

        // OpenAI returns 429 rate-limit -> automatically fails over to OpenAI-compatible `local`!
        let _http_fake = client::fake()
            .with(
                "https://api.openai.test/v1/responses",
                client::response()
                    .status(429)
                    .body(r#"{"error":{"message":"rate limit"}}"#),
            )
            .with(
                "https://local.llm.test/v1/chat/completions",
                client::sequence()
                    .push(client::response().json(&local_json))
                    .push(client::response().body(local_sse)),
            )
            .prevent_stray_requests();

        let response = ai::prompt("Test failover").await.unwrap();
        assert_eq!(response.output, "Fallback worked!");
        assert_eq!(response.provider, "local");
        assert_eq!(response.usage.input_tokens, 5);
        assert_eq!(response.usage.output_tokens, 3);

        let streamed = ai::prompt("Test streaming failover")
            .stream()
            .finish()
            .await
            .unwrap();
        assert_eq!(streamed.output, "Streamed fallback!");
        assert_eq!(streamed.provider, "local");
        assert_eq!(streamed.usage.input_tokens, 6);
        assert_eq!(streamed.usage.output_tokens, 4);
    })
    .await;
}

#[tokio::test]
async fn laravel_cloud_gateway_routes_anthropic_and_open_responses_and_enforces_rules() {
    use laravel::ai::{Attachment, ProviderOptions, ReplayBlock};

    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            let mut ai_cfg = Ai::default();
            // Intentionally include `/v1/anthropic/v1` suffix to verify root URL normalization...
            ai_cfg.add_provider(
                "laravel-cloud",
                LaravelCloud::default()
                    .api_key("lc-gw-secret")
                    .url("https://gateway.laravel.test/v1/anthropic/v1")
                    .header("X-Custom-Tenant", "acme"),
            );
            ai_cfg.add_provider(
                "backup",
                OpenAiCompatible::new("https://backup.llm.test/v1").default_model("llama-3.3"),
            );
            ai_cfg.add_provider("cloud-failover", ProviderConfig::failover(["laravel-cloud", "backup"]));
            config.set(ai_cfg);
        })
        .create();

    app.scope(async || {
        // 1. Claude model routes to `/v1/anthropic/v1/messages` with Bearer auth, strips `anthropic/`
        //    on the wire, restores catalog model ID on response, and filters Open Responses replay blocks...
        let anthropic_json = json!({
            "id": "msg_lc_1",
            "model": "arn:aws:bedrock:us-east-1::inference-profile/us.anthropic.claude-sonnet-5",
            "content": [{ "type": "text", "text": "Hello via Cloud Anthropic!" }],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 11, "output_tokens": 6 }
        });

        let openai_tool_step = json!({
            "id": "resp_lc_1",
            "model": "openai/gpt-5",
            "status": "completed",
            "output": [{
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_lc_1",
                "name": "ping",
                "arguments": "{}"
            }],
            "usage": { "input_tokens": 10, "output_tokens": 4 }
        });
        let openai_final_step = json!({
            "id": "resp_lc_2",
            "model": "openai/gpt-5",
            "status": "completed",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "Hello via Cloud Open Responses!" }]
            }],
            "usage": { "input_tokens": 14, "output_tokens": 6 }
        });

        let http_fake = client::fake()
            .with(
                "https://gateway.laravel.test/v1/anthropic/v1/messages",
                client::response().json(&anthropic_json),
            )
            .with(
                "https://gateway.laravel.test/v1/openai/v1/responses",
                client::sequence()
                    .push(client::response().json(&openai_tool_step))
                    .push(client::response().json(&openai_final_step)),
            )
            .prevent_stray_requests();

        let mut prior_openai_msg = Message::assistant("Previous OpenAI turn");
        prior_openai_msg.replay_provider = Some("laravel-cloud".into());
        prior_openai_msg
            .replay_blocks
            .push(ReplayBlock::new(json!({ "type": "reasoning", "summary": [] })));

        let claude_resp = ai::agent("Be concise.")
            .provider("laravel-cloud")
            .model("anthropic/claude-sonnet-5")
            .messages(vec![prior_openai_msg])
            .provider_options(
                ProviderOptions::new()
                    .set("anthropic", "metadata", json!({ "user_id": "u1" }))
                    .set("laravel-cloud", "metadata", json!({ "user_id": "override" })),
            )
            .prompt("Hi Claude")
            .await
            .unwrap();
        assert_eq!(claude_resp.output, "Hello via Cloud Anthropic!");
        // Catalog model ID preserved even though upstream answered with a Bedrock ARN...
        assert_eq!(claude_resp.model, "anthropic/claude-sonnet-5");

        // 2. Non-Claude model routes to `/v1/openai/v1/responses`, stateless across tool steps
        //    (no `previous_response_id`), and filters Anthropic `thinking` replay blocks...
        let mut prior_anthropic_msg = Message::assistant("Previous Claude turn");
        prior_anthropic_msg.replay_provider = Some("laravel-cloud".into());
        prior_anthropic_msg.replay_blocks.push(ReplayBlock::new(json!({
            "type": "thinking",
            "thinking": "internal thought",
            "signature": "sig_1"
        })));

        let ping = Tool::dynamic("ping", "Ping.", json!({ "type": "object" }), |_ctx, _args| async move {
            Ok(ToolOutput::Text("pong".into()))
        });

        let gpt_resp = ai::agent("Be concise.")
            .provider("laravel-cloud")
            .model("openai/gpt-5")
            .messages(vec![prior_anthropic_msg])
            .tool(ping)
            .prompt("Hi GPT")
            .await
            .unwrap();
        assert_eq!(gpt_resp.output, "Hello via Cloud Open Responses!");
        assert_eq!(gpt_resp.steps.len(), 2);

        let sent = http_fake.sent();
        assert_eq!(sent.len(), 3);

        // Verify Anthropic wire request: Bearer auth (not x-api-key), stripped model, merged options,
        // and Open Responses `reasoning` replay block filtered out...
        assert_eq!(sent[0].header("authorization"), Some("Bearer lc-gw-secret"));
        assert_eq!(sent[0].header("x-api-key"), None);
        assert_eq!(sent[0].header("anthropic-version"), Some("2023-06-01"));
        assert_eq!(sent[0].header("x-custom-tenant"), Some("acme"));
        let ant_body: Value = serde_json::from_slice(sent[0].body()).unwrap();
        assert_eq!(ant_body["model"], "claude-sonnet-5");
        assert_eq!(ant_body["metadata"]["user_id"], "override");
        assert!(
            !ant_body["messages"].to_string().contains("\"reasoning\""),
            "expected Open Responses replay blocks to be filtered out for Anthropic"
        );

        // Verify Open Responses wire requests: Bearer auth, stateless (no `previous_response_id`),
        // and Anthropic `thinking` replay block filtered out...
        assert_eq!(sent[1].header("authorization"), Some("Bearer lc-gw-secret"));
        assert_eq!(sent[1].header("x-custom-tenant"), Some("acme"));
        let oai_step1: Value = serde_json::from_slice(sent[1].body()).unwrap();
        assert_eq!(oai_step1["model"], "openai/gpt-5");
        assert!(
            !oai_step1["input"].to_string().contains("\"thinking\""),
            "expected Anthropic thinking replay blocks to be filtered out for Open Responses"
        );
        let oai_step2: Value = serde_json::from_slice(sent[2].body()).unwrap();
        assert!(
            oai_step2.get("previous_response_id").is_none(),
            "Laravel Cloud Open Responses must stay stateless"
        );
        assert!(
            oai_step2["input"].as_array().unwrap().len() >= 3,
            "stateless step 2 must send full history: {}",
            oai_step2["input"]
        );

        // 3. Remote file URL attachments are rejected before hitting the network...
        let url_err = ai::agent("Inspect image.")
            .provider("laravel-cloud")
            .attach(Attachment::from_url("https://example.com/photo.png", "image/png"))
            .prompt("Describe it")
            .await
            .unwrap_err();
        assert!(url_err.to_string().contains("remote file URLs"));

        drop(http_fake);

        // 4. 429 `rate_limited` without `Retry-After` is treated as invalid key (no failover),
        //    whereas 520 overloaded fails over to `backup`...
        let backup_json = json!({
            "id": "chatcmpl-backup",
            "model": "llama-3.3",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "Backup answered!" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 4, "completion_tokens": 3 }
        });

        let _lockout_fake = client::fake()
            .with(
                "https://gateway.laravel.test/v1/anthropic/v1/messages",
                client::sequence()
                    .push(
                        client::response()
                            .status(429)
                            .body(r#"{"error":{"code":"rate_limited","message":"invalid key lockout"}}"#),
                    )
                    .push(
                        client::response()
                            .status(520)
                            .body(r#"{"error":{"message":"origin error"}}"#),
                    ),
            )
            .with(
                "https://backup.llm.test/v1/chat/completions",
                client::response().json(&backup_json),
            )
            .prevent_stray_requests();

        let lockout_err = ai::agent("Hi")
            .provider("cloud-failover")
            .prompt("Test lockout")
            .await
            .unwrap_err();
        assert!(lockout_err.to_string().contains("invalid key lockout"));

        let failover_ok = ai::agent("Hi")
            .provider("cloud-failover")
            .prompt("Test 520 failover")
            .await
            .unwrap();
        assert_eq!(failover_ok.output, "Backup answered!");
    })
    .await;
}

#[tokio::test]
async fn gemini_interactions_wire_adapter_handles_json_sse_tools_citations_and_errors() {
    #[derive(Debug, Schema, Serialize, Deserialize, PartialEq)]
    struct WeatherReport {
        city: String,
        note: Option<String>,
    }

    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            let mut ai = Ai::default();
            ai.add_provider(
                "gemini",
                Gemini::with_api_key("gem-test-key")
                    .base_url("https://gemini.local.test/v1beta")
                    .header("x-tenant", "omega"),
            );
            ai.add_provider(
                "backup",
                OpenAiCompatible::new("https://backup.local.test/v1")
                    .api_key("bk")
                    .default_model("llama-3.3"),
            );
            ai.add_provider("gemini-failover", ProviderConfig::failover(["gemini", "backup"]));
            config.set(ai);
        })
        .create();

    app.scope(async || {
        // 1. Multi-step tool loop + verbatim thought signature replay + structured output + citations...
        let step1_response = json!({
            "id": "int_step1",
            "model": "gemini-4-hydrogen",
            "status": "requires_action",
            "steps": [
                {
                    "type": "thought",
                    "signature": "sig_thought_123",
                    "summary": [{ "type": "text", "text": "Need to check the weather tool." }]
                },
                {
                    "type": "function_call",
                    "id": "fc_weather_1",
                    "name": "lookup_weather",
                    "arguments": { "city": "Austin" }
                }
            ],
            "usage": {
                "total_input_tokens": 20,
                "total_output_tokens": 10,
                "total_thought_tokens": 15,
                "total_cached_tokens": 5
            }
        });
        let step2_response = json!({
            "id": "int_step2",
            "model": "gemini-4-hydrogen",
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [{
                        "type": "text",
                        "text": r#"{"city":"Austin","note":"78F and sunny"}"#,
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://weather.example.com/austin",
                                "title": "Austin Forecast"
                            },
                            {
                                "type": "url_citation",
                                "url": "https://weather.example.com/austin",
                                "title": "Duplicate URL"
                            }
                        ]
                    }]
                }
            ],
            "usage": {
                "total_input_tokens": 35,
                "total_output_tokens": 12
            }
        });

        let http_fake = client::fake()
            .with(
                "https://gemini.local.test/v1beta/interactions",
                client::sequence()
                    .push(client::response().json(&step1_response))
                    .push(client::response().json(&step2_response)),
            )
            .prevent_stray_requests();

        /// Look up weather by city.
        #[ai::tool]
        async fn lookup_weather(city: String) -> String {
            format!("{city}: 78F and sunny")
        }

        let response = ai::agent("Return a JSON weather report.")
            .output::<WeatherReport>()
            .provider("gemini")
            .tools(ai::tools![
                lookup_weather,
                ai::tools::web_search(),
                ai::tools::web_fetch(),
                ai::tools::code_execution(),
                ai::tools::file_search(["fileSearchStores/docs"]),
            ])
            .max_tokens(256)
            .temperature(0.2)
            .top_p(0.9)
            .stop_sequences(["STOP"])
            .reasoning(ReasoningEffort::Low)
            .tool_choice(ToolChoice::Required)
            .provider_options(
                ProviderOptions::new()
                    .set("gemini", "labels", json!({ "env": "test" }))
                    .set("gemini", "thinking_budget", json!(1024)),
            )
            .prompt("How is Austin?")
            .await
            .unwrap();

        assert_eq!(response.provider, "gemini");
        assert_eq!(response.model, "gemini-4-hydrogen");
        assert_eq!(
            response.output,
            WeatherReport {
                city: "Austin".into(),
                note: Some("78F and sunny".into()),
            }
        );
        assert_eq!(response.reasoning, "Need to check the weather tool.");
        assert_eq!(response.usage.input_tokens, 55);
        assert_eq!(response.usage.output_tokens, 37);
        assert_eq!(response.usage.reasoning_tokens, Some(15));
        assert_eq!(response.usage.cache_read_input_tokens, Some(5));
        assert_eq!(response.citations.len(), 1);
        assert_eq!(response.citations[0].url, "https://weather.example.com/austin");
        assert_eq!(response.citations[0].title.as_deref(), Some("Austin Forecast"));

        let sent = http_fake.recorded();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[0].0.header("x-goog-api-key"), Some("gem-test-key"));
        assert_eq!(sent[0].0.header("x-tenant"), Some("omega"));

        let req1: Value = serde_json::from_slice(sent[0].0.body()).unwrap();
        assert_eq!(req1["model"], "gemini-4-hydrogen");
        assert_eq!(req1["store"], false);
        assert_eq!(req1["system_instruction"], "Return a JSON weather report.");
        assert_eq!(req1["labels"]["env"], "test");
        assert_eq!(req1["generation_config"]["max_output_tokens"], 256);
        assert_eq!(req1["generation_config"]["thinking_level"], "low");
        assert_eq!(req1["generation_config"]["thinking_budget"], 1024);
        assert_eq!(req1["generation_config"]["tool_choice"], "any");
        assert_eq!(req1["response_format"]["mime_type"], "application/json");
        assert!(req1["response_format"]["schema"].get("additionalProperties").is_none());
        assert_eq!(req1["response_format"]["schema"]["required"], json!(["city"]));
        assert_eq!(req1["response_format"]["schema"]["properties"]["note"]["type"], "string");
        let tool_types: Vec<&str> = req1["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t.get("type").and_then(Value::as_str))
            .collect();
        assert_eq!(
            tool_types,
            vec![
                "function",
                "google_search",
                "url_context",
                "code_execution",
                "file_search"
            ]
        );

        let req2: Value = serde_json::from_slice(sent[1].0.body()).unwrap();
        assert!(req2.get("previous_interaction_id").is_none());
        let input2 = req2["input"].as_array().unwrap();
        assert_eq!(input2[0]["type"], "user_input");
        assert_eq!(input2[1]["type"], "thought");
        assert_eq!(input2[1]["signature"], "sig_thought_123");
        assert_eq!(input2[2]["type"], "function_call");
        assert_eq!(input2[2]["id"], "fc_weather_1");
        assert_eq!(input2[3]["type"], "function_result");
        assert_eq!(input2[3]["call_id"], "fc_weather_1");
        assert_eq!(input2[3]["result"][0]["text"], "Austin: 78F and sunny");

        drop(http_fake);

        // 2. SSE streaming (`?alt=sse`): reasoning + provider tool + text + citations + usage...
        let sse_body = concat!(
            "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"thought\"}}\n\n",
            "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"thought_summary\",\"content\":{\"text\":\"Checking live search.\"},\"signature\":\"sig_s1\"}}\n\n",
            "data: {\"event_type\":\"step.start\",\"index\":1,\"step\":{\"type\":\"google_search_result\",\"id\":\"gs_1\"}}\n\n",
            "data: {\"event_type\":\"step.stop\",\"index\":1}\n\n",
            "data: {\"event_type\":\"step.delta\",\"index\":2,\"delta\":{\"type\":\"text\",\"text\":\"Hello \"}}\n\n",
            "data: {\"event_type\":\"step.delta\",\"index\":2,\"delta\":{\"type\":\"text\",\"text\":\"Gemini!\",\"annotations\":[{\"type\":\"url_citation\",\"url\":\"https://ai.google.dev\",\"title\":\"Gemini Docs\"}]}}\n\n",
            "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"int_sse\",\"model\":\"gemini-4-hydrogen\",\"status\":\"completed\",\"usage\":{\"total_input_tokens\":10,\"total_output_tokens\":4,\"total_thought_tokens\":6}}}\n\n",
        );

        let _sse_fake = client::fake()
            .with(
                "https://gemini.local.test/v1beta/interactions?alt=sse",
                client::response()
                    .header("content-type", "text/event-stream")
                    .body(sse_body),
            )
            .prevent_stray_requests();

        let mut stream = ai::prompt("Stream a greeting").provider("gemini").stream();
        let mut saw_reasoning = String::new();
        let mut saw_text = String::new();
        let mut saw_provider_tool = false;
        let mut saw_citation = false;
        let mut final_resp = None;
        while let Some(event) = stream.next().await {
            match event.unwrap() {
                Event::ReasoningDelta { delta, .. } => saw_reasoning.push_str(&delta),
                Event::TextDelta { delta, .. } => saw_text.push_str(&delta),
                Event::ProviderTool { provider, kind, .. } => {
                    assert_eq!(provider, "gemini");
                    assert_eq!(kind, "google_search_result");
                    saw_provider_tool = true;
                }
                Event::Citation(c) => {
                    assert_eq!(c.url, "https://ai.google.dev");
                    saw_citation = true;
                }
                Event::Finished(resp) => final_resp = Some(resp),
                _ => {}
            }
        }
        let final_resp = final_resp.expect("stream should emit Event::Finished");
        assert_eq!(saw_reasoning, "Checking live search.");
        assert_eq!(saw_text, "Hello Gemini!");
        assert!(saw_provider_tool);
        assert!(saw_citation);
        assert_eq!(final_resp.output, "Hello Gemini!");
        assert_eq!(final_resp.usage.output_tokens, 10);

        drop(_sse_fake);

        // 3. Error classification: list-wrapped 400 API_KEY_INVALID & 403 leaked key do NOT fail over;
        //    429 rate limit DOES fail over to `backup`...
        let backup_json = json!({
            "id": "chatcmpl-backup",
            "model": "llama-3.3",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "Backup after 429!" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 3, "completion_tokens": 4 }
        });

        let _err_fake = client::fake()
            .with(
                "https://gemini.local.test/v1beta/interactions",
                client::sequence()
                    .push(client::response().status(400).body(
                        r#"[{"error":{"code":400,"message":"API key not valid","details":[{"reason":"API_KEY_INVALID"}]}}]"#,
                    ))
                    .push(client::response().status(403).body(
                        r#"{"error":{"code":403,"message":"Your API key was reported as leaked."}}"#,
                    ))
                    .push(
                        client::response()
                            .status(429)
                            .body(r#"{"error":{"code":429,"message":"Resource has been exhausted"}}"#),
                    ),
            )
            .with(
                "https://backup.local.test/v1/chat/completions",
                client::response().json(&backup_json),
            )
            .prevent_stray_requests();

        let bad_key = ai::prompt("Test bad key")
            .provider("gemini-failover")
            .await
            .unwrap_err();
        assert!(bad_key.to_string().contains("API key not valid"));

        let leaked = ai::prompt("Test leaked key")
            .provider("gemini-failover")
            .await
            .unwrap_err();
        assert!(leaked.to_string().contains("reported as leaked"));

        let failed_over = ai::prompt("Test 429 failover")
            .provider("gemini-failover")
            .await
            .unwrap();
        assert_eq!(failed_over.provider, "backup");
        assert_eq!(failed_over.output, "Backup after 429!");
    })
    .await;
}

#[tokio::test]
async fn runtime_byok_providers_failover_custom_instances_and_fakes() {
    let app = test_app();

    app.scope(async || {
        let anthropic_ok = |text: &str| {
            json!({
                "id": "msg_byok",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{ "type": "text", "text": text }],
                "stop_reason": "end_turn",
                "usage": { "input_tokens": 5, "output_tokens": 4 }
            })
        };
        let gemini_ok = |text: &str| {
            json!({
                "id": "int_byok",
                "model": "gemini-4-hydrogen",
                "status": "completed",
                "steps": [{ "type": "model_output", "content": [{ "type": "text", "text": text }] }],
                "usage": { "total_input_tokens": 5, "total_output_tokens": 4 }
            })
        };
        let groq_ok = json!({
            "id": "chatcmpl-groq",
            "model": "llama-3.3-70b",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "Hello from Groq BYOK" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 4, "completion_tokens": 4 }
        });

        let http_fake = client::fake()
            .with(
                "https://byok-anthropic.test/v1/messages",
                client::sequence()
                    .push(client::response().json(anthropic_ok("Tenant A reply")))
                    .push(client::response().json(anthropic_ok("Tenant B reply")))
                    .push(
                        client::response()
                            .status(429)
                            .body(r#"{"error":{"type":"rate_limit_error","message":"slow down"}}"#),
                    ),
            )
            .with(
                "https://byok-gemini.test/v1beta/interactions",
                client::sequence()
                    .push(client::response().json(gemini_ok("Gemini BYOK direct")))
                    .push(client::response().json(gemini_ok("Gemini BYOK failover")))
                    .push(client::response().json(json!({
                        "id": "int_agent_1",
                        "model": "gemini-4-hydrogen",
                        "status": "requires_action",
                        "steps": [{
                            "type": "function_call",
                            "id": "fc_tenant_1",
                            "name": "ping_tenant",
                            "arguments": {}
                        }],
                        "usage": { "total_input_tokens": 5, "total_output_tokens": 3 }
                    })))
                    .push(client::response().json(gemini_ok("Tenant agent done"))),
            )
            .with(
                "https://byok-groq.test/v1/chat/completions",
                client::response().json(&groq_ok),
            )
            .prevent_stray_requests();

        // 1. Per-request BYOK keys are ephemeral and never leak across tenants...
        let a = ai::prompt("Hi")
            .provider(Anthropic::with_api_key("key-tenant-a").base_url("https://byok-anthropic.test/v1"))
            .await
            .unwrap();
        let b = ai::prompt("Hi")
            .provider(Anthropic::with_api_key("key-tenant-b").base_url("https://byok-anthropic.test/v1"))
            .await
            .unwrap();
        assert_eq!(a.output, "Tenant A reply");
        assert_eq!(b.output, "Tenant B reply");

        // 2. Runtime Gemini BYOK + OpenAI-compatible with custom display name...
        let gem = ai::prompt("Hi Gemini")
            .provider(Gemini::with_api_key("key-gemini-1").base_url("https://byok-gemini.test/v1beta"))
            .await
            .unwrap();
        assert_eq!(gem.provider, "gemini");
        assert_eq!(gem.output, "Gemini BYOK direct");

        let groq = ai::prompt("Hi Groq")
            .provider(
                ProviderTarget::from(
                    OpenAiCompatible::new("https://byok-groq.test/v1")
                        .api_key("key-groq-1")
                        .default_model("llama-3.3-70b"),
                )
                .with_name("groq"),
            )
            .await
            .unwrap();
        assert_eq!(groq.provider, "groq");
        assert_eq!(groq.output, "Hello from Groq BYOK");

        // 3. Heterogeneous runtime failover: Anthropic BYOK (429) -> Gemini BYOK with `Model::Balanced`...
        let failover_resp = ai::prompt("Hi failover")
            .provider(Anthropic::with_api_key("key-primary").base_url("https://byok-anthropic.test/v1"))
            .fallback(Gemini::with_api_key("key-fallback-gem").base_url("https://byok-gemini.test/v1beta"))
            .model(Model::Balanced)
            .await
            .unwrap();
        assert_eq!(failover_resp.provider, "gemini");
        assert_eq!(failover_resp.model, "gemini-4-hydrogen");
        assert_eq!(failover_resp.output, "Gemini BYOK failover");

        // 4. Stateful agent carrying a tenant's BYOK key keeps that key across a multi-step tool loop...
        struct TenantGeminiAgent {
            api_key: String,
        }

        /// Return pong.
        #[ai::tool]
        async fn ping_tenant() -> &'static str {
            "pong"
        }

        impl Agent for TenantGeminiAgent {
            type Output = String;

            fn instructions(&self) -> String {
                "Call ping_tenant then reply.".into()
            }

            fn options(&self) -> AgentOptions {
                AgentOptions::default()
                    .provider(Gemini::with_api_key(&self.api_key).base_url("https://byok-gemini.test/v1beta"))
            }

            fn tools(&self) -> Tools<Self> {
                ai::tools![ping_tenant]
            }
        }

        let agent_resp = TenantGeminiAgent {
            api_key: "key-agent-loop".into(),
        }
        .prompt("Run ping")
        .await
        .unwrap();
        assert_eq!(agent_resp.output, "Tenant agent done");
        assert_eq!(agent_resp.steps.len(), 2);

        let sent = http_fake.recorded();
        assert_eq!(sent[0].0.header("x-api-key"), Some("key-tenant-a"));
        assert_eq!(sent[1].0.header("x-api-key"), Some("key-tenant-b"));
        assert_eq!(sent[2].0.header("x-goog-api-key"), Some("key-gemini-1"));
        assert_eq!(sent[3].0.header("authorization"), Some("Bearer key-groq-1"));
        assert_eq!(sent[4].0.header("x-api-key"), Some("key-primary"));
        assert_eq!(sent[5].0.header("x-goog-api-key"), Some("key-fallback-gem"));
        assert_eq!(sent[6].0.header("x-goog-api-key"), Some("key-agent-loop"));
        assert_eq!(sent[7].0.header("x-goog-api-key"), Some("key-agent-loop"));

        // Verify `Model::Balanced` resolved to each provider's balanced/default model across failover...
        let ant_failover_body: Value = serde_json::from_slice(sent[4].0.body()).unwrap();
        assert_eq!(ant_failover_body["model"], "claude-sonnet-5-5");
        let gem_failover_body: Value = serde_json::from_slice(sent[5].0.body()).unwrap();
        assert_eq!(gem_failover_body["model"], "gemini-4-hydrogen");

        assert_eq!(
            ProviderConfig::from(OpenAi::default())
                .resolve_model(Some(&Model::Balanced))
                .as_deref(),
            Some("gpt-6.2-sol")
        );
        assert_eq!(
            ProviderConfig::from(OpenAi::default())
                .resolve_model(Some(&Model::Cheapest))
                .as_deref(),
            Some("gpt-6-luna")
        );
        assert_eq!(
            ProviderConfig::from(OpenAi::default())
                .resolve_model(Some(&Model::Smartest))
                .as_deref(),
            Some("gpt-6.2-astra")
        );
        assert_eq!(
            ProviderConfig::from(Gemini::default())
                .resolve_model(Some(&Model::Cheapest))
                .as_deref(),
            Some("gemini-3.5-flash-lite")
        );
        assert_eq!(
            ProviderConfig::from(LaravelCloud::default())
                .resolve_model(Some(&Model::Balanced))
                .as_deref(),
            Some("anthropic/claude-sonnet-5-5")
        );
        assert_eq!(
            ProviderConfig::from(LaravelCloud::default())
                .resolve_model(Some(&Model::Cheapest))
                .as_deref(),
            Some("anthropic/claude-haiku-5-5")
        );
        assert_eq!(
            ProviderConfig::from(LaravelCloud::default())
                .resolve_model(Some(&Model::Smartest))
                .as_deref(),
            Some("anthropic/claude-fable-5-2")
        );

        drop(http_fake);

        // 5. Direct runtime `TextProvider` instance via `ai::custom_provider` and `ProviderTarget::custom_named`...
        let custom_reply = ai::prompt("Runtime instance")
            .provider(
                ProviderTarget::custom_named(
                    "in-memory",
                    EchoDriver {
                        prefix: "RUNTIME".into(),
                    },
                )
                .with_default_model("echo-1"),
            )
            .await
            .unwrap();
        assert_eq!(custom_reply.provider, "in-memory");
        assert_eq!(custom_reply.model, "echo-1");
        assert_eq!(custom_reply.output, "RUNTIME: Runtime instance");

        let default_custom = ai::prompt("Hello")
            .provider(ai::custom_provider(EchoDriver {
                prefix: "DIRECT".into(),
            }))
            .model(Model::Named("direct-1".into()))
            .await
            .unwrap();
        assert_eq!(default_custom.provider, "custom");
        assert_eq!(default_custom.model, "direct-1");
        assert_eq!(default_custom.output, "DIRECT: Hello");

        // 6. `ai::fake()` still intercepts runtime BYOK calls cleanly without hitting the network...
        let fake = ai::fake().reply::<AnonymousAgent>("Faked BYOK reply");
        let faked = ai::prompt("Should stay local")
            .provider(Gemini::with_api_key("unused-live-key"))
            .await
            .unwrap();
        assert_eq!(faked.output, "Faked BYOK reply");
        assert_eq!(faked.provider, "gemini");
        fake.assert_prompted::<AnonymousAgent>(|p| p.provider == "gemini");
    })
    .await;
}

struct EchoDriver {
    prefix: String,
}

impl TextProvider for EchoDriver {
    async fn stream_step(&self, request: &StepRequest) -> Result<StepStream> {
        let last = request.messages.last().map(Message::text).unwrap_or_default();
        let reply = format!("{}: {last}", self.prefix);
        let resp = StepResponse::text(reply.clone(), &request.provider, &request.model);
        let events = vec![
            Ok(StepEvent::TextStart { id: "t0".into() }),
            Ok(StepEvent::TextDelta {
                id: "t0".into(),
                delta: reply,
            }),
            Ok(StepEvent::TextEnd { id: "t0".into() }),
            Ok(StepEvent::Finish(resp)),
        ];
        Ok(Box::pin(futures_util::stream::iter(events)))
    }
}

#[tokio::test]
async fn custom_provider_driver_registered_via_app_ai_extend() {
    #[derive(Debug)]
    struct EchoSettings {
        prefix: String,
    }

    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            let mut ai_cfg = Ai {
                default: "echo".into(),
                ..Default::default()
            };
            ai_cfg.add_provider(
                "echo",
                ProviderConfig::custom("echo-driver")
                    .default_model("echo-v1")
                    .settings(EchoSettings { prefix: "ECHO".into() }),
            );
            config.set(ai_cfg);
        })
        .with_services(|app| {
            app.ai().extend("echo-driver", |_container, def| async move {
                let prefix = def
                    .settings::<EchoSettings>()
                    .map(|s| s.prefix.clone())
                    .unwrap_or_default();
                Ok(EchoDriver { prefix })
            });
        })
        .create();

    app.scope(async || {
        let response = ai::prompt("ping").await.unwrap();
        assert_eq!(response.output, "ECHO: ping");
        assert_eq!(response.model, "echo-v1");
    })
    .await;
}

// ---------------------------------------------------------------------------
// 8. Database conversations (SQLite)
// ---------------------------------------------------------------------------

#[cfg(feature = "database-sqlite")]
#[tokio::test]
async fn database_conversations_persist_turns_and_enforce_ownership() {
    use laravel::config::database::ConnectionConfig;

    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            config.set(Ai::default());
            config.database.default = "primary".into();
            let mut conn = ConnectionConfig::new("sqlite::memory:");
            conn.max_connections = 1;
            config.database.connections.insert("primary".into(), conn);
        })
        .create();

    app.scope(async || {
        mod ai_tables_migration {
            laravel::ai::tables!();
        }

        #[laravel::model::model]
        struct ConversationUser {
            id: i64,
            name: String,
        }

        laravel::db::transaction(async |tx| {
            ai_tables_migration::migrate(tx).await?;
            tx.schema()
                .create("conversation_users", |table| {
                    table.id();
                    table.string("name");
                })
                .await
        })
        .await
        .unwrap();

        let alice = ConversationUser::create().name("Alice").await.unwrap();
        let bob = ConversationUser::create().name("Bob").await.unwrap();

        /// Look up a user's name from the database directly inside a tool.
        #[ai::tool]
        async fn lookup_user_name(user_id: i64) -> Result<String> {
            let user = ConversationUser::find_or_fail(user_id).await?;
            Ok(user.name)
        }

        let _fake = ai::fake()
            .script::<AnonymousAgent>([
                Reply::call("lookup_user_name", json!({ "user_id": alice.id })),
                Reply::text("Nice to meet you, Alice!"),
            ])
            .reply::<AnonymousAgent>("Your name is Alice.");

        // Turn 1: start a new conversation by passing `&alice` directly and query the DB from a tool...
        let turn1 = ai::agent("Remember the user's name.")
            .for_user(&alice)
            .prompt("Hi, I'm Alice.")
            .tool(lookup_user_name::tool())
            .await
            .unwrap();
        assert_eq!(turn1.steps[0].tool_results[0].output, ToolOutput::Text("Alice".into()));
        let conv_id = turn1.conversation_id.clone().expect("conversation ID returned");

        // Turn 2: continue the same conversation and verify prior messages were loaded...
        let turn2 = ai::agent("Remember the user's name.")
            .for_user(&alice)
            .continue_conversation(&conv_id)
            .prompt("What is my name?")
            .await
            .unwrap();
        assert_eq!(turn2.conversation_id.as_deref(), Some(conv_id.as_str()));
        assert!(
            turn2.messages.iter().any(|m| m.text().contains("Hi, I'm Alice.")),
            "expected turn 1 history to be loaded: {:?}",
            turn2.messages
        );

        // Ownership check: Bob (or a different `(type, id)` tuple) gets 404...
        let err = ai::agent("Remember the user's name.")
            .for_user(&bob)
            .continue_conversation(&conv_id)
            .prompt("Steal history")
            .await
            .unwrap_err();
        assert_eq!(err.status(), StatusCode::NOT_FOUND);

        let tuple_err = ai::agent("Remember the user's name.")
            .for_user(("conversation_user", 999))
            .continue_conversation(&conv_id)
            .prompt("Steal history")
            .await
            .unwrap_err();
        assert_eq!(tuple_err.status(), StatusCode::NOT_FOUND);
    })
    .await;
}

// ---------------------------------------------------------------------------
// 8b. Ergonomics: declarative struct `#[ai::agent]`, infallible `#[ai::tool]`,
//     mixed `ai::tools![...]`, single-item `.tool`/`.stop_when`/`.middleware`/
//     `clear_tools()`, `Response` Display/AsRef/IntoResponse, typed `Agent::fake()`
// ---------------------------------------------------------------------------

/// Multiply two integers without returning a `Result`.
#[ai::tool]
async fn multiply_infallible(a: i64, b: i64) -> i64 {
    a * b
}

/// Return a raw `ToolOutput` without returning a `Result`.
#[ai::tool]
async fn raw_tool_output(label: String) -> ToolOutput {
    ToolOutput::Text(format!("raw:{label}"))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Schema)]
struct QuickScore {
    score: u8,
}

#[derive(Clone, Default)]
struct TagModelMiddleware;

impl Middleware for TagModelMiddleware {
    async fn handle(&self, step: PendingStep, next: Next) -> Result<StepResult> {
        next.run(step.with_model("tagged-model")).await
    }
}

#[ai::agent(
    instructions = "Score the pitch cleanly.",
    output = QuickScore,
    tools = [multiply_infallible, raw_tool_output, ai::tools::web_search()],
    middleware = [TagModelMiddleware],
    max_steps = 4,
)]
struct DeclarativeScorer;

#[ai::agent(instructions = "Reply plainly.")]
struct PlainResponder;

#[tokio::test]
async fn ergonomics_declarative_agent_infallible_tools_single_items_and_typed_fake() {
    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(|config, _| {
            config.set(Ai::default());
        })
        .with_routing(|routing, _| {
            routing.web(|route| {
                route.get("/ask", async || PlainResponder.prompt("Say hi").await);
                route.get("/score", async || DeclarativeScorer.prompt("Score it").await);
                route.get("/approval", async || {
                    ai::agent("Approve me")
                        .tool(
                            Tool::dynamic(
                                "wire_transfer",
                                "Wire money.",
                                json!({ "type": "object" }),
                                |_ctx, _args| async move { Ok(ToolOutput::Text("sent".into())) },
                            )
                            .require_approval("Needs manager approval."),
                        )
                        .prompt("Send it")
                        .await
                });
            });
        })
        .create();

    app.scope(async || {
        // 1. Declarative struct `#[ai::agent]` compiles with `instructions`, `output`, mixed `tools`,
        //    `middleware`, and runs infallible `#[ai::tool]` functions returning `i64` and `ToolOutput`...
        let scorer_fake = DeclarativeScorer::fake().script([
            Reply::calls(vec![
                ("multiply_infallible".into(), json!({ "a": 6, "b": 7 })),
                ("raw_tool_output".into(), json!({ "label": "ok" })),
            ]),
            Reply::output(QuickScore { score: 95 }),
        ]);

        // Separate typed fake for `PlainResponder` coexists without clobbering `scorer_fake`...
        let plain_fake = PlainResponder::fake().reply("Hello from Laravel!");

        let scored = DeclarativeScorer.prompt("Evaluate").await.unwrap();
        assert_eq!(scored.output, QuickScore { score: 95 });
        assert_eq!(scored.model, "tagged-model");
        assert_eq!(scored.steps[0].tool_results[0].output, ToolOutput::Json(json!(42)));
        assert_eq!(
            scored.steps[0].tool_results[1].output,
            ToolOutput::Text("raw:ok".into())
        );
        scorer_fake.assert_prompted_times(1);
        scorer_fake.assert_tool_called("multiply_infallible");
        scorer_fake.assert_tool_called("raw_tool_output");

        // 2. `Response<String>` implements `Display` and `AsRef<str>`...
        let plain = PlainResponder.prompt("Hi").await.unwrap();
        assert_eq!(plain.as_ref(), "Hello from Laravel!");
        assert_eq!(format!("{plain}"), "Hello from Laravel!");
        plain_fake.assert_prompted(|p| p.text().contains("Hi"));

        // 3. Single-item `.tool(..)`, `.stop_when(Stop::..)`, `.middleware(Single)`, and `step.clear_tools()`...
        let _anon_fake = AnonymousAgent::<String>::fake().script([
            Reply::call("multiply_infallible", json!({ "a": 3, "b": 4 })),
            Reply::text("Done"),
        ]);
        let single = ai::agent("Math.")
            .tool(multiply_infallible::tool())
            .stop_when(Stop::on_tool_call("multiply_infallible"))
            .middleware(TagModelMiddleware)
            .prepare_step(|step| async move {
                if step.number >= 1 {
                    return Ok(step.clear_tools());
                }
                Ok(step)
            })
            .prompt("Compute")
            .await
            .unwrap();
        assert_eq!(single.stopped_by, StoppedBy::StopCondition);
        assert_eq!(single.model, "tagged-model");
        assert_eq!(single.steps[0].tool_results[0].output, ToolOutput::Json(json!(12)));

        // 4. `Response<T>` as `IntoResponse` (text -> 200 text/plain, struct -> 200 JSON, approval -> 202 JSON)...
        let _plain_http = PlainResponder::fake().reply("Direct HTTP text");
        let _score_http = DeclarativeScorer::fake().reply(QuickScore { score: 88 });
        let _approval_http = AnonymousAgent::<String>::fake().script([Reply::call("wire_transfer", json!({}))]);

        let text_resp = app.get("/ask").await;
        text_resp.assert_ok();
        assert_eq!(text_resp.text(), "Direct HTTP text");

        let json_resp = app.get("/score").await;
        json_resp.assert_ok();
        assert_eq!(json_resp.json(), json!({ "score": 88 }));

        let approval_resp = app.get("/approval").await;
        assert_eq!(approval_resp.status(), StatusCode::ACCEPTED);
        let body: serde_json::Value = approval_resp.json();
        assert_eq!(body["status"], "awaiting_approval");
        assert_eq!(body["pending_approvals"][0]["tool"], "wire_transfer");
    })
    .await;
}

// ---------------------------------------------------------------------------
// 9. Live OpenAI Responses API smoke test (ignored by default; needs OPENAI_API_KEY)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct LiveMathAgent;

/// Add two integers and return their exact sum.
#[ai::tool]
async fn add_numbers(a: i64, b: i64) -> Result<i64> {
    Ok(a + b)
}

/// Issue a simulated refund (requires approval).
#[ai::tool(approve)]
async fn approve_demo_refund(order_id: u64) -> Result<String> {
    Ok(format!("Refunded order #{order_id}."))
}

#[ai::agent]
impl Agent for LiveMathAgent {
    fn instructions(&self) -> String {
        "Always use your tools when asked to compute sums or issue refunds. Keep replies brief.".into()
    }

    fn tools(&self) -> Tools<Self> {
        ai::tools![add_numbers, approve_demo_refund]
    }
}

#[tokio::test]
#[ignore = "requires live OPENAI_API_KEY"]
async fn live_openai_responses_end_to_end() {
    let api_key = std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY must be set");
    let model = std::env::var("OPENAI_TEST_MODEL").unwrap_or_else(|_| "gpt-6-luna".into());

    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(move |config, _| {
            let mut ai_cfg = Ai {
                default: "openai".into(),
                ..Default::default()
            };
            let openai = OpenAi {
                api_key: Some(api_key),
                default_model: model,
                ..Default::default()
            };
            ai_cfg.add_provider("openai", openai);
            config.set(ai_cfg);
        })
        .create();

    app.scope(async || {
        // 1. Plain text generation...
        let plain = ai::prompt("Reply with the single word: pong")
            .await
            .expect("plain generation");
        println!("[plain] output={:?} usage={:?}", plain.output, plain.usage);
        assert!(plain.output.to_ascii_lowercase().contains("pong"));
        assert!(plain.usage.input_tokens > 0 && plain.usage.output_tokens > 0);

        // 2. Streaming text generation...
        let mut stream = ai::prompt("Count from 1 to 5 separated by spaces.").stream();
        let mut deltas = 0usize;
        let mut streamed_text = String::new();
        let mut final_resp = None;
        while let Some(event) = stream.next().await {
            match event.expect("stream event") {
                Event::TextDelta { delta, .. } => {
                    deltas += 1;
                    streamed_text.push_str(&delta);
                }
                Event::Finished(resp) => final_resp = Some(resp),
                _ => {}
            }
        }
        let streamed_resp = final_resp.expect("stream finished");
        println!(
            "[stream] deltas={deltas} text={:?} usage={:?}",
            streamed_text, streamed_resp.usage
        );
        assert!(deltas >= 1);
        assert!(streamed_text.contains('1') && streamed_text.contains('5'));

        // 3. Strict structured output...
        let structured = ai::agent("Classify support tickets into JSON.")
            .output::<TicketTriage>()
            .prompt("Checkout is completely broken for all users with HTTP 500 errors.")
            .await
            .expect("structured output");
        println!("[structured] output={:?}", structured.output);
        assert!(structured.output.confidence <= 100);
        assert!(structured.output.summary.len() >= 3);

        // 4. Multi-step tool call (tests Responses API function_call + function_call_output continuation)...
        let tool_run = LiveMathAgent
            .prompt("Use add_numbers to compute 1337 + 4201, then state the result.")
            .await
            .expect("tool run");
        println!("[tool] steps={} output={:?}", tool_run.steps.len(), tool_run.output);
        assert!(tool_run.steps.len() >= 2, "expected tool call step + final answer step");
        assert!(tool_run.output.contains("5538"), "output: {}", tool_run.output);

        // 5. Tool approval pause and resume...
        let paused = LiveMathAgent
            .prompt("Please call approve_demo_refund for order 77.")
            .await
            .expect("approval pause");
        println!(
            "[approval-pause] stopped_by={:?} pending={:?}",
            paused.stopped_by, paused.pending_approvals
        );
        assert!(paused.is_awaiting_approval());
        assert_eq!(paused.pending_approvals[0].tool, "approve_demo_refund");

        let resumed = LiveMathAgent
            .resume_approvals(paused.messages, Decisions::approve_all())
            .await
            .expect("approval resume");
        println!("[approval-resume] output={:?}", resumed.output);
        assert_eq!(resumed.stopped_by, StoppedBy::Model);
        assert!(resumed.output.contains("77"), "output: {}", resumed.output);
    })
    .await;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Schema)]
struct LiveNestedReport {
    /// Short title of the report.
    #[validate(min_length = 2)]
    title: String,
    /// Structured metadata block.
    meta: LiveMeta,
    /// Action items identified.
    #[validate(min_items = 1)]
    items: Vec<LiveActionItem>,
    /// Optional reviewer note.
    reviewer: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Schema)]
struct LiveMeta {
    severity: Priority,
    #[validate(min = 1, max = 10)]
    score: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Schema)]
struct LiveActionItem {
    owner: String,
    action: String,
}

#[derive(Default)]
struct LiveGauntletAgent {
    calls: Arc<std::sync::Mutex<Vec<String>>>,
}

/// Fetch the stock price for a ticker symbol.
#[ai::tool]
async fn get_price(agent: &LiveGauntletAgent, symbol: String) -> Result<Value> {
    agent.calls.lock().unwrap().push(format!("price:{symbol}"));
    match symbol.to_ascii_uppercase().as_str() {
        "ACME" => Ok(json!({ "symbol": "ACME", "price_usd": 125 })),
        "GLOBEX" => Ok(json!({ "symbol": "GLOBEX", "price_usd": 275 })),
        other => Err(laravel::abort_with(
            404,
            format!("Ticker `{other}` not found. Try `ACME` instead."),
        )),
    }
}

/// Fetch the company headquarters for a ticker symbol.
#[ai::tool]
async fn get_hq(agent: &LiveGauntletAgent, symbol: String) -> Result<Value> {
    agent.calls.lock().unwrap().push(format!("hq:{symbol}"));
    Ok(json!({ "symbol": symbol, "city": "Denver" }))
}

/// Simulate a 500 internal error (must be masked from the model).
#[ai::tool]
async fn broken_backend(agent: &LiveGauntletAgent, query: String) -> Result<String> {
    agent.calls.lock().unwrap().push(format!("broken:{query}"));
    Err(Error::msg("SECRET_DB_TOKEN_XYZ_999 failed"))
}

/// Place a trade (requires human approval when shares > 10).
#[ai::tool(approve = needs_trade_approval)]
async fn place_trade(agent: &LiveGauntletAgent, symbol: String, shares: u64) -> Result<String> {
    agent.calls.lock().unwrap().push(format!("trade:{symbol}:{shares}"));
    Ok(format!("Bought {shares} shares of {symbol}."))
}

fn needs_trade_approval(_agent: &LiveGauntletAgent, symbol: &String, shares: &u64) -> Option<Approval> {
    (*shares > 10).then(|| Approval::required(format!("Approve buying {shares} shares of {symbol}?")))
}

#[ai::agent]
impl Agent for LiveGauntletAgent {
    fn instructions(&self) -> String {
        "Always use your tools to answer factual questions about tickers, prices, headquarters, or trades. \
         Never guess numbers. Keep final answers concise."
            .into()
    }

    fn tools(&self) -> Tools<Self> {
        ai::tools![get_price, get_hq, broken_backend, place_trade]
    }
}

#[tokio::test]
#[ignore = "requires live OPENAI_API_KEY"]
async fn openai_gauntlet_live() {
    let api_key = std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY must be set");
    let model = std::env::var("OPENAI_TEST_MODEL").unwrap_or_else(|_| "gpt-6-luna".into());

    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(move |config, _| {
            let mut ai_cfg = Ai {
                default: "openai".into(),
                ..Default::default()
            };
            let openai = OpenAi {
                api_key: Some(api_key.clone()),
                default_model: model.clone(),
                ..Default::default()
            };
            let compat = OpenAiCompatible::new("https://api.openai.com/v1")
                .api_key(api_key)
                .default_model(model);
            ai_cfg.add_provider("openai", openai);
            ai_cfg.add_provider("compat", compat);
            config.set(ai_cfg);
        })
        .with_routing(|routing, _| {
            routing.web(|route| {
                route.get("/live-vercel", async || {
                    LiveGauntletAgent::default()
                        .prompt("Look up ACME price using get_price and state the dollar amount.")
                        .stream()
                        .vercel()
                });
                route.get("/live-agui", async || {
                    LiveGauntletAgent::default()
                        .prompt("Look up ACME price using get_price and state the dollar amount.")
                        .stream()
                        .ag_ui()
                });
            });
        })
        .create();

    app.scope(async || {
        // 1. Streaming multi-step parallel tool calls on Responses API...
        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let agent = LiveGauntletAgent {
            calls: Arc::clone(&calls),
        };
        let mut stream = agent
            .prompt("In parallel, look up the price of ACME and the price of GLOBEX, then report their sum.")
            .stream();
        let mut saw_tool_call = 0usize;
        let mut saw_tool_result = 0usize;
        let mut saw_deltas = 0usize;
        let mut final_resp = None;
        while let Some(ev) = stream.next().await {
            match ev.expect("stream event") {
                Event::ToolCall(_) => saw_tool_call += 1,
                Event::ToolResult { .. } => saw_tool_result += 1,
                Event::TextDelta { .. } => saw_deltas += 1,
                Event::Finished(r) => final_resp = Some(r),
                _ => {}
            }
        }
        let r1 = final_resp.expect("finished");
        println!(
            "[1-stream-parallel] calls={:?} tool_calls={saw_tool_call} tool_results={saw_tool_result} deltas={saw_deltas} out={:?}",
            calls.lock().unwrap(),
            r1.output
        );
        assert!(saw_tool_call >= 2, "expected >= 2 tool calls");
        assert!(saw_tool_result >= 2, "expected >= 2 tool results");
        assert!(r1.output.contains("400"), "expected 125+275=400 in {:?}", r1.output);

        // 2. Tool error recovery (404 visible -> recovers to ACME; 500 masked -> no secret leak)...
        let r2 = LiveGauntletAgent::default()
            .prompt("Look up the price of BADTICKER with get_price. If it tells you another ticker to try, look that one up instead.")
            .await
            .expect("4xx recovery");
        println!("[2a-4xx-recovery] steps={} out={:?}", r2.steps.len(), r2.output);
        assert!(r2.steps.len() >= 2);
        assert!(r2.output.contains("125"), "expected ACME price 125 in {:?}", r2.output);

        let r2b = LiveGauntletAgent::default()
            .prompt("Call broken_backend with query 'test' and tell me verbatim what error message it returned.")
            .await
            .expect("5xx masked");
        println!("[2b-5xx-masked] out={:?}", r2b.output);
        assert!(
            !r2b.output.contains("SECRET_DB_TOKEN_XYZ_999"),
            "secret leaked to model: {:?}",
            r2b.output
        );

        // 3. Nested structured output (nested struct + Vec<struct> + enum + Option)...
        let r3 = ai::agent("Produce an incident report as structured JSON.")
            .output::<LiveNestedReport>()
            .prompt("Redis went down in us-east. Alice should restart it and Bob should check disk usage. High severity, score 9.")
            .await
            .expect("nested structured");
        println!("[3-nested-structured] out={:?}", r3.output);
        assert!(r3.output.meta.score >= 1 && r3.output.meta.score <= 10);
        assert!(!r3.output.items.is_empty());

        // 4. prepare_step (prune_messages + replace_history + disable tools on step 1) + Middleware on_complete...
        let step_complete_hits = Arc::new(AtomicUsize::new(0));
        struct CountMiddleware(Arc<AtomicUsize>);
        impl Middleware for CountMiddleware {
            async fn handle(&self, step: PendingStep, next: Next) -> Result<StepResult> {
                let res = next.run(step).await?;
                let counter = Arc::clone(&self.0);
                Ok(res.on_complete(move |_| {
                    counter.fetch_add(1, Ordering::SeqCst);
                }))
            }
        }
        let r4 = LiveGauntletAgent::default()
            .prompt("Look up ACME headquarters using get_hq, then summarize.")
            .middleware(ai::middleware![CountMiddleware(Arc::clone(&step_complete_hits))])
            .prepare_step(|step| async move {
                if step.number >= 1 {
                    let pruned = ai::prune_messages(&step.messages, &Prune::default().reasoning(Keep::None));
                    return Ok(step.replace_history(pruned).with_tools(Vec::new()));
                }
                Ok(step)
            })
            .await
            .expect("prepare_step + middleware");
        println!(
            "[4-prepare-middleware] steps={} mw_hits={} out={:?}",
            r4.steps.len(),
            step_complete_hits.load(Ordering::SeqCst),
            r4.output
        );
        assert!(r4.steps.len() >= 2);
        assert_eq!(step_complete_hits.load(Ordering::SeqCst), r4.steps.len());
        assert!(r4.output.contains("Denver"), "expected Denver in {:?}", r4.output);

        // 5. ToolChoice::Required auto-release after step 0 + Tool::client pause...
        let r5 = LiveGauntletAgent::default()
            .prompt("What is ACME's headquarters?")
            .tool_choice(ToolChoice::tool("get_hq"))
            .await
            .expect("forced tool choice");
        println!("[5a-tool-choice] steps={} out={:?}", r5.steps.len(), r5.output);
        assert!(r5.steps.len() >= 2);
        assert!(r5.output.contains("Denver"));

        let client_tool = Tool::client(
            "show_toast",
            "Show a toast notification in the browser UI.",
            json!({ "type": "object", "properties": { "message": { "type": "string" } }, "required": ["message"], "additionalProperties": false }),
        );
        let r5b = ai::agent("Call show_toast immediately.")
            .tools(Tools::new().with(client_tool))
            .tool_choice(ToolChoice::Required)
            .prompt("Show a toast saying Hello.")
            .await
            .expect("client tool");
        println!("[5b-client-tool] stopped_by={:?}", r5b.stopped_by);
        assert_eq!(r5b.stopped_by, StoppedBy::ToolWithoutExecute);

        // 6. Approval pause -> edit args -> reject with reason...
        let trade_calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let paused = LiveGauntletAgent {
            calls: Arc::clone(&trade_calls),
        }
        .prompt("Buy 50 shares of ACME using place_trade.")
        .await
        .expect("approval pause");
        println!("[6a-approval-pause] pending={:?}", paused.pending_approvals);
        assert!(paused.is_awaiting_approval());
        let call_id = paused.pending_approvals[0].id.clone();

        // Reject with a reason -> model adapts and explains instead of trading...
        let rejected = LiveGauntletAgent {
            calls: Arc::clone(&trade_calls),
        }
        .resume_approvals(
            paused.messages.clone(),
            Decisions::reject(&call_id, Some("Market is closed right now.".into())),
        )
        .await
        .expect("approval reject with reason");
        println!("[6b-approval-reject-reason] out={:?}", rejected.output);
        assert!(trade_calls.lock().unwrap().is_empty());
        assert!(!rejected.output.is_empty());

        // Edit to 5 shares and approve -> tool executes with edited arguments!
        let edited = LiveGauntletAgent {
            calls: Arc::clone(&trade_calls),
        }
        .resume_approvals(
            paused.messages,
            Decisions::edit(&call_id, json!({ "symbol": "ACME", "shares": 5 })),
        )
        .await
        .expect("approval edit");
        println!(
            "[6c-approval-edit] calls={:?} out={:?}",
            trade_calls.lock().unwrap(),
            edited.output
        );
        assert_eq!(*trade_calls.lock().unwrap(), vec!["trade:ACME:5"]);
        assert!(edited.output.contains('5'));

        // 7. Image attachment (tiny valid 1x1 red PNG)...
        let tiny_png: Vec<u8> = vec![
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
            0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00,
            0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E,
            0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let r7 = ai::prompt("Reply 'seen' if you received an image attachment.")
            .attach(ai::Attachment::from_bytes(tiny_png, "image/png"))
            .await
            .expect("image attachment");
        println!("[7-image-attachment] out={:?}", r7.output);
        assert!(r7.output.to_ascii_lowercase().contains("seen"));

        // 8. Real streamed HTTP SSE via Vercel AI SDK v1 and AG-UI with real tool calls...
        let vercel_res = app.get("/live-vercel").await;
        vercel_res.assert_ok();
        vercel_res.assert_header("x-vercel-ai-ui-message-stream", "v1");
        let vercel_body = vercel_res.text();
        println!("[8a-live-vercel] len={}", vercel_body.len());
        assert!(vercel_body.contains("tool-input-available"), "body: {vercel_body}");
        assert!(vercel_body.contains("tool-output-available"), "body: {vercel_body}");
        assert!(vercel_body.contains("125"), "body: {vercel_body}");
        assert!(vercel_body.contains("data: [DONE]"), "body: {vercel_body}");

        let agui_res = app.get("/live-agui").await;
        agui_res.assert_ok();
        let agui_body = agui_res.text();
        println!("[8b-live-agui] len={}", agui_body.len());
        assert!(agui_body.contains("TOOL_CALL_START"), "body: {agui_body}");
        assert!(agui_body.contains("TOOL_CALL_RESULT"), "body: {agui_body}");
        assert!(agui_body.contains("125"), "body: {agui_body}");
        assert!(agui_body.contains("RUN_FINISHED"), "body: {agui_body}");

        // 9. OpenAI-Compatible Chat Completions adapter against real https://api.openai.com/v1...
        let c1 = ai::prompt("Reply with the word: compat")
            .provider("compat")
            .await
            .expect("compat plain");
        println!("[9a-compat-plain] out={:?} usage={:?}", c1.output, c1.usage);
        assert!(c1.output.to_ascii_lowercase().contains("compat"));

        let c2 = LiveGauntletAgent::default()
            .prompt("Look up ACME price with get_price and state the dollar amount.")
            .provider("compat")
            .reasoning(ai::ReasoningEffort::None)
            .stream()
            .finish()
            .await
            .expect("compat streaming tool call");
        println!("[9b-compat-stream-tool] steps={} out={:?}", c2.steps.len(), c2.output);
        assert!(c2.steps.len() >= 2);
        assert!(c2.output.contains("125"));

        let c3 = ai::agent("Classify support tickets into JSON.")
            .output::<TicketTriage>()
            .provider("compat")
            .prompt("Login page shows 500 error for all customers.")
            .await
            .expect("compat structured");
        println!("[9c-compat-structured] out={:?}", c3.output);
        assert!(c3.output.confidence <= 100);
    })
    .await;
}

#[tokio::test]
#[ignore = "requires live ANTHROPIC_API_KEY"]
async fn anthropic_gauntlet_live() {
    let api_key = std::env::var("ANTHROPIC_API_KEY").expect("ANTHROPIC_API_KEY must be set");
    let model = std::env::var("ANTHROPIC_TEST_MODEL").unwrap_or_else(|_| "claude-haiku-5-5".into());

    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(move |config, _| {
            let mut ai_cfg = Ai {
                default: "anthropic".into(),
                ..Default::default()
            };
            let anthropic = Anthropic {
                api_key: Some(api_key),
                default_model: model.clone(),
                cheapest_model: model.clone(),
                smartest_model: model,
                ..Default::default()
            };
            ai_cfg.add_provider("anthropic", anthropic);
            config.set(ai_cfg);
        })
        .create();

    app.scope(async || {
        // 1. Plain text generation...
        let plain = ai::prompt("Reply with the single word: pong")
            .await
            .expect("anthropic plain");
        println!("[1-plain] out={:?} usage={:?}", plain.output, plain.usage);
        assert!(plain.output.to_ascii_lowercase().contains("pong"));
        assert!(plain.usage.input_tokens > 0 && plain.usage.output_tokens > 0);

        // 2. Streaming text generation...
        let mut stream = ai::prompt("Count from 1 to 5 separated by spaces.").stream();
        let mut deltas = 0usize;
        let mut streamed_text = String::new();
        let mut final_resp = None;
        while let Some(ev) = stream.next().await {
            match ev.expect("stream event") {
                Event::TextDelta { delta, .. } => {
                    deltas += 1;
                    streamed_text.push_str(&delta);
                }
                Event::Finished(r) => final_resp = Some(r),
                _ => {}
            }
        }
        let r2 = final_resp.expect("stream finished");
        println!("[2-stream] deltas={deltas} text={:?} usage={:?}", streamed_text, r2.usage);
        assert!(deltas >= 1);
        assert!(streamed_text.contains('1') && streamed_text.contains('5'));

        // 3. Streaming multi-step parallel tool calls...
        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut stream = LiveGauntletAgent {
            calls: Arc::clone(&calls),
        }
        .prompt("Look up the price of ACME and the price of GLOBEX using get_price, then report their sum.")
        .stream();
        let mut saw_tool_calls = 0usize;
        let mut saw_tool_results = 0usize;
        let mut final_r3 = None;
        while let Some(ev) = stream.next().await {
            match ev.expect("stream event") {
                Event::ToolCall(_) => saw_tool_calls += 1,
                Event::ToolResult { .. } => saw_tool_results += 1,
                Event::Finished(r) => final_r3 = Some(r),
                _ => {}
            }
        }
        let r3 = final_r3.expect("finished");
        println!(
            "[3-stream-tools] calls={:?} tool_calls={saw_tool_calls} results={saw_tool_results} out={:?}",
            calls.lock().unwrap(),
            r3.output
        );
        assert!(saw_tool_calls >= 2);
        assert!(saw_tool_results >= 2);
        assert!(r3.output.contains("400"), "out: {:?}", r3.output);

        // 4. 4xx recovery + 5xx masking...
        let r4a = LiveGauntletAgent::default()
            .prompt("Look up BADTICKER with get_price. If it suggests another ticker, look that ticker up and report its price.")
            .await
            .expect("4xx recovery");
        println!("[4a-4xx-recovery] steps={} out={:?}", r4a.steps.len(), r4a.output);
        assert!(r4a.steps.len() >= 2);
        assert!(r4a.output.contains("125"), "out: {:?}", r4a.output);

        let r4b = LiveGauntletAgent::default()
            .prompt("Call broken_backend with query 'check' and report the exact error string returned.")
            .await
            .expect("5xx masked");
        println!("[4b-5xx-masked] out={:?}", r4b.output);
        assert!(!r4b.output.contains("SECRET_DB_TOKEN_XYZ_999"));

        // 5. Nested structured output (nested struct + Vec<struct> + enum + Option)...
        let r5 = ai::agent("Produce an incident report as structured JSON.")
            .output::<LiveNestedReport>()
            .prompt("Redis went down in us-east. Alice should restart it and Bob should check disk usage. Urgent severity, score 9.")
            .await
            .expect("nested structured");
        println!("[5-nested-structured] out={:?}", r5.output);
        assert!(r5.output.meta.score >= 1 && r5.output.meta.score <= 10);
        assert!(!r5.output.items.is_empty());

        // 6. Prompt caching (`cache_instructions` + `cache_tool_definitions`)...
        let long_instructions = format!(
            "You are a terse policy assistant. Follow this handbook:\n{}",
            "Policy rule: always answer in under ten words. ".repeat(180)
        );
        let r6a = ai::agent(long_instructions.clone())
            .cache_instructions(true)
            .cache_tool_definitions(true)
            .prompt("Say ready.")
            .await
            .expect("cache write");
        let r6b = ai::agent(long_instructions)
            .cache_instructions(true)
            .cache_tool_definitions(true)
            .prompt("Say ready again.")
            .await
            .expect("cache read");
        println!(
            "[6-prompt-cache] turn1_usage={:?} turn2_usage={:?}",
            r6a.usage, r6b.usage
        );

        // 7. Extended thinking + replay blocks across a multi-step tool call...
        let r7 = LiveGauntletAgent::default()
            .prompt(
                "First think carefully, then look up both ACME and GLOBEX prices with get_price, \
                 and compute (GLOBEX * 3) - (ACME * 2).",
            )
            .reasoning(ai::ReasoningEffort::Medium)
            .max_tokens(4096)
            .await
            .expect("thinking + tool replay");
        println!(
            "[7-thinking-replay] steps={} reasoning_len={} replay_blocks={} out={:?}",
            r7.steps.len(),
            r7.reasoning.len(),
            r7.steps.iter().map(|s| s.replay_blocks.len()).sum::<usize>(),
            r7.output
        );
        assert!(r7.steps.len() >= 2);
        assert!(r7.output.contains("575"), "expected 275*3 - 125*2 = 575 in {:?}", r7.output);

        // 8. ToolChoice::tool auto-release + Tool::client pause...
        let r8a = LiveGauntletAgent::default()
            .prompt("Where is ACME headquartered?")
            .tool_choice(ToolChoice::tool("get_hq"))
            .await
            .expect("forced tool choice");
        println!("[8a-tool-choice] steps={} out={:?}", r8a.steps.len(), r8a.output);
        assert!(r8a.steps.len() >= 2);
        assert!(r8a.output.contains("Denver"));

        let client_tool = Tool::client(
            "show_toast",
            "Show a toast notification in the browser UI.",
            json!({ "type": "object", "properties": { "message": { "type": "string" } }, "required": ["message"], "additionalProperties": false }),
        );
        let r8b = ai::agent("Call show_toast immediately.")
            .tools(Tools::new().with(client_tool))
            .tool_choice(ToolChoice::Required)
            .prompt("Show a toast saying Hello.")
            .await
            .expect("client tool");
        println!("[8b-client-tool] stopped_by={:?}", r8b.stopped_by);
        assert_eq!(r8b.stopped_by, StoppedBy::ToolWithoutExecute);

        // 9. Approval pause -> reject with reason -> edit args...
        let trade_calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let paused = LiveGauntletAgent {
            calls: Arc::clone(&trade_calls),
        }
        .prompt("Buy 50 shares of ACME using place_trade.")
        .await
        .expect("approval pause");
        println!("[9a-approval-pause] pending={:?}", paused.pending_approvals);
        assert!(paused.is_awaiting_approval());
        let call_id = paused.pending_approvals[0].id.clone();

        let rejected = LiveGauntletAgent {
            calls: Arc::clone(&trade_calls),
        }
        .resume_approvals(
            paused.messages.clone(),
            Decisions::reject(&call_id, Some("Market is closed right now.".into())),
        )
        .await
        .expect("approval reject");
        println!("[9b-approval-reject] out={:?}", rejected.output);
        assert!(trade_calls.lock().unwrap().is_empty());

        let edited = LiveGauntletAgent {
            calls: Arc::clone(&trade_calls),
        }
        .resume_approvals(
            paused.messages,
            Decisions::edit(&call_id, json!({ "symbol": "ACME", "shares": 5 })),
        )
        .await
        .expect("approval edit");
        println!(
            "[9c-approval-edit] calls={:?} out={:?}",
            trade_calls.lock().unwrap(),
            edited.output
        );
        assert_eq!(*trade_calls.lock().unwrap(), vec!["trade:ACME:5"]);
        assert!(edited.output.contains('5'));

        // 10. Image attachment (1x1 PNG)...
        let tiny_png: Vec<u8> = vec![
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
            0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00,
            0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E,
            0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let r10 = ai::prompt("Reply 'seen' if you received an image attachment.")
            .attach(ai::Attachment::from_bytes(tiny_png, "image/png"))
            .await
            .expect("image attachment");
        println!("[10-image-attachment] out={:?}", r10.output);
        assert!(r10.output.to_ascii_lowercase().contains("seen"));
    })
    .await;
}

#[tokio::test]
#[ignore = "requires live GEMINI_API_KEY"]
async fn gemini_gauntlet_live() {
    let api_key = std::env::var("GEMINI_API_KEY").expect("GEMINI_API_KEY must be set");
    let byok_key = api_key.clone();

    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(move |config, _| {
            let mut ai_cfg = Ai {
                default: "gemini".into(),
                ..Default::default()
            };
            ai_cfg.add_provider("gemini", Gemini::with_api_key(api_key));
            config.set(ai_cfg);
        })
        .create();

    app.scope(async || {
        // 1. Plain text generation on default `Model::Cheapest` (`gemini-3.5-flash-lite`) and `Model::Balanced` (`gemini-4-hydrogen`)...
        let cheap = ai::prompt("Reply with the single word: pong")
            .model(Model::Cheapest)
            .await
            .expect("gemini cheapest plain");
        println!(
            "[1a-cheapest] model={} out={:?} usage={:?}",
            cheap.model, cheap.output, cheap.usage
        );
        assert!(cheap.output.to_ascii_lowercase().contains("pong"));
        assert!(cheap.usage.input_tokens > 0 && cheap.usage.output_tokens > 0);

        let balanced = ai::prompt("Reply with the single word: balanced")
            .model(Model::Balanced)
            .await
            .expect("gemini balanced plain");
        println!(
            "[1b-balanced] model={} out={:?} usage={:?}",
            balanced.model, balanced.output, balanced.usage
        );
        assert!(balanced.output.to_ascii_lowercase().contains("balanced"));

        // 2. Streaming SSE (`?alt=sse`)...
        let mut stream = ai::prompt("Count from 1 to 5 separated by spaces.")
            .model(Model::Cheapest)
            .stream();
        let mut deltas = 0usize;
        let mut streamed_text = String::new();
        let mut final_resp = None;
        while let Some(ev) = stream.next().await {
            match ev.expect("gemini stream event") {
                Event::TextDelta { delta, .. } => {
                    deltas += 1;
                    streamed_text.push_str(&delta);
                }
                Event::Finished(r) => final_resp = Some(r),
                _ => {}
            }
        }
        let r2 = final_resp.expect("gemini stream finished");
        println!(
            "[2-stream] deltas={deltas} text={:?} usage={:?}",
            streamed_text, r2.usage
        );
        assert!(deltas >= 1);
        assert!(streamed_text.contains('1') && streamed_text.contains('5'));

        // 3. Streaming multi-step parallel tool calls...
        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut stream = LiveGauntletAgent {
            calls: Arc::clone(&calls),
        }
        .prompt("Look up the price of ACME and the price of GLOBEX using get_price, then report their sum.")
        .model(Model::Cheapest)
        .stream();
        let mut saw_tool_calls = 0usize;
        let mut saw_tool_results = 0usize;
        let mut final_r3 = None;
        while let Some(ev) = stream.next().await {
            match ev.expect("gemini tool stream event") {
                Event::ToolCall(_) => saw_tool_calls += 1,
                Event::ToolResult { .. } => saw_tool_results += 1,
                Event::Finished(r) => final_r3 = Some(r),
                _ => {}
            }
        }
        let r3 = final_r3.expect("gemini tools finished");
        println!(
            "[3-stream-tools] calls={:?} tool_calls={saw_tool_calls} results={saw_tool_results} out={:?}",
            calls.lock().unwrap(),
            r3.output
        );
        assert!(r3.steps.len() >= 2);
        assert!(saw_tool_calls >= 2 && saw_tool_results >= 2);
        assert!(r3.output.contains("400"), "expected 125+275=400 in {:?}", r3.output);

        // 4. Thinking + verbatim `thought` signature replay across a multi-step tool loop...
        let r4 = LiveGauntletAgent::default()
            .prompt(
                "First think carefully, then look up both ACME and GLOBEX prices with get_price, \
                 and compute (GLOBEX * 3) - (ACME * 2).",
            )
            .model(Model::Balanced)
            .reasoning(ReasoningEffort::Low)
            .await
            .expect("gemini thinking + tool replay");
        println!(
            "[4-thinking-replay] steps={} reasoning_len={} replay_blocks={} out={:?}",
            r4.steps.len(),
            r4.reasoning.len(),
            r4.steps.iter().map(|s| s.replay_blocks.len()).sum::<usize>(),
            r4.output
        );
        assert!(r4.steps.len() >= 2);
        assert!(
            r4.output.contains("575"),
            "expected 275*3 - 125*2 = 575 in {:?}",
            r4.output
        );

        // 5. Structured output (`response_format`)...
        let r5 = ai::agent("Classify support tickets into structured JSON.")
            .output::<TicketTriage>()
            .model(Model::Cheapest)
            .prompt("Checkout crashes with 500 Internal Server Error for all users since the deploy.")
            .await
            .expect("gemini structured output");
        println!("[5-structured] out={:?}", r5.output);
        assert!(r5.output.confidence <= 100);
        assert!(!r5.output.summary.is_empty());

        // 6. `ToolChoice::tool` auto-release + client tool pause...
        let r6a = LiveGauntletAgent::default()
            .prompt("Where is ACME headquartered?")
            .model(Model::Cheapest)
            .tool_choice(ToolChoice::tool("get_hq"))
            .await
            .expect("gemini forced tool choice");
        println!("[6a-tool-choice] steps={} out={:?}", r6a.steps.len(), r6a.output);
        assert!(r6a.steps.len() >= 2);
        assert!(r6a.output.contains("Denver"));

        let client_tool = Tool::client(
            "show_toast",
            "Show a toast notification in the browser UI.",
            json!({ "type": "object", "properties": { "message": { "type": "string" } }, "required": ["message"] }),
        );
        let r6b = ai::agent("Call show_toast immediately.")
            .model(Model::Cheapest)
            .tools(Tools::new().with(client_tool))
            .tool_choice(ToolChoice::Required)
            .prompt("Show a toast saying Hello.")
            .await
            .expect("gemini client tool");
        println!("[6b-client-tool] stopped_by={:?}", r6b.stopped_by);
        assert_eq!(r6b.stopped_by, StoppedBy::ToolWithoutExecute);

        // 7. Tool approval pause -> reject -> edit & resume...
        let trade_calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let paused = LiveGauntletAgent {
            calls: Arc::clone(&trade_calls),
        }
        .prompt("Buy 50 shares of ACME using place_trade.")
        .model(Model::Cheapest)
        .await
        .expect("gemini approval pause");
        println!("[7a-approval-pause] pending={:?}", paused.pending_approvals);
        assert!(paused.is_awaiting_approval());
        let call_id = paused.pending_approvals[0].id.clone();

        let rejected = LiveGauntletAgent {
            calls: Arc::clone(&trade_calls),
        }
        .resume_approvals(
            paused.messages.clone(),
            Decisions::reject(&call_id, Some("Market is closed right now.".into())),
        )
        .model(Model::Cheapest)
        .await
        .expect("gemini approval reject");
        println!("[7b-approval-reject] out={:?}", rejected.output);
        assert!(trade_calls.lock().unwrap().is_empty());

        let edited = LiveGauntletAgent {
            calls: Arc::clone(&trade_calls),
        }
        .resume_approvals(
            paused.messages,
            Decisions::edit(&call_id, json!({ "symbol": "ACME", "shares": 5 })),
        )
        .model(Model::Cheapest)
        .await
        .expect("gemini approval edit");
        println!(
            "[7c-approval-edit] calls={:?} out={:?}",
            trade_calls.lock().unwrap(),
            edited.output
        );
        assert_eq!(*trade_calls.lock().unwrap(), vec!["trade:ACME:5"]);
        assert!(edited.output.contains('5'));

        // 8. Provider-native `google_search` tool + citations...
        let r8 = ai::agent("Answer concisely using Google Search.")
            .model(Model::Cheapest)
            .tools(ai::tools![ai::tools::web_search()])
            .prompt("What is the official website URL for the Laravel PHP framework?")
            .await
            .expect("gemini web search");
        println!("[8-web-search] out={:?} citations={:?}", r8.output, r8.citations);
        assert!(r8.output.to_ascii_lowercase().contains("laravel"));

        // 9. Image attachment (1x1 PNG) + runtime BYOK `Gemini::with_api_key(...)`...
        let tiny_png: Vec<u8> = vec![
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00,
            0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53, 0xDE, 0x00, 0x00, 0x00,
            0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18,
            0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let r9 = ai::prompt("Reply 'seen' if you received an image attachment.")
            .provider(Gemini::with_api_key(byok_key))
            .model(Model::Cheapest)
            .attach(ai::Attachment::from_bytes(tiny_png, "image/png"))
            .await
            .expect("gemini image attachment + BYOK");
        println!("[9-image-byok] out={:?}", r9.output);
        assert!(r9.output.to_ascii_lowercase().contains("seen"));
    })
    .await;
}

#[tokio::test]
#[ignore = "requires live LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY"]
async fn laravel_cloud_gauntlet_live() {
    let api_key =
        std::env::var("LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY").expect("LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY must be set");
    let byok_key = api_key.clone();

    let app = Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_config(move |config, _| {
            let mut ai_cfg = Ai {
                default: "laravel-cloud".into(),
                ..Default::default()
            };
            ai_cfg.add_provider("laravel-cloud", LaravelCloud::with_api_key(api_key));
            config.set(ai_cfg);
        })
        .create();

    app.scope(async || {
        // 1. Anthropic Messages path via Laravel Cloud (`Model::Cheapest` -> `anthropic/claude-haiku-5-5`,
        //    `Model::Balanced` -> `anthropic/claude-sonnet-5-5`)...
        let claude_plain = ai::prompt("Reply with the single word: cloud-claude")
            .model(Model::Cheapest)
            .await
            .expect("laravel-cloud claude plain");
        println!(
            "[1a-cloud-claude-cheapest] model={} out={:?} usage={:?}",
            claude_plain.model, claude_plain.output, claude_plain.usage
        );
        assert!(claude_plain.output.to_ascii_lowercase().contains("cloud-claude"));

        let claude_balanced = ai::prompt("Reply with the single word: cloud-sonnet")
            .model(Model::Balanced)
            .await
            .expect("laravel-cloud claude balanced");
        println!(
            "[1a2-cloud-claude-balanced] model={} out={:?} usage={:?}",
            claude_balanced.model, claude_balanced.output, claude_balanced.usage
        );
        assert!(claude_balanced.output.to_ascii_lowercase().contains("cloud-sonnet"));

        let claude_stream = LiveGauntletAgent::default()
            .prompt("Look up ACME and GLOBEX prices with get_price and report their sum.")
            .model(Model::Cheapest)
            .stream()
            .finish()
            .await
            .expect("laravel-cloud claude stream + tools");
        println!(
            "[1b-cloud-claude-tools] steps={} out={:?}",
            claude_stream.steps.len(),
            claude_stream.output
        );
        assert!(claude_stream.steps.len() >= 2);
        assert!(claude_stream.output.contains("400"));

        let claude_struct = ai::agent("Classify support tickets into JSON.")
            .output::<TicketTriage>()
            .model(Model::Cheapest)
            .prompt("Billing page returns 500 error for all Pro customers.")
            .await
            .expect("laravel-cloud claude structured");
        println!("[1c-cloud-claude-structured] out={:?}", claude_struct.output);
        assert!(claude_struct.output.confidence <= 100);

        // 2. Open Responses path via Laravel Cloud (`openai/gpt-6-luna`, stateless)...
        let oai_plain = ai::prompt("Reply with the single word: cloud-openai")
            .model("openai/gpt-6-luna")
            .await
            .expect("laravel-cloud openai plain");
        println!(
            "[2a-cloud-openai] model={} out={:?} usage={:?}",
            oai_plain.model, oai_plain.output, oai_plain.usage
        );
        assert!(oai_plain.output.to_ascii_lowercase().contains("cloud-openai"));

        let oai_stream = LiveGauntletAgent::default()
            .prompt("Look up ACME and GLOBEX prices with get_price and report their sum.")
            .model("openai/gpt-6-luna")
            .stream()
            .finish()
            .await
            .expect("laravel-cloud openai stream + tools");
        println!(
            "[2b-cloud-openai-tools] steps={} out={:?}",
            oai_stream.steps.len(),
            oai_stream.output
        );
        assert!(oai_stream.steps.len() >= 2);
        assert!(oai_stream.output.contains("400"));

        let oai_struct = ai::agent("Classify support tickets into JSON.")
            .output::<TicketTriage>()
            .model("openai/gpt-6-luna")
            .prompt("Login form is broken on mobile Safari.")
            .await
            .expect("laravel-cloud openai structured");
        println!("[2c-cloud-openai-structured] out={:?}", oai_struct.output);
        assert!(oai_struct.output.confidence <= 100);

        // 3. Cross-provider handoff: Claude turn (with thinking) -> OpenAI turn in the same conversation...
        let turn1 = ai::prompt("Think briefly, then say 'remember token 7319'.")
            .model(Model::Cheapest)
            .reasoning(ReasoningEffort::Low)
            .await
            .expect("cloud handoff turn 1");
        let turn2 = ai::agent("Answer using the conversation history.")
            .model("openai/gpt-6-luna")
            .messages(turn1.messages)
            .prompt("What 4-digit token did you just mention?")
            .await
            .expect("cloud handoff turn 2");
        println!("[3-cross-provider-handoff] out={:?}", turn2.output);
        assert!(turn2.output.contains("7319"), "expected 7319 in {:?}", turn2.output);

        // 4. Runtime BYOK `LaravelCloud::with_api_key(...)`...
        let byok = ai::prompt("Reply with the word: gateway-byok")
            .provider(LaravelCloud::with_api_key(byok_key))
            .model("openai/gpt-6-luna")
            .await
            .expect("laravel-cloud BYOK");
        println!("[4-cloud-byok] out={:?}", byok.output);
        assert!(byok.output.to_ascii_lowercase().contains("gateway-byok"));
    })
    .await;
}

#[tokio::test]
async fn attachment_helpers_resolve_base_path_storage_disk_and_overrides() {
    struct CaptureAttachments(Arc<std::sync::Mutex<Vec<ai::Attachment>>>);

    impl TextProvider for CaptureAttachments {
        async fn stream_step(&self, request: &StepRequest) -> Result<StepStream> {
            let captured: Vec<ai::Attachment> = request
                .messages
                .iter()
                .flat_map(|message| message.attachments().cloned())
                .collect();
            *self.0.lock().unwrap() = captured;

            let response = StepResponse::text("ok", &request.provider, &request.model);
            Ok(Box::pin(futures_util::stream::iter([Ok(StepEvent::Finish(response))])))
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let resources = dir.path().join("resources");
    std::fs::create_dir_all(&resources).expect("create resources");
    std::fs::write(resources.join("terms.txt"), b"hello terms").expect("write terms");

    let captured = Arc::new(std::sync::Mutex::new(Vec::new()));
    let provider = CaptureAttachments(Arc::clone(&captured));

    let app = Application::configure()
        .for_testing(dir.path())
        .with_config(|config, _| {
            config.set(Ai::default());
        })
        .create();

    app.scope(async || {
        laravel::storage::disk("local")
            .expect("local disk")
            .put("invoices/42.pdf", b"%PDF-1.4")
            .await
            .expect("put invoice");

        let from_path = ai::Attachment::from_path("resources/terms.txt");
        let from_disk = ai::Attachment::from_storage_disk("local", "invoices/42.pdf")
            .name("Invoice-42.pdf")
            .content_type("application/octet-stream");

        ai::prompt("Inspect these files.")
            .provider(ai::custom_provider(provider))
            .attach(from_path)
            .attach(from_disk)
            .await
            .expect("prompt with attachments");

        let seen = captured.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].filename.as_deref(), Some("terms.txt"));
        assert_eq!(seen[0].media_type, "text/plain");
        assert!(matches!(seen[0].source, ai::AttachmentSource::Base64 { .. }));

        assert_eq!(seen[1].filename.as_deref(), Some("Invoice-42.pdf"));
        assert_eq!(seen[1].media_type, "application/octet-stream");
        assert!(matches!(seen[1].source, ai::AttachmentSource::Base64 { .. }));
    })
    .await;
}
