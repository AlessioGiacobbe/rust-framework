//! OpenAI Responses API text provider (`/v1/responses`).

use std::collections::BTreeMap;

use futures_util::StreamExt;
use serde_json::{Map, Value, json};

use super::{map_http_error, map_laravel_cloud_http_error};
use crate::ai::config::OpenAi;
use crate::ai::error::ProviderError;
use crate::ai::message::{
    AttachmentSource, Citation, ContentPart, FinishReason, Message, ReasoningEffort, ReplayBlock, Role, Usage,
};
use crate::ai::provider::TextProvider;
use crate::ai::step::{ResponseFormat, StepEvent, StepRequest, StepResponse, StepStream};
use crate::ai::tool::{ProviderTool, ToolCall, ToolChoice, ToolDefinition};
use crate::http::client;
use crate::{Error, Result};

pub(crate) struct OpenAiProvider {
    name: String,
    config: OpenAi,
    stateless: bool,
    extra_headers: BTreeMap<String, String>,
    laravel_cloud_errors: bool,
}

impl OpenAiProvider {
    pub(crate) fn new(name: &str, config: OpenAi) -> Self {
        Self {
            name: name.to_owned(),
            config,
            stateless: false,
            extra_headers: BTreeMap::new(),
            laravel_cloud_errors: false,
        }
    }

    pub(crate) fn for_laravel_cloud(name: &str, config: OpenAi, extra_headers: BTreeMap<String, String>) -> Self {
        Self {
            name: name.to_owned(),
            config,
            stateless: true,
            extra_headers,
            laravel_cloud_errors: true,
        }
    }

    fn api_key(&self) -> Result<&str> {
        let env_name = if self.laravel_cloud_errors {
            "LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY"
        } else {
            "OPENAI_API_KEY"
        };
        self.config
            .api_key
            .as_deref()
            .filter(|k| !k.is_empty())
            .ok_or_else(|| Error::msg(format!("AI provider `{}` has no `{env_name}` configured", self.name)))
    }

    fn map_error(&self, response: &client::Response) -> Error {
        if self.laravel_cloud_errors {
            map_laravel_cloud_http_error(&self.name, response)
        } else {
            map_http_error(&self.name, response)
        }
    }

    fn endpoint(&self) -> String {
        format!("{}/responses", self.config.base_url.trim_end_matches('/'))
    }

    fn build_body(&self, request: &StepRequest, stream: bool) -> Value {
        let mut body = Map::new();
        body.insert("model".into(), json!(request.model));
        body.insert("stream".into(), json!(stream));

        if let Some(instructions) = &request.instructions
            && !instructions.is_empty()
        {
            body.insert("instructions".into(), json!(instructions));
        }

        if !self.stateless
            && let Some(prev) = &request.continuation_token
        {
            body.insert("previous_response_id".into(), json!(prev));
            // Only send the newest trailing tool-result / user messages when continuing via response ID...
            let delta_messages = trailing_continuation_messages(&request.messages);
            body.insert("input".into(), Value::Array(encode_input(&self.name, delta_messages)));
        } else {
            body.insert(
                "input".into(),
                Value::Array(encode_input(&self.name, &request.messages)),
            );
        }

        if let Some(max_tokens) = request.max_tokens {
            body.insert("max_output_tokens".into(), json!(max_tokens));
        }
        if let Some(temp) = request.temperature {
            body.insert("temperature".into(), json!(temp));
        }
        if let Some(top_p) = request.top_p {
            body.insert("top_p".into(), json!(top_p));
        }

        if let Some(effort) = encode_reasoning(request.reasoning) {
            body.insert("reasoning".into(), json!({ "effort": effort }));
        }

        if !request.tools.is_empty() {
            let tools = encode_tools(&request.tools);
            if !tools.is_empty() {
                body.insert("tools".into(), Value::Array(tools));
            }
        }

        if let Some(choice) = &request.tool_choice {
            body.insert("tool_choice".into(), encode_tool_choice(choice));
        }

        if let ResponseFormat::JsonSchema {
            name,
            description,
            schema,
            strict,
        } = &request.response_format
        {
            let mut format = Map::new();
            format.insert("type".into(), json!("json_schema"));
            format.insert("name".into(), json!(name));
            let wire_schema = if *strict {
                super::normalize_openai_strict_schema(schema)
            } else {
                schema.clone()
            };
            format.insert("schema".into(), wire_schema);
            format.insert("strict".into(), json!(strict));
            if let Some(desc) = description {
                format.insert("description".into(), json!(desc));
            }
            body.insert("text".into(), json!({ "format": Value::Object(format) }));
        }

        if let Some(extra) = request.provider_options.for_provider("openai") {
            for (key, value) in extra {
                body.insert(key.clone(), value.clone());
            }
        }

        Value::Object(body)
    }

    fn prepare_http(&self, request: &StepRequest, body: Value) -> Result<client::PendingRequest> {
        let key = self.api_key()?;
        let mut req = client::post(self.endpoint()).token(key);
        if let Some(org) = &self.config.organization {
            req = req.header("OpenAI-Organization", org);
        }
        if let Some(project) = &self.config.project {
            req = req.header("OpenAI-Project", project);
        }
        for (name, value) in &self.extra_headers {
            req = req.header(name, value);
        }
        req = req.json(body);
        if let Some(timeout) = request.timeout {
            req = req.total_timeout(timeout);
        }
        Ok(req)
    }
}

impl TextProvider for OpenAiProvider {
    async fn stream_step(&self, request: &StepRequest) -> Result<StepStream> {
        let body = self.build_body(request, true);
        let streamed = self.prepare_http(request, body)?.stream().await?;

        if !streamed.successful() {
            let full = streamed.into_response().await?;
            return Err(self.map_error(&full));
        }

        let sse = streamed.events();
        let state = OpenAiStreamState::new(self.name.clone(), request.model.clone());

        let out = futures_util::stream::unfold(
            (sse, state, Vec::<Result<StepEvent>>::new(), false),
            |(mut sse, mut state, mut pending_events, done)| async move {
                loop {
                    if !pending_events.is_empty() {
                        let next = pending_events.remove(0);
                        return Some((next, (sse, state, pending_events, done)));
                    }
                    if done {
                        return None;
                    }
                    match sse.next().await {
                        Some(Ok(event)) => {
                            let data = event.data().trim();
                            if data.is_empty() || data == "[DONE]" {
                                continue;
                            }
                            match serde_json::from_str::<Value>(data) {
                                Ok(payload) => {
                                    if let Err(err) = state.handle_event(&payload, &mut pending_events) {
                                        pending_events.push(Err(err));
                                        return Some((pending_events.remove(0), (sse, state, pending_events, true)));
                                    }
                                }
                                Err(error) => {
                                    return Some((
                                        Err(Error::from(ProviderError::new(
                                            &state.provider,
                                            None,
                                            format!("invalid OpenAI Responses SSE JSON: {error}"),
                                            false,
                                        ))),
                                        (sse, state, pending_events, true),
                                    ));
                                }
                            }
                        }
                        Some(Err(error)) => {
                            return Some((Err(error.into()), (sse, state, pending_events, true)));
                        }
                        None => {
                            if !state.finished {
                                state.emit_finish(&mut pending_events);
                                if !pending_events.is_empty() {
                                    let next = pending_events.remove(0);
                                    return Some((next, (sse, state, pending_events, true)));
                                }
                            }
                            return None;
                        }
                    }
                }
            },
        );

        Ok(Box::pin(out))
    }

    async fn generate_step(&self, request: &StepRequest) -> Result<StepResponse> {
        let body = self.build_body(request, false);
        let response = self.prepare_http(request, body)?.await?;
        if !response.successful() {
            return Err(self.map_error(&response));
        }

        let payload: Value = response.json()?;
        let mut step = parse_response(&self.name, &request.model, &payload);
        if self.stateless {
            step.continuation_token = None;
        }
        Ok(step)
    }
}

struct OpenAiStreamState {
    provider: String,
    model: String,
    response_id: Option<String>,
    text: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    citations: Vec<Citation>,
    replay_blocks: Vec<ReplayBlock>,
    usage: Usage,
    finish_reason: FinishReason,
    raw_finish_reason: Option<String>,
    text_started: bool,
    reasoning_started: bool,
    pending_calls: BTreeMap<String, (String, String, String)>,
    finished: bool,
}

impl OpenAiStreamState {
    fn new(provider: String, model: String) -> Self {
        Self {
            provider,
            model,
            response_id: None,
            text: String::new(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            citations: Vec::new(),
            replay_blocks: Vec::new(),
            usage: Usage::default(),
            finish_reason: FinishReason::Stop,
            raw_finish_reason: None,
            text_started: false,
            reasoning_started: false,
            pending_calls: BTreeMap::new(),
            finished: false,
        }
    }

    fn handle_event(&mut self, payload: &Value, out: &mut Vec<Result<StepEvent>>) -> Result<()> {
        let kind = payload.get("type").and_then(Value::as_str).unwrap_or_default();
        match kind {
            "response.created" => {
                if let Some(resp) = payload.get("response") {
                    if let Some(id) = resp.get("id").and_then(Value::as_str) {
                        self.response_id = Some(id.to_owned());
                    }
                    if let Some(model) = resp.get("model").and_then(Value::as_str) {
                        self.model = model.to_owned();
                    }
                }
            }
            "response.output_text.delta" => {
                let id = payload
                    .get("item_id")
                    .and_then(Value::as_str)
                    .unwrap_or("text_0")
                    .to_owned();
                if !self.text_started {
                    self.text_started = true;
                    out.push(Ok(StepEvent::TextStart { id: id.clone() }));
                }
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or_default();
                self.text.push_str(delta);
                out.push(Ok(StepEvent::TextDelta {
                    id,
                    delta: delta.to_owned(),
                }));
            }
            "response.output_text.done" => {
                if self.text_started {
                    let id = payload
                        .get("item_id")
                        .and_then(Value::as_str)
                        .unwrap_or("text_0")
                        .to_owned();
                    out.push(Ok(StepEvent::TextEnd { id }));
                    self.text_started = false;
                }
            }
            "response.reasoning_summary_text.delta" => {
                let id = payload
                    .get("item_id")
                    .and_then(Value::as_str)
                    .unwrap_or("reasoning_0")
                    .to_owned();
                if !self.reasoning_started {
                    self.reasoning_started = true;
                    out.push(Ok(StepEvent::ReasoningStart { id: id.clone() }));
                }
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or_default();
                self.reasoning.push_str(delta);
                out.push(Ok(StepEvent::ReasoningDelta {
                    id,
                    delta: delta.to_owned(),
                }));
            }
            "response.reasoning_summary_text.done" => {
                if self.reasoning_started {
                    let id = payload
                        .get("item_id")
                        .and_then(Value::as_str)
                        .unwrap_or("reasoning_0")
                        .to_owned();
                    out.push(Ok(StepEvent::ReasoningEnd { id }));
                    self.reasoning_started = false;
                }
            }
            "response.output_item.added" => {
                let item = payload.get("item").unwrap_or(&Value::Null);
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    let item_id = item.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
                    let call_id = item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .unwrap_or(&item_id)
                        .to_owned();
                    let name = item.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
                    out.push(Ok(StepEvent::ToolInputStart {
                        id: call_id.clone(),
                        tool_name: name.clone(),
                    }));
                    self.pending_calls.insert(item_id, (call_id, name, String::new()));
                }
            }
            "response.function_call_arguments.delta" => {
                let item_id = payload.get("item_id").and_then(Value::as_str).unwrap_or_default();
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or_default();
                if let Some((call_id, _, buf)) = self.pending_calls.get_mut(item_id) {
                    buf.push_str(delta);
                    out.push(Ok(StepEvent::ToolInputDelta {
                        id: call_id.clone(),
                        delta: delta.to_owned(),
                    }));
                }
            }
            "response.output_item.done" => {
                let item = payload.get("item").unwrap_or(&Value::Null);
                match item.get("type").and_then(Value::as_str).unwrap_or_default() {
                    "function_call" => {
                        let item_id = item.get("id").and_then(Value::as_str).unwrap_or_default();
                        let tracked = self.pending_calls.remove(item_id);
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                            .or_else(|| tracked.as_ref().map(|(c, _, _)| c.clone()))
                            .unwrap_or_else(|| item_id.to_owned());
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                            .or_else(|| tracked.as_ref().map(|(_, n, _)| n.clone()))
                            .unwrap_or_default();
                        let raw_args = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                            .or_else(|| tracked.map(|(_, _, b)| b))
                            .unwrap_or_default();
                        let arguments: Value = if raw_args.trim().is_empty() {
                            json!({})
                        } else {
                            serde_json::from_str(&raw_args).unwrap_or_else(|_| Value::String(raw_args))
                        };
                        let call = ToolCall {
                            id: call_id.clone(),
                            name,
                            arguments,
                            result_id: Some(call_id),
                        };
                        self.tool_calls.push(call.clone());
                        out.push(Ok(StepEvent::ToolCall(call)));
                    }
                    "reasoning" => {
                        self.replay_blocks.push(ReplayBlock::new(item.clone()));
                    }
                    _ => {}
                }
            }
            "response.output_text.annotation.added" => {
                if let Some(citation) = parse_annotation(payload.get("annotation")) {
                    self.citations.push(citation.clone());
                    out.push(Ok(StepEvent::Citation(citation)));
                }
            }
            "response.completed" | "response.incomplete" => {
                if let Some(resp) = payload.get("response") {
                    if let Some(id) = resp.get("id").and_then(Value::as_str) {
                        self.response_id = Some(id.to_owned());
                    }
                    if let Some(usage) = resp.get("usage") {
                        self.usage = parse_openai_usage(usage);
                    }
                    let status = resp.get("status").and_then(Value::as_str).unwrap_or("completed");
                    let incomplete_reason = resp.pointer("/incomplete_details/reason").and_then(Value::as_str);
                    self.raw_finish_reason = incomplete_reason.or(Some(status)).map(str::to_owned);
                    self.finish_reason = map_openai_finish(status, incomplete_reason, !self.tool_calls.is_empty());
                }
                self.emit_finish(out);
            }
            "response.failed" | "error" => {
                if let Some(usage) = payload
                    .pointer("/response/usage")
                    .filter(|v| v.is_object())
                    .map(parse_openai_usage)
                {
                    out.push(Ok(StepEvent::Usage(usage)));
                }
                let message = payload
                    .pointer("/response/error/message")
                    .or_else(|| payload.pointer("/error/message"))
                    .or_else(|| payload.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("OpenAI stream error");
                return Err(Error::from(ProviderError::new(&self.provider, None, message, true)));
            }
            _ => {}
        }
        Ok(())
    }

    fn emit_finish(&mut self, out: &mut Vec<Result<StepEvent>>) {
        if self.finished {
            return;
        }
        self.finished = true;
        let continuation_token = self.response_id.clone();
        out.push(Ok(StepEvent::Finish(StepResponse {
            text: std::mem::take(&mut self.text),
            reasoning: std::mem::take(&mut self.reasoning),
            tool_calls: std::mem::take(&mut self.tool_calls),
            finish_reason: self.finish_reason,
            raw_finish_reason: self.raw_finish_reason.take(),
            usage: self.usage.clone(),
            provider: self.provider.clone(),
            model: self.model.clone(),
            response_id: self.response_id.take(),
            continuation_token,
            replay_blocks: std::mem::take(&mut self.replay_blocks),
            citations: std::mem::take(&mut self.citations),
        })));
    }
}

fn parse_response(provider: &str, fallback_model: &str, payload: &Value) -> StepResponse {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    let mut replay_blocks = Vec::new();
    let mut citations = Vec::new();

    if let Some(items) = payload.get("output").and_then(Value::as_array) {
        for item in items {
            match item.get("type").and_then(Value::as_str).unwrap_or_default() {
                "message" => {
                    if let Some(parts) = item.get("content").and_then(Value::as_array) {
                        for part in parts {
                            if matches!(part.get("type").and_then(Value::as_str), Some("output_text" | "text")) {
                                if let Some(t) = part.get("text").and_then(Value::as_str) {
                                    text.push_str(t);
                                }
                                if let Some(annotations) = part.get("annotations").and_then(Value::as_array) {
                                    for ann in annotations {
                                        if let Some(cit) = parse_annotation(Some(ann)) {
                                            citations.push(cit);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                "function_call" => {
                    let call_id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let name = item.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
                    let raw_args = item.get("arguments").and_then(Value::as_str).unwrap_or("{}");
                    let arguments: Value =
                        serde_json::from_str(raw_args).unwrap_or_else(|_| Value::String(raw_args.to_owned()));
                    tool_calls.push(ToolCall {
                        id: call_id.clone(),
                        name,
                        arguments,
                        result_id: Some(call_id),
                    });
                }
                "reasoning" => {
                    if let Some(summaries) = item.get("summary").and_then(Value::as_array) {
                        for summary in summaries {
                            if let Some(t) = summary.get("text").and_then(Value::as_str) {
                                reasoning.push_str(t);
                            }
                        }
                    }
                    replay_blocks.push(ReplayBlock::new(item.clone()));
                }
                _ => {}
            }
        }
    }

    let response_id = payload.get("id").and_then(Value::as_str).map(str::to_owned);
    let usage = payload.get("usage").map(parse_openai_usage).unwrap_or_default();
    let status = payload.get("status").and_then(Value::as_str).unwrap_or("completed");
    let incomplete_reason = payload.pointer("/incomplete_details/reason").and_then(Value::as_str);
    let finish_reason = map_openai_finish(status, incomplete_reason, !tool_calls.is_empty());

    StepResponse {
        text,
        reasoning,
        tool_calls,
        finish_reason,
        raw_finish_reason: incomplete_reason.or(Some(status)).map(str::to_owned),
        usage,
        provider: provider.to_owned(),
        model: payload
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(fallback_model)
            .to_owned(),
        continuation_token: response_id.clone(),
        response_id,
        replay_blocks,
        citations,
    }
}

fn trailing_continuation_messages(messages: &[Message]) -> &[Message] {
    if let Some(last_assistant) = messages.iter().rposition(|m| m.role == Role::Assistant) {
        &messages[last_assistant + 1..]
    } else {
        messages
    }
}

fn encode_input(provider: &str, messages: &[Message]) -> Vec<Value> {
    let mut items = Vec::new();
    for message in messages {
        match message.role {
            Role::System => {}
            Role::User => {
                let mut content = Vec::new();
                for part in &message.content {
                    match part {
                        ContentPart::Text { text } if !text.is_empty() => {
                            content.push(json!({ "type": "input_text", "text": text }));
                        }
                        ContentPart::Attachment(attachment) => {
                            if attachment.is_image() {
                                let url = match &attachment.source {
                                    AttachmentSource::Base64 { data } => {
                                        format!("data:{};base64,{data}", attachment.media_type)
                                    }
                                    AttachmentSource::Url { url } => url.clone(),
                                    AttachmentSource::Path { .. } | AttachmentSource::Storage { .. } => {
                                        unreachable!("attachments are resolved before provider dispatch")
                                    }
                                };
                                content.push(json!({ "type": "input_image", "image_url": url }));
                            } else {
                                match &attachment.source {
                                    AttachmentSource::Base64 { data } => {
                                        let mut file = Map::new();
                                        file.insert("type".into(), json!("input_file"));
                                        file.insert(
                                            "file_data".into(),
                                            json!(format!("data:{};base64,{data}", attachment.media_type)),
                                        );
                                        if let Some(name) = &attachment.filename {
                                            file.insert("filename".into(), json!(name));
                                        }
                                        content.push(Value::Object(file));
                                    }
                                    AttachmentSource::Url { url } => {
                                        content.push(json!({ "type": "input_file", "file_url": url }));
                                    }
                                    AttachmentSource::Path { .. } | AttachmentSource::Storage { .. } => {
                                        unreachable!("attachments are resolved before provider dispatch")
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !content.is_empty() {
                    items.push(json!({ "role": "user", "content": content }));
                }
            }
            Role::Assistant => {
                if message.replay_provider.as_deref().is_none_or(|p| p == provider) {
                    for replay in &message.replay_blocks {
                        items.push(replay.data.clone());
                    }
                }
                let text = message.text();
                if !text.is_empty() {
                    items.push(json!({
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": text }],
                    }));
                }
                for call in message.tool_calls() {
                    items.push(json!({
                        "type": "function_call",
                        "call_id": call.result_id.as_deref().unwrap_or(&call.id),
                        "name": call.name,
                        "arguments": serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_owned()),
                    }));
                }
            }
            Role::Tool => {
                for result in message.tool_results_iter() {
                    items.push(json!({
                        "type": "function_call_output",
                        "call_id": result.result_id.as_deref().unwrap_or(&result.id),
                        "output": result.output.as_text(),
                    }));
                }
            }
        }
    }
    items
}

fn encode_tools(tools: &[ToolDefinition]) -> Vec<Value> {
    let mut out = Vec::new();
    for tool in tools {
        match tool {
            ToolDefinition::Function {
                name,
                description,
                parameters,
                strict,
            } => {
                let wire_params = if *strict {
                    super::normalize_openai_strict_schema(parameters)
                } else {
                    parameters.clone()
                };
                out.push(json!({
                    "type": "function",
                    "name": name,
                    "description": description,
                    "parameters": wire_params,
                    "strict": strict,
                }));
            }
            ToolDefinition::Provider(ProviderTool::WebSearch { .. }) => {
                out.push(json!({ "type": "web_search_preview" }));
            }
            ToolDefinition::Provider(ProviderTool::FileSearch { store_ids }) => {
                out.push(json!({ "type": "file_search", "vector_store_ids": store_ids }));
            }
            ToolDefinition::Provider(ProviderTool::CodeExecution) => {
                out.push(json!({ "type": "code_interpreter", "container": { "type": "auto" } }));
            }
            ToolDefinition::Provider(ProviderTool::WebFetch { .. }) => {}
        }
    }
    out
}

fn encode_tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Tool(name) => json!({ "type": "function", "name": name }),
    }
}

fn encode_reasoning(effort: ReasoningEffort) -> Option<&'static str> {
    match effort {
        ReasoningEffort::ProviderDefault => None,
        ReasoningEffort::None => Some("none"),
        ReasoningEffort::Minimal => Some("minimal"),
        ReasoningEffort::Low => Some("low"),
        ReasoningEffort::Medium => Some("medium"),
        ReasoningEffort::High => Some("high"),
        ReasoningEffort::Max => Some("high"),
    }
}

fn parse_openai_usage(raw: &Value) -> Usage {
    Usage {
        input_tokens: raw.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
        output_tokens: raw.get("output_tokens").and_then(Value::as_u64).unwrap_or(0),
        cache_read_input_tokens: raw
            .pointer("/input_tokens_details/cached_tokens")
            .and_then(Value::as_u64),
        cache_write_input_tokens: raw
            .pointer("/input_tokens_details/cache_write_tokens")
            .and_then(Value::as_u64),
        reasoning_tokens: raw
            .pointer("/output_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64),
    }
}

fn map_openai_finish(status: &str, incomplete_reason: Option<&str>, has_tool_calls: bool) -> FinishReason {
    if has_tool_calls {
        return FinishReason::ToolCalls;
    }
    match (status, incomplete_reason) {
        (_, Some("max_output_tokens")) => FinishReason::Length,
        (_, Some("content_filter")) => FinishReason::ContentFilter,
        ("completed", _) => FinishReason::Stop,
        ("cancelled", _) => FinishReason::Cancelled,
        ("failed", _) => FinishReason::Error,
        _ => FinishReason::Unknown,
    }
}

fn parse_annotation(value: Option<&Value>) -> Option<Citation> {
    let value = value?;
    if value.get("type").and_then(Value::as_str) != Some("url_citation") {
        return None;
    }
    let url = value.get("url").and_then(Value::as_str)?;
    Some(Citation {
        url: url.to_owned(),
        title: value.get("title").and_then(Value::as_str).map(str::to_owned),
        cited_text: None,
    })
}
