//! `laravel::ai`, which the `laravel-rust` package documents behind the `ai` feature.

pub mod config;
pub mod events;

mod agent;
mod conversation;
mod error;
mod fake;
mod loop_runner;
mod message;
mod provider;
mod providers;
mod prune;
mod schema;
mod step;
mod stream;
mod tool;

#[cfg(feature = "database")]
pub use laravel_rust_ai_macros::tables;
pub use laravel_rust_ai_macros::{Schema, agent, tool, tools};

pub use agent::{
    Agent, AgentOptions, AnonymousAgent, PendingPrompt, Response, Steering, SteeringHandle, SteeringOutcome, steering,
};
pub use config::Model;
pub use conversation::{ConversationId, ConversationStore, ForUser, Participant};
pub use error::{
    ApprovalMismatch, Cancelled, InsufficientCredits, InvalidOutput, NoSuchTool, Overloaded, ProviderError,
    RateLimited, TooManySteps,
};
pub use fake::{AgentFake, AiFake, RecordedPrompt, Reply, fake};
pub use message::{
    Attachment, AttachmentSource, Citation, ContentPart, FinishReason, Message, ReasoningEffort, ReplayBlock, Role,
    StoppedBy, Usage,
};
pub use provider::{
    Drivers, IntoProvider, ProviderDefinition, ProviderTarget, Registry, TextProvider, custom_provider, failover,
    registry,
};
pub use prune::{Keep, Prune, prune_messages};
#[doc(hidden)]
pub use schema::__validate_constraints;
pub use schema::Schema;
pub use step::{
    BoxedMiddleware, IntoMiddlewareList, IntoStops, Middleware, Next, PendingStep, ProviderOptions, ResponseFormat,
    Step, StepEvent, StepRequest, StepResponse, StepResult, StepStream, Stop, StopContext, middleware_fn,
};
pub use stream::{Event, Stream};
pub use tool::tools_helpers as tools;
#[doc(hidden)]
pub use tool::{
    __IntoApproval, __IntoToolOutputResultDirect, __IntoToolOutputResultSerialize, __IntoToolOutputValueDirect,
    __IntoToolOutputValueSerialize, __ToolFactory, __invalid_tool_input, __invalid_tool_validation,
    __missing_tool_input,
};
pub use tool::{
    Approval, Decision, Decisions, FailedToolCall, FailedToolCallKind, IntoTool, PendingApproval, ProviderTool, Tool,
    ToolCall, ToolChoice, ToolContext, ToolDefinition, ToolOutput, ToolResult, Tools,
};

pub use crate::__ai_middleware as middleware;

/// Start a one-off prompt with no agent struct and default instructions.
///
/// ```no_run
/// use laravel::ai;
///
/// # async fn example() -> laravel::Result<()> {
/// let reply = ai::prompt("Summarize this ticket in one sentence.").await?.output;
/// # Ok(()) }
/// ```
pub fn prompt(text: impl Into<String>) -> PendingPrompt<AnonymousAgent<String>> {
    PendingPrompt::new(AnonymousAgent::new("")).prompt(text)
}

/// Start an ad-hoc agent with `instructions`, supporting tools, structured output, streaming,
/// `prepare_step`, `stop_when`, and step middleware without declaring an agent struct.
///
/// ```no_run
/// use laravel::ai;
///
/// # async fn example() -> laravel::Result<()> {
/// let response = ai::agent("You are a concise copy editor.")
///     .model("claude-sonnet-5-5")
///     .prompt("Tighten this paragraph: ...")
///     .await?;
/// # Ok(()) }
/// ```
pub fn agent(instructions: impl Into<String>) -> PendingPrompt<AnonymousAgent<String>> {
    PendingPrompt::new(AnonymousAgent::new(instructions))
}
