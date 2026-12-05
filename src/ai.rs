//! AI agents, text generation, structured output, tools, streaming, and multi-step loops.
//!
//! Enable the `ai` feature in `Cargo.toml` to use `laravel::ai`:
//!
//! ```toml
//! laravel-rust = { version = "0.2", features = ["ai"] }
//! ```
//!
//! Run a one-off prompt with [`prompt`] or [`agent`], or define a reusable [`Agent`] with
//! `#[agent]` and `#[tool]`:
//!
//! ```no_run
//! use laravel::ai::{self, Agent};
//!
//! #[derive(Default)]
//! struct SupportAgent;
//!
//! #[ai::agent(model = "claude-sonnet-4-5")]
//! impl Agent for SupportAgent {
//!     fn instructions(&self) -> String {
//!         "You are a helpful customer support assistant.".into()
//!     }
//! }
//!
//! # async fn example() -> laravel::Result<()> {
//! let reply = SupportAgent::default()
//!     .prompt("Where is order #42?")
//!     .await?;
//! println!("{}", reply.output);
//! # Ok(()) }
//! ```
//!
//! The [AI guide](https://github.com/laravel/rust-framework/blob/0.x/docs/ai.md) covers agents,
//! structured output, tools, streaming, step hooks and middleware, tool approvals, conversations,
//! providers, failover, and testing.

use crate::foundation::ServiceProvider;

#[cfg(feature = "database")]
/// Define a migration's `migrate` function to create the `agent_conversations` and
/// `agent_conversation_messages` tables used by [`Agent::for_user`].
///
/// Put the macro alone in a migration file:
///
/// ```
/// // database/migrations/0001_01_01_000004_create_agent_conversations_tables.rs
/// laravel::ai::tables!();
/// ```
pub use laravel_ai::ai::tables;
#[doc(hidden)]
pub use laravel_ai::ai::{
    __IntoApproval, __IntoToolOutputResultDirect, __IntoToolOutputResultSerialize, __IntoToolOutputValueDirect,
    __IntoToolOutputValueSerialize, __ToolFactory, __invalid_tool_input, __invalid_tool_validation,
    __missing_tool_input, __validate_constraints,
};
#[doc(inline)]
pub use laravel_ai::ai::{
    Agent, AgentFake, AgentOptions, AiFake, AnonymousAgent, Approval, ApprovalMismatch, Attachment, AttachmentSource,
    BoxedMiddleware, Cancelled, Citation, ContentPart, ConversationId, ConversationStore, Decision, Decisions, Drivers,
    Event, FailedToolCall, FailedToolCallKind, FinishReason, ForUser, InsufficientCredits, IntoMiddlewareList,
    IntoProvider, IntoStops, IntoTool, InvalidOutput, Keep, Message, Middleware, Model, Next, NoSuchTool, Overloaded,
    Participant, PendingApproval, PendingPrompt, PendingStep, ProviderDefinition, ProviderError, ProviderOptions,
    ProviderTarget, ProviderTool, Prune, RateLimited, ReasoningEffort, RecordedPrompt, Registry, ReplayBlock, Reply,
    Response, ResponseFormat, Role, Schema, Steering, SteeringHandle, SteeringOutcome, Step, StepEvent, StepRequest,
    StepResponse, StepResult, StepStream, Stop, StopContext, StoppedBy, Stream, TextProvider, TooManySteps, Tool,
    ToolCall, ToolChoice, ToolContext, ToolDefinition, ToolOutput, ToolResult, Tools, Usage, agent, custom_provider,
    events, failover, fake, middleware, middleware_fn, prompt, prune_messages, steering, tool, tools,
};

pub(crate) struct AiServiceProvider;

impl ServiceProvider for AiServiceProvider {
    fn config(&self, config: &mut crate::config::Config, env: &crate::config::Env) {
        config.set(crate::config::ai::Ai::from_env(env));
    }
}
