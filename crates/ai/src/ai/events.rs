//! Application-wide AI events dispatched through [`laravel::event`](crate::event).

use super::message::{FinishReason, StoppedBy, Usage};
use super::tool::PendingApproval;

/// Dispatched once an agent or prompt finishes running.
#[derive(Debug, Clone)]
pub struct AgentPrompted {
    /// Unique identifier for the run.
    pub invocation_id: String,
    /// Agent name (or `"AnonymousAgent"`).
    pub agent: String,
    /// Provider name that produced the final step.
    pub provider: String,
    /// Model ID that produced the final step.
    pub model: String,
    /// Number of steps executed.
    pub steps: usize,
    /// Accumulated token usage across all steps.
    pub usage: Usage,
    /// Why the loop terminated.
    pub stopped_by: StoppedBy,
}

/// Dispatched when one model step completes.
#[derive(Debug, Clone)]
pub struct StepCompleted {
    /// Unique identifier for the run.
    pub invocation_id: String,
    /// Zero-based step number.
    pub step_number: usize,
    /// Agent name.
    pub agent: String,
    /// Provider name.
    pub provider: String,
    /// Model ID.
    pub model: String,
    /// Token usage for this step.
    pub usage: Usage,
    /// Unified finish reason.
    pub finish_reason: FinishReason,
}

/// Dispatched when a model step fails with an error.
#[derive(Debug, Clone)]
pub struct StepFailed {
    /// Unique identifier for the run.
    pub invocation_id: String,
    /// Zero-based step number.
    pub step_number: usize,
    /// Agent name.
    pub agent: String,
    /// Provider name.
    pub provider: String,
    /// Model ID.
    pub model: String,
    /// Failure description.
    pub error: String,
    /// Token usage the provider reported before the step failed, if any.
    pub usage: Option<Usage>,
}

/// Dispatched when a tool finishes executing.
#[derive(Debug, Clone)]
pub struct ToolInvoked {
    /// Unique identifier for the run.
    pub invocation_id: String,
    /// Tool call ID.
    pub tool_call_id: String,
    /// Agent name.
    pub agent: String,
    /// Tool name.
    pub tool: String,
    /// Whether the tool succeeded.
    pub successful: bool,
}

/// Dispatched when a tool fails with an error.
#[derive(Debug, Clone)]
pub struct ToolFailed {
    /// Unique identifier for the run.
    pub invocation_id: String,
    /// Tool call ID.
    pub tool_call_id: String,
    /// Agent name.
    pub agent: String,
    /// Tool name.
    pub tool: String,
    /// Failure description.
    pub error: String,
}

/// Dispatched when failover moves from one provider to the next.
#[derive(Debug, Clone)]
pub struct AgentFailedOver {
    /// Unique identifier for the run.
    pub invocation_id: String,
    /// Agent name.
    pub agent: String,
    /// Provider that failed.
    pub from_provider: String,
    /// Next provider being tried.
    pub to_provider: String,
    /// Error that triggered failover.
    pub error: String,
}

/// Dispatched when a run pauses because one or more tool calls require human approval.
#[derive(Debug, Clone)]
pub struct ToolApprovalRequested {
    /// Unique identifier for the run.
    pub invocation_id: String,
    /// Agent name.
    pub agent: String,
    /// Pending approval items.
    pub pending_approvals: Vec<PendingApproval>,
}
