//! Stored conversations scoped to an owning participant, with optional database persistence.

use std::fmt;
use std::future::Future;

use super::agent::{Agent, PendingPrompt};
use super::message::Message;
use super::tool::Decisions;
use crate::{Error, Result};

/// Unique identifier for a stored conversation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ConversationId(String);

impl ConversationId {
    /// Wrap a conversation ID string.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Generate a fresh ULID conversation ID.
    #[must_use]
    pub fn generate() -> Self {
        Self(ulid::Ulid::new().to_string().to_ascii_lowercase())
    }

    /// The underlying ID string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ConversationId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl From<String> for ConversationId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for ConversationId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<&String> for ConversationId {
    fn from(value: &String) -> Self {
        Self(value.clone())
    }
}

impl From<&ConversationId> for ConversationId {
    fn from(value: &ConversationId) -> Self {
        value.clone()
    }
}

/// Identifies the owner of a stored conversation passed to [`Agent::for_user`].
///
/// Any [`#[model]`](crate::model) implements `Participant` by reference using its morph name and
/// primary key (for example `.for_user(&user)`). For custom identifiers, pass a `(type, id)` tuple
/// such as `.for_user(("users", "42"))` or `.for_user(("users", user_id))`.
pub trait Participant {
    /// Returns the `(participant_type, participant_id)` pair stored on the conversation.
    fn participant_identity(self) -> (String, String);
}

#[cfg(feature = "database")]
impl<M: crate::model::Model> Participant for &M {
    fn participant_identity(self) -> (String, String) {
        (M::META.morph.to_owned(), M::META.key.get(self).to_string())
    }
}

impl<T, I> Participant for (T, I)
where
    T: AsRef<str>,
    I: fmt::Display,
{
    fn participant_identity(self) -> (String, String) {
        (self.0.as_ref().to_owned(), self.1.to_string())
    }
}

/// Persistence contract for multi-turn conversations.
pub trait ConversationStore: Send + Sync + 'static {
    /// Create a new conversation owned by `(participant_type, participant_id)` and return its ID.
    fn create(
        &self,
        participant_type: &str,
        participant_id: &str,
        title: &str,
    ) -> impl Future<Output = Result<ConversationId>> + Send;

    /// Load messages for `conversation_id`, failing with `404` if it does not exist or belongs
    /// to a different participant.
    fn load(
        &self,
        conversation_id: &ConversationId,
        participant_type: &str,
        participant_id: &str,
    ) -> impl Future<Output = Result<Vec<Message>>> + Send;

    /// Append newly produced messages to `conversation_id`.
    fn append(
        &self,
        conversation_id: &ConversationId,
        participant_type: &str,
        participant_id: &str,
        agent: &str,
        messages: &[Message],
    ) -> impl Future<Output = Result<()>> + Send;
}

#[derive(Debug, Clone)]
pub(crate) struct ConversationTarget {
    pub(crate) participant_type: String,
    pub(crate) participant_id: String,
    pub(crate) conversation_id: Option<ConversationId>,
}

/// Builder returned by [`Agent::for_user`] to start or ownership-checked resume a conversation.
pub struct ForUser<A: Agent> {
    agent: A,
    participant_type: String,
    participant_id: String,
    conversation_id: Option<ConversationId>,
}

impl<A: Agent> fmt::Debug for ForUser<A> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ForUser")
            .field("agent", &self.agent.name())
            .field("participant_type", &self.participant_type)
            .field("conversation_id", &self.conversation_id)
            .finish()
    }
}

impl<A: Agent> ForUser<A> {
    pub(crate) fn new(agent: A, participant_type: String, participant_id: String) -> Self {
        Self {
            agent,
            participant_type,
            participant_id,
            conversation_id: None,
        }
    }

    /// Resume an existing conversation. Fails with `404` if the conversation belongs to a
    /// different participant.
    #[must_use]
    pub fn resume(mut self, conversation_id: impl Into<ConversationId>) -> Self {
        self.conversation_id = Some(conversation_id.into());
        self
    }

    /// Send a prompt in this conversation.
    pub fn prompt(self, prompt: impl Into<String>) -> PendingPrompt<A> {
        let mut pending = PendingPrompt::new(self.agent).prompt(prompt);
        pending.conversation = Some(ConversationTarget {
            participant_type: self.participant_type,
            participant_id: self.participant_id,
            conversation_id: self.conversation_id,
        });
        pending
    }

    /// Resume a paused tool-approval turn in this conversation with human [`Decisions`].
    pub fn approvals(self, decisions: Decisions) -> PendingPrompt<A> {
        let mut pending = PendingPrompt::new(self.agent).approvals(decisions);
        pending.conversation = Some(ConversationTarget {
            participant_type: self.participant_type,
            participant_id: self.participant_id,
            conversation_id: self.conversation_id,
        });
        pending
    }
}

#[cfg(feature = "database")]
pub(crate) async fn load_conversation(target: &ConversationTarget) -> Result<(ConversationId, Vec<Message>)> {
    if let Some(id) = &target.conversation_id {
        let rows = crate::db::table("agent_conversations")
            .select(["id", "participant_type", "participant_id"])
            .filter(crate::db::col("id").eq(id.as_str()))
            .first::<ConversationRow>()
            .await?;

        let Some(row) = rows else {
            return Err(crate::abort_with(404, "Conversation not found."));
        };

        if row.participant_type != target.participant_type || row.participant_id != target.participant_id {
            return Err(crate::abort_with(404, "Conversation not found."));
        }

        let stored = crate::db::table("agent_conversation_messages")
            .select(["payload"])
            .filter(crate::db::col("conversation_id").eq(id.as_str()))
            .order_by("id")
            .get::<StoredMessageRow>()
            .await?;

        let mut messages = Vec::with_capacity(stored.len());
        for row in stored {
            let msg: Message = serde_json::from_str(&row.payload)
                .map_err(|error| Error::msg(format!("stored conversation message isn't valid JSON: {error}")))?;
            messages.push(msg);
        }

        Ok((id.clone(), messages))
    } else {
        Ok((ConversationId::generate(), Vec::new()))
    }
}

#[cfg(feature = "database")]
pub(crate) async fn save_conversation_turn(
    target: &ConversationTarget,
    id: &ConversationId,
    is_new: bool,
    agent_name: &str,
    title: &str,
    new_messages: &[Message],
) -> Result<()> {
    let now = crate::now().timestamp();
    if is_new {
        let title_trimmed: String = title.chars().take(100).collect();
        crate::db::table("agent_conversations")
            .insert(crate::db::values! {
                id: id.as_str(),
                participant_type: target.participant_type.as_str(),
                participant_id: target.participant_id.as_str(),
                title: title_trimmed.as_str(),
                created_at: now,
                updated_at: now,
            })
            .await?;
    } else {
        crate::db::table("agent_conversations")
            .filter(crate::db::col("id").eq(id.as_str()))
            .update(crate::db::values! {
                updated_at: now,
            })
            .await?;
    }

    for message in new_messages {
        let payload = serde_json::to_string(message)?;
        let role = match message.role {
            super::message::Role::System => "system",
            super::message::Role::User => "user",
            super::message::Role::Assistant => "assistant",
            super::message::Role::Tool => "tool",
        };
        crate::db::table("agent_conversation_messages")
            .insert(crate::db::values! {
                conversation_id: id.as_str(),
                agent: agent_name,
                role: role,
                content: message.text(),
                payload: payload,
                created_at: now,
            })
            .await?;
    }

    Ok(())
}

#[cfg(feature = "database")]
#[derive(Debug, crate::db::FromRow)]
struct ConversationRow {
    #[expect(dead_code, reason = "selected for clarity alongside participant columns")]
    id: String,
    participant_type: String,
    participant_id: String,
}

#[cfg(feature = "database")]
#[derive(Debug, crate::db::FromRow)]
struct StoredMessageRow {
    payload: String,
}

#[cfg(not(feature = "database"))]
pub(crate) async fn load_conversation(_target: &ConversationTarget) -> Result<(ConversationId, Vec<Message>)> {
    Err(Error::msg(
        "stored conversations require a database feature (such as `database-sqlite` or `database-postgres`)",
    ))
}

#[cfg(not(feature = "database"))]
pub(crate) async fn save_conversation_turn(
    _target: &ConversationTarget,
    _id: &ConversationId,
    _is_new: bool,
    _agent_name: &str,
    _title: &str,
    _new_messages: &[Message],
) -> Result<()> {
    Ok(())
}
