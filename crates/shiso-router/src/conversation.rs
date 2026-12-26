//! Conversation identity for requests whose client names no session.
//!
//! Some providers route and cache by a session id that must stay the same for
//! a whole conversation, and plenty of clients send none. Clients of the chat
//! APIs resend the history on every turn, so how a conversation starts (its
//! system prompt and first user message) is the same on each of them, and a
//! digest of that start can stand in for the missing id.
//!
//! Two conversations that open identically share an id. That costs nothing:
//! they share the prompt prefix a cache would key on anyway.

use serde_json::Value;
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::providers::uuid_from_digest;

/// Domain separation tag for conversation id derivation.
const DOMAIN: &[u8] = b"shiso-router:conversation:v1:";

/// Derives an id that is the same for every turn of the conversation `body`
/// belongs to.
///
/// `None` means there is no conversation to name: `path` is not a chat
/// endpoint, or `body` is not a JSON object.
pub(crate) fn derive_session_uuid(
    client_key_id: &str,
    model: &str,
    path: &str,
    body: &[u8],
) -> Option<Uuid> {
    let (system_field, turns_field) = match path {
        "/v1/chat/completions" => (None, "messages"),
        "/v1/messages" | "/v1/messages/count_tokens" => (Some("system"), "messages"),
        "/v1/responses" | "/v1/responses/input_tokens" => (Some("instructions"), "input"),
        _ => return None,
    };
    let body: Value = serde_json::from_slice(body).ok()?;
    let body = body.as_object()?;

    let mut system = String::new();
    if let Some(content) = system_field.and_then(|f| body.get(f)) {
        push_content(&mut system, content);
    }
    let mut first_user = String::new();
    match body.get(turns_field) {
        // The Responses API takes a bare string for a single user message.
        Some(Value::String(text)) => first_user.push_str(text),
        Some(Value::Array(turns)) => {
            for turn in turns {
                let content = turn.get("content").unwrap_or(&Value::Null);
                match turn.get("role").and_then(Value::as_str) {
                    Some("system" | "developer") => push_content(&mut system, content),
                    Some("user") => {
                        push_content(&mut first_user, content);
                        break;
                    }
                    // Any other turn means the opening is over.
                    _ => break,
                }
            }
        }
        _ => {}
    }

    let mut hasher = Sha256::new();
    hasher.update(DOMAIN);
    for part in [client_key_id, model, &system, &first_user] {
        // Length-prefixed, so text cannot slide from one part into the next.
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part.as_bytes());
    }
    Some(uuid_from_digest(&hasher.finalize().into()))
}

/// Appends what `content` says, independent of how it is spelled.
///
/// A client that marks its newest message for caching moves `cache_control`
/// along as the history grows, turning strings into blocks and back. Neither
/// may change the id.
fn push_content(out: &mut String, content: &Value) {
    match content {
        Value::Null => {}
        Value::String(text) => out.push_str(text),
        Value::Array(blocks) => blocks.iter().for_each(|b| push_content(out, b)),
        other => match other.get("text").and_then(Value::as_str) {
            Some(text) => out.push_str(text),
            None => {
                let mut block = other.clone();
                strip_cache_control(&mut block);
                out.push_str(&block.to_string());
            }
        },
    }
}

fn strip_cache_control(value: &mut Value) {
    match value {
        Value::Object(map) => {
            // `shift_remove` keeps the remaining keys in order; the order is
            // part of the serialized text that gets hashed.
            map.shift_remove("cache_control");
            map.values_mut().for_each(strip_cache_control);
        }
        Value::Array(items) => items.iter_mut().for_each(strip_cache_control),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    const CHAT: &str = "/v1/chat/completions";
    const MESSAGES: &str = "/v1/messages";
    const RESPONSES: &str = "/v1/responses";

    fn id(path: &str, body: &Value) -> Uuid {
        derive_session_uuid("key-1", "m", path, body.to_string().as_bytes())
            .expect("a conversation has an id")
    }

    #[test]
    fn stable_as_history_grows() {
        let chat1 = json!({"messages":[
            {"role":"system","content":"sys"},{"role":"user","content":"hi"}]});
        let chat2 = json!({"messages":[
            {"role":"system","content":"sys"},{"role":"user","content":"hi"},
            {"role":"assistant","content":"yo"},{"role":"user","content":"more"}]});
        assert_eq!(id(CHAT, &chat1), id(CHAT, &chat2));

        let msg1 = json!({"system":"sys","messages":[{"role":"user","content":"hi"}]});
        let msg2 = json!({"system":"sys","messages":[
            {"role":"user","content":"hi"},{"role":"assistant","content":"yo"},
            {"role":"user","content":"more"}]});
        assert_eq!(id(MESSAGES, &msg1), id(MESSAGES, &msg2));

        let resp1 = json!({"instructions":"sys","input":[{"role":"user","content":"hi"}]});
        let resp2 = json!({"instructions":"sys","input":[
            {"role":"user","content":"hi"},
            {"type":"function_call","call_id":"c","name":"f","arguments":"{}"},
            {"type":"function_call_output","call_id":"c","output":"x"},
            {"role":"user","content":"more"}]});
        assert_eq!(id(RESPONSES, &resp1), id(RESPONSES, &resp2));
    }

    #[test]
    fn ignores_cache_control_and_block_form() {
        let plain = json!({"system":"sys","messages":[{"role":"user","content":"hi"}]});
        let blocks = json!({
            "system":[{"type":"text","text":"sys","cache_control":{"type":"ephemeral"}}],
            "messages":[{"role":"user","content":[
                {"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}]}]});
        assert_eq!(id(MESSAGES, &plain), id(MESSAGES, &blocks));

        let image = |cache: bool| {
            let mut block = json!({"type":"image","source":{"type":"url","url":"u"}});
            if cache {
                block["cache_control"] = json!({"type":"ephemeral"});
            }
            json!({"messages":[{"role":"user","content":[block]}]})
        };
        assert_eq!(id(MESSAGES, &image(false)), id(MESSAGES, &image(true)));
    }

    #[test]
    fn distinguishes() {
        let body = |system: &str, user: &str| {
            json!({"messages":[
                {"role":"system","content":system},{"role":"user","content":user}]})
        };
        let base = body("sys", "hi");
        let raw = base.to_string();
        let base_id = id(CHAT, &base);
        assert_ne!(base_id, id(CHAT, &body("other", "hi")));
        assert_ne!(base_id, id(CHAT, &body("sys", "bye")));
        // The parts are delimited: text cannot slide from one to the next.
        assert_ne!(id(CHAT, &body("ab", "c")), id(CHAT, &body("a", "bc")));
        assert_ne!(
            Some(base_id),
            derive_session_uuid("key-2", "m", CHAT, raw.as_bytes())
        );
        assert_ne!(
            Some(base_id),
            derive_session_uuid("key-1", "m2", CHAT, raw.as_bytes())
        );
    }

    #[test]
    fn responses_string_input_matches_list() {
        assert_eq!(
            id(RESPONSES, &json!({"input":"hi"})),
            id(
                RESPONSES,
                &json!({"input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}]})
            )
        );
    }

    #[test]
    fn none_without_a_conversation() {
        let body = br#"{"input":"hi"}"#;
        assert_eq!(derive_session_uuid("k", "m", "/v1/embeddings", body), None);
        assert_eq!(derive_session_uuid("k", "m", "/v1/decisions", body), None);
        assert_eq!(derive_session_uuid("k", "m", CHAT, b"not json"), None);
    }
}
