//! `POST /v1/messages/count_tokens`: the input tokens a message request
//! would cost, without running it.
//!
//! The body is a message request without `max_tokens`, which this format
//! leaves off a count: nothing is generated. It is parsed as a message
//! request with a cap of one filled in, so the conversation, the system
//! prompt and the tools map to the prompt exactly as `/v1/messages` maps
//! them, and the count is that prompt's length. The answer carries
//! `max_input_tokens` beside this format's `input_tokens`: the context, which
//! a caller trimming a conversation needs next.

use crate::error::ErrorResponse as _;
use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::response::{IntoResponse as _, Response};
use serde::Serialize;

use crate::anthropic::messages_to_ir::to_ir;
use crate::anthropic::messages_wire::MessagesBody;
use crate::api::pipeline;
use crate::error::{ApiSurface, AppError};
use crate::state::AppState;

/// The answer.
#[derive(Debug, Clone, Serialize)]
pub struct CountTokensResponse {
    /// The tokens the system prompt, tools and messages occupy.
    pub input_tokens: u64,
    /// The language model's context.
    pub max_input_tokens: u64,
}

/// `POST /v1/messages/count_tokens`.
pub async fn count_tokens(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    match answer(&state, &body) {
        Ok(response) => Json(response).into_response(),
        Err(error) => error.on(ApiSurface::Anthropic).into_response(),
    }
}

fn answer(state: &AppState, body: &Bytes) -> Result<CountTokensResponse, AppError> {
    let mut value: serde_json::Value = serde_json::from_slice(body).map_err(|error| {
        AppError::bad_request(
            format!("the request body is not a token count request: {error}"),
            None,
            "invalid_request",
        )
    })?;
    let Some(object) = value.as_object_mut() else {
        return Err(AppError::bad_request(
            "the request body is not a JSON object",
            None,
            "invalid_request",
        ));
    };
    // A count generates nothing; the cap is only there to make the body a
    // message request.
    object
        .entry("max_tokens")
        .or_insert(serde_json::Value::from(1));
    let parsed: MessagesBody = serde_json::from_value(value).map_err(|error| {
        AppError::bad_request(
            format!("the request body is not a token count request: {error}"),
            None,
            "invalid_request",
        )
    })?;
    parsed.validate()?;
    let request = to_ir(&parsed, &state.model_id)?;
    Ok(CountTokensResponse {
        input_tokens: pipeline::count_prompt(state, &request)?,
        max_input_tokens: u64::from(state.ctx),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_body_without_max_tokens_parses_as_a_message_request() {
        let mut value = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        });
        value
            .as_object_mut()
            .expect("object")
            .entry("max_tokens")
            .or_insert(serde_json::Value::from(1));
        let parsed: MessagesBody = serde_json::from_value(value).expect("parses");
        parsed.validate().expect("valid");
        assert_eq!(parsed.max_tokens, 1);
    }
}
