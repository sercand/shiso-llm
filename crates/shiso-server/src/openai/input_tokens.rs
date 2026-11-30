//! `POST /v1/responses/input_tokens`: what a Responses request would cost in
//! input tokens, without running it.
//!
//! # Which model counts
//!
//! The body's `model` picks the counter when the process serves two: the
//! embedding model's id counts as an embedding input would occupy the
//! embedder (task prompt, text and its markers, the number its length limit
//! is checked against), anything else renders the prompt the language model
//! would read. A process with an embedder and no language model counts every
//! request against the embedder, the way `/v1/embeddings` answers whichever
//! embedder is loaded.
//!
//! # What this server adds to the answer
//!
//! `max_input_tokens` is the most the counted model reads (the embedder's
//! input limit, the language model's context), so a caller sizing chunks
//! needs no second question. `input_type` on the request is the embeddings
//! route's task name, because the task prompt is part of what is counted.

use crate::error::ErrorResponse as _;
use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::response::{IntoResponse as _, Response};
use serde::{Deserialize, Serialize};
use shiso_ir::{Block, EmbedInput};

use crate::api::pipeline;
use crate::error::AppError;
use crate::openai::responses::resolve_prior;
use crate::openai::responses_to_ir::to_ir;
use crate::openai::responses_wire::{InputField, ResponsesBody};
use crate::state::AppState;

/// The answer.
#[derive(Debug, Clone, Serialize)]
pub struct InputTokensResponse {
    /// Always `response.input_tokens`.
    pub object: &'static str,
    /// The tokens the input occupies.
    pub input_tokens: u64,
    /// The most input tokens the counted model reads.
    pub max_input_tokens: u64,
}

/// The fields this route reads beyond a Responses body.
#[derive(Debug, Default, Deserialize)]
struct Extensions {
    /// The embedding task whose prompt opens the input.
    #[serde(default)]
    input_type: Option<String>,
}

/// `POST /v1/responses/input_tokens`.
pub async fn input_tokens(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    match answer(&state, &body).await {
        Ok(response) => Json(response).into_response(),
        Err(error) => error.into_response(),
    }
}

async fn answer(state: &AppState, body: &Bytes) -> Result<InputTokensResponse, AppError> {
    let not_a_body = |error: serde_json::Error| {
        AppError::bad_request(
            format!("the request body is not an input token count request: {error}"),
            None,
            "invalid_request",
        )
    };
    let parsed: ResponsesBody = serde_json::from_slice(body).map_err(not_a_body)?;
    let extensions: Extensions = serde_json::from_slice(body).map_err(not_a_body)?;
    if counts_embedding(state, parsed.model.as_deref()) {
        return count_embedding(state, parsed, extensions.input_type).await;
    }
    if extensions.input_type.is_some() {
        return Err(AppError::bad_request(
            "input_type names an embedding task; this model is not an embedding model",
            Some("input_type"),
            "invalid_request",
        ));
    }
    parsed.validate()?;
    let prior = resolve_prior(state, parsed.previous_response_id.as_deref())?;
    let request = to_ir(&parsed, &state.model_id, prior)?;
    Ok(InputTokensResponse {
        object: "response.input_tokens",
        input_tokens: pipeline::count_prompt(state, &request)?,
        max_input_tokens: u64::from(state.ctx),
    })
}

/// Whether `model` is counted by the embedder rather than the language model.
fn counts_embedding(state: &AppState, model: Option<&str>) -> bool {
    let Some(embedding) = &state.embedding else {
        return false;
    };
    model == Some(embedding.model_id()) || state.engine.is_none()
}

/// The count of one text input to the embedder.
async fn count_embedding(
    state: &AppState,
    parsed: ResponsesBody,
    input_type: Option<String>,
) -> Result<InputTokensResponse, AppError> {
    let service = state.embedding()?;
    let text = match parsed.input {
        Some(InputField::Text(text)) => text,
        Some(InputField::Items(_)) | None => {
            return Err(AppError::bad_request(
                "an embedding model counts one string input",
                Some("input"),
                "invalid_request",
            ));
        }
    };
    let counts = service
        .count(
            vec![EmbedInput::Content(vec![Block::Text(text)])],
            input_type.as_deref(),
        )
        .await?;
    let tokens = counts.first().copied().unwrap_or_default();
    Ok(InputTokensResponse {
        object: "response.input_tokens",
        input_tokens: u64::try_from(tokens).unwrap_or(u64::MAX),
        max_input_tokens: u64::try_from(service.info().max_tokens).unwrap_or(u64::MAX),
    })
}
