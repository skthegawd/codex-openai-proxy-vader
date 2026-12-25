use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::stream::StreamExt;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{debug, error, info, warn};

use crate::config::{AppState, REASONING_EFFORTS, UPSTREAM_BASE};
use crate::models::{build_auth_headers, copy_codex_passthrough_headers};

// ── Request types ─────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub max_completion_tokens: Option<u64>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub n: Option<u64>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDef>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub frequency_penalty: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    pub response_format: Option<Value>,
    #[serde(default)]
    #[allow(dead_code)]
    pub seed: Option<i64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub user: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub service_tier: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub name: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    #[allow(dead_code)]
    pub call_type: Option<String>,
    pub function: FunctionCall,
}

#[derive(Debug, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Deserialize)]
pub struct ToolDef {
    #[serde(rename = "type")]
    #[allow(dead_code)]
    pub tool_type: String,
    pub function: Option<FunctionDef>,
}

#[derive(Debug, Deserialize)]
pub struct FunctionDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

// ── Response types ────────────────────────────────────────────────────────

#[derive(Debug, Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
}

#[derive(Debug, Serialize)]
struct ChunkChoice {
    index: u32,
    delta: Delta,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Default)]
struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<DeltaToolCall>>,
}

#[derive(Debug, Serialize)]
struct DeltaToolCall {
    index: u32,
    id: Option<String>,
    #[serde(rename = "type")]
    call_type: Option<String>,
    function: Option<DeltaFunction>,
}

#[derive(Debug, Serialize)]
struct DeltaFunction {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Debug, Serialize, PartialEq)]
struct PromptTokensDetails {
    cached_tokens: u64,
}

#[derive(Debug, Serialize, PartialEq)]
struct Usage {
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
    // The upstream Responses payload reports prompt-cache hits under
    // `input_tokens_details.cached_tokens`. Chat Completions names the same number
    // `prompt_tokens_details.cached_tokens`. Translating without this field silently
    // reported every cached call as a full-price miss.
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_tokens_details: Option<PromptTokensDetails>,
}

/// Translate an upstream Responses `usage` object into the Chat Completions shape.
fn usage_from_upstream(u: &Value) -> Usage {
    let prompt_tokens = u["input_tokens"].as_u64().unwrap_or(0);
    let completion_tokens = u["output_tokens"].as_u64().unwrap_or(0);
    Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens + completion_tokens,
        // Absent upstream (rather than zero) stays absent, so a caller can tell
        // "no cache information" apart from "measured, and nothing was cached".
        prompt_tokens_details: u["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .map(|cached_tokens| PromptTokensDetails { cached_tokens }),
    }
}

/// The usage upstream actually measured, or `None` when it reported none.
///
/// A missing, `null` or empty `usage` is "not known", never zero: a caller that
/// bills by usage reads zero as "this call was free" (2026-12-22, a cut stream
/// answered as 200 with zero tokens stopped a client's background work for days).
fn measured_usage(u: Option<&Value>) -> Option<Usage> {
    let u = u?;
    if u["input_tokens"].as_u64().is_none() && u["output_tokens"].as_u64().is_none() {
        return None;
    }
    Some(usage_from_upstream(u))
}

/// Chat Completions `finish_reason` for an upstream `response.incomplete`.
fn incomplete_finish_reason(event: &Value) -> &'static str {
    match event["response"]["incomplete_details"]["reason"].as_str() {
        Some("content_filter") => "content_filter",
        // `max_output_tokens`, and any reason not known here: the answer was cut short.
        _ => "length",
    }
}

/// An upstream stream that produced no answer this proxy can stand behind.
///
/// Both cases are answered as an error (an HTTP error status, or an SSE error
/// frame once a stream has begun), as the OpenAI API does, and never as a 200
/// with an empty or zero-usage completion.
#[derive(Debug, PartialEq)]
pub(crate) enum UpstreamFailure {
    /// Upstream said so itself: a `response.failed` or an `error` event.
    Failed {
        code: Option<String>,
        message: String,
    },
    /// The stream closed, or broke, before any terminal event
    /// (`response.completed`, `response.incomplete`, `response.failed`).
    Cut { detail: Option<String> },
}

impl UpstreamFailure {
    /// Read a `response.failed` or `error` event.
    pub(crate) fn from_event(event_type: &str, event: &Value) -> Self {
        let detail = if event_type == "response.failed" {
            &event["response"]["error"]
        } else if event["error"].is_object() {
            &event["error"]
        } else {
            event
        };
        UpstreamFailure::Failed {
            code: detail["code"].as_str().map(str::to_string),
            message: detail["message"]
                .as_str()
                .unwrap_or("upstream gave no reason")
                .to_string(),
        }
    }

    /// What kind of failure this is, as the error body's `type`.
    fn kind(&self) -> &'static str {
        match self {
            UpstreamFailure::Failed { .. } => "upstream_response_failed",
            UpstreamFailure::Cut { .. } => "upstream_stream_cut",
        }
    }

    pub(crate) fn message(&self) -> String {
        match self {
            UpstreamFailure::Failed { code, message } => match code {
                Some(code) => format!("Upstream response failed ({code}): {message}"),
                None => format!("Upstream response failed: {message}"),
            },
            UpstreamFailure::Cut { detail } => {
                let base = "Upstream stream ended before the response completed \
                            (no response.completed, response.incomplete or response.failed event); \
                            the answer is incomplete and its usage is unknown";
                match detail {
                    Some(detail) => format!("{base}: {detail}"),
                    None => base.to_string(),
                }
            }
        }
    }

    /// The OpenAI-shaped error object. It carries no `usage` key: none is known.
    fn error_body(&self) -> Value {
        let code = match self {
            UpstreamFailure::Failed {
                code: Some(code), ..
            } => code.as_str(),
            _ => self.kind(),
        };
        serde_json::json!({
            "error": {
                "message": self.message(),
                "type": self.kind(),
                "param": null,
                "code": code,
            }
        })
    }

    /// The error as one SSE frame, for a stream that has already begun.
    fn sse_frame(&self) -> String {
        format!("data: {}\n\n", self.error_body())
    }

    /// The HTTP status for a reply that has not begun.
    ///
    /// 502 invites the client to send the request again, so it is kept for
    /// failures a resend can get past. A failure upstream names as caused by
    /// the request itself is a 400; a rate or quota refusal is a 429, as it is
    /// when upstream refuses before the stream starts.
    fn status(&self) -> StatusCode {
        let UpstreamFailure::Failed {
            code: Some(code), ..
        } = self
        else {
            return StatusCode::BAD_GATEWAY;
        };
        match code.as_str() {
            "context_length_exceeded" | "invalid_prompt" => StatusCode::BAD_REQUEST,
            "rate_limit_exceeded" | "insufficient_quota" => StatusCode::TOO_MANY_REQUESTS,
            _ => StatusCode::BAD_GATEWAY,
        }
    }

    pub(crate) fn into_response(self) -> Response {
        (self.status(), Json(self.error_body())).into_response()
    }
}

#[derive(Debug, Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<CompletionChoice>,
    // Omitted when upstream reported none. Never filled with zeros.
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
}

#[derive(Debug, Serialize)]
struct CompletionChoice {
    index: u32,
    message: ResponseMessage,
    finish_reason: String,
}

#[derive(Debug, Serialize)]
struct ResponseMessage {
    role: String,
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCallResponse>>,
}

#[derive(Debug, Serialize)]
struct ToolCallResponse {
    id: String,
    #[serde(rename = "type")]
    call_type: String,
    function: FunctionResponse,
}

#[derive(Debug, Serialize)]
struct FunctionResponse {
    name: String,
    arguments: String,
}

// ── Reasoning suffix parser ──────────────────────────────────────────────

/// Parse model name for reasoning effort suffix.
/// E.g. "gpt-5.5-xhigh" -> ("gpt-5.5", Some("xhigh"))
fn parse_reasoning_suffix(model: &str) -> (String, Option<String>) {
    for effort in REASONING_EFFORTS {
        let suffix = format!("-{}", effort);
        if model.ends_with(&suffix) {
            return (
                model[..model.len() - suffix.len()].to_string(),
                Some(effort.to_string()),
            );
        }
    }
    (model.to_string(), None)
}

// ── Translation: Chat -> Responses ───────────────────────────────────────

fn translate_messages(messages: &[ChatMessage]) -> (String, Vec<Value>) {
    let mut instruction_parts: Vec<String> = Vec::new();
    let mut input: Vec<Value> = Vec::new();

    for msg in messages {
        match msg.role.as_str() {
            "system" | "developer" => {
                instruction_parts.push(extract_text(&msg.content));
            }
            "user" => {
                input.push(serde_json::json!({
                    "type": "message",
                    "role": "user",
                    "content": translate_content(&msg.content, "input_text"),
                }));
            }
            "assistant" => {
                let mut content_parts: Vec<Value> = Vec::new();
                if let Some(ref c) = msg.content {
                    let text = extract_text_val(c);
                    if !text.is_empty() {
                        content_parts.push(serde_json::json!({
                            "type": "output_text",
                            "text": text,
                        }));
                    }
                }
                if !content_parts.is_empty() {
                    input.push(serde_json::json!({
                        "type": "message",
                        "role": "assistant",
                        "content": content_parts,
                    }));
                }
                if let Some(ref tool_calls) = msg.tool_calls {
                    for tc in tool_calls {
                        input.push(serde_json::json!({
                            "type": "function_call",
                            "call_id": tc.id,
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }));
                    }
                }
            }
            "tool" => {
                input.push(serde_json::json!({
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id,
                    "output": extract_text(&msg.content),
                }));
            }
            other => {
                warn!("Unknown message role: {other}, treating as user");
                input.push(serde_json::json!({
                    "type": "message",
                    "role": "user",
                    "content": translate_content(&msg.content, "input_text"),
                }));
            }
        }
    }

    let instructions = instruction_parts.join("\n\n");
    (instructions, input)
}

fn extract_text(content: &Option<Value>) -> String {
    match content {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(""),
        Some(v) => v.to_string(),
    }
}

fn extract_text_val(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|v| v.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(""),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn translate_content(content: &Option<Value>, text_type: &str) -> Value {
    match content {
        None => Value::Array(vec![serde_json::json!({"type": text_type, "text": ""})]),
        Some(Value::String(s)) => {
            Value::Array(vec![serde_json::json!({"type": text_type, "text": s})])
        }
        Some(Value::Array(arr)) => {
            let parts: Vec<Value> = arr
                .iter()
                .map(|v| {
                    let part_type = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    match part_type {
                        "text" => {
                            let text = v.get("text").and_then(|t| t.as_str()).unwrap_or("");
                            serde_json::json!({"type": text_type, "text": text})
                        }
                        "image_url" => {
                            let url = v
                                .get("image_url")
                                .and_then(|iu| iu.get("url"))
                                .and_then(|u| u.as_str())
                                .unwrap_or("");
                            serde_json::json!({"type": "input_image", "image_url": url})
                        }
                        _ => v.clone(),
                    }
                })
                .collect();
            Value::Array(parts)
        }
        Some(v) => Value::Array(vec![
            serde_json::json!({"type": text_type, "text": v.to_string()}),
        ]),
    }
}

fn build_responses_body(req: &ChatRequest) -> Value {
    let (model_clean, reasoning_from_suffix) = parse_reasoning_suffix(&req.model);
    let (instructions, input) = translate_messages(&req.messages);

    let mut body = serde_json::json!({
        "model": model_clean,
        "instructions": instructions,
        "input": input,
        // Always stream from upstream (Codex requires it). For non-streaming
        // client requests, we collect the SSE into a single response.
        "stream": true,
        "store": false,
    });

    // Reasoning effort: explicit request param takes priority over model suffix.
    let effort = req
        .reasoning_effort
        .as_deref()
        .or(reasoning_from_suffix.as_deref());
    if let Some(effort) = effort {
        body["reasoning"] = serde_json::json!({"effort": effort});
    }

    // Sampling controls are intentionally accepted for OpenAI compatibility
    // but not forwarded. Codex Responses rejects these fields for GPT-5/Codex
    // models, and callers frequently send low-temperature chat-completion
    // defaults that would otherwise turn into 400s before Bifrost can fall
    // back or retry cleanly.

    // Codex rejects the Responses API token cap, so chat token limits are
    // intentionally accepted for OpenAI compatibility but not forwarded.

    // Stop sequences
    if let Some(ref stop) = req.stop {
        match stop {
            Value::String(s) => {
                body["stop"] = serde_json::json!([s]);
            }
            Value::Array(arr) => {
                body["stop"] = Value::Array(arr.clone());
            }
            _ => {}
        }
    }

    // Pass through tools if present.
    if let Some(ref tools) = req.tools {
        let codex_tools: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                t.function.as_ref().map(|f| {
                    serde_json::json!({
                        "type": "function",
                        "name": f.name,
                        "description": f.description,
                        "parameters": f.parameters,
                    })
                })
            })
            .collect();
        if !codex_tools.is_empty() {
            body["tools"] = Value::Array(codex_tools);
        }
    }

    // Tool choice - only pass through explicit function selection.
    // The Codex API does not accept {"type":"auto"} etc.
    if let Some(ref tc) = req.tool_choice {
        match tc {
            Value::String(s) => {
                // "auto", "none", "required" are OpenAI spec values but Codex
                // doesn't support them as objects. Omit for auto/required, send
                // empty tools array for none.
                if s == "none" {
                    body["tools"] = Value::Array(vec![]);
                }
                // For "auto" / "required" - just omit tool_choice to let Codex decide.
            }
            Value::Object(obj) => {
                if obj.get("type").and_then(|v| v.as_str()) == Some("function") {
                    if let Some(fname) = obj
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                    {
                        body["tool_choice"] =
                            serde_json::json!({"type": "function", "name": fname});
                    }
                }
            }
            _ => {}
        }
    }

    // Parallel tool calls
    if let Some(p) = req.parallel_tool_calls {
        body["parallel_tool_calls"] = serde_json::json!(p);
    }

    body
}

// ── Handler ───────────────────────────────────────────────────────────────

pub async fn handle_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ChatRequest>,
) -> Response {
    let auth_candidates = match load_and_refresh_auth().await {
        Ok(a) => a,
        Err(e) => {
            return (
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({"error": {"message": e}})),
            )
                .into_response();
        }
    };

    let stream = req.stream;
    let stream_include_usage = req
        .stream_options
        .as_ref()
        .and_then(|so| so.include_usage)
        .unwrap_or(false);
    let resp_id = format!("chatcmpl-{}", uuid_short());
    let model = req.model.clone();

    let upstream_body = build_responses_body(&req);
    debug!(
        "Translated request body: {}",
        serde_json::to_string_pretty(&upstream_body).unwrap_or_default()
    );

    let url = format!("{}/responses", UPSTREAM_BASE);
    let mut last_error: Option<(StatusCode, String)> = None;

    for (idx, auth) in auth_candidates.iter().enumerate() {
        let has_next = idx + 1 < auth_candidates.len();
        let account = auth.account_label();
        let user_agent = state.codex_user_agent().await;
        let version = state.client_version().await;
        let mut auth_headers = build_auth_headers(auth, &user_agent, &version);
        // Always send OpenAI-Beta header for the Responses API.
        auth_headers.insert(
            "openai-beta",
            "responses=experimental"
                .parse()
                .expect("valid header value"),
        );
        copy_codex_passthrough_headers(&headers, &mut auth_headers);

        let mut upstream_resp = match state
            .http
            .post(&url)
            .headers(auth_headers.clone())
            .json(&upstream_body)
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                error!("Upstream request error for {account}: {e}");
                if has_next {
                    last_error = Some((
                        StatusCode::BAD_GATEWAY,
                        format!("Upstream request failed: {e}"),
                    ));
                    continue;
                }
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(serde_json::json!({"error": {"message": format!("Upstream request failed: {e}")}})),
                )
                    .into_response();
            }
        };

        if upstream_resp.status() == StatusCode::UNAUTHORIZED {
            info!("Received 401 for {account}, attempting token refresh...");
            match crate::auth::refresh_existing_token(auth).await {
                Ok(refreshed) => {
                    let ua = state.codex_user_agent().await;
                    let version = state.client_version().await;
                    let mut retry_headers = build_auth_headers(&refreshed, &ua, &version);
                    retry_headers.insert(
                        "openai-beta",
                        "responses=experimental"
                            .parse()
                            .expect("valid header value"),
                    );
                    copy_codex_passthrough_headers(&headers, &mut retry_headers);
                    match state
                        .http
                        .post(&url)
                        .headers(retry_headers)
                        .json(&upstream_body)
                        .send()
                        .await
                    {
                        Ok(r) => upstream_resp = r,
                        Err(e) => {
                            error!("Retry failed for {account}: {e}");
                            if has_next {
                                last_error =
                                    Some((StatusCode::BAD_GATEWAY, format!("Retry failed: {e}")));
                                continue;
                            }
                            return (
                                StatusCode::BAD_GATEWAY,
                                Json(serde_json::json!({"error": {"message": format!("Retry failed: {e}")}})),
                            )
                                .into_response();
                        }
                    }
                }
                Err(e) => {
                    error!("Token refresh failed for {account}: {e}");
                }
            }
        }

        let status = upstream_resp.status();
        if status.is_success() {
            return if stream {
                handle_streaming(upstream_resp, &resp_id, &model, stream_include_usage).await
            } else {
                handle_non_streaming(upstream_resp, &resp_id, &model).await
            };
        }

        let body = upstream_resp.text().await.unwrap_or_default();
        error!("Upstream error for {account} ({status}): {body}");
        if has_next && crate::auth::should_fallback_status(status) {
            info!("Falling back from {account} after upstream status {status}");
            last_error = Some((status, body));
            continue;
        }
        return (
            status,
            Json(serde_json::json!({"error": {"message": body}})),
        )
            .into_response();
    }

    let (status, body) = last_error.unwrap_or_else(|| {
        (
            StatusCode::UNAUTHORIZED,
            "No configured auth accounts are usable".to_string(),
        )
    });
    (
        status,
        Json(serde_json::json!({"error": {"message": body}})),
    )
        .into_response()
}

// ── Streaming translation ─────────────────────────────────────────────────

async fn handle_streaming(
    upstream: reqwest::Response,
    resp_id: &str,
    model: &str,
    stream_include_usage: bool,
) -> Response {
    let state = ChatStream::new(resp_id, model, stream_include_usage);
    let body = Body::from_stream(chat_sse_stream(upstream.bytes_stream(), state));
    Response::builder()
        .status(StatusCode::OK)
        .header("Content-Type", "text/event-stream")
        .header("Cache-Control", "no-cache")
        .header("Connection", "keep-alive")
        .body(body)
        .unwrap()
}

/// How long the error frame is given to reach the client before the body is
/// aborted. Without a pause the frame and the abort are produced in one poll,
/// and the connection is dropped with the frame still unwritten.
const ERROR_FRAME_FLUSH: std::time::Duration = std::time::Duration::from_millis(50);

/// Translate an upstream Responses SSE stream into a Chat Completions one.
///
/// A stream that ends cleanly (`response.completed` or `response.incomplete`)
/// closes with `data: [DONE]`. One that does not (`response.failed`, an `error`
/// event, or a stream that is cut) gets an OpenAI-shaped `data: {"error": ...}`
/// frame and NO `[DONE]`, and then the body itself is ended with an error, so
/// the HTTP transfer is aborted rather than closed cleanly. A client that reads
/// error frames is told why; one that does not still cannot mistake a cut
/// answer for a whole one.
fn chat_sse_stream<S, E>(
    upstream: S,
    state: ChatStream,
) -> impl futures::Stream<Item = Result<Bytes, std::io::Error>>
where
    S: futures::Stream<Item = Result<Bytes, E>>,
    E: std::fmt::Display,
{
    futures::stream::unfold(
        (Box::pin(upstream), state, false),
        |(mut upstream, mut state, aborted)| async move {
            loop {
                match state.end {
                    Some(StreamEnd::Clean) => return None,
                    Some(StreamEnd::Failed) if aborted => return None,
                    Some(StreamEnd::Failed) => {
                        tokio::time::sleep(ERROR_FRAME_FLUSH).await;
                        return Some((
                            Err(std::io::Error::other(
                                "upstream stream did not complete; response aborted",
                            )),
                            (upstream, state, true),
                        ));
                    }
                    None => {}
                }

                let output = match upstream.next().await {
                    Some(Ok(chunk)) => state.feed(&chunk),
                    Some(Err(e)) => {
                        error!("Upstream stream error: {e}");
                        state.finish(Some(e.to_string()))
                    }
                    None => state.finish(None),
                };
                if output.is_empty() {
                    continue;
                }
                return Some((Ok(Bytes::from(output)), (upstream, state, aborted)));
            }
        },
    )
}

#[derive(Debug, PartialEq, Clone, Copy)]
enum StreamEnd {
    /// A terminal event arrived and `[DONE]` was sent.
    Clean,
    /// An error frame was sent; no `[DONE]` follows.
    Failed,
}

/// The state of one translated chat stream.
struct ChatStream {
    resp_id: String,
    model: String,
    include_usage: bool,
    /// Bytes of an SSE line that has not ended yet. Upstream events are not
    /// aligned to network chunks, and `response.completed` (which carries the
    /// usage) is large enough to be split across several.
    pending: Vec<u8>,
    saw_tool_call: bool,
    saw_function_arg_delta: bool,
    end: Option<StreamEnd>,
}

impl ChatStream {
    fn new(resp_id: &str, model: &str, include_usage: bool) -> Self {
        ChatStream {
            resp_id: resp_id.to_string(),
            model: model.to_string(),
            include_usage,
            pending: Vec::new(),
            saw_tool_call: false,
            saw_function_arg_delta: false,
            end: None,
        }
    }

    /// Take one upstream chunk; return the SSE text to send for it (may be empty).
    fn feed(&mut self, chunk: &[u8]) -> String {
        if self.end.is_some() {
            return String::new();
        }
        self.pending.extend_from_slice(chunk);
        let Some(last_newline) = self.pending.iter().rposition(|b| *b == b'\n') else {
            return String::new();
        };
        let rest = self.pending.split_off(last_newline + 1);
        let complete = std::mem::replace(&mut self.pending, rest);
        self.translate(&complete)
    }

    /// Upstream closed, or broke with `read_error`. If no terminal event has
    /// arrived, the client is told with an error frame.
    fn finish(&mut self, read_error: Option<String>) -> String {
        let mut output = String::new();
        if self.end.is_none() && !self.pending.is_empty() {
            let rest = std::mem::take(&mut self.pending);
            output = self.translate(&rest);
        }
        if self.end.is_none() {
            let failure = UpstreamFailure::Cut { detail: read_error };
            error!("{}", failure.message());
            output.push_str(&failure.sse_frame());
            self.end = Some(StreamEnd::Failed);
        }
        output
    }

    fn translate(&mut self, complete_lines: &[u8]) -> String {
        let translation = translate_stream_chunk(
            complete_lines,
            &self.resp_id,
            &self.model,
            self.saw_tool_call,
            self.saw_function_arg_delta,
            self.include_usage,
        );
        self.saw_tool_call |= translation.saw_tool_call;
        self.saw_function_arg_delta |= translation.saw_function_arg_delta;
        if translation.end.is_some() {
            self.end = translation.end;
        }
        translation.output
    }
}

struct StreamTranslation {
    output: String,
    /// Set by the terminal event; nothing after it is translated.
    end: Option<StreamEnd>,
    saw_tool_call: bool,
    saw_function_arg_delta: bool,
}

fn translate_stream_chunk(
    chunk: &[u8],
    resp_id: &str,
    model: &str,
    saw_tool_call_before: bool,
    saw_function_arg_delta_before: bool,
    stream_include_usage: bool,
) -> StreamTranslation {
    let raw = String::from_utf8_lossy(chunk);
    let mut output = String::new();
    let mut end: Option<StreamEnd> = None;
    let mut saw_tool_call = false;
    let mut saw_function_arg_delta = false;
    let mut tool_call_seen = saw_tool_call_before;
    let mut arg_delta_seen = saw_function_arg_delta_before;

    for line in raw.lines() {
        if end.is_some() {
            break;
        }
        let line = line.trim();
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                // Not a terminal event: `[DONE]` is sent to the client only after
                // `response.completed` / `response.incomplete`, by `final_stream_chunk`.
                continue;
            }

            let event: Value = match serde_json::from_str(data) {
                Ok(v) => v,
                Err(e) => {
                    debug!("Failed to parse SSE event: {e}");
                    continue;
                }
            };

            let event_type = event["type"].as_str().unwrap_or("");

            match event_type {
                "response.created" => {
                    let chunk = ChatCompletionChunk {
                        id: resp_id.to_string(),
                        object: "chat.completion.chunk",
                        created: now_epoch(),
                        model: model.to_string(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: Delta {
                                role: Some("assistant".into()),
                                content: None,
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    output.push_str(&format!(
                        "data: {}\n\n",
                        serde_json::to_string(&chunk).unwrap_or_default()
                    ));
                }
                "response.output_item.added" => {
                    let item = &event["item"];
                    if item["type"].as_str() == Some("function_call") {
                        saw_tool_call = true;
                        tool_call_seen = true;
                        let fname = item["name"].as_str().unwrap_or("");
                        let fid = item
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .or_else(|| item["id"].as_str())
                            .unwrap_or("");
                        let chunk = ChatCompletionChunk {
                            id: resp_id.to_string(),
                            object: "chat.completion.chunk",
                            created: now_epoch(),
                            model: model.to_string(),
                            choices: vec![ChunkChoice {
                                index: 0,
                                delta: Delta {
                                    role: None,
                                    content: None,
                                    tool_calls: Some(vec![DeltaToolCall {
                                        index: 0,
                                        id: Some(fid.to_string()),
                                        call_type: Some("function".into()),
                                        function: Some(DeltaFunction {
                                            name: Some(fname.to_string()),
                                            arguments: Some(String::new()),
                                        }),
                                    }]),
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        output.push_str(&format!(
                            "data: {}\n\n",
                            serde_json::to_string(&chunk).unwrap_or_default()
                        ));
                    }
                }
                "response.output_text.delta" => {
                    let text = event["delta"].as_str().unwrap_or("");
                    let chunk = ChatCompletionChunk {
                        id: resp_id.to_string(),
                        object: "chat.completion.chunk",
                        created: now_epoch(),
                        model: model.to_string(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: Delta {
                                role: None,
                                content: Some(text.to_string()),
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    output.push_str(&format!(
                        "data: {}\n\n",
                        serde_json::to_string(&chunk).unwrap_or_default()
                    ));
                }
                "response.function_call_arguments.delta" => {
                    saw_tool_call = true;
                    tool_call_seen = true;
                    saw_function_arg_delta = true;
                    arg_delta_seen = true;
                    let delta_args = event["delta"].as_str().unwrap_or("");
                    let chunk = ChatCompletionChunk {
                        id: resp_id.to_string(),
                        object: "chat.completion.chunk",
                        created: now_epoch(),
                        model: model.to_string(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: Delta {
                                role: None,
                                content: None,
                                tool_calls: Some(vec![DeltaToolCall {
                                    index: 0,
                                    id: None,
                                    call_type: Some("function".into()),
                                    function: Some(DeltaFunction {
                                        name: None,
                                        arguments: Some(delta_args.to_string()),
                                    }),
                                }]),
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    output.push_str(&format!(
                        "data: {}\n\n",
                        serde_json::to_string(&chunk).unwrap_or_default()
                    ));
                }
                "response.output_item.done" => {
                    // A function call item finished — check if it's a function_call
                    let item = &event["item"];
                    if item["type"].as_str() == Some("function_call") {
                        saw_tool_call = true;
                        tool_call_seen = true;
                        if arg_delta_seen {
                            continue;
                        }
                        let fname = item["name"].as_str().unwrap_or("");
                        let fid = item
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .or_else(|| item["id"].as_str())
                            .unwrap_or("");
                        let fargs = item["arguments"].as_str().unwrap_or("");
                        let chunk = ChatCompletionChunk {
                            id: resp_id.to_string(),
                            object: "chat.completion.chunk",
                            created: now_epoch(),
                            model: model.to_string(),
                            choices: vec![ChunkChoice {
                                index: 0,
                                delta: Delta {
                                    role: None,
                                    content: None,
                                    tool_calls: Some(vec![DeltaToolCall {
                                        index: 0,
                                        id: Some(fid.to_string()),
                                        call_type: Some("function".into()),
                                        function: Some(DeltaFunction {
                                            name: Some(fname.to_string()),
                                            arguments: Some(fargs.to_string()),
                                        }),
                                    }]),
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        output.push_str(&format!(
                            "data: {}\n\n",
                            serde_json::to_string(&chunk).unwrap_or_default()
                        ));
                    }
                }
                "response.completed" => {
                    end = Some(StreamEnd::Clean);
                    let usage = event.get("response").and_then(|r| r.get("usage"));
                    let finish_reason = if tool_call_seen { "tool_calls" } else { "stop" };
                    output.push_str(&final_stream_chunk(
                        resp_id,
                        model,
                        usage,
                        finish_reason,
                        stream_include_usage,
                    ));
                }
                "response.incomplete" => {
                    // A truncated answer is still an answer (the OpenAI API ends
                    // such a stream normally, with `length` or `content_filter`).
                    end = Some(StreamEnd::Clean);
                    let usage = event.get("response").and_then(|r| r.get("usage"));
                    output.push_str(&final_stream_chunk(
                        resp_id,
                        model,
                        usage,
                        incomplete_finish_reason(&event),
                        stream_include_usage,
                    ));
                }
                "response.failed" | "error" => {
                    let failure = UpstreamFailure::from_event(event_type, &event);
                    error!("{}", failure.message());
                    end = Some(StreamEnd::Failed);
                    output.push_str(&failure.sse_frame());
                }
                _ => {
                    // Forward unknown events as-is (helps debugging).
                    debug!("Unhandled SSE event type: {event_type}");
                }
            }
        }
    }

    StreamTranslation {
        output,
        end,
        saw_tool_call,
        saw_function_arg_delta,
    }
}

fn final_stream_chunk(
    resp_id: &str,
    model: &str,
    usage: Option<&Value>,
    finish_reason: &str,
    stream_include_usage: bool,
) -> String {
    let usage_obj = measured_usage(usage);

    let finish_chunk = ChatCompletionChunk {
        id: resp_id.to_string(),
        object: "chat.completion.chunk",
        created: now_epoch(),
        model: model.to_string(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: Delta::default(),
            finish_reason: Some(finish_reason.into()),
        }],
        usage: None,
    };

    // If stream_options.include_usage is true, emit a separate final chunk with usage.
    // When upstream reported none there is no usage chunk at all: its absence says
    // "not known", which a zero-filled or empty one would not.
    if stream_include_usage && usage_obj.is_none() {
        warn!("Upstream ended the response without usage; sending no usage chunk");
    }
    if stream_include_usage && usage_obj.is_some() {
        let usage_chunk = ChatCompletionChunk {
            id: resp_id.to_string(),
            object: "chat.completion.chunk",
            created: now_epoch(),
            model: model.to_string(),
            choices: vec![],
            usage: usage_obj,
        };
        format!(
            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            serde_json::to_string(&finish_chunk).unwrap_or_default(),
            serde_json::to_string(&usage_chunk).unwrap_or_default(),
        )
    } else {
        format!(
            "data: {}\n\ndata: [DONE]\n\n",
            serde_json::to_string(&finish_chunk).unwrap_or_default(),
        )
    }
}

// ── Non-streaming translation ─────────────────────────────────────────────

/// Collect the SSE stream from upstream into a single chat completion response.
async fn handle_non_streaming(upstream: reqwest::Response, resp_id: &str, model: &str) -> Response {
    let status = upstream.status();
    if !status.is_success() {
        let body = upstream.text().await.unwrap_or_default();
        error!("Upstream error ({status}): {body}");
        return (
            status,
            Json(serde_json::json!({"error": {"message": body}})),
        )
            .into_response();
    }

    // Read chunk by chunk so a connection that breaks keeps what did arrive:
    // if the terminal event is already in hand, the answer is whole.
    let mut raw: Vec<u8> = Vec::new();
    let mut read_error: Option<String> = None;
    let mut body = upstream.bytes_stream();
    while let Some(chunk) = body.next().await {
        match chunk {
            Ok(bytes) => raw.extend_from_slice(&bytes),
            Err(e) => {
                error!("Upstream stream error: {e}");
                read_error = Some(e.to_string());
                break;
            }
        }
    }

    non_streaming_response(&String::from_utf8_lossy(&raw), read_error, resp_id, model)
}

/// The reply for a collected upstream stream: the completion, or an error
/// (see `UpstreamFailure::status`) when upstream failed or the stream ended
/// without a terminal event.
fn non_streaming_response(
    text: &str,
    read_error: Option<String>,
    resp_id: &str,
    model: &str,
) -> Response {
    let collected = match collect_chat_completion(text) {
        Ok(collected) => collected,
        Err(UpstreamFailure::Cut { .. }) => {
            let failure = UpstreamFailure::Cut { detail: read_error };
            error!("{}", failure.message());
            return failure.into_response();
        }
        Err(failure) => {
            error!("{}", failure.message());
            return failure.into_response();
        }
    };

    if collected.usage.is_none() {
        // The answer is real and was paid for, so it is returned; its cost is
        // not known, so `usage` is left out rather than reported as zero.
        warn!("Upstream ended the response without usage; replying without a usage object");
    }

    let response = ChatCompletionResponse {
        id: resp_id.to_string(),
        object: "chat.completion",
        created: now_epoch(),
        model: model.to_string(),
        choices: vec![CompletionChoice {
            index: 0,
            message: ResponseMessage {
                role: "assistant".into(),
                content: if collected.content.is_empty() {
                    None
                } else {
                    Some(collected.content)
                },
                tool_calls: if collected.tool_calls.is_empty() {
                    None
                } else {
                    Some(collected.tool_calls)
                },
            },
            finish_reason: collected.finish_reason.to_string(),
        }],
        usage: collected.usage,
    };

    Json(response).into_response()
}

/// What a whole upstream stream amounted to.
#[derive(Debug)]
struct CollectedCompletion {
    content: String,
    tool_calls: Vec<ToolCallResponse>,
    finish_reason: &'static str,
    /// `None` when the terminal event carried no usage.
    usage: Option<Usage>,
}

/// Fold upstream Responses SSE text into one completion.
///
/// Only a terminal event makes an answer: `response.completed`, or
/// `response.incomplete` (a truncated answer, `length` / `content_filter`).
/// `response.failed`, an `error` event, and a stream with no terminal event at
/// all are failures, whatever text arrived before them.
fn collect_chat_completion(text: &str) -> Result<CollectedCompletion, UpstreamFailure> {
    let mut content_text = String::new();
    let mut tool_calls_resp: Vec<ToolCallResponse> = Vec::new();

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        let data = match line.strip_prefix("data: ") {
            Some(d) => d.trim(),
            None => continue,
        };
        if data == "[DONE]" {
            continue;
        }

        let event: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => continue,
        };

        let event_type = event["type"].as_str().unwrap_or("");

        match event_type {
            "response.output_text.delta" => {
                if let Some(delta) = event["delta"].as_str() {
                    content_text.push_str(delta);
                }
            }
            "response.output_item.added" => {
                let item = &event["item"];
                if item["type"].as_str() == Some("function_call") {
                    let id = item
                        .get("call_id")
                        .and_then(|v| v.as_str())
                        .or_else(|| item["id"].as_str())
                        .unwrap_or("")
                        .to_string();
                    let name = item["name"].as_str().unwrap_or("").to_string();
                    tool_calls_resp.push(ToolCallResponse {
                        id,
                        call_type: "function".into(),
                        function: FunctionResponse {
                            name,
                            arguments: String::new(),
                        },
                    });
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(tc) = tool_calls_resp.last_mut() {
                    if let Some(delta) = event["delta"].as_str() {
                        tc.function.arguments.push_str(delta);
                    }
                }
            }
            "response.output_item.done" => {
                let item = &event["item"];
                if item["type"].as_str() == Some("function_call") {
                    let id = item
                        .get("call_id")
                        .and_then(|v| v.as_str())
                        .or_else(|| item["id"].as_str())
                        .unwrap_or("");
                    // If we already have partial args from deltas, keep them.
                    // Otherwise use the full args from this done event.
                    if let Some(tc) = tool_calls_resp.iter_mut().find(|t| t.id == id) {
                        if tc.function.arguments.is_empty() {
                            tc.function.arguments =
                                item["arguments"].as_str().unwrap_or("").to_string();
                        }
                    }
                }
            }
            "response.completed" | "response.incomplete" => {
                let finish_reason = if event_type == "response.incomplete" {
                    incomplete_finish_reason(&event)
                } else if !tool_calls_resp.is_empty() {
                    "tool_calls"
                } else {
                    "stop"
                };
                return Ok(CollectedCompletion {
                    content: content_text,
                    tool_calls: tool_calls_resp,
                    finish_reason,
                    usage: measured_usage(event.get("response").and_then(|r| r.get("usage"))),
                });
            }
            "response.failed" | "error" => {
                return Err(UpstreamFailure::from_event(event_type, &event));
            }
            _ => {}
        }
    }

    Err(UpstreamFailure::Cut { detail: None })
}

// ── helpers ───────────────────────────────────────────────────────────────

async fn load_and_refresh_auth() -> Result<Vec<crate::auth::AuthTokens>, String> {
    crate::auth::load_and_refresh_auth_candidates().await
}

fn uuid_short() -> String {
    let mut bytes = [0u8; 8];
    rand::RngCore::fill_bytes(&mut rand::thread_rng(), &mut bytes);
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

fn now_epoch() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(messages: Vec<ChatMessage>) -> ChatRequest {
        ChatRequest {
            model: "gpt-5.5".to_string(),
            messages,
            stream: true,
            temperature: None,
            top_p: None,
            max_tokens: None,
            max_completion_tokens: None,
            stop: None,
            n: None,
            stream_options: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            reasoning_effort: None,
            frequency_penalty: None,
            presence_penalty: None,
            logprobs: None,
            response_format: None,
            seed: None,
            user: None,
            service_tier: None,
        }
    }

    fn message(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: Some(Value::String(content.to_string())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    fn assistant_tool_call_message(content: Option<&str>) -> ChatMessage {
        ChatMessage {
            role: "assistant".to_string(),
            content: content.map(|s| Value::String(s.to_string())),
            tool_calls: Some(vec![ToolCall {
                id: "call_123".to_string(),
                call_type: Some("function".to_string()),
                function: FunctionCall {
                    name: "lookup".to_string(),
                    arguments: r#"{"query":"status"}"#.to_string(),
                },
            }]),
            tool_call_id: None,
            name: None,
        }
    }

    #[test]
    fn chat_translation_always_includes_instructions() {
        let body = build_responses_body(&request(vec![message("user", "hello")]));

        assert_eq!(body["instructions"], Value::String(String::new()));
        assert_eq!(body["input"][0]["role"], "user");
    }

    #[test]
    fn chat_translation_uses_system_message_as_instructions() {
        let body = build_responses_body(&request(vec![
            message("system", "be direct"),
            message("user", "hello"),
        ]));

        assert_eq!(body["instructions"], "be direct");
        assert_eq!(body["input"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn chat_translation_uses_developer_message_as_instructions() {
        let body = build_responses_body(&request(vec![
            message("developer", "follow the repo instructions"),
            message("user", "hello"),
        ]));

        assert_eq!(body["instructions"], "follow the repo instructions");
        assert_eq!(body["input"].as_array().unwrap().len(), 1);
        assert_eq!(body["input"][0]["content"][0]["text"], "hello");
    }

    #[test]
    fn chat_translation_omits_unsupported_token_caps() {
        let mut req = request(vec![message("user", "title this")]);
        req.max_tokens = Some(12);
        req.max_completion_tokens = Some(8);

        let body = build_responses_body(&req);

        assert!(body.get("max_output_tokens").is_none());
    }

    #[test]
    fn chat_translation_omits_unsupported_sampling_params() {
        let mut req = request(vec![message("user", "title this")]);
        req.temperature = Some(0.1);
        req.top_p = Some(0.2);

        let body = build_responses_body(&req);

        assert!(body.get("temperature").is_none());
        assert!(body.get("top_p").is_none());
    }

    #[test]
    fn chat_translation_puts_assistant_tool_calls_at_top_level() {
        let body = build_responses_body(&request(vec![
            message("user", "check status"),
            assistant_tool_call_message(Some("I will check.")),
            ChatMessage {
                role: "tool".to_string(),
                content: Some(Value::String(r#"{"status":"ok"}"#.to_string())),
                tool_calls: None,
                tool_call_id: Some("call_123".to_string()),
                name: None,
            },
        ]));

        assert_eq!(body["input"][1]["type"], "message");
        assert_eq!(body["input"][1]["content"][0]["type"], "output_text");
        assert_eq!(body["input"][2]["type"], "function_call");
        assert_eq!(body["input"][2]["call_id"], "call_123");
        assert!(body["input"][2].get("content").is_none());
        assert_eq!(body["input"][3]["type"], "function_call_output");
    }

    #[test]
    fn chat_translation_omits_empty_assistant_message_for_tool_only_turn() {
        let body = build_responses_body(&request(vec![
            message("user", "check status"),
            assistant_tool_call_message(None),
        ]));

        assert_eq!(body["input"].as_array().unwrap().len(), 2);
        assert_eq!(body["input"][1]["type"], "function_call");
    }

    #[test]
    fn usage_translation_carries_prompt_cache_hits() {
        let upstream = serde_json::json!({
            "input_tokens": 29741,
            "input_tokens_details": {"cached_tokens": 29440, "cache_write_tokens": 0},
            "output_tokens": 15
        });

        let usage = usage_from_upstream(&upstream);

        assert_eq!(usage.prompt_tokens, 29741);
        assert_eq!(usage.completion_tokens, 15);
        assert_eq!(usage.total_tokens, 29756);
        assert_eq!(
            usage.prompt_tokens_details,
            Some(PromptTokensDetails {
                cached_tokens: 29440
            })
        );
    }

    #[test]
    fn usage_translation_reports_a_measured_zero_as_zero() {
        let upstream = serde_json::json!({
            "input_tokens": 1200,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 4
        });

        let usage = usage_from_upstream(&upstream);

        assert_eq!(
            usage.prompt_tokens_details,
            Some(PromptTokensDetails { cached_tokens: 0 })
        );
    }

    #[test]
    fn usage_translation_omits_details_when_upstream_is_silent() {
        // No cache information at all must stay absent, not become a fabricated zero.
        let upstream = serde_json::json!({"input_tokens": 10, "output_tokens": 2});

        let usage = usage_from_upstream(&upstream);

        assert_eq!(usage.prompt_tokens_details, None);
        let encoded = serde_json::to_value(&usage).expect("serializes");
        assert!(encoded.get("prompt_tokens_details").is_none());
    }

    // ── An upstream stream that does not complete (2026-12-22) ─────────────

    const USAGE: &str = r#""usage":{"input_tokens":120,"output_tokens":8,"input_tokens_details":{"cached_tokens":100}}"#;

    fn sse(events: &[String]) -> String {
        events.iter().map(|e| format!("data: {e}\n\n")).collect()
    }

    fn text_delta(text: &str) -> String {
        serde_json::json!({"type": "response.output_text.delta", "delta": text}).to_string()
    }

    fn created() -> String {
        r#"{"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}"#
            .to_string()
    }

    fn completed() -> String {
        format!(
            r#"{{"type":"response.completed","response":{{"id":"resp_1","status":"completed",{USAGE}}}}}"#
        )
    }

    fn incomplete(reason: &str, with_usage: bool) -> String {
        let usage = if with_usage {
            format!(",{USAGE}")
        } else {
            r#","usage":null"#.to_string()
        };
        format!(
            r#"{{"type":"response.incomplete","response":{{"id":"resp_1","status":"incomplete","incomplete_details":{{"reason":"{reason}"}}{usage}}}}}"#
        )
    }

    fn failed() -> String {
        r#"{"type":"response.failed","response":{"id":"resp_1","status":"failed","error":{"code":"server_error","message":"The model overloaded"},"usage":null}}"#.to_string()
    }

    async fn reply(text: &str, read_error: Option<&str>) -> (StatusCode, Value) {
        let response = non_streaming_response(
            text,
            read_error.map(str::to_string),
            "chatcmpl-1",
            "gpt-5.5",
        );
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        (status, serde_json::from_slice(&body).expect("json body"))
    }

    /// Every `data:` payload of a translated stream, in order.
    fn frames(output: &str) -> Vec<String> {
        output
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(str::to_string)
            .collect()
    }

    fn run_stream(chunks: &[&[u8]], include_usage: bool) -> (String, Option<StreamEnd>) {
        let mut state = ChatStream::new("chatcmpl-1", "gpt-5.5", include_usage);
        let mut output = String::new();
        for chunk in chunks {
            output.push_str(&state.feed(chunk));
        }
        output.push_str(&state.finish(None));
        (output, state.end)
    }

    #[tokio::test]
    async fn non_streamed_completed_reply_carries_the_measured_usage() {
        let text = sse(&[created(), text_delta("hel"), text_delta("lo"), completed()]);

        let (status, body) = reply(&text, None).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["message"]["content"], "hello");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["prompt_tokens"], 120);
        assert_eq!(body["usage"]["completion_tokens"], 8);
        assert_eq!(body["usage"]["total_tokens"], 128);
        assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 100);
    }

    #[tokio::test]
    async fn non_streamed_cut_stream_is_a_502_not_a_zero_usage_200() {
        // The 2026-12-22 case: text arrived, then the stream simply ended.
        let text = sse(&[created(), text_delta("partial ans")]);

        let (status, body) = reply(&text, None).await;

        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_eq!(body["error"]["type"], "upstream_stream_cut");
        assert_eq!(body["error"]["code"], "upstream_stream_cut");
        assert!(body["error"]["message"]
            .as_str()
            .expect("message")
            .contains("ended before the response completed"));
        assert!(body.get("usage").is_none());
        assert!(body.get("choices").is_none());
    }

    #[tokio::test]
    async fn non_streamed_empty_or_broken_body_is_a_502_naming_the_read_error() {
        let (status, body) = reply("", Some("connection reset by peer")).await;

        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_eq!(body["error"]["type"], "upstream_stream_cut");
        assert!(body["error"]["message"]
            .as_str()
            .expect("message")
            .ends_with(": connection reset by peer"));
    }

    #[tokio::test]
    async fn non_streamed_break_after_the_terminal_event_keeps_the_answer() {
        let text = sse(&[text_delta("hello"), completed()]);

        let (status, body) = reply(&text, Some("connection reset by peer")).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["usage"]["total_tokens"], 128);
    }

    #[tokio::test]
    async fn non_streamed_failed_response_is_a_502_with_the_upstream_reason() {
        let text = sse(&[created(), text_delta("partial"), failed()]);

        let (status, body) = reply(&text, None).await;

        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_eq!(body["error"]["type"], "upstream_response_failed");
        assert_eq!(body["error"]["code"], "server_error");
        assert_eq!(
            body["error"]["message"],
            "Upstream response failed (server_error): The model overloaded"
        );
        assert!(body["error"]["param"].is_null());
        assert!(body.get("usage").is_none());
    }

    #[tokio::test]
    async fn non_streamed_error_event_is_a_502() {
        let text = sse(&[
            created(),
            r#"{"type":"error","code":"server_is_overloaded","message":"Try again"}"#.to_string(),
        ]);

        let (status, body) = reply(&text, None).await;

        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_eq!(body["error"]["code"], "server_is_overloaded");
        assert_eq!(body["error"]["type"], "upstream_response_failed");
    }

    fn failed_with(code: &str) -> String {
        format!(
            r#"{{"type":"response.failed","response":{{"id":"resp_1","status":"failed","error":{{"code":"{code}","message":"no"}},"usage":null}}}}"#
        )
    }

    #[tokio::test]
    async fn non_streamed_failure_the_request_itself_caused_is_a_400_not_a_502() {
        // A 502 is resent by clients; the same request fails the same way each time.
        for code in ["context_length_exceeded", "invalid_prompt"] {
            let text = sse(&[created(), failed_with(code)]);

            let (status, body) = reply(&text, None).await;

            assert_eq!(status, StatusCode::BAD_REQUEST, "{code}");
            assert_eq!(body["error"]["code"], code);
            assert_eq!(body["error"]["type"], "upstream_response_failed");
            assert!(body.get("usage").is_none());
        }
    }

    #[tokio::test]
    async fn non_streamed_rate_or_quota_failure_is_a_429() {
        // The status the same refusal has when upstream gives it before the stream.
        let as_failed = sse(&[created(), failed_with("insufficient_quota")]);
        let as_error = sse(&[
            created(),
            r#"{"type":"error","code":"rate_limit_exceeded","message":"Slow down"}"#.to_string(),
        ]);

        let (failed_status, failed_body) = reply(&as_failed, None).await;
        let (error_status, error_body) = reply(&as_error, None).await;

        assert_eq!(failed_status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(failed_body["error"]["code"], "insufficient_quota");
        assert_eq!(error_status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(error_body["error"]["code"], "rate_limit_exceeded");
    }

    // ── Tool calls, and bytes that arrive in any split ─────────────────────

    /// A tool call whose arguments arrive as deltas, after some text.
    fn tool_call_events() -> Vec<String> {
        vec![
            created(),
            text_delta("naïve — 你好"),
            r#"{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":""}}"#.to_string(),
            r#"{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"q\":"}"#.to_string(),
            r#"{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"\"é\"}"}"#.to_string(),
            r#"{"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{\"q\":\"é\"}"}}"#.to_string(),
            completed(),
        ]
    }

    /// A tool call that arrives whole, with no argument deltas.
    fn tool_call_done_only_events() -> Vec<String> {
        vec![
            created(),
            r#"{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":""}}"#.to_string(),
            r#"{"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{\"q\":\"é\"}"}}"#.to_string(),
            completed(),
        ]
    }

    #[tokio::test]
    async fn non_streamed_tool_call_answer_carries_the_call_and_its_arguments() {
        for events in [tool_call_events(), tool_call_done_only_events()] {
            let (status, body) = reply(&sse(&events), None).await;

            assert_eq!(status, StatusCode::OK);
            let choice = &body["choices"][0];
            assert_eq!(choice["finish_reason"], "tool_calls");
            let call = &choice["message"]["tool_calls"][0];
            assert_eq!(call["id"], "call_1");
            assert_eq!(call["type"], "function");
            assert_eq!(call["function"]["name"], "lookup");
            assert_eq!(call["function"]["arguments"], r#"{"q":"é"}"#);
            assert_eq!(body["usage"]["total_tokens"], 128);
        }
    }

    /// The translated frames without `created`, which is the wall clock.
    fn frames_without_clock(output: &str) -> Vec<Value> {
        frames(output)
            .iter()
            .map(|frame| {
                let mut value: Value =
                    serde_json::from_str(frame).unwrap_or_else(|_| Value::String(frame.clone()));
                if let Some(object) = value.as_object_mut() {
                    object.remove("created");
                }
                value
            })
            .collect()
    }

    #[test]
    fn streamed_tool_call_answer_finishes_with_tool_calls() {
        for events in [tool_call_events(), tool_call_done_only_events()] {
            let (output, end) = run_stream(&[sse(&events).as_bytes()], true);

            let frames = frames_without_clock(&output);
            assert_eq!(end, Some(StreamEnd::Clean));
            let calls: Vec<&Value> = frames
                .iter()
                .filter(|f| f["choices"][0]["delta"]["tool_calls"].is_array())
                .map(|f| &f["choices"][0]["delta"]["tool_calls"][0])
                .collect();
            assert_eq!(calls[0]["id"], "call_1");
            assert_eq!(calls[0]["function"]["name"], "lookup");
            let arguments: String = calls
                .iter()
                .filter_map(|c| c["function"]["arguments"].as_str())
                .collect();
            assert_eq!(arguments, r#"{"q":"é"}"#);
            assert_eq!(frames[frames.len() - 1], Value::String("[DONE]".into()));
            assert_eq!(frames[frames.len() - 2]["usage"]["total_tokens"], 128);
            assert_eq!(
                frames[frames.len() - 3]["choices"][0]["finish_reason"],
                "tool_calls"
            );
        }
    }

    #[test]
    fn streamed_output_is_the_same_wherever_the_bytes_are_split() {
        for events in [tool_call_events(), tool_call_done_only_events()] {
            for text in [sse(&events), sse(&events).replace('\n', "\r\n")] {
                let bytes = text.as_bytes();
                let (whole, whole_end) = run_stream(&[bytes], true);
                let whole = frames_without_clock(&whole);
                assert_eq!(whole_end, Some(StreamEnd::Clean));

                for cut in 1..bytes.len() {
                    let (split, end) = run_stream(&[&bytes[..cut], &bytes[cut..]], true);
                    assert_eq!(end, Some(StreamEnd::Clean), "cut at {cut}");
                    assert_eq!(frames_without_clock(&split), whole, "cut at {cut}");
                }

                let single: Vec<&[u8]> = bytes.chunks(1).collect();
                let (split, end) = run_stream(&single, true);
                assert_eq!(end, Some(StreamEnd::Clean));
                assert_eq!(frames_without_clock(&split), whole);
            }
        }
    }

    #[tokio::test]
    async fn non_streamed_incomplete_is_a_truncated_answer_with_its_usage() {
        let text = sse(&[
            text_delta("half an ans"),
            incomplete("max_output_tokens", true),
        ]);

        let (status, body) = reply(&text, None).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["message"]["content"], "half an ans");
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert_eq!(body["usage"]["total_tokens"], 128);
    }

    #[tokio::test]
    async fn non_streamed_incomplete_for_content_filter_says_so() {
        let text = sse(&[text_delta("half"), incomplete("content_filter", true)]);

        let (_, body) = reply(&text, None).await;

        assert_eq!(body["choices"][0]["finish_reason"], "content_filter");
    }

    #[tokio::test]
    async fn non_streamed_answer_without_usage_omits_usage_instead_of_zeros() {
        let text = sse(&[text_delta("half"), incomplete("max_output_tokens", false)]);

        let (status, body) = reply(&text, None).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert!(
            body.get("usage").is_none(),
            "usage must be absent, not zero"
        );
    }

    #[test]
    fn usage_that_upstream_did_not_measure_is_not_usage() {
        assert_eq!(measured_usage(None), None);
        assert_eq!(measured_usage(Some(&Value::Null)), None);
        assert_eq!(measured_usage(Some(&serde_json::json!({}))), None);
        // A zero upstream did report is passed on as measured.
        let zero = serde_json::json!({"input_tokens": 0, "output_tokens": 0});
        assert_eq!(
            measured_usage(Some(&zero)).expect("measured").total_tokens,
            0
        );
    }

    #[test]
    fn streamed_completed_ends_with_usage_then_done() {
        let text = sse(&[created(), text_delta("hello"), completed()]);

        let (output, end) = run_stream(&[text.as_bytes()], true);

        let frames = frames(&output);
        assert_eq!(end, Some(StreamEnd::Clean));
        assert_eq!(frames.last().map(String::as_str), Some("[DONE]"));
        let usage: Value = serde_json::from_str(&frames[frames.len() - 2]).expect("usage chunk");
        assert_eq!(usage["usage"]["total_tokens"], 128);
        assert_eq!(usage["choices"], serde_json::json!([]));
        let finish: Value = serde_json::from_str(&frames[frames.len() - 3]).expect("finish chunk");
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn streamed_terminal_event_split_across_chunks_is_still_read() {
        // `response.completed` is large; it does not arrive in one network chunk.
        let text = sse(&[text_delta("hello"), completed()]);
        let bytes = text.as_bytes();
        let cut = bytes.len() - 40;

        let (output, end) = run_stream(&[&bytes[..cut], &bytes[cut..]], true);

        let frames = frames(&output);
        assert_eq!(end, Some(StreamEnd::Clean));
        assert_eq!(frames.last().map(String::as_str), Some("[DONE]"));
        let usage: Value = serde_json::from_str(&frames[frames.len() - 2]).expect("usage chunk");
        assert_eq!(usage["usage"]["prompt_tokens"], 120);
    }

    #[test]
    fn streamed_cut_stream_ends_with_an_error_frame_and_no_done() {
        let text = sse(&[created(), text_delta("partial ans")]);

        let (output, end) = run_stream(&[text.as_bytes()], true);

        let frames = frames(&output);
        assert_eq!(end, Some(StreamEnd::Failed));
        assert!(!output.contains("[DONE]"));
        assert!(!output.contains("finish_reason\":\"stop"));
        let last: Value = serde_json::from_str(frames.last().expect("a frame")).expect("json");
        assert_eq!(last["error"]["type"], "upstream_stream_cut");
        assert!(last.get("usage").is_none());
    }

    #[test]
    fn streamed_upstream_done_without_a_terminal_event_is_still_a_cut() {
        let mut text = sse(&[text_delta("partial")]);
        text.push_str("data: [DONE]\n\n");

        let (output, end) = run_stream(&[text.as_bytes()], false);

        assert_eq!(end, Some(StreamEnd::Failed));
        assert!(!output.contains("[DONE]"));
        assert!(output.contains("upstream_stream_cut"));
    }

    #[test]
    fn streamed_failed_response_ends_with_an_error_frame_and_no_done() {
        let text = sse(&[created(), text_delta("partial"), failed(), completed()]);

        let (output, end) = run_stream(&[text.as_bytes()], true);

        let frames = frames(&output);
        assert_eq!(end, Some(StreamEnd::Failed));
        assert!(!output.contains("[DONE]"));
        let last: Value = serde_json::from_str(frames.last().expect("a frame")).expect("json");
        assert_eq!(last["error"]["code"], "server_error");
        assert_eq!(last["error"]["type"], "upstream_response_failed");
    }

    #[test]
    fn streamed_incomplete_finishes_with_length_and_usage() {
        let text = sse(&[text_delta("half"), incomplete("max_output_tokens", true)]);

        let (output, end) = run_stream(&[text.as_bytes()], true);

        let frames = frames(&output);
        assert_eq!(end, Some(StreamEnd::Clean));
        assert_eq!(frames.last().map(String::as_str), Some("[DONE]"));
        let usage: Value = serde_json::from_str(&frames[frames.len() - 2]).expect("usage chunk");
        assert_eq!(usage["usage"]["total_tokens"], 128);
        let finish: Value = serde_json::from_str(&frames[frames.len() - 3]).expect("finish chunk");
        assert_eq!(finish["choices"][0]["finish_reason"], "length");
    }

    #[test]
    fn streamed_answer_without_usage_sends_no_usage_chunk() {
        let text = sse(&[text_delta("half"), incomplete("content_filter", false)]);

        let (output, end) = run_stream(&[text.as_bytes()], true);

        let frames = frames(&output);
        assert_eq!(end, Some(StreamEnd::Clean));
        assert_eq!(frames.last().map(String::as_str), Some("[DONE]"));
        let finish: Value = serde_json::from_str(&frames[frames.len() - 2]).expect("finish chunk");
        assert_eq!(finish["choices"][0]["finish_reason"], "content_filter");
        assert!(!output.contains("\"usage\""));
    }

    /// The translated stream as an HTTP client sees it: every byte received,
    /// and whether the transfer ended in an error.
    async fn over_http(upstream: Vec<Result<Bytes, std::io::Error>>) -> (String, bool) {
        let upstream = std::sync::Arc::new(std::sync::Mutex::new(Some(upstream)));
        let app = axum::Router::new().route(
            "/chat",
            axum::routing::get(move || {
                let upstream = upstream.clone();
                async move {
                    let items = upstream.lock().expect("lock").take().expect("one request");
                    let state = ChatStream::new("chatcmpl-1", "gpt-5.5", true);
                    Body::from_stream(chat_sse_stream(futures::stream::iter(items), state))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("serve");
        });

        let response = reqwest::get(format!("http://{addr}/chat"))
            .await
            .expect("headers");
        let mut body = response.bytes_stream();
        let mut received = Vec::new();
        let mut transfer_failed = false;
        while let Some(chunk) = body.next().await {
            match chunk {
                Ok(bytes) => received.extend_from_slice(&bytes),
                Err(_) => {
                    transfer_failed = true;
                    break;
                }
            }
        }
        (
            String::from_utf8_lossy(&received).into_owned(),
            transfer_failed,
        )
    }

    #[tokio::test]
    async fn a_completed_stream_closes_cleanly_over_http() {
        let text = sse(&[created(), text_delta("hello"), completed()]);

        let (received, transfer_failed) = over_http(vec![Ok(Bytes::from(text))]).await;

        assert!(!transfer_failed);
        assert!(received.ends_with("data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn a_cut_stream_reaches_the_client_as_an_error_frame_and_an_aborted_transfer() {
        let text = sse(&[created(), text_delta("partial ans")]);

        let (received, transfer_failed) = over_http(vec![Ok(Bytes::from(text))]).await;

        assert!(received.contains("partial ans"));
        assert!(received.contains("upstream_stream_cut"), "{received}");
        assert!(!received.contains("[DONE]"));
        assert!(transfer_failed, "the transfer must not end cleanly");
    }

    #[tokio::test]
    async fn a_broken_upstream_connection_names_the_error_and_aborts() {
        let text = sse(&[created(), text_delta("partial ans")]);

        let (received, transfer_failed) = over_http(vec![
            Ok(Bytes::from(text)),
            Err(std::io::Error::other("connection reset by peer")),
        ])
        .await;

        assert!(received.contains("connection reset by peer"), "{received}");
        assert!(!received.contains("[DONE]"));
        assert!(transfer_failed);
    }
}
