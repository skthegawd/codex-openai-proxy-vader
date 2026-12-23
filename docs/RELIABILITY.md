# Reliability

This proxy sits between OpenAI-compatible clients and upstream ChatGPT/Codex
APIs. Reliability work should protect client compatibility, streaming behavior,
and authentication recovery.

## Invariants

- `/health` returns a local health response and does not require upstream
  connectivity.
- When `PROXY_API_KEY` is configured, all non-health routes require a matching
  bearer token.
- Token refresh should happen before expiry when possible and retry once after
  an upstream `401`.
- Streaming endpoints must preserve SSE semantics and should avoid buffering
  unless the client explicitly requested a non-streaming response.
- The service remains stateless across requests unless the README and
  architecture docs are updated in the same change.
- `/v1/chat/completions` answers `200` (or a stream closed by `[DONE]`) only
  for an upstream response that reached `response.completed` or
  `response.incomplete`. `response.failed`, an `error` event, and a stream that
  ends with no terminal event are errors: `502` with an OpenAI-shaped error
  body, or, once a stream has begun, an error frame with no `[DONE]` and an
  aborted transfer. Non-streamed `/v1/responses` follows the same rule: only
  the response object of a terminal event is returned as an answer.
- `502` is for failures a resend can get past. An in-stream failure upstream
  names as caused by the request (`context_length_exceeded`, `invalid_prompt`)
  is a `400`, and a rate or quota refusal (`rate_limit_exceeded`,
  `insufficient_quota`) is a `429`; the list is in the README.
- Reported `usage` is what upstream measured. Unknown usage is omitted, never
  zero: a client that bills by usage reads zero as "this call was free"
  (2026-12-22: a cut stream answered as `200` with zero tokens stopped one
  client's background work for days).

## Verification

Use the smallest check that proves the changed behavior, then broaden when
protocol translation, auth, or streaming is touched.

Recommended baseline:

```bash
cargo fmt --check
cargo check
cargo test
```

For route changes, run the service locally and exercise the affected route with
`curl` or an SDK client. For streaming changes, validate both streaming and
non-streaming code paths when applicable.

## Failure Handling

- Return clear JSON error bodies for client-visible failures where practical.
- Use `tracing` for diagnostics, but never log secrets or full auth headers.
- Preserve upstream status codes when forwarding responses unless translation
  is required for OpenAI compatibility.
- Avoid infinite retry loops. A single refresh-and-retry on auth failure is the
  expected behavior.

## Agent Feedback Loops

When reliability issues repeat, encode the lesson mechanically:

- Add a focused unit test for parser or translator behavior.
- Add an integration-style route test if the issue crosses modules.
- Add documentation only when it captures a durable operational rule.
- Add scripts or CI checks if humans would otherwise need to remember the rule.
