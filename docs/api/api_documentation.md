# API documentation

PromptShield provides a local prompt-screening API and a server-rendered
dashboard. It does not proxy prompts to an LLM provider. The development
server binds to loopback; history and statistics also require a loopback
client and a trusted `localhost`, `127.0.0.1`, or `[::1]` Host header.

## `GET /`

Returns the single-page prompt-screening dashboard.

## `POST /api/analyze`

Request:

```json
{"prompt": "Explain secure coding.", "store_prompt": false}
```

`prompt` is required, non-empty, and bounded by `MAX_PROMPT_CHARS`.
`store_prompt` defaults to false. The endpoint requires a loopback connection
and a trusted local Host header. If `PROMPTSHIELD_ADMIN_API_KEY` is configured,
send it as a bearer token or `X-API-Key`. Requests are rate-limited.

Returns `201` with a sanitized decision (`ALLOW`, `BLOCK`, or `REVIEW`), risk
tier, high-level threat category, latency, redacted input preview, and history
record metadata. It does not return probabilities, model internals, feature
weights, or rule patterns. Explicitly retained prompts remain in the local
database but are never returned by the history API.

## `GET /api/health`

Returns screening-service status and the active policy/model version strings.
This endpoint reports process state, not security efficacy.

## `GET /api/statistics`

Local loopback client and trusted localhost Host header only. Returns database
totals and safe/malicious classification counts.

## `GET /api/history`

Local loopback client and trusted localhost Host header only. Supports `limit`
(1–100), `offset` (non-negative), `classification` (`safe` or `malicious`),
and `q` (searches opt-in retained text only). Returns sanitized metadata; no
prompt text, probabilities, or model internals are exposed. Prompt retention is
disabled by default.

## `DELETE /api/history/<id>`

Local loopback client and trusted localhost Host header only. Deletes a
detection row and any explicitly retained prompt text. Returns `404` for an
unknown identifier.

## `GET /api/model-performance`

Returns model-report availability and active policy/model versions, not
evaluation metrics or calibration internals. Returns `404` if no report is
available.

## Removed interfaces

The former `/v1/*` provider proxy, `/api/gateway/*` administration APIs,
`/api/ops/*` gateway telemetry, and `/metrics` endpoint are no longer
registered. Requests to those paths return `404`.
