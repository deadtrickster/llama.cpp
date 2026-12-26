# Delta turns (client contract, draft)

A client continues a conversation by sending only the messages that are new since its previous
request, plus the id of the previous response. The server keeps that conversation's rendered
prompt, tokens and KV state in its cache tiers and prefills only the new tail. When the state is
gone the server says so with a `409` and the client resends the full conversation.

Off by default. The server enables it with `--delta-turns`. A client may send
`previous_response_id` only to a server whose `GET /props` returns `"delta_turns": {"enabled": true}`.
An older server ignores the field and would treat the tail as the whole conversation.

## Request

`POST /v1/chat/completions` (also `/chat/completions`, `/v1/responses` input as messages).

- `previous_response_id` - the `id` of the response the previous request produced (`chatcmpl-...`).
- `conversation_hash` - lowercase hex SHA-256 of the previous request's body bytes, from byte 0
  through the last byte of the last element of its `messages` array (the element's closing `}`;
  the `]` and everything after it are excluded). The previous request is the one that produced
  `previous_response_id`, whether it was a full body or a delta body.
- `messages` - only the messages after the previous request's `messages`: the assistant reply
  the client stored for `previous_response_id` (as the client will keep it in its history), then
  the new user/tool messages. Must not be empty.
- Everything else (`model`, `tools`, `tool_choice`, `chat_template_kwargs`, `reasoning_effort`,
  sampling, `stream`) is sent as for a full request. Fields that change the rendered prompt
  (`tools`, `chat_template_kwargs`, reasoning settings, template) must be the same as in the
  previous request, otherwise the answer is `409 resend_full` with reason `params_changed`.
- `n` must be 1.

Bodies are byte-stable: stable fields first (`model`, `tools`, system), `messages` next, volatile
fields last, deterministic serialization. The hash is over bytes, so the client hashes exactly
what it sent.

## Response

- The response id is the existing `id` (`chatcmpl-...`): the `id` of every SSE chunk, or of the
  non-streamed body. Every response, full or delta, gets a state the next turn can refer to.
- `delta_state` (extension field) - in the non-streamed body, and in the final SSE chunk (the one
  that carries `finish_reason`). This is the one place to read it:

  ```json
  "delta_state": {
    "response_id": "chatcmpl-...",
    "tier": "seat",
    "age_s": 0,
    "hit": "ram",
    "prefilled": 812,
    "reused": 241337
  }
  ```

  - `tier` - where the new response's state is now: `seat` | `ram` | `disk` | `gone`.
  - `age_s` - seconds since that state was last written.
  - `hit` - where this request found the previous state (`seat` | `ram` | `disk`), or `full`
    for a request without `previous_response_id`.
  - `prefilled` / `reused` - prompt tokens computed / taken from the cache.

- Headers mirror the lookup for the request, sent before the stream starts:
  `x-llama-delta-hit: seat|ram|disk|full`. They do not carry the new state; use the body.

- `GET /v1/delta/{response_id}` returns `{"response_id", "tier", "age_s", "n_tokens"}` without
  touching the state, so a client can price the next turn before sending it (`tier: "gone"` with
  `404` when unknown).

## Errors

`409` with an OpenAI-shaped error body:

```json
{"error": {"code": "resend_full", "type": "delta_miss", "reason": "gone", "message": "..."}}
```

`reason` is for logs; the client acts on `code` only:

- `unknown_id` - the server never had this id, or has restarted.
- `gone` - the state was evicted from every tier (seat, RAM, disk) or garbage collected.
- `hash_mismatch` - `conversation_hash` does not match the stored hash for the id.
- `params_changed` - tools, template kwargs or reasoning settings differ from the previous request.
- `template_unsafe` - this model's template does not render a tail the same way as the full
  conversation (see below), or the tail holds something the delta path refuses (media under a
  template that numbers images).

No silent cold prefill: the server never rebuilds a delta request into a full one by itself.

## Retry rule

On `409 resend_full`: resend once with the full conversation and without `previous_response_id`
and `conversation_hash`. Never retry the delta. The full request pays a re-prefill (the client may
say so). Its response carries a new id, so the following turn can be a delta again. Any other
error is handled as for a full request.

## Templates

Delta-safe when the template renders the earlier messages of a conversation the same way after
messages are appended, and the tail the same way with a shortened history. Status per fleet
template is filled in by the tests in `tools/server/tests/unit/test_delta_turns.py`.
