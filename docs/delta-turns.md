# Delta turns (client contract)

A client continues a conversation by sending only the messages that are new since its previous
request, plus the id of the previous response. The server keeps that conversation's prompt tokens
and a short window of its history, renders only the new messages, and prefills only them on top of
the cached KV state. When no server knows the id it says so with a `409` and the client resends
the full conversation. When the id is known but its KV state is not (all of it or part of it was
evicted, or the box that held it died), the server restores the deepest state any tier holds and
prefills the rest itself: the client's full resend would cost the same.

On by default. `--no-delta-turns` (`LLAMA_ARG_DELTA_TURNS=0`) turns it off.
`GET /props` returns `"delta_turns": {"enabled": true}` when it is on. A client sends
`previous_response_id` only to a server that says so. A server built with this code but running
with it off answers a delta request with `409 resend_full` (reason `disabled`). An older server
ignores the field and would treat the tail as the whole conversation.

## Request

`POST /v1/chat/completions` (or `/chat/completions`). `/v1/responses` is not covered yet.

- `previous_response_id` - the `id` of the response the previous request produced (`chatcmpl-...`).
- `conversation_hash` - lowercase hex SHA-256 of the previous request's body bytes, from byte 0
  through the last byte of the last element of its `messages` array (the element's closing `}`;
  the `]` and everything after it are excluded). The previous request is the one that produced
  `previous_response_id`, whether it was a full body or a delta body.
- `messages` - only the messages after the previous request's `messages`: the assistant reply
  for `previous_response_id` as the client keeps it in its history, then the new user/tool
  messages. Must not be empty.
- Everything else (`model`, `tools`, `tool_choice`, `chat_template_kwargs`, `reasoning_effort`,
  sampling, `stream`) is sent as for a full request. Fields that change the rendered prompt
  (`tools`, `tool_choice`, `chat_template_kwargs`, reasoning settings, `json_schema`, `grammar`)
  must be the same as in the previous request, otherwise the answer is `409 resend_full`
  (reason `params_changed`).
- `n` must be 1.

Bodies are byte-stable: stable fields first (`model`, `tools`, system), `messages` next, volatile
fields last, deterministic serialization. The hash is over bytes, so the client hashes exactly
what it sent.

## Response

- The response id is the existing `id` (`chatcmpl-...`): the `id` of every SSE chunk, or of the
  non-streamed body. Every response, full or delta, gets a state the next turn can refer to.
- With `--delta-durable-ms N` (default 0, off) and a disk tier, the event that carries `finish_reason` and
  `delta_state` is sent once the turn's record is on a disk: an id a client holds survives a crash of its server.
  Content chunks are not held. Past N ms `response_id` is `null` with `reason: not_durable`, and the next turn is a
  full request. Off, a graceful stop still writes every seat, and a peer asked for an id writes it on demand.
- `delta_state` (extension field) is on the SSE chunk that carries `finish_reason` (not the
  separate usage chunk), and on the non-streamed body. This is the one place to read it:

  ```json
  "delta_state": {
    "response_id": "chatcmpl-...",
    "tier": "seat",
    "age_s": 0,
    "hit": "ram",
    "prefilled": 812,
    "reused": 241337,
    "host_ms": 3.1
  }
  ```

  - `response_id` - the id the next delta names; `null` when this response has no state to
    continue from (then `tier` is `gone` and `reason` says why; the next turn is a full request).
  - `tier` - where the new response's state is: `seat` | `ram` | `disk` | `peer` | `gone`.
  - `age_s` - seconds since that state was last used.
  - `hit` - where this request found the previous state (`seat` | `ram` | `disk` | `peer`), or
    `full` for a request without `previous_response_id`. `partial` when the deepest state found
    covers less than 90% of the previous prompt (or does not reach past its first user turn); then
    `depth` is the tokens restored and `gap` the tokens of the prompt prefilled on top of them.
  - `prefilled` / `reused` - prompt tokens computed / taken from the cache.
  - `host_ms` - server time from receiving the body to queueing the prompt.

- Headers, on every `200` answer of a server running `--delta-turns`, full or delta, sent before
  the stream starts: `x-llama-delta-hit: seat|ram|disk|peer|partial|full` and `x-llama-delta-host-ms`.
  They do not carry the new state; use the body.
- `delta_hit` - the same value again, on the stream's usage chunk (`stream_options.include_usage`) and beside
  `delta_state` in a non-streamed body, for a client that reads the hit at the end.

- `GET /v1/delta/{response_id}` returns `{"response_id", "tier", "age_s", "n_tokens", "depth"}`
  without touching the state, so a client can price the next turn before sending it. Unknown ids
  answer `404` with `"tier": "gone"`.

## Errors

`409` with an OpenAI-shaped error body:

```json
{"error": {"code": "resend_full", "type": "delta_miss", "reason": "gone", "message": "..."}}
```

`reason` is for logs; the client acts on `code` only:

- `unknown_id` - no tier holds a state that carries this id. A record rides the KV state of its response: on the
  seat, in the RAM tier's entries, and in the header of every disk record written from that state, so it survives a
  restart and a move to a peer replica wherever the state does, and goes when the state goes. The error says why in
  `cause`: `evicted` (this process finished the response and its state left every tier), `cancelled` (this process
  made the id and the response never finished), `restarted` (an earlier process of
  this backend made it and no record of it survived), `other_backend` (another host or port made it and no peer
  record carries it), `never_seen`. Before answering it, a server with `--cache-tier-peer-url` asks its peers
  (`POST /cache/v1/flush`): the one holding the id writes it, and the request waits for the record while a peer is
  writing it or still running the turn that continues it (at most `--delta-peer-wait-ms`, default 600000). `peer` in
  the error says what each peer answered; a peer that answered `disk` also names the record file it is in (`dir`,
  which of the directories it serves, d0 first, and `name`), the asker reads that file directly, and one it cannot
  read is named in `peer` with the reason. `full_hits_prefix` says whether the
  full body that follows will start from the previous turn's bytes on this server (the ingest path holds them for
  this `X-Session-Id`). Last, the server reads the id's stub (below) from its own and its peers' cache
  directories.
- `gone` - only with `LLAMA_DELTA_MIN_REUSE` set (a share, e.g. `0.9`): the deepest state any tier
  holds covers less than that share of the previous prompt, or does not reach past its first user
  turn. Unset, such a delta runs as `partial`.
- `hash_mismatch` - `conversation_hash` is missing or does not match.
- `params_changed` - tools, template kwargs or reasoning settings differ from the previous request.
  They are compared by value: JSON key order and `1.0` against `1` do not count.
- `lora_changed` - the previous turn's state was made under another LoRA adapter config (adapter files and scales,
  the `lora` field or the server's default) than this request runs.
- `prefix_changed` - the template renders the earlier messages differently once the new ones are
  appended (reasoning dropped before the newest user turn, for example). The full request still
  reuses the cache up to the point where the render changed.
- `template_unsafe` - the template renders the new messages differently with a shorter history,
  or the server does not tokenize chat prompts part by part (a projector loaded without
  `LLAMA_SERVER_TOKEN_CACHE_MIB`, or `--chat-input-special`).
- `media` - the tail holds images or audio and the server has no projector loaded; a delta tail's media needs
  `--mmproj`. A record's media is metadata only - the chunk, not its pixels - and the vision tower's rows for each
  image are kept on disk beside the cache tier, keyed by the image's bytes under the projector that made them
  (`--media-embd-mib`, `--media-embd-hot-mib`). An image is encoded once: a delta whose gap reaches an image decodes
  the rows the tower already made instead of asking the client for the bytes again. A record whose rows are
  evicted by that cap is evicted with them, so the id is gone as any evicted id is.
- `render_error` - the template raised on the shortened history.
- `verify_mismatch` - only with `LLAMA_DELTA_VERIFY=1`: the delta prompt differs from a full render.
- `disabled` - the server runs with `--no-delta-turns`.

No silent cold prefill: the server never rebuilds a delta request into a full one by itself.

A streaming request that has to wait at the admission gate (`--http-admit`, `Accept: text/event-stream`) gets its
`200` headers and `: queued` comments before its handler runs. `unknown_id`, `lora_changed`, `hash_mismatch`, `media`,
`template_unsafe` and `disabled` are decided on the body before that stream opens, so they are always a real `409`.
The refusals that need a render or a cache probe (`params_changed`, `prefix_changed`, `render_error`,
`verify_mismatch`, `gone`) come after admission; for such a stream they arrive as the stream's one event,
`data: {"error":{"code":"resend_full","type":"delta_miss","reason":"...","message":"...","status":409}}`, and the
stream ends. The client treats an `error` event with `code: resend_full` exactly as a `409`.

## Records and the cache index

A record's header carries its response record as fields and a window: the history messages a render of new
messages needs, as the client sent them. The prompt cache's index of disk records keeps a record's id, its token
count and hash, its seam and spans - not its window: the window is read back out of the header when the id is used
(a restore of that record, or a delta lookup that matches it). A record does not copy its prompt token list while it
rides a seat or an entry: the task that runs the prompt and the record hold one immutable list, which a mutation
copies out of first, and the record's bytes are counted in the `[mem]` line's `delta` figure.

## Id stubs

With a disk tier, each response that hands out an id also writes `dls-<key>-<id>.bin` into the tier's
first directory as its final event goes out: the record's token ids and fields, no KV. The window and
the render params go to `dlw-<key>-<hash>.json`, written once per distinct value. Both are written
to a temporary name and renamed, without fsync: they survive the process, not a power loss. A box
that does not know an id reads its stub from its own directories, then from each peer's sidecar by
name (stubs are never listed), and runs the delta as `partial` from the deepest state it finds. A
stub costs about 4 bytes per prompt token plus the last message's text. `LLAMA_DELTA_STUB_MIB`
(default 1024) caps the files per directory; the oldest go first.

## Queue position and progress (streaming)

A streaming request that waits for a seat gets `X-Llama-Queue-Position` / `X-Llama-Queue-Depth` headers at once and
SSE comments while it waits:

- `: queued N/M` - its place and the queue's depth. While it is being restored it is out of the queue and says
  `: queued 0/M` with every restore line, so the position never goes silent.
- `: restoring <tier> D/T tokens` and `: progress restore D/T tokens eta_ms E` - restore progress; the ETA comes
  from this restore's own rate, or from the rate measured over earlier restores until it has one (`-1`: nothing
  measured yet).
- `: seated` - it has a seat; prefill and generation follow.
- Prefill progress, with `"return_progress": true`: `prompt_progress` carries `eta_ms` from the prefill's own rate
  (`-1` until it has computed a token).

## Retry rule

On `409 resend_full`: resend once with the full conversation and without `previous_response_id`
and `conversation_hash`. Never retry the delta. The full request pays a re-prefill only for what
the cache no longer holds (the client may say so). Its response carries a new id, so the following
turn can be a delta again. Any other error is handled as for a full request.

## Shadow lineage (background compaction)

A client may keep a second, compacted lineage of a conversation and extend it in the background, then switch to
it at compaction with a short tail.

- Extension turns are prefill-only: `max_tokens: 0` and `add_generation_prompt: false`, as a full body or as a
  delta on the lineage's previous id. The prompt is computed into the cache, nothing is sampled, and the answer
  carries a new `id` and `delta_state` as any other turn (`completion_tokens: 0`). Without
  `add_generation_prompt: false` the state ends in a generation prompt the next extension does not continue,
  and a recurrent model then resumes from an earlier checkpoint.
- A tail that ends with an assistant message is a prefill continuation: the server continues that message, so the
  prompt ends inside it. The turn still names its id as any other turn does (`delta_state.response_id`, a stub at
  the turn start): the record's stable part is the prompt up to that message, its seam is the message rendered as
  history renders it, and the next turn resumes there. Send an extension with the chunk's user (or system) message
  unless that continuation is what you want; a full body ending with an assistant message answers `500` today from
  the message-span renders (`common/chat.cpp` renders the history prefixes with the continuation still set).
- Templates that write something after the last message (darwin's effort line follows the last non-assistant
  message) re-render the end of the previous extension. With `--chat-input-special` (the default) the server
  resumes at the special token before that point; with `--no-chat-input-special` such an extension is a
  `409 prefix_changed`.
- Send extensions with `x-llama-priority: batch`: interactive turns go first.
- A cancelled extension (the client closes the connection, or the server stops it) gets no id: an id becomes
  usable only when its prompt is in the cache. The lineage stays at its last complete extension; send the next
  extension on that id.
- One id may be continued more than once (after a swap the live chain and the shadow both go on from it, even
  concurrently). Records are immutable: each continuation gets its own new id, and the continued id stays usable
  while a state carrying its continuation is held (a state carries its own record and the one it continued). Each
  branch reuses the shared prefix from whichever tier holds it and prefills only its own tail. A disk record
  carries only the latest id: an older id answers `409`, and the full body still hits the prefix.
- A record of a conversation with media stays with the seat and the RAM tier: disk records do not carry it, so it
  does not survive a restart.
- Several lineages under one `X-Session-Id` coexist: ids are independent. The old lineage needs no pin and no
  delete; it ages out through the normal cache eviction, and a delta on it then answers `409`.
  `DELETE /v1/sessions/{id}` drops every lineage of the session at once, with its KV state.
- At compaction, send the short tail as a delta on the shadow's id with the request's normal `max_tokens` and
  generation prompt. The prompt is token for token the one a full body of the compacted conversation renders.

## What the letibot client relies on

`crates/provider/src/delta_turns.rs`:

- `x-llama-delta-hit` is present on every `200` answer to a delta. When it is absent the client
  treats the server as old, drops the stream, resends the full body and distrusts the door for
  10 minutes.
- It sends a delta only after a response whose final chunk carried `delta_state` with a non-null
  `response_id`.
- It acts on `error.code` only.
- It caches `GET /props` for 10 s.

## Templates

The server renders the new messages after a window of the history: the leading system messages,
the last user turn before the recent run, and the recent run (from one message before the last
assistant message). A second render with one message less in the window must give the same tail,
or the delta is refused. Token identity with the full path per fleet template is measured by
`tests/test-delta-turns.cpp`; the results and the list of delta-safe templates are in the results
file of the 2026-12-24 window (`results-delta-turns.md`).
