# Harness hints and the cache probe

A private contract between this server and a harness that opts in (letibot's local mode). Two parts:
per-request hints (`x_hint`) and a read-only warmth probe (`POST /v1/cache/probe`).

Both are additive. A request without a hint, or with a field this server does not know, is served
exactly as it was before the contract existed; a server that does not have these endpoints is a 404
and the harness carries on. Version the hint with `"v": 1`; this server ignores a version it does not
know and serves the request unchanged.

## 1. `x_hint`, in the body of a completion request

Any request that goes through `handle_completions_impl` (`/completion`, `/v1/chat/completions`,
`/v1/completions`, `/infill`, the Responses and Anthropic paths once converted) carries it. It is
parsed in `read_hint()` (`server-context.cpp`) and stored on the `server_task`.

```json
"x_hint": {
  "v": 1,
  "lane": "interactive",      // interactive | result | background
  "human_waiting": true,      // a person is reading this stream, not just its end
  "next_turn_s": 12.5         // this conversation's next turn, in seconds; 0 or "not_soon" = not soon
}
```

| field | values | server default (absent) | what the server does with it |
|---|---|---|---|
| `lane` | `interactive` (0), `result` (1), `background` (2) | 1 | Order of admission among deferred requests (`pop_deferred_task`, `server-queue.cpp`): the seat that frees up goes to the lowest lane first, then to the cheapest state. A `background` generation also yields at a quarter of `--slot-quantum` (`slot_maybe_yield`, `server-context.cpp`), because nobody is reading it stream. |
| `human_waiting` | bool | false | Reserved: it does not change a decision on its own yet. It is carried for the reader of `/metrics`-style reports and for the state-mover track, where a copy that a person is waiting on may overtake a background one. |
| `next_turn_s` | number, or `"not_soon"` | unknown | Kept on the sequence (`server_sequence::hint_next_turn_at`, an absolute instant, so it expires by itself) and used by the pool's eviction order (`seq_evictable`): a conversation whose next turn is expected keeps its cells while anything else can go; one that said `not_soon`, or whose instant has passed, is evicted first. Unknown keeps today's order. |

Two rules the server applies to lanes:

- `--prefill-chunk` protects a conversation that is being read. If every slot generating beside a
  prefill is `background`, the cap is dropped for that pass and the prefill takes the whole `-b`. The cap
  is a per-pass budget, so two prefills in one tick cannot spend twice it, and it is never applied to a
  prompt that cannot be split or that a decision or an embedding reads out of one batch.
- `--slot-defer-aging` (default 2000 ms) outranks both the lane and the state: past it a deferred
  request is ordered by arrival again, so a stream of cheap arrivals cannot starve a costly one.

Arrival order is the default everywhere else. Admission ranking - by lane, then by the depth the
conversation would resume from - is **off** unless a request carries a hint or the server is started with
`--slot-defer-rank`: it changes when requests are served, so it is a decision to take on measurements.

### What letibot already knows, and where it goes

| fact in letibot | field |
|---|---|
| the turn was started by the operator's message and the TUI is attached (`harnessd`: `hub.attached_heads()`) | `lane: "interactive"`, `human_waiting: true` |
| a job/subagent/monitor result is being delivered (`delivery.rs`: `ResultKind`, `WantedNow`) | `lane: "result"` |
| a fold/compaction, a title, a probe (`crates/turn/src/compaction.rs`) | `lane: "background"` |
| a job is running and will post its result (`jobwatch.rs`: `JobWatchers`) | `next_turn_s`: its expected remaining time, else `"not_soon"` |
| nothing is running for this conversation | `next_turn_s: "not_soon"` |

## 2. `POST /v1/cache/probe`

"Would this request find its state warm, and how much of it?" Answered without running, loading or
spilling anything.

**Request**: the body of the completion that would follow - `messages`, `tools`, `response_format`,
`chat_template_kwargs` (including the reasoning effort), and the same sampling fields - so the
tokenization is the one the real request gets. It is parsed exactly as `/v1/chat/completions/input_tokens`
does (`handle_count_tokens`, `oaicompat_chat_params_parse` + `tokenize_mixed`). The `/completion` shape
(`prompt`: token ids, a string, or the mixed array) and a bare `{"tokens": [...]}` are accepted too, for
a harness that tokenizes itself.

The chat body is the one that has to be exact: it is what letibot sends, with the effort as a
`chat_template_kwargs` entry, and production runs with `--mmproj` loaded. Two consequences, both measured
against a running projector:

- A body that carries media is **measured, not refused**: with a projector loaded, the probe runs
  `process_mtmd_prompt()` in placeholder mode - the image is decoded to its dimensions, the span it reserves
  is the real one, no pixels are kept and nothing is encoded. That is the same count
  `/v1/chat/completions/input_tokens` gives and the same one the request reports in `usage.prompt_tokens`.
  Without a projector the probe falls back to `tokenize_mixed()`, exactly as `handle_count_tokens` does.
  The answer carries `"media": true`. A depth match stops at the image: the probe's placeholder carries no
  image hash, and reuse through a media chunk needs the image itself to match (`get_common_prefix` compares
  chunk ids), so the probe never claims depth through a picture it has not looked at.
- A chat body with no media is tokenized as text even on a server with a projector loaded.
  `process_mtmd_prompt()` returns tokens carrying a media map, and a probe has no media to put in it -
  asking it for the ids aborts the server (`server_tokens::get_tokens` asserts `!has_mtmd`). Same
  tokenizer, same flags, no map.

Every token id of a plain (non-media) probe is checked against the vocabulary, and both the handler and the
queue task catch: a probe this server cannot parse is a 400, never a crash. A media token stream is not
checked - its image spans are `LLAMA_TOKEN_NULL` by design, and its text tokens came from this model's own
tokenizer.

**Response**:

```json
{
  "prompt_tokens": 31240,
  "media": false,
  "best":   {"tier": "disk", "tokens": 30720, "est_restore_ms": 1.9},
  "best_lcp_tokens": 30720,
  "best_entry_tokens": 30812,
  "f_keep": 0.997,
  "f_sim": 0.983,
  "would_restore": true,
  "reuse_tokens": 30720,
  "per_tier": [
    {"tier": "vram", "tokens": 0},
    {"tier": "ram",  "tokens": 30720},
    {"tier": "disk", "tokens": 30720},
    {"tier": "peer", "tokens": 0}
  ]
}
```

- `tokens` is the depth a restore would actually resume from, not the raw common prefix: the same
  `l2_restorable_depth()` the loader ranks by, so a recurrent model reports the checkpoint it would land
  on rather than the tip. `vram` is a live sequence's depth the same way, including a sequence that is
  being decoded right now.
- an entry is a candidate on the terms a launch uses: the same lora configuration, and the same `f_keep`
  floor of a quarter of itself. An entry nothing would resume from reports 0 rather than its raw prefix.
- `tier`: `vram` (cells in the KV under a resident sequence), `ram` (a prompt-cache entry in memory),
  `disk` (a record spilled to this replica's NVMe), `peer` (a record read from another replica's
  directory). `best` is the deepest of them; `"tier": "none"` with `tokens: 0` when nothing matches.
- `est_restore_ms` is arithmetic on the chosen entry's size at the measured rates of this box (a host copy
  for `ram`, ~8 GB/s of NVMe for `disk`, 0 for `vram`), for ranking one candidate against another. It is
  not a promise.
- the depth fields answer the launch question, not the warmth question: they come from `find_better()`
  over an empty seat, the same ranking a request lands with, plus the one refusal `load()` adds on top
  (a recurrent state at an entry's tip has no position for a request that stops short of it).
  `best_lcp_tokens` and `best_entry_tokens` name the entry the launcher picked, or the closest one it
  refused; `f_keep` is `lcp / entry_tokens` (how much of the entry survives) and `f_sim` is
  `lcp / prompt_tokens` (how much of the request is covered). `would_restore` says whether a launch with
  this prompt would install a state at all, and `reuse_tokens` is the depth it would resume from (0 when
  it would not).
- read `would_restore` and `reuse_tokens`, not the ratio `best.tokens / prompt_tokens`. The ratio cannot
  tell a restore from a coincidence: a measured 158/208 (76%) read as "warm" was a template preamble
  matching a small entry, and the request behind it prefilled 212k tokens with `cache_n: 0`. The same
  prompt priced by the depth fields answers `would_restore: false` - the entry is below the launcher's
  keep floor and no restore happens.

**Guarantees**: the probe

- loads nothing, spills nothing, allocates no cell, takes no lock the decode loop holds;
- does not touch `t_last_used`, the LRU order, the spill files or the cache index;
- runs as a queue task (`SERVER_TASK_TYPE_CACHE_PROBE`) handled in `process_single_task` like
  `/slots`: a lookup over the sequences and the cache's entries, no decode between it and the next
  batch, so a probe can delay a batch by the length of the lookup and nothing more;
- **does not wake a sleeping server.** While it sleeps the model is unloaded and the disk index is not in
  memory, so the answer says what is true there instead of loading the model to answer a question:
  `{"asleep": true, "best": {"tier": "disk", "tokens": 0}, ...}`, every tier 0, `would_restore: false`,
  `reuse_tokens: 0`. Read that as "this replica would have to read from disk, and its depth is unknown
  until it wakes".

## 3. The router (`llama-router`, port 8083)

A replica answers only for the state it holds, so the probe has to reach the replica the next request
will land on. The router already decides that: `Pool::choose(chain, key, exclude)` (`src/pool.rs:98-144`)
picks the backend holding the deepest matching prefix block, the session key breaking ties, and
`record()` (`src/pool.rs:158`) is what makes the next turn follow the conversation there.

The router side of the probe:

1. `POST /v1/cache/probe` is treated as routed: parse the body to prefix blocks and the session key
   exactly as for `/v1/chat/completions` (same body, same `tools`/`response_format` folding, same
   `x-session-id` header; a token array under `tokens` hashes as `prompt: [ids]` does), and call the same
   `choose()`  - no second policy.
2. Forward it to that one backend. Do **not** call `record()`: a probe is not a request, and letting
   it move the conversation's affinity would be a probe that changes what it measured.
3. A probe does not count as a request either: no in-flight increment (it would decide the next
   request's tie-break) and no routed counter.
4. Add `{"replica": "<backend url>", "why": "<choice.why>"}` to the backend's JSON before relaying.
5. Two replicas, both cold for the prefix: `choose()` already breaks that tie by load, which is the
   same rule the real request would follow, so no fan-out is needed. A fan-out would answer "the best
   of both", which is the wrong question: it would report warmth on a replica the request will not
   reach.

This is a llama-router change, not a llama.cpp one. Until it lands, a probe sent to a replica directly
answers for that replica, and a probe sent through the router is routed as an unrouted path would be.

## Tests

`tools/server/tests/unit/test_perceived_concurrency.py` covers the hint (`x_hint` ordering by lane,
aging, the background prefill relaxation). The probe's own tests live beside the cache tests and cover
all four tiers, `"none"`, and that a probe changes nothing (LRU order and the cache directory are the
same before and after).
