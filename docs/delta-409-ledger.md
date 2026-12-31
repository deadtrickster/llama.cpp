# Delta 409 ledger

Every live 409 class gets a row here and a test that fails on the build that answered it, before the fix. A
class is green at the sha where its test first passes. Times are CET, 2026-12-29; boxes are the darwin halos
(lu1 .76, lu2 .78, lu3 .82). Ids are the tail of the response id.

| time | box | id | class | cause | test | green at |
|---|---|---|---|---|---|---|
| 12:10:15 | lu2 (made on lu3) | - | owner down at turn end | lu3 forwarded the turn-end record to its owner lu1, which was loading (503); lu3 then gave the seat away with no takeover and no local copy | `test_delta_zero.py::test_an_owner_down_at_the_turn_end_does_not_lose_the_turn` | e0d6930486 |
| 12:18:21, 12:19:37, 12:24:52 | lu2 (made on lu1) | - | owner-flush none | the owner's flush lookup did not see an id its own seat or its forward-acked record carried (the acked view was marked from_peer), so it answered `none` 1-2 s after the answer ended | `test_delta_zero.py::test_a_delta_sent_the_instant_the_answer_ends_hits_on_any_box`, `test_delta_zero.py::test_a_delta_on_an_id_whose_next_turn_runs_on_its_owner_waits` | 1f3d0cde68 |
| 13:13:09, 13:31:53 | lu3 | tmHY0W, 8am311 | owner-flush none | as above: the maker freed its seat at the turn end and forwarded the record to the asking box, then answered `none` | as above | 1f3d0cde68 |
| 12:58:01, 13:12:03 | lu1, lu2, lu3 | 538aiJ, jEzbcb, r67rUe | stopping server | ids handed out by a server that was stopping (router off-owner); its shutdown flush did not cover delta state, and a peer going down while asked read as unreachable | `test_delta_zero.py::test_a_retry_after_an_answer_cut_by_a_graceful_stop_hits_elsewhere` | 8f47682b49, 414ef62101 |
| 14:43:53 | lu2 | GPHzH8 | stopping server | the turn was routed to lu2 while it was stopping; it looked the id up instead of answering 503 | `test_delta_zero.py::test_a_delta_turn_on_a_stopping_server_is_503_and_hits_elsewhere` | 631b126ba3 |
| 14:25:02 | lu1 (made on lu2) | Tk1jY7 | mixed-build supersede | a successor record written by the older build carried no DLT2 parent, so it superseded the record holding the id and the id was released | `test-server-component` `delta_id_record_survives` (`test_prompt_cache_keeps_a_record_whose_id_the_successor_lacks`) | 67d8b7394e, narrowed 631b126ba3 |
| 09:22:27 | lu2 | task 103548 | retry after cut (parked record) | a parked task's record was dropped when its sequence id was reused | `test-server-component` `parked_record_survives`; `test_delta_zero.py::test_a_record_written_mid_turn_from_a_restored_seat_carries_the_id` | 46c861a04f, 67d8b7394e |
| 12:58:01 | lu1, lu2 | 538aiJ, jEzbcb | retry after cut | the answer was cut by a dying or stopping server; the retry named the previous turn's id, which only the dead box's seat held | `test_delta_zero.py::test_a_retry_after_an_answer_cut_by_a_dying_server_hits_elsewhere`, `test_delta_zero.py::test_a_retry_of_the_previous_turn_resolves_after_the_next_turn_superseded_it` | 8f47682b49 |
| 17:15:3x | lu2, then lu3 | vABswa | gone after kill | earlyoom SIGKILLed lu2; the id resolved but the deepest record (47360 of 55731) was below the 90% floor, so `gone` | `test_delta_partial.py::test_a_delta_after_its_owner_was_killed_runs_partial_and_answers_like_the_full_request` | c78c601323 |
| 17:18, 17:58 | - | - | unknown_id after kill/restart | the box that made the id died before any record carried it | `test_delta_partial.py::test_a_stub_resolves_an_id_whose_box_died_right_after_the_final` | c78c601323; no 30 s wait on a dead owner 396647ced7 |
| 15:35:12, 17:52:43 | - | - | router key reorder | the router's takeover re-serialized the body with sorted keys; the params key hashed tool JSON as bytes: `params_changed` | `test_delta_turns.py::test_tools_with_their_keys_reordered_continue_the_delta`, `test-delta-turns` params key check | 0b5ad724d2 |
| chaos soak | test | - | peer in its down window | a sidecar whose model server was just killed is marked down for 5-120 s; the flush and the stub read skipped it, so an id its box made answered unknown_id though the box was back up | `test_delta_chaos.py::test_chaos_soak_500_turns_with_kills_restarts_and_takeovers` (86 409s before) | 4c806c07cb |
| chaos soak | test | - | probe during a graceful stop | a delta that reached a stopping server answered 409 gone when its probe went unanswered | as above (1 409 before) | 4c806c07cb |
| 18:50:05 | lu1 | NxQX | re-seat during a refused forward | the turn's tip record was forwarded to its owner zero-copy from the cells; a launch re-seated the sequence and skipped its save because a write of the same tokens was in flight, took the cells, and the owner then refused the record (409, missing groups): the state was nowhere | `test_delta_owner_refused.py::test_a_seat_is_not_taken_while_its_forward_is_on_its_way_and_then_refused` | 29360e6b86 |
| chaos (rollout) | - | mDTJ3h | unanswered probe | the state probe got no answer (a restart race before shutdown is flagged) and the delta answered 409 gone | `test_delta_owner_refused.py::test_an_unanswered_probe_is_a_503_not_a_409` | 29360e6b86 |
| 19:01, 19:04:30 | lu2, lu1 | (smoke test) | id held by an unwritable tiny turn | not a 409: the spill-cost gates refused every write of a 273-token turn and the never-drop rule kept its cells and sequence id for good, one of 6 ids per restart | `test_delta_owner_refused.py::test_a_tiny_conversation_the_gates_will_not_write_does_not_hold_its_id` | 29360e6b86 |
| 12-31 | lu2, lu3 | - | continuation turn names no id | a delta body whose tail ends with an assistant message is a prefill continuation (`prefill_assistant`, `continue_final_message` AUTO), so the prompt ends inside that message and `server_delta_compose_prompt` found no seam to record at: `can_record` false, `comp.next` null, `finish()` wrote no stub, and `delta_state.response_id` was null while the answer carried a fresh id; the next request naming that id answered 409 `unknown_id`. The stub is written once, at `finish()`, so every hit kind took the same path (`hit partial` and `hit peer` alike) | `test_delta_partial.py::test_a_continued_turn_names_its_id_and_the_next_turn_hits_on_a_peer` (arms `peer` and `partial`) | 85d6ed954b |
| 12-31 | - | - | peer flush said `disk` and named nothing | `delta_flush` answered `state: disk` without saying which file, so an asker whose own listing of that peer's directories did not carry the record waited out the 5 s bound, logged `no peer holds it (http://127.0.0.1:PORT disk)`, and ran the turn cold at depth 0. `delta_flush` now names the file (`dir`, `name`), the asker reads it directly (`fetch_peer_record`), and what it cannot read is named with the reason | `test_delta_peer.py::test_a_peer_that_says_disk_names_its_record_file_and_the_asker_reads_it` | 268c30fbe3 |

## DeepSeek V4.1 on lab2x1 (:8090), build b14969 = 712b71f135, log of 2026-12-29/30

1926 `[delta]` lines in the window: hit seat 1428, ram 467, disk 14. The 409s:

| count | class | what happened | covered by | test |
|---|---|---|---|---|
| 10 | unknown_id | 6 within seconds of a restart: the id was made by the earlier process and no record carried it (write-through off, records every 600 s and at a stop). 4 mid-run, 766 s after the start: the state left every tier before any record carried it | the id stub written with the final event, read back when no tier holds the id, and the delta runs as `partial` (a resolved delta never answers gone) | `test_delta_partial.py::test_a_stub_resolves_an_id_whose_server_died_right_after_the_final` |
| 4 | gone | "deepest 26 of 560 tokens": the record was known, the deepest state any tier held was under 90% of the prompt | the partial hit: the deepest state is restored and the gap prefilled | `test_delta_partial.py::test_a_delta_after_its_owner_was_killed_runs_partial_and_answers_like_the_full_request` |
| 2 | media | an image or a file in the delta tail | not covered: media go through the full path by design, and the client sends no delta for them |
| 1 | prefix_changed | the template renders earlier messages differently once the new ones are appended | not covered: by design. The full body that follows still reuses the cache up to the point where the render changed |

Classes seen on the darwin pool and fixed on the s10 line, with the port that brings each to this branch:

| class | port |
|---|---|
| an older id unknown after the next turn's record superseded its own | a record carries the id its turn continued (`DLT2`): `test_delta_turns.py::test_a_retry_after_a_restart_resolves_the_id_the_next_turn_superseded_it` |
| a seat cut with a delta turn in flight wrote its state without the last finished response's record | the seat names the response it continues: `test_delta_turns.py::test_restart_after_an_inflight_turn_keeps_the_last_finished_id`, `test_delta_zero.py::test_a_record_written_mid_turn_from_a_restored_seat_carries_the_id` |
| a delta on a stopping server, or whose probe went unanswered, answered 409 | 503 shutting down: `test_delta_zero.py::test_a_delta_turn_on_a_stopping_server_is_503_not_409` |
| a proxy that sorted JSON keys made the params key differ | the params key compares JSON by value: `test_delta_turns.py::test_tools_with_their_keys_reordered_continue_the_delta` |
| a resend re-rendering its last user turn resumed far below it | the checkpoint cap keeps the turn-start state: `test_seat_turn_checkpoint.py::test_a_resend_that_rewrites_the_last_user_turn_resumes_at_its_start` |

## Cross-class tests

- `test_delta_chaos.py::test_all_owners_stop_gracefully_together_and_every_delta_hits` - every box stops at once
  and restarts; each conversation's next delta, on any box, must not 409.
- `test_delta_chaos.py::test_chaos_soak_500_turns_with_kills_restarts_and_takeovers` - 500 turns over 3 boxes with
  SIGKILLs, graceful restarts and router-style takeovers; 0 409s.
  On edc5971049 (production): 35 and 56 409s on the turns, 56 and 66 on the takeovers, in two runs. On this branch:
  0, 0 and 0 in three runs (8-9 SIGKILLs, 4-6 graceful restarts, 67-82 takeovers each).
- `test_delta_zero.py::test_soak_500_random_delta_turns_over_three_boxes` - 500 turns, random box per turn, no
  failures injected.

## Rule

A new live 409 gets a row here and a red test before its fix. The fix's sha goes in the last column when the test
turns green.
