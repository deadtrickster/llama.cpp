# Delta 409 ledger

Every live 409 class gets a row here and a test that fails on the build that answered it, before the fix. A class is
green at the sha where its test first passes. The client acts on `code` only (`resend_full`), so what a row saves is
the re-prefill a full resend costs.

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

## Rule

A new live 409 gets a row here and a red test before its fix. The fix's sha goes in the last column when the test
turns green.
