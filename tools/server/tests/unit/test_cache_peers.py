import glob
import os
import shutil

import pytest
from utils import *

# A cache directory another replica writes. This process reads it on a local miss and never writes to it: no
# append, no punch, no journal, no eviction. These tests are about what a peer restore gives, and about the ways
# it must give nothing.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32
WT_TOKENS = 32

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 3
PROMPT_OTHER = "A red boat rocked at its mooring while the tide came in over the flat stones. " * 3


def make_server(cache_dir: str, log: str, alias: str = "qwen4exp") -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = alias
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 256               # the model's training context, and the server refuses more
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = GROUP_TOKENS
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def dir_state(path: str) -> dict:
    """what a directory holds: every file's size. A peer's directory must look the same after we read it"""
    return payload_files(path)


def wait_for_packs(cache_dir: str, timeout_s: float = 20.0) -> list[str]:
    """the writer lands a snapshot on its own thread and the server thread applies the result while a request
    runs, so a directory read straight after a reply races both: poll until the rows are there"""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        packs = glob.glob(os.path.join(cache_dir, "pkp-*.pack"))
        if packs and os.path.getsize(packs[0]) > 0:
            return packs
        time.sleep(0.05)
    return glob.glob(os.path.join(cache_dir, "pkp-*.pack"))


def write_a_conversation(cache_dir: str, log: str, alias: str = "qwen4exp", prompt: str = PROMPT,
                         model_file: str | None = None) -> dict:
    os.makedirs(cache_dir, exist_ok=True)
    server = make_server(cache_dir, log, alias=alias)
    if model_file is not None:
        server.model_file = model_file
    server.start()
    try:
        body = complete(server, prompt)
        wait_for_packs(cache_dir)
    finally:
        server.stop()

    # the record that names the rows is written when the conversation is released, and a clean shutdown flushes
    # the cache: a second pass over the same directory makes that deterministic
    for _ in range(3):
        if glob.glob(os.path.join(cache_dir, "l2p-*.spill")):
            break

        server = make_server(cache_dir, log + ".again", alias=alias)
        if alias == "qwen4exp" and model_file is not None:
            server.model_file = model_file
        server.start()
        try:
            complete(server, prompt)
            complete(server, "Hi.", n_predict=1)
        finally:
            server.stop()

    return body


def reader(cache_dir: str, log: str, peers: list[str], alias: str = "qwen4exp") -> ServerProcess:
    os.makedirs(cache_dir, exist_ok=True)
    server = make_server(cache_dir, log, alias=alias)
    server.cache_disk_peer = list(peers)

    try:
        server.start()
    except RuntimeError as err:
        pytest.fail(f"the server does not take --cache-tier-disk-peer {peers}: a peer's cache cannot be read at all. {err}")

    return server


def test_a_conversation_cached_by_another_replica_is_restored(tmp_path):
    """The reason for the feature: a failover must not pay for a cold prefill of a conversation the other
    replica already has on disk."""
    peer = str(tmp_path / "peer")
    mine = str(tmp_path / "mine")

    cold = write_a_conversation(str(tmp_path / "cold"), str(tmp_path / "cold.log"))
    write_a_conversation(peer, str(tmp_path / "peer.log"))
    before = dir_state(peer)

    server = reader(mine, str(tmp_path / "mine.log"), [peer])
    try:
        timings = complete(server, PROMPT)["timings"]
    finally:
        server.stop()

    assert timings["cache_n"] > 0, \
        f"a conversation on the peer's disk was not restored: {timings}. peer holds {sorted(before)}"

    # and the peer's directory is untouched: read, never written, punched or journaled into
    assert dir_state(peer) == before, \
        f"reading a peer changed its directory: {sorted(dir_state(peer))} against {sorted(before)}"


def test_a_group_the_peer_punched_mid_read_falls_back_to_prefill(tmp_path):
    """Between the index and the read a peer may reap what it indexed. Every group is verified, so a state that
    is half gone is a miss and the request prefills - it never installs what is left."""
    peer = str(tmp_path / "peer")
    mine = str(tmp_path / "mine")

    cold = write_a_conversation(str(tmp_path / "cold"), str(tmp_path / "cold.log"))
    write_a_conversation(peer, str(tmp_path / "peer.log"))

    # the reader indexes the peer when it starts; the peer's rows are damaged afterwards, which is the order a
    # punch in the middle of a read puts them in
    server = reader(mine, str(tmp_path / "mine.log"), [peer])
    server.start()
    try:
        packs = glob.glob(os.path.join(peer, "pkp-*.pack"))
        assert packs, f"precondition: the peer wrote no rows: {sorted(os.listdir(peer))}"
        for path in packs:
            with open(path, "r+b") as f:
                f.truncate(0)       # what a punch does to the bytes, without the journal telling anyone

        timings = complete(server, PROMPT)["timings"]
        body = complete(server, PROMPT)["content"]
        text = open(str(tmp_path / "mine.log")).read()
    finally:
        server.stop()

    # the property is that nothing half-read is ever installed: either the restore refused - and said so - or it
    # restored nothing at all, and the turn answers what a cold server answers either way
    refused = "cannot restore" in text or "processed in full" in text
    assert timings["cache_n"] == 0 or refused, \
        (f"a restore installed state from a pack the peer no longer has ({timings['cache_n']} tokens reused) and "
         f"said nothing about it")
    assert body == cold["content"], \
        f"the turn answered something else than a cold prefill: {body!r} != {cold['content']!r}"


def test_a_peer_of_another_model_key_is_never_restored_from(tmp_path, monkeypatch):
    """Another build or another configuration writes a different key. Its rows are not this model's state, and a
    restore from them would answer wrongly rather than miss. The key covers the context geometry and the cache
    types, so a peer that ran with --kv-unified (a different kind of pool) is a peer of another key."""
    peer = str(tmp_path / "peer")
    mine = str(tmp_path / "mine")
    # the path key: under the content keys a copy of the same bytes is the same model
    monkeypatch.setenv("LLAMA_ARG_CACHE_TIER_MODEL_KEY", "path")

    # a copy of the same weights under another name: the key covers the model file's own identity, so this is
    # the "another build, another file" case without changing how the model runs
    other_model = str(tmp_path / "other-model.gguf")
    shutil.copyfile(MODEL, other_model)

    write_a_conversation(peer, str(tmp_path / "peer.log"), model_file=other_model)

    # without a record on the peer there is nothing to refuse, and the test would prove nothing
    assert glob.glob(os.path.join(peer, "l2p-*.spill")), \
        f"precondition: the peer wrote no record: {sorted(os.listdir(peer))}"

    server = reader(mine, str(tmp_path / "mine.log"), [peer])
    try:
        timings = complete(server, PROMPT)["timings"]
    finally:
        server.stop()

    assert timings["cache_n"] == 0, \
        f"a peer written by another model key was restored from: {timings}"


def peer_files(peer_dir: str) -> dict:
    return payload_files(peer_dir)


def replica_with_a_peer(tmp_path, peer: str, log: str, **knobs) -> ServerProcess:
    """this replica, reading that peer, with whatever budget or reaper the path under test needs"""
    cache_dir = str(tmp_path / "mine")
    os.makedirs(cache_dir, exist_ok=True)
    sp = make_server(cache_dir, log)
    sp.cache_disk_peer = [peer]
    for name, value in knobs.items():
        setattr(sp, name, value)
    return sp


def test_a_peer_record_arriving_mid_run_is_priced_before_the_restore(tmp_path):
    """The peers are listed before the pool prices the restore. Priced first, the entry this replica still holds is
    the short one - or none - so the restore is granted and then wasted: the pool cannot host what the peer wrote.
    Refused up front, nothing is read, and the refusal prices the peer's own entry."""
    peer = str(tmp_path / "peer")
    os.makedirs(peer)

    # the reader is this replica, pricing cells: a static pool of the model's whole context, so the entry a
    # conversation that filled that context leaves cannot be hosted (its own length plus a token and a seat)
    server = replica_with_a_peer(tmp_path, peer, str(tmp_path / "mine.log"), kv_unified=True, pool_static=True)
    server.start()
    try:
        # a prompt long enough that the peer's reply fills the context, so its record needs more than the pool
        long_prompt = FOX * 12
        writer = make_server(peer, str(tmp_path / "peer.log"))
        writer.kv_unified = True    # a record is keyed by the geometry that wrote it, this flag among it
        writer.pool_static = True
        writer.n_predict = 200      # the server's own --n-predict is a cap on what a request may ask for
        writer.start()
        try:
            complete(writer, long_prompt, n_predict=200)
        finally:
            writer.stop()

        assert glob.glob(os.path.join(peer, "l2p-*.spill")), \
            f"precondition: the peer wrote no record: {sorted(os.listdir(peer))}"

        time.sleep(2.2)   # the 2000 ms default, counted from this replica's startup

        timings = complete(server, long_prompt, n_predict=1)["timings"]
        text = open(str(tmp_path / "mine.log")).read()
    finally:
        server.stop()

    evidence = "\n".join([l for l in text.splitlines() if "L2:" in l or "[pool]" in l][-10:])

    assert "peer refresh:" in text, f"the peers were never listed:\n{evidence}"
    assert "[pool] restore refused" in text, \
        f"the restore was priced over this replica's stale pick, not the peer's record:\n{evidence}"
    assert "cannot restore" not in text, \
        f"a restore the pool could not host was read before it was priced:\n{evidence}"
    assert timings["cache_n"] == 0, f"the turn claims reuse the refusal did not give it: {timings}"
    assert timings["predicted_n"] >= 1, f"the refused restore broke the request: {timings}"


def test_a_record_the_peer_writes_after_we_started_is_restored(tmp_path):
    """A replica listed its peers once, at startup, and a peer keeps writing: darwin@0 started at 14:47, darwin@1
    wrote a 170k conversation through to its own disk at 00:16, and the failover reprefilled ~130k tokens from a
    record that had been on the peer's disk the whole time - while a record the peer wrote the day before was the
    only one darwin@0 knew about."""
    peer = str(tmp_path / "peer")
    os.makedirs(peer)          # the peer's directory exists and holds nothing when the reader starts

    server = replica_with_a_peer(tmp_path, peer, str(tmp_path / "mine.log"))
    server.start()
    try:
        # the writer starts AFTER the reader, and finishes the conversation after it too
        write_a_conversation(peer, str(tmp_path / "peer.log"))
        assert glob.glob(os.path.join(peer, "l2p-*.spill")), \
            f"precondition: the peer wrote no record: {sorted(os.listdir(peer))}"

        # The default rate limit is 2000 ms and the clock starts at this replica's startup, so the request must come later than that.
        # The default is what is exercised here, not the flag: the same file then runs against a build that has no flag at all.
        time.sleep(2.2)

        timings = complete(server, PROMPT)["timings"]
        text = open(str(tmp_path / "mine.log")).read()
    finally:
        server.stop()

    assert timings["cache_n"] > 0, (
        f"a record the peer wrote after this replica started was not restored: {timings}\n" +
        "\n".join([l for l in text.splitlines() if "peer" in l or "no entry" in l][-6:]))
    # the restore is from the peer's rows, and the listing is what found them: a pass that happened to see the record at startup would prove nothing about a peer that keeps writing
    assert "peer refresh:" in text and "new record" in text, \
        ("the peers were never listed again after startup, so the record was not found by a re-listing\n" +
         "\n".join([l for l in text.splitlines() if "L2" in l][-8:]))
    assert "restored" in text and "row group" in text, \
        "the record was indexed but its rows were not read back through the peer's packs"


def test_the_peer_relisting_can_be_turned_off(tmp_path):
    """The flag is on by default and 0 is what turns it off: with it off this is the behaviour production had, one
    listing at startup and a re-prefill for anything the peer wrote since."""
    peer = str(tmp_path / "peer")
    os.makedirs(peer)

    server = replica_with_a_peer(tmp_path, peer, str(tmp_path / "mine.log"), cache_peer_refresh_ms=0)
    server.start()
    try:
        write_a_conversation(peer, str(tmp_path / "peer.log"))
        assert glob.glob(os.path.join(peer, "l2p-*.spill")), \
            f"precondition: the peer wrote no record: {sorted(os.listdir(peer))}"
        timings = complete(server, PROMPT)["timings"]
        text = open(str(tmp_path / "mine.log")).read()
    finally:
        server.stop()

    assert timings["cache_n"] == 0, f"the peers were listed again with the flag off: {timings}"
    assert "peer refresh:" not in text, \
        "a peer listing ran with --cache-tier-peer-refresh-ms 0"


def test_the_reaper_does_not_unlink_a_peers_record(tmp_path):
    """A peer's entry is a view of a file this replica does not own, but it sat in the same list as our own, so the
    reaper erased it and erase() unlinked the file - production had darwin@1 delete darwin@0's records."""
    peer = str(tmp_path / "peer")
    write_a_conversation(peer, str(tmp_path / "peer.log"))
    before = peer_files(peer)
    assert before, "precondition: the peer wrote nothing"

    server = replica_with_a_peer(tmp_path, peer, str(tmp_path / "mine.log"), cache_reap_seconds=1)
    server.start()
    try:
        timings = complete(server, PROMPT)["timings"]
        assert timings["cache_n"] > 0, f"precondition: the peer's conversation was not restored: {timings}"
        time.sleep(3.0)          # the reaper's threshold is one second
    finally:
        server.stop()

    assert peer_files(peer) == before, \
        f"the reaper unlinked a peer's record: {sorted(peer_files(peer))} against {sorted(before)}"


def test_a_superseding_write_does_not_unlink_a_peers_record(tmp_path):
    """The same list is walked by release_superseded: a longer snapshot of the conversation made this replica
    release the peer's shorter record - which deleted the peer's file."""
    peer = str(tmp_path / "peer")
    write_a_conversation(peer, str(tmp_path / "peer.log"))
    before = peer_files(peer)

    server = replica_with_a_peer(tmp_path, peer, str(tmp_path / "mine.log"))
    server.start()
    try:
        assert complete(server, PROMPT)["timings"]["cache_n"] > 0, "precondition: nothing was restored from the peer"
        complete(server, PROMPT + " And so the fox slept. ", n_predict=2)   # longer, so it supersedes
        time.sleep(1.0)
    finally:
        server.stop()

    assert peer_files(peer) == before, \
        f"a superseding write unlinked a peer's record: {sorted(peer_files(peer))} against {sorted(before)}"


def test_the_disk_budget_does_not_count_or_evict_a_peers_record(tmp_path):
    """disk_size() sums every spilled entry, the peer's included, so a budget far below the peer's own directory
    was spent on bytes this replica does not hold - and the eviction that followed deleted the peer's file."""
    peer = str(tmp_path / "peer")
    write_a_conversation(peer, str(tmp_path / "peer.log"))
    before = peer_files(peer)
    peer_bytes = sum(before.values())
    assert peer_bytes > 0

    server = replica_with_a_peer(tmp_path, peer, str(tmp_path / "mine.log"), cache_tier_disk_mib=1)   # 1 MiB, below the peer's
    server.start()
    try:
        assert complete(server, PROMPT)["timings"]["cache_n"] > 0, "precondition: nothing was restored from the peer"
        complete(server, PROMPT_OTHER, n_predict=2)      # would put this replica over its budget, if it counted
        time.sleep(1.0)
        text = open(str(tmp_path / "mine.log")).read()
    finally:
        server.stop()

    assert peer_files(peer) == before, \
        f"the budget evicted a peer's entry and took its file: {sorted(peer_files(peer))} against {sorted(before)}"
    assert "removing oldest spilled entry" not in text, \
        f"the budget acted on a peer's bytes: {[l for l in text.splitlines() if 'disk limit' in l][-3:]}"


def test_indexing_under_a_small_budget_does_not_remove_a_peers_records(tmp_path):
    """index_disk() runs its budget over every directory it scanned, the peer's included, and removed what did not
    fit - a peer directory larger than our --cache-tier-disk-mib lost its oldest records to our startup."""
    peer = str(tmp_path / "peer")

    # a peer directory with enough records that together they are over this replica's whole budget (the budget is
    # in whole MiB and a record here is a fifth of one, so it takes several)
    for i in range(9):
        write_a_conversation(peer, str(tmp_path / f"peer{i}.log"), prompt=PROMPT + f" Turn {i}. " * 3)

    before = peer_files(peer)
    n_records = len([n for n in before if n.startswith("l2p-")])
    record_bytes = sum(v for k, v in before.items() if k.startswith("l2p-"))
    assert n_records >= 6, f"precondition: the peer wrote {n_records} record(s): {sorted(before)}"
    assert record_bytes > 1 << 20, f"precondition: the peer's records hold {record_bytes} bytes, under the 1 MiB budget"

    server = replica_with_a_peer(tmp_path, peer, str(tmp_path / "mine.log"), cache_tier_disk_mib=1)   # 1 MiB
    server.start()
    try:
        time.sleep(1.0)
        text = open(str(tmp_path / "mine.log")).read()
    finally:
        server.stop()

    assert peer_files(peer) == before, \
        (f"indexing under our budget removed a peer's records: {sorted(peer_files(peer))} against {sorted(before)}\n" +
         "\n".join([l for l in text.splitlines() if "disk budget" in l or "not removing" in l][-4:]))


def test_a_ladder_degrade_does_not_unlink_a_peers_record(tmp_path):
    """The cache ladder drops a stale mirror when it degrades an entry: an entry restored from a peer is resident
    with the peer's path, and that drop unlinked the peer's file."""
    peer = str(tmp_path / "peer")
    write_a_conversation(peer, str(tmp_path / "peer.log"))
    before = peer_files(peer)
    assert before, "precondition: the peer wrote nothing"

    # the rung that degrades a resident entry: a RAM tier too small for what is resident forces it, and an entry
    # here is a fifth of the MiB the tier is sized in, so it takes a crowd of conversations to press
    server = replica_with_a_peer(tmp_path, peer, str(tmp_path / "mine.log"), cache_ram=1)
    server.start()
    try:
        assert complete(server, PROMPT)["timings"]["cache_n"] > 0, "precondition: nothing was restored from the peer"
        for i in range(9):
            complete(server, PROMPT_OTHER + f" Boat {i} sat at its mooring. " * 3, n_predict=2)
        time.sleep(1.0)
        text = open(str(tmp_path / "mine.log")).read()
    finally:
        server.stop()

    if "degraded entry" not in text:
        pytest.skip("this model's entries have no draft or checkpoint state for the ladder to drop, so the "
                    "stale-mirror rung never runs at test scale; the guard is the from_peer check in that block")

    assert peer_files(peer) == before, \
        (f"a ladder degrade unlinked a peer's record: {sorted(peer_files(peer))} against {sorted(before)}\n" +
         "\n".join([l for l in text.splitlines() if "degraded" in l or "not removing" in l][-4:]))


EXTRA = " The river wind turned over three smooth stones and the boats creaked. "
OWL = " Then the owl woke twice and sang."


def tokenize_ids(server: ServerProcess, text: str, add_bos: bool) -> list[int]:
    """the supersede chain is built from token ids: this dummy tokenizer re-tokenizes a concatenated string
    differently from the concatenation of its parts, and an exact-prefix supersede is about the ids"""
    for _ in range(20):
        res = server.make_request("POST", "/tokenize", data={
            "content": text, "add_special": add_bos, "parse_special": True})
        if res.status_code == 200 and res.body.get("tokens"):
            return res.body["tokens"]
        time.sleep(0.5)
    pytest.fail(f"/tokenize never answered: {res.status_code} {res.body}")


def complete_ids(server: ServerProcess, ids: list[int], n_predict: int) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": ids, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def record_tokens(path: str) -> int:
    """the token count a record's name carries: the tip it was written at"""
    return int(os.path.basename(path).split("-")[3])


def test_a_superseded_peer_record_does_not_cost_the_prompt(tmp_path):
    """A peer supersedes a conversation while this replica holds the older record indexed: the deeper one lands
    and the file we point at is unlinked under it. Taking that dead view failed the read, discarded the entry
    and prefilled the whole prompt, although the peer's deeper record covers nearly all of it."""
    peer = str(tmp_path / "peer")
    os.makedirs(peer)

    tk = make_server(peer, str(tmp_path / "tk.log"))
    tk.start()
    try:
        ids1 = tokenize_ids(tk, PROMPT, True)
        ids_extra = tokenize_ids(tk, EXTRA, False)
        ids_owl = tokenize_ids(tk, OWL, False)
    finally:
        tk.stop()
    # the tokenizer pass never completed, but a startup snapshot could still land: start the chain clean
    shutil.rmtree(peer)
    os.makedirs(peer)

    # pass 1: R1 = ids1 with no reply, so the record ends exactly at the tip
    sp = make_server(peer, str(tmp_path / "p1.log"))
    sp.start()
    try:
        complete_ids(sp, ids1, 0)
        wait_for_packs(peer)
    finally:
        sp.stop()
    r1 = glob.glob(os.path.join(peer, "l2p-*.spill"))
    assert len(r1) == 1, f"precondition: pass 1 left these records: {r1}"

    # the reader indexes R1 now and re-lists far outside this test - that is the stale view
    server = replica_with_a_peer(tmp_path, peer, str(tmp_path / "mine.log"), cache_peer_refresh_ms=600000)
    server.start()
    try:
        # pass 2: the deeper record of the same conversation, again ending at the tip
        sp = make_server(peer, str(tmp_path / "p2.log"))
        sp.start()
        try:
            complete_ids(sp, ids1 + ids_extra, 0)
            wait_for_packs(peer)
        finally:
            sp.stop()

        records = glob.glob(os.path.join(peer, "l2p-*.spill"))
        assert r1[0] not in records, \
            f"precondition: the peer kept R1, nothing superseded it: {sorted(records)}"
        assert any(record_tokens(p) >= len(ids1) + len(ids_extra) for p in records), \
            f"precondition: no record covers the deeper tip: {sorted(records)}"

        # a request past the dead record's tip: the peer's deeper record covers all but the tail of it
        body = complete_ids(server, ids1 + ids_extra + ids_owl, 4)
        cache_n = body["timings"]["cache_n"]
        text = open(str(tmp_path / "mine.log")).read()
        assert cache_n > 0, \
            (f"the dead peer view cost the whole prompt: cache_n {cache_n} of "
             f"{len(ids1) + len(ids_extra) + len(ids_owl)} tokens, while the peer's deeper record is on disk\n"
             + "\n".join([l for l in text.splitlines() if "L2:" in l][-8:]))
    finally:
        server.stop()


def test_a_peer_record_the_peer_unlinks_is_forgotten_at_the_next_refresh(tmp_path):
    """The refresh indexed records it had not seen and never dropped the ones whose file the peer unlinked: a
    dead view stayed in the index, kept winning the match, and every request that took it paid a failed read."""
    peer = str(tmp_path / "peer")
    write_a_conversation(peer, str(tmp_path / "peer.log"))
    records = glob.glob(os.path.join(peer, "l2p-*.spill"))
    assert records, "precondition: the peer wrote no record"

    server = replica_with_a_peer(tmp_path, peer, str(tmp_path / "mine.log"), cache_peer_refresh_ms=200)
    server.start()
    try:
        assert complete(server, PROMPT)["timings"]["cache_n"] > 0, "precondition: nothing was restored from the peer"

        # the peer reaps its records under its own budget: from here every view of them points at nothing
        # (one record alone is not enough: a short one the indexer never kept could be any element of the glob)
        for path in records:
            os.remove(path)

        # the re-list is rate-limited to --cache-tier-peer-refresh-ms and the startup listing just happened: the miss
        # below is answered by the refresh only past that window
        time.sleep(0.5)

        # an unrelated prompt misses, so the next refresh walks the directory without the file in it
        complete(server, PROMPT_OTHER + " Deck 3 sat above the waterline. " * 3, n_predict=2)

        text = ""
        deadline = time.time() + 5.0
        while time.time() < deadline:
            text = open(str(tmp_path / "mine.log")).read()
            if "dropping the view" in text:
                break
            time.sleep(0.2)

        assert "dropping the view" in text, \
            ("a peer record the peer unlinked stayed indexed: the refresh only ever adds\n"
             + "\n".join([l for l in text.splitlines() if "peer refresh" in l][-4:]))
    finally:
        server.stop()


LONG_FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 65
LONG_MORE = "Far up the valley the old stone bridge carried travellers over the cold water. " * 20
LONG_TAIL = " At first light the market opened."


def test_a_deeper_superseding_record_is_installed_under_the_unified_pool(tmp_path):
    """Production runs the unified pool, and its cells are priced before the load for the entry find() picks. The
    record that superseded the dead view is always deeper, so the retry has to be judged by the cells free right
    now - not by the depth the dead one would have needed."""
    peer = str(tmp_path / "peer")
    mine = str(tmp_path / "mine")
    os.makedirs(peer)
    os.makedirs(mine)

    def make_fixture(cache_dir: str, log: str, **knobs) -> ServerProcess:
        sp = ServerPreset.small_test()
        sp.n_ctx = 4096
        sp.n_slots = 1
        sp.n_predict = 0
        sp.temperature = 0.0
        sp.cache_ram = 16
        sp.cache_tier_disk_mib = 1024
        sp.cache_wt_tokens = WT_TOKENS
        sp.cache_group_tokens = GROUP_TOKENS
        sp.slot_save_path = cache_dir
        sp.log_path = log
        sp.env = {"CUDA_VISIBLE_DEVICES": ""}
        for name, value in knobs.items():
            setattr(sp, name, value)
        return sp

    tk = make_fixture(peer, str(tmp_path / "tk.log"))
    tk.start()
    try:
        ids1 = tokenize_ids(tk, LONG_FOX, True)
        ids_extra = tokenize_ids(tk, LONG_MORE, False)
        ids_tail = tokenize_ids(tk, LONG_TAIL, False)
    finally:
        tk.stop()
    shutil.rmtree(peer)
    os.makedirs(peer)

    assert len(ids1) > 1000, f"precondition: the first record covers only {len(ids1)} tokens"
    assert len(ids_extra) > 200, f"precondition: the deeper record adds only {len(ids_extra)} tokens"
    assert len(ids1) + len(ids_extra) + len(ids_tail) + 8 < 4096, "precondition: the request fits the context"

    # pass 1: R1 = ids1 with no reply, so the record ends exactly at the tip
    sp = make_fixture(peer, str(tmp_path / "p1.log"))
    sp.start()
    try:
        complete_ids(sp, ids1, 0)
        wait_for_packs(peer)
    finally:
        sp.stop()
    r1 = glob.glob(os.path.join(peer, "l2p-*.spill"))
    assert len(r1) == 1, f"precondition: pass 1 left these records: {r1}"

    # the reader indexes R1 now, under the unified pool of a production deploy
    server = make_fixture(mine, str(tmp_path / "mine.log"),
                          cache_disk_peer=[peer], cache_peer_refresh_ms=600000)
    server.start()
    try:
        sp = make_fixture(peer, str(tmp_path / "p2.log"))
        sp.start()
        try:
            complete_ids(sp, ids1 + ids_extra, 0)
            wait_for_packs(peer)
        finally:
            sp.stop()

        records = glob.glob(os.path.join(peer, "l2p-*.spill"))
        assert r1[0] not in records, f"precondition: the peer kept R1, nothing superseded it: {sorted(records)}"
        assert any(record_tokens(p) >= len(ids1) + len(ids_extra) for p in records), \
            f"precondition: no record covers the deeper tip: {sorted(records)}"

        body = complete_ids(server, ids1 + ids_extra + ids_tail, 4)
        cache_n = body["timings"]["cache_n"]
        text = open(str(tmp_path / "mine.log")).read()
        assert cache_n > len(ids1), \
            (f"the deeper record was not installed under the unified pool: cache_n {cache_n} of "
             f"{len(ids1) + len(ids_extra) + len(ids_tail)} tokens, while the first record covers {len(ids1)} "
             f"and the deeper one {len(ids1) + len(ids_extra)}\n"
             + "\n".join([l for l in text.splitlines() if "L2:" in l or "[pool]" in l][-10:]))
    finally:
        server.stop()
