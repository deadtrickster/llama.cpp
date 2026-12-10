import re
import threading
import time

from utils import *

# [pool-uma] On an integrated GPU the device memory IS the host memory: on the gfx1151 "Strix Halo" APUs
# (lubuntu1/2/3) ROCm allocates the pool's cells through the GTT, which is system RAM. The free figure the
# elastic pool prices a grow against is then free GTT, and it never sees the host running out. lubuntu1,
# 2026-12-10 01:19: the pool grew +2, +5.2 and +6.0 GiB restoring 65k/170k/220k-token conversations, GTT
# reached 115 GB against 1 GiB of MemAvailable, and the kernel OOM-killed the server (which then wedged in
# amdgpu teardown and needed a reboot). --seq-max-headroom is held back against the device's own figure,
# so it does not save the host either.
#
# The rule: on a host-shared device (ggml_backend_dev_type() == GGML_BACKEND_DEVICE_TYPE_IGPU, which the
# HIP build sets from hipDeviceProp.integrated) the free figure the pool prices against is
# min(device free, host MemAvailable from /proc/meminfo). A grow that does not fit is refused the same way
# a full discrete card refuses it, so the existing eviction/spill ladder answers. A discrete device never
# consults the host.
#
# There is no APU on this box, so the fake device of test_pool_elastic.py (LLAMA_SERVER_POOL_SELFTEST=
# <budget_mib>:<id_mib>) takes an optional ":uma" third field - this fake device is the host's own RAM -
# and LLAMA_SERVER_HOST_MEM_AVAILABLE_MIB fakes the host figure. Under ":uma" it is a capacity in MiB and
# falls as the pool spends, the way the kernel's MemAvailable does, so a fake host of C MiB prices exactly
# like the proven fake-device wall of test_pool_elastic.py at the same C. Both hooks are test scaffolding;
# production consults the device's real type and reads /proc/meminfo.

HOST_ENV = "LLAMA_SERVER_HOST_MEM_AVAILABLE_MIB"

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)


def _mk(log_path: str, host_mib: str, uma: bool = True, n_slots: int = 1,
        headroom_mib: int | None = None) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = n_slots
    sp.n_ctx = 512
    sp.n_batch = 256
    sp.kv_unified = True
    sp.n_predict = 8
    sp.temperature = 0.0
    sp.cache_ram = 0
    sp.spec_type = "none"
    sp.debug = True
    sp.n_gpu_layer = 0
    sp.log_path = log_path
    sp.env = {
        "CUDA_VISIBLE_DEVICES": "",
        # the device budget never bites here (1 GiB): the host figure is the only wall this file sets
        "LLAMA_SERVER_POOL_SELFTEST": "1024.0:0" + (":uma" if uma else ""),
        HOST_ENV: host_mib,
    }
    if headroom_mib is not None:
        sp.env["LLAMA_ARG_SEQ_MAX_HEADROOM"] = str(headroom_mib)
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def _complete(sp: ServerProcess, prompt: str, timeout: float = 60):
    return sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": 8, "temperature": 0.0, "cache_prompt": True}, timeout=timeout)


def _grew_lines(log: str):
    # the resize INFO line ("[pool] 256 -> 512 cells (256 held, ...") is the only one that says a grow
    # LANDED. The same "N -> M cells" pattern also opens the DEBUG pricing line of every candidate that
    # did NOT fit ("[pool] 256 -> 512 cells does not fit: ...") - counting those as grows reads a refusal
    # as the thing it refused.
    return [(int(a), int(b)) for a, b in re.findall(r"\[pool\] (\d+) -> (\d+) cells \(", log) if int(b) > int(a)]


def _wait_log(path: str, ok, timeout: float = 3.0) -> str:
    """The server's log is written by the async common_log worker: a read the instant a request returns
    can still miss the lines that request just caused (measured: the same binary, the same test, red on
    the assert and green on the one after it, across two runs). Poll until ok(text) or the deadline."""
    text = ""
    deadline = time.time() + timeout
    while True:
        text = _log(path)
        if ok(text) or time.time() >= deadline:
            return text
        time.sleep(0.05)


def _host_refusals(log: str):
    """[pool] refusal lines naming the host figure as part of the verdict (a grow that LANDED carries the
    figure too - the pricing string - so this matches refusals only)"""
    return [l for l in log.splitlines() if "[pool]" in l and "host MemAvailable" in l
            and re.search(r"do(es)? not fit", l)]


def test_a_uma_grow_past_host_mem_available_is_refused():
    """The red case from lubuntu1: the device (here the 1 GiB fake one) would pay for the grow, but the
    host has nothing. The grow must be refused with the host figure in the refusal, and the server must
    still be a server afterwards."""
    log = server_log_path()
    sp = _mk(log, host_mib="0")
    sp.start(timeout_seconds=180)
    try:
        try:
            _complete(sp, _prompt_of(sp, 700), timeout=15)  # needs a grow the host cannot pay for
        except Exception:
            pass  # the refusal shape (an error answer or no answer) is not what this asserts
        text = _wait_log(log, lambda t: _host_refusals(t) or _grew_lines(t))

        refusals = _host_refusals(text)
        assert refusals, (
            "a grow was priced with the host at 0 MiB available and no [pool] line said so: "
            f"{[l for l in text.splitlines() if '[pool]' in l][-6:]}")
        assert not _grew_lines(text), (
            f"the pool grew while the host had nothing to pay for it: {_grew_lines(text)}")

        r = _complete(sp, "A short one. " + _prompt_of(sp, 20))
        assert r.status_code == 200, r.body  # the refusal refused a grow, not the server
    finally:
        sp.stop()


def test_a_discrete_device_never_consults_the_host():
    """The control for the other half of the rule: a device that is NOT host-shared keeps its own figure.
    The host says 0 MiB and the grow happens anyway, byte-identical to today's behaviour."""
    log = server_log_path()
    sp = _mk(log, host_mib="0", uma=False)
    sp.start(timeout_seconds=180)
    try:
        prompt = _prompt_of(sp, 700)
        r = _complete(sp, prompt)
        assert r.status_code == 200, r.body
        assert r.body["tokens_evaluated"] >= 700

        text = _wait_log(log, _grew_lines)
        assert _grew_lines(text), "the discrete fixture did not grow: the control proves nothing"
        assert not _host_refusals(text), (
            f"a discrete device consulted the host: {_host_refusals(text)[:2]}")
    finally:
        sp.stop()


def test_a_uma_grow_within_host_mem_available_is_allowed():
    """The other control: a UMA device with room on the host behaves like the discrete one - the grow
    happens and the prompt is served."""
    log = server_log_path()
    sp = _mk(log, host_mib="64")
    sp.start(timeout_seconds=180)
    try:
        r = _complete(sp, _prompt_of(sp, 700))
        assert r.status_code == 200, r.body
        assert r.body["tokens_evaluated"] >= 700

        text = _wait_log(log, _grew_lines)
        assert _grew_lines(text), "the pool did not grow for a 700-token prompt with a 64 MiB host"
        assert not _host_refusals(text), f"a fitting grow was refused against the host: {_host_refusals(text)[:2]}"
    finally:
        sp.stop()


def test_seq_max_headroom_is_held_against_host_mem_available():
    """--seq-max-headroom is held back inside the same fits() check, so on a UMA device the headroom
    counts against the host figure too: 2 MiB of host with 16 MiB held back refuses a grow of well
    under 1 MiB that the same host without headroom allows (the margin is the self-test's own book:
    ~0.3 MiB per 256 cells, ~0.9 MiB needed with the --pool-min-ctx reserve against 1.7 MiB free)."""
    def run(headroom_mib: int):
        log = server_log_path()
        sp = _mk(log, host_mib="2", headroom_mib=headroom_mib)
        sp.start(timeout_seconds=180)
        try:
            try:
                status = _complete(sp, _prompt_of(sp, 700), timeout=15).status_code
            except Exception:
                status = None
            text = _wait_log(log, lambda t: _host_refusals(t) or _grew_lines(t))
            return status, _grew_lines(text), _host_refusals(text)
        finally:
            sp.stop()

    status, grows, refusals = run(0)
    assert status == 200 and grows, (
        f"the shape the headroom test refuses must be served without a headroom: status {status}, grows {grows}")

    status, grows, refusals = run(16)
    assert refusals, "with 16 MiB held back against a 2 MiB host, no [pool] line refused the grow"
    assert not grows, f"the grow landed despite the headroom the host cannot leave: {grows}"


def test_three_conversations_at_a_uma_wall_are_served_by_eviction():
    """The production shape: conversations arrive one after another, the host fills up, and from the
    wall on every grow is refused against the host figure while the ladder (evict, offload, suspend)
    keeps answering. Same wall fixture as test_pool_elastic.py at 6 MiB - there the fake DEVICE is the
    wall, here the 6 MiB fake HOST is (the fake device has 1 GiB): on the base build, which never
    consults the host, nothing is refused and this is red."""
    log = server_log_path()
    sp = _mk(log, host_mib="6", n_slots=3)
    sp.n_ctx = 2048
    sp.n_batch = 512
    sp.n_predict = 700
    sp.n_threads = 1
    sp.start(timeout_seconds=180)

    def gen(k, prompt, n):
        try:
            res[k] = sp.make_request("POST", "/completion", data={
                "prompt": prompt, "n_predict": n, "temperature": 0.0,
                "cache_prompt": True, "ignore_eos": True}, timeout=120)
        except Exception as e:
            res[k] = e

    res = {}
    threads = []
    try:
        for k, n_prompt in [("A", 1000), ("B", 1000), ("C", 1000)]:
            t = threading.Thread(target=gen, args=(k, f"{k}. " + _prompt_of(sp, n_prompt), 700))
            t.start()
            threads.append(t)
            deadline = time.time() + 30
            while time.time() < deadline:
                if re.search(r"task \d+ \| n_gen = 1,", _log(log)):
                    break
                time.sleep(0.05)
            time.sleep(0.05)
        for t in threads:
            t.join(timeout=300)
        text = _wait_log(log, _host_refusals, timeout=5.0)
    finally:
        sp.stop()

    for k in "ABC":
        assert k in res and not isinstance(res[k], Exception), f"{k}: the server died: {res.get(k)!r}"
        assert res[k].status_code == 200, f"{k}: {res[k].body}"

    refusals = _host_refusals(text)
    assert refusals, (
        "three conversations past a 6 MiB host and no grow was refused against it: "
        f"{[l for l in text.splitlines() if '[pool]' in l][-6:]}")
    assert re.search(r"do(es)? not fit", text), (
        f"the host-bounded free figure never produced a refusal: {refusals[:2]}")
