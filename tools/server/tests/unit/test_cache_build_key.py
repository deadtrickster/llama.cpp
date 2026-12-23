import glob
import os

import pytest
from utils import *

# LLAMA_CACHE_KEY_BUILD puts the build identity into the disk cache key: records another build wrote are not
# restored, records this build wrote are

from test_cache_peers import MODEL, PROMPT, make_server, complete, wait_for_packs


def run(cache_dir: str, log: str, build: str | None, prompts: list[str]) -> list[dict]:
    os.makedirs(cache_dir, exist_ok=True)
    server = make_server(cache_dir, log)
    if build is not None:
        server.env = {**server.env, "LLAMA_CACHE_KEY_BUILD": build}
    server.start()
    try:
        out = [complete(server, p) for p in prompts]
        wait_for_packs(cache_dir)
    finally:
        server.stop()
    return out


def write(cache_dir: str, log: str, build: str | None) -> None:
    for i in range(3):
        run(cache_dir, f"{log}.{i}", build, [PROMPT, "Hi."])
        if glob.glob(os.path.join(cache_dir, "l2p-*.spill")):
            return
    pytest.fail(f"precondition: no record written: {sorted(os.listdir(cache_dir))}")


def test_records_of_another_build_are_not_restored(tmp_path):
    d = str(tmp_path / "cache")
    write(d, str(tmp_path / "w.log"), "build-a")

    other = run(d, str(tmp_path / "b.log"), "build-b", [PROMPT])[0]
    assert other["timings"]["cache_n"] == 0, f"a record of another build was restored: {other['timings']}"

    off = run(d, str(tmp_path / "off.log"), None, [PROMPT])[0]
    assert off["timings"]["cache_n"] == 0, f"a build-keyed record was restored with the key off: {off['timings']}"

    same = run(d, str(tmp_path / "a.log"), "build-a", [PROMPT])[0]
    assert same["timings"]["cache_n"] > 0, f"a record of this build was not restored: {same['timings']}"
    assert same["content"] == other["content"]


def test_build_1_names_this_binary(tmp_path):
    d = str(tmp_path / "cache")
    run(d, str(tmp_path / "one.log"), "1", ["Hi."])
    text = "".join(open(p).read() for p in glob.glob(str(tmp_path / "one.log*")))
    assert "carries build b" in text, "LLAMA_CACHE_KEY_BUILD=1 did not name the build"
