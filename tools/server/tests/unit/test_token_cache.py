import pytest
from utils import *

# LLAMA_SERVER_TOKEN_CACHE_MIB: the ids of large prompt parts come from a cache keyed by their text. With a projector
# loaded, a prompt without media takes the text path then. Prompts and greedy replies must equal the uncached server's.

TEXT = " ".join(f"line {i}: the quick brown fox jumps over the lazy dog <|im_end|> and keeps running." for i in range(50))


def turns(server: ServerProcess, n_turns: int) -> list[tuple[int, str]]:
    out = []
    msgs = [{"role": "system", "content": "You are a helpful assistant."}]
    for t in range(n_turns):
        msgs.append({"role": "user", "content": f"turn {t}: " + TEXT})
        # twice: the second request finds its parts cached
        for _ in range(2):
            res = server.make_request("POST", "/chat/completions", data={
                "messages": msgs, "max_tokens": 8, "temperature": 0.0, "cache_prompt": False,
            })
            assert res.status_code == 200, res.body
            content = res.body["choices"][0]["message"]["content"]
            out.append((res.body["usage"]["prompt_tokens"], content))
        msgs.append({"role": "assistant", "content": content + " " + TEXT})
    return out


@pytest.mark.parametrize("no_mmproj", [False, True])
def test_token_cache_same_prompt(no_mmproj: bool):
    results = []
    for env in [None, {"LLAMA_SERVER_TOKEN_CACHE_MIB": "16"}]:
        server = ServerPreset.tinygemma3()
        server.no_mmproj = no_mmproj
        server.env = env
        server.n_ctx = 32768
        server.n_slots = 1
        server.start()
        try:
            results.append(turns(server, 3))
        finally:
            server.stop()
    assert results[0] == results[1]
    assert len(TEXT) > 4096 and results[0][0][0] > 500
