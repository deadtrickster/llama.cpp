#!/usr/bin/env python3
"""Shares of the sampled small allocations of an alloc-sites window by where they come from: the HIP runtime
(a HIP call under our frame), request handling (JSON, templates, tokenizer, parsers), the KV cache and batch, ggml.
usage: alloc-share.py <dump a> <dump b>"""
import collections, importlib.util, os, re, sys

spec = importlib.util.spec_from_file_location("a", os.path.join(os.path.dirname(os.path.abspath(__file__)), "alloc-sites.py"))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)

CATS = [
    ("HIP/ROCm runtime", r"^(libamdhip64|libhsa-runtime64|librocblas|libamd_comgr|libLLVM|libhipblas)"),
    ("request: JSON/template/tokenizer/parser", r"(jinja|common_json|json|chat|template|tokeniz|peg|grammar|oaicompat|delta|ingest|format_literal|unicode|http)"),
    ("KV state write/read, batch", r"(state_write|state_read|batch_allocr|ubatch|kv_cache|kv_cells|memory_)"),
    ("ggml scheduler/graph", r"(ggml_backend_sched|gallocr|ggml_graph|graph_result|llm_graph|fusion|ggml_cuda_graph)"),
]


def main():
    A, B = a.load(sys.argv[1]), a.load(sys.argv[2])
    sym = a.Sym(B["maps"])
    tot = collections.Counter()
    rows = []
    for h, s in B["sites"].items():
        if s["kind"] != "malloc_small":
            continue
        dn = s["n"] - (A["sites"][h]["n"] if h in A["sites"] else 0)
        if dn > 0:
            rows.append((dn, s["f"][:24]))
    allf = sorted({f for _, fr in rows for f in fr})
    names = dict(zip(allf, sym.resolve(allf)))
    for dn, fr in rows:
        fns = [names[f] for f in fr]
        cat = "other"
        # the innermost frames decide: a HIP call anywhere below our first frame is the runtime's allocation
        first_ours = next((i for i, x in enumerate(fns) if a.OURS.match(x)), len(fns))
        if any(re.match(CATS[0][1], x) for x in fns[:first_ours + 1]):
            cat = CATS[0][0]
        else:
            joined = " ".join(fns[first_ours:first_ours + 8])
            for name, rx in CATS[1:]:
                if re.search(rx, joined):
                    cat = name
                    break
        tot[cat] += dn
    n = sum(tot.values())
    for k, v in tot.most_common():
        print(f"{v:>12} {100.0 * v / n:5.1f}%  {k}")


if __name__ == "__main__":
    main()
