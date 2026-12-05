"""evaluate.py - retrieval and groundedness evaluation for the passing-drill RAG.

Retrieval: a retrieved chunk counts as relevant if its (source, page) is in the
query's hand-labelled set of relevant pages (eval_queries.json).

    precision@k = (# relevant chunks in the top k) / k
    recall@k    = (# distinct relevant pages hit in the top k) / (# labelled pages)
    hit@k       = 1 if any of the top k is relevant
    MRR         = mean of 1 / (rank of the first relevant chunk)

Groundedness: every answer must cite (source, page) pairs that actually came back
from retrieval. A citation that resolves to no retrieved chunk is a fabricated
reference - the failure mode risk R-05 is about.

Usage:
    python evaluate.py                       # k = 1, 3, 5 in the configured mode
    python evaluate.py -k 1 3 5 10 --verbose
    python evaluate.py --compare             # dense vs hybrid, side by side
    python evaluate.py --tune                # in-scope vs out-of-scope similarity
    python evaluate.py --groundedness        # citation validity + refusal rate (needs GEMINI_API_KEY)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import config
from rag import retrieve

EVAL_FILE = Path(__file__).with_name("eval_queries.json")


def load() -> dict:
    return json.loads(EVAL_FILE.read_text(encoding="utf-8"))


def is_relevant(chunk, rel: list[dict]) -> bool:
    return any(chunk.source == r["source"] and chunk.page in r["pages"] for r in rel)


def measure(queries: list[dict], ks: list[int], mode: str, verbose: bool = False) -> dict:
    kmax = max(ks)
    sums = {k: {"p": 0.0, "r": 0.0, "hit": 0.0} for k in ks}
    mrr = 0.0
    for q in queries:
        chunks = retrieve(q["question"], kmax, mode=mode)
        flags = [is_relevant(c, q["relevant"]) for c in chunks]
        total_rel_pages = sum(len(r["pages"]) for r in q["relevant"])
        first = next((i for i, f in enumerate(flags) if f), None)
        mrr += 1.0 / (first + 1) if first is not None else 0.0
        for k in ks:
            top = flags[:k]
            sums[k]["p"] += sum(top) / k
            hit_pages = {(c.source, c.page) for c, f in zip(chunks[:k], top) if f}
            sums[k]["r"] += len(hit_pages) / total_rel_pages
            sums[k]["hit"] += 1.0 if any(top) else 0.0
        if verbose:
            marks = "".join("+" if f else "." for f in flags)
            print(f"[{marks}] {q['question']}")
            for c, f in zip(chunks, flags):
                tag = "/".join(c.retrievers) or "-"
                print(f"      {'REL' if f else '   '} {c.score:.3f}  {c.ref:<58} {tag}")
    n = len(queries)
    out = {k: {m: v / n for m, v in s.items()} for k, s in sums.items()}
    out["mrr"] = mrr / n
    return out


def evaluate(ks: list[int], verbose: bool, mode: str) -> None:
    queries = load()["in_scope"]
    res = measure(queries, ks, mode, verbose)
    print(f"\nRetrieval evaluation on {len(queries)} labelled queries "
          f"(chunk={config.CHUNK_SIZE}/{config.CHUNK_OVERLAP}, model={config.EMBED_MODEL}, mode={mode})\n")
    print(f"{'k':>4} | {'precision@k':>11} | {'recall@k':>8} | {'hit@k':>6}")
    print("-" * 40)
    for k in ks:
        print(f"{k:>4} | {res[k]['p']:>11.3f} | {res[k]['r']:>8.3f} | {res[k]['hit']:>6.3f}")
    print(f"\nMRR@{max(ks)}: {res['mrr']:.3f}")


def compare(ks: list[int]) -> None:
    """Dense-only versus hybrid (dense + BM25 fused with RRF)."""
    queries = load()["in_scope"]
    dense = measure(queries, ks, "dense")
    hybrid = measure(queries, ks, "hybrid")
    print(f"\nDense vs hybrid retrieval on {len(queries)} labelled queries "
          f"(candidates={config.CANDIDATE_K}, rrf_k={config.RRF_K})\n")
    print(f"{'metric':>12} | {'dense':>7} | {'hybrid':>7} | {'delta':>7}")
    print("-" * 44)
    for k in ks:
        for m, name in (("p", "precision"), ("r", "recall"), ("hit", "hit")):
            d, h = dense[k][m], hybrid[k][m]
            print(f"{name + '@' + str(k):>12} | {d:>7.3f} | {h:>7.3f} | {h - d:>+7.3f}")
    print(f"{'MRR':>12} | {dense['mrr']:>7.3f} | {hybrid['mrr']:>7.3f} | {hybrid['mrr'] - dense['mrr']:>+7.3f}")


def tune(mode: str) -> None:
    """Top-1 similarity for in-scope vs out-of-scope queries, to choose the threshold."""
    data = load()
    ins = [(q["question"], max(c.score for c in retrieve(q["question"], 1, mode=mode)))
           for q in data["in_scope"]]
    outs = [(q, max(c.score for c in retrieve(q, 1, mode=mode))) for q in data["out_of_scope"]]
    print("In-scope top-1 similarity:")
    for q, s in sorted(ins, key=lambda x: x[1]):
        print(f"  {s:.3f}  {q}")
    print("\nOut-of-scope top-1 similarity:")
    for q, s in sorted(outs, key=lambda x: -x[1]):
        print(f"  {s:.3f}  {q}")
    lo_in, hi_out = min(s for _, s in ins), max(s for _, s in outs)
    print(f"\nmin in-scope = {lo_in:.3f}, max out-of-scope = {hi_out:.3f}, "
          f"current threshold = {config.SIMILARITY_THRESHOLD:.2f}")
    t = config.SIMILARITY_THRESHOLD
    print(f"At threshold {t:.2f}: {sum(s >= t for _, s in ins)}/{len(ins)} in-scope answered, "
          f"{sum(s < t for _, s in outs)}/{len(outs)} out-of-scope refused")
    best, best_acc = t, -1.0
    for cand in [i / 100 for i in range(40, 86)]:
        acc = (sum(s >= cand for _, s in ins) + sum(s < cand for _, s in outs)) / (len(ins) + len(outs))
        if acc > best_acc:
            best, best_acc = cand, acc
    print(f"Best threshold on this set: {best:.2f} ({best_acc:.1%} of queries handled correctly)")


def groundedness(k: int, mode: str) -> None:
    """Do the generated answers cite only pages that retrieval actually returned?"""
    from rag import answer, citations, has_llm_credentials
    if not has_llm_credentials():
        print("GEMINI_API_KEY is not set (backend/.env.local): skipping groundedness.")
        return
    data = load()
    n_cited = n_valid = n_labelled = 0
    answered = 0
    bad: list[str] = []
    for q in data["in_scope"]:
        ans = answer(q["question"], k=k, mode=mode)
        if not ans.grounded:
            continue
        answered += 1
        retrieved = {(c.source, c.page) for c in ans.chunks}
        for src, page in citations(ans.text):
            n_cited += 1
            # A citation is valid when it names a chunk this answer was shown.
            match = next((r for r in retrieved if r[0] == src and r[1] == page), None)
            if match:
                n_valid += 1
                if any(src == r["source"] and page in r["pages"] for r in q["relevant"]):
                    n_labelled += 1
            else:
                bad.append(f"{q['question']} -> ({src}, p. {page})")

    refused = sum(1 for q in data["out_of_scope"] if not answer(q, k=k, mode=mode).grounded)

    n_in, n_out = len(data["in_scope"]), len(data["out_of_scope"])
    print(f"\nGroundedness on {n_in} in-scope + {n_out} out-of-scope queries "
          f"(k={k}, mode={mode}, model={config.LLM_MODEL})\n")
    print(f"  in-scope answered          : {answered}/{n_in}")
    print(f"  out-of-scope refused       : {refused}/{n_out}")
    print(f"  citations emitted          : {n_cited} ({n_cited / max(answered, 1):.1f} per answer)")
    print(f"  citations resolvable       : {n_valid}/{n_cited}"
          + (f" ({n_valid / n_cited:.1%})" if n_cited else ""))
    print(f"  cited a labelled page      : {n_labelled}/{n_cited}"
          + (f" ({n_labelled / n_cited:.1%})" if n_cited else ""))
    if bad:
        print(f"\n  unresolvable citations ({len(bad)}):")
        for b in bad[:10]:
            print(f"    {b}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--mode", default=config.RETRIEVAL_MODE, choices=["dense", "hybrid"])
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--groundedness", action="store_true")
    a = ap.parse_args()
    if a.tune:
        tune(a.mode)
    elif a.compare:
        compare(sorted(a.k))
    elif a.groundedness:
        groundedness(max(a.k), a.mode)
    else:
        evaluate(sorted(a.k), a.verbose, a.mode)
