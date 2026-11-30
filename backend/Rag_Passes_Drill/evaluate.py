"""evaluate.py - retrieval evaluation with precision@k (plus recall@k / hit@k / MRR).

A retrieved chunk counts as relevant if its (paper, page) is in the query's
hand-labelled set of relevant pages (eval_queries.json).

precision@k = (# relevant chunks in the top k) / k

Usage:
    python evaluate.py                 # k = 1, 3, 5
    python evaluate.py -k 1 3 5 10 --verbose
    python evaluate.py --tune          # report similarity scores for in-scope vs out-of-scope queries
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import config
from rag import retrieve

EVAL_FILE = Path(__file__).with_name("eval_queries.json")


def is_relevant(chunk, rel: list[dict]) -> bool:
    return any(chunk.source == r["source"] and chunk.page in r["pages"] for r in rel)


def evaluate(ks: list[int], verbose: bool) -> None:
    data = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    queries = data["in_scope"]
    kmax = max(ks)
    sums = {k: {"p": 0.0, "r": 0.0, "hit": 0.0} for k in ks}
    mrr = 0.0

    for q in queries:
        chunks = retrieve(q["question"], kmax)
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
            marks = "".join("✓" if f else "·" for f in flags)
            print(f"[{marks}] {q['question']}")
            for c, f in zip(chunks, flags):
                print(f"      {'REL' if f else '   '} {c.score:.3f}  {c.ref}")

    n = len(queries)
    print(f"\nRetrieval evaluation on {n} labelled queries "
          f"(chunk={config.CHUNK_SIZE}/{config.CHUNK_OVERLAP}, model={config.EMBED_MODEL})\n")
    print(f"{'k':>4} | {'precision@k':>11} | {'recall@k':>8} | {'hit@k':>6}")
    print("-" * 40)
    for k in ks:
        s = sums[k]
        print(f"{k:>4} | {s['p']/n:>11.3f} | {s['r']/n:>8.3f} | {s['hit']/n:>6.3f}")
    print(f"\nMRR@{kmax}: {mrr/n:.3f}")


def tune() -> None:
    """Show top-1 similarity for in-scope vs out-of-scope queries to choose the threshold."""
    data = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    ins = [(q["question"], retrieve(q["question"], 1)[0].score) for q in data["in_scope"]]
    outs = [(q, retrieve(q, 1)[0].score) for q in data["out_of_scope"]]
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    tune() if a.tune else evaluate(sorted(a.k), a.verbose)
