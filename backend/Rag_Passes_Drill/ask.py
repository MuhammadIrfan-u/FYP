"""ask.py - command-line interface: retrieve & answer with page references.

Usage:
    python ask.py "How should a player receive the ball on the back foot?"
    python ask.py                       # interactive mode
    python ask.py -k 8 --debug "..."    # show retrieved chunks
"""
from __future__ import annotations

import argparse
import textwrap

import config
from rag import answer


def show(question: str, k: int, threshold: float, debug: bool, extractive: bool) -> None:
    ans = answer(question, k=k, threshold=threshold, use_llm=False if extractive else None)
    print("\n=== Answer " + "=" * 60)
    print(ans.text)

    print("\n=== Sources (page refs) " + "=" * 47)
    if ans.grounded:
        for c in ans.chunks:
            print(f"  - {c.ref}  (similarity {c.score:.3f})")
    else:
        best = ans.chunks[0].score if ans.chunks else float("nan")
        print(f"  (no answer - best similarity {best:.3f}, threshold {threshold:.2f})")

    if debug:
        print("\n=== Debug: retrieved chunks " + "=" * 43)
        for i, c in enumerate(ans.chunks, 1):
            print(f"\n[{i}] {c.ref} | cosine={c.score:.3f}")
            print(textwrap.indent(textwrap.fill(c.text, 100), "    "))
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask questions about the indexed passing-drill documents.")
    ap.add_argument("question", nargs="*", help="question (omit for interactive mode)")
    ap.add_argument("-k", type=int, default=config.TOP_K, help="number of chunks to retrieve")
    ap.add_argument("--threshold", type=float, default=config.SIMILARITY_THRESHOLD)
    ap.add_argument("--debug", action="store_true", help="print the retrieved chunks")
    ap.add_argument("--extractive", action="store_true", help="skip the LLM; show best-matching sentences")
    args = ap.parse_args()

    if args.question:
        show(" ".join(args.question), args.k, args.threshold, args.debug, args.extractive)
        return
    print("Ask about passing & receiving drills (empty line to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        show(q, args.k, args.threshold, args.debug, args.extractive)


if __name__ == "__main__":
    main()
