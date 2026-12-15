"""Run the exam from the command line.

    python scripts/evaluate.py                       # rules baseline only (no API key needed)
    python scripts/evaluate.py --llm                 # + LLM only, RAG v1, RAG v1 + rules
    python scripts/evaluate.py --llm --dense         # + meaning search (needs sentence-transformers)
    python scripts/evaluate.py --llm --exam fresh    # the held-out 20-note exam

LLM settings come from environment variables (see .env.example).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icd_suggester import pipeline as P  # noqa: E402
from icd_suggester.baseline import rule_based_coder  # noqa: E402
from icd_suggester.evaluate import DATA, load_notes, run, summarize  # noqa: E402
from icd_suggester.guideline_rules import apply_guideline_rules  # noqa: E402
from icd_suggester.retrieval import BM25Retriever  # noqa: E402


def with_rules(coder):
    def wrapped(note):
        out = dict(coder(note))
        out["codes"], _ = apply_guideline_rules(out["codes"])
        return out
    return wrapped


def pooled(fn, size):
    def wrapped(note):
        P.MAX_POOL = size
        return fn(note)
    return wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exam", choices=["v1.1", "fresh"], default="v1.1")
    ap.add_argument("--llm", action="store_true", help="include LLM-based coders")
    ap.add_argument("--dense", action="store_true", help="include meaning search (Phase 5)")
    ap.add_argument("--out", default=None, help="save the table as CSV")
    args = ap.parse_args()

    path = DATA / ("eval_notes.jsonl" if args.exam == "v1.1" else "eval_notes_fresh.jsonl")
    notes = load_notes(path)
    r = BM25Retriever()
    configs = {"Rules + search": lambda n: rule_based_coder(n, r)}

    if args.llm:
        from icd_suggester.llm import LLM
        from icd_suggester.pipeline import Suggester

        llm = LLM()
        base = Suggester(r, llm)
        configs.update({
            "LLM only": base.llm_only,
            "RAG v1": pooled(base.rag, 60),
            "RAG v1 + rules": with_rules(pooled(base.rag, 60)),
        })
        if args.dense:
            from icd_suggester.retrieval import DenseRetriever

            dense = Suggester(r, llm, dense=DenseRetriever())
            configs.update({
                "RAG + dense": pooled(dense.rag, 80),
                "RAG v2 (dense + rules)": with_rules(pooled(dense.rag, 80)),
            })

    rows = {}
    for name, coder in configs.items():
        print(f"running {name} ...")
        rows[name] = summarize(run(coder, notes, verbose=True))[0]
    table = pd.DataFrame(rows).T.drop(columns="notes")
    print(f"\nExam: {args.exam} ({len(notes)} notes)\n")
    print(table.to_markdown())
    if args.out:
        table.to_csv(args.out)


if __name__ == "__main__":
    main()
