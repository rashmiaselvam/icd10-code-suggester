"""Baseline coder: Phase 2 rules + Phase 1 search, no LLM.

For each codable mention, take the top search hit. Also add the top hit for any
combination query. This is the "before" number every later phase must beat.
"""

from __future__ import annotations

from .context import combination_queries, extract_mentions
from .retrieval import BM25Retriever


def rule_based_coder(note: str, retriever: BM25Retriever, pool_k: int = 20) -> dict:
    """Returns {"codes": final picks, "candidates": everything search surfaced}.

    "candidates" matters for evaluation: in Phase 4 the LLM may only choose from
    this pool, so if the right code isn't in it, no LLM can save us.
    """
    mentions = extract_mentions(note)
    codes, candidates = [], []

    def add(lst, code):
        if code not in lst:
            lst.append(code)

    for m in mentions:
        if not m.codable:
            continue
        best = None
        for q in m.queries:
            hits = retriever.search(q, pool_k)
            for h in hits:
                add(candidates, h.code)
            if hits and (best is None or hits[0].score > best.score):
                best = hits[0]
        if best:
            add(codes, best.code)

    for q in combination_queries([m.text for m in mentions if m.status == "current"]):
        hits = retriever.search(q, 10)
        for h in hits:
            add(candidates, h.code)
        if hits:
            add(codes, hits[0].code)

    return {"codes": codes, "candidates": candidates, "mentions": mentions}
