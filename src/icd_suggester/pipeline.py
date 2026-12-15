"""The full RAG coder, the LLM-only baseline, and the guardrails.

RAG flow (open-book exam):
  1. EXTRACT   LLM reads the note, lists each condition with a status
               (current / history / family / negated / uncertain) and an ICD-style search phrase.
               If the LLM fails, fall back to the Phase 2 rules.
  2. RETRIEVE  search the codebook for each codable condition (+ combination queries)
               -> a candidate pool of real, billable codes.
  3. SELECT    LLM picks the final codes, ONLY from the pool, with evidence quotes.
  4. GUARD     reject anything that isn't a real billable code or wasn't in the pool;
               downgrade confidence if the evidence quote isn't actually in the note.
"""

from __future__ import annotations

import re

import simple_icd_10_cm as cm

from .codebook import load_codebook
from .context import CODABLE, combination_queries, extract_mentions
from .guideline_rules import apply_guideline_rules
from .llm import LLM

PER_QUERY_K = 10     # keyword-search candidates per search phrase
DENSE_K = 5          # extra meaning-search candidates per phrase (Phase 5)
COMBO_K = 5          # candidates per combination phrase
MAX_POOL = 80        # cap so the prompt stays small (free tiers limit tokens/minute)


# ---- guardrail helpers ---------------------------------------------------------

def normalize_code(code: str) -> str:
    """'e1122' / 'E11.22 ' / 'E11.22 - Type 2...' -> 'E11.22'."""
    parts = str(code).strip().upper().split()
    if not parts:
        return ""
    code = parts[0].rstrip(".,;:")
    try:
        dotted = cm.add_dot(code.replace(".", ""))  # always return the dotted form
        if cm.is_valid_item(dotted):
            return dotted
    except Exception:
        pass
    return code


def check_code(code: str, pool: set[str] | None = None) -> str | None:
    """Return None if the code passes, else the reason it's rejected."""
    if not cm.is_valid_item(code):
        return "not a real ICD-10-CM code (hallucinated)"
    if not cm.is_leaf(code):
        return "real but not billable (a category, not a leaf)"
    if pool is not None and code not in pool:
        return "not in the retrieved candidate list"
    return None


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def evidence_in_note(evidence: str, note: str) -> bool:
    """Models sometimes wrap the quote in quotation marks or add a full stop. Strip those first."""
    ev = str(evidence or "").strip().strip("\"'“”‘’").strip().rstrip(".")
    return bool(ev) and _squash(ev) in _squash(note)


# ---- the coder -----------------------------------------------------------------

class Suggester:
    """retriever: keyword search (BM25). dense: optional meaning search (Phase 5) whose hits are
    ADDED to the keyword hits, so the pool can only grow, never lose what BM25 found.
    use_rules: apply deterministic guideline rules after the LLM (Phase 5)."""

    def __init__(self, retriever, llm: LLM | None = None, dense=None, use_rules: bool = False):
        self.retriever = retriever
        self.llm = llm
        self.dense = dense
        self.use_rules = use_rules
        self.codebook = load_codebook()

    # Step 1
    def extract(self, note: str) -> tuple[list[dict], str]:
        if self.llm is not None:
            try:
                mentions = self.llm.extract(note)
                if isinstance(mentions, list):
                    return mentions, "llm"
            except Exception as e:
                print(f"[extract] LLM failed ({type(e).__name__}); using rules")
        rule = extract_mentions(note)
        return [
            {"text": m.text, "status": m.status, "evidence": m.evidence, "search_query": q}
            for m in rule
            for q in (m.queries or [m.text])
        ], "rules"

    # Step 2
    def retrieve(self, mentions: list[dict]) -> list[str]:
        pool: list[str] = []

        def add(hits):
            for h in hits:
                if h.code not in pool:
                    pool.append(h.code)

        codable = [m for m in mentions if m.get("status") in CODABLE]
        for m in codable:
            for q in {m.get("search_query") or "", m.get("text") or ""}:
                if q.strip():
                    add(self.retriever.search(q, PER_QUERY_K))
        if self.dense is not None:  # second pass so keyword hits keep their place at the front
            for m in codable:
                for q in {m.get("search_query") or "", m.get("text") or ""}:
                    if q.strip():
                        add(self.dense.search(q, DENSE_K))
        current = [m.get("search_query") or m.get("text", "") for m in codable if m["status"] == "current"]
        for q in combination_queries(current):
            add(self.retriever.search(q, COMBO_K))
        return pool[:MAX_POOL]

    def _format_candidates(self, pool: list[str]) -> str:
        lines = []
        for c in pool:
            e = self.codebook[c]
            note = ""
            if e.use_additional or e.code_first:
                note = " [" + "; ".join((e.use_additional + e.code_first))[:140].replace("\n", " ") + "]"
            lines.append(f"{c} | {e.description}{note}")
        return "\n".join(lines)

    # Steps 3 + 4
    def rag(self, note: str) -> dict:
        if self.llm is None:
            raise ValueError("RAG needs an LLM. Use baseline.rule_based_coder for the no-LLM version.")
        mentions, source = self.extract(note)
        codable = [m for m in mentions if m.get("status") in CODABLE]
        pool = self.retrieve(mentions)
        result = {"codes": [], "suggestions": [], "rejected": [], "unmatched": [],
                  "candidates": pool, "mentions": mentions, "extracted_by": source}
        if not codable or not pool:
            return result

        conditions = "\n".join(
            f"- {m.get('text')} [{m.get('status')}] evidence: \"{m.get('evidence', '')}\"" for m in codable
        )
        answer = self.llm.select(note, conditions, self._format_candidates(pool))
        result["unmatched"] = answer.get("unmatched", [])

        pool_set = set(pool)
        for s in answer.get("codes", []):
            code = normalize_code(s.get("code", ""))
            reason = check_code(code, pool_set)
            if reason:
                result["rejected"].append({"code": code, "reason": reason, **s})
                continue
            if code in result["codes"]:
                continue
            conf = s.get("confidence", "medium")
            flags = []
            if not evidence_in_note(s.get("evidence", ""), note):
                conf, flags = "low", ["evidence quote not found in note: review"]
            result["codes"].append(code)
            result["suggestions"].append({
                "code": code,
                "description": self.codebook[code].description,
                "condition": s.get("condition", ""),
                "evidence": s.get("evidence", ""),
                "confidence": conf,
                "rationale": s.get("rationale", ""),
                "flags": flags,
            })

        if self.use_rules:
            fixed, changes = apply_guideline_rules(result["codes"])
            result["rule_changes"] = changes
            if changes:
                by_code = {x["code"]: x for x in result["suggestions"]}
                for ch in changes:
                    if ch["added"] and ch["added"] not in by_code:
                        replaced = [by_code[c] for c in ch["removed"] if c in by_code]
                        by_code[ch["added"]] = {
                            "code": ch["added"],
                            "description": self.codebook[ch["added"]].description,
                            "condition": ", ".join(ch["removed"]) or "",
                            # keep the evidence of the code(s) the rule replaced
                            "evidence": " / ".join(x["evidence"] for x in replaced if x.get("evidence")),
                            "confidence": "high",
                            "rationale": f"{ch['reason']} (replaced {', '.join(ch['removed'])})",
                            "flags": ["set by guideline rule"],
                        }
                result["codes"] = fixed
                result["suggestions"] = [by_code[c] for c in fixed]
        return result

    # Baseline: "just ask the LLM", no search, no guardrails
    def llm_only(self, note: str) -> dict:
        if self.llm is None:
            raise ValueError("llm_only needs an LLM.")
        raw = self.llm.code_directly(note)
        codes = []
        for s in raw:
            c = normalize_code(s.get("code", ""))
            if c and c not in codes:
                codes.append(c)
        return {"codes": codes, "candidates": codes, "raw": raw}
