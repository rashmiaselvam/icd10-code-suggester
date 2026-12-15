"""Score any coder against the frozen test set.

A "coder" is any function: note text -> {"codes": [...], "candidates": [...]}.
The same scorer is used for every approach (rules, LLM-only, RAG), so the
comparison is fair.

Metrics, in plain words:
  precision       of the codes we suggested, how many were right?
  recall          of the right codes, how many did we find?
  F1              one number balancing the two
  exact match     % of notes where we got the code set exactly right
  safety errors   codes from the note's must_not list (coding a negated,
                  uncertain or family condition as the patient's own). The
                  number a compliance team cares about most.
  invalid codes   suggested codes that don't exist or aren't billable (hallucinations)
  pool recall     % of right codes that search put in the candidate pool.
                  This is the ceiling for Phase 4: the LLM can only pick from the pool.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import pandas as pd
import simple_icd_10_cm as cm

DATA = Path(__file__).resolve().parents[2] / "data"
EVAL_FILE = DATA / "eval_notes.jsonl"


def file_hash(path: Path = EVAL_FILE) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_file_for(path: Path) -> Path:
    """eval_notes.jsonl -> eval_notes.sha256 ; eval_notes_fresh.jsonl -> eval_notes_fresh.sha256"""
    return Path(path).with_suffix(".sha256")


def freeze(path: Path = EVAL_FILE) -> str:
    """Record the test set's fingerprint. After this, any edit is detectable."""
    h = file_hash(path)
    hash_file_for(path).write_text(h + "\n")
    return h


def load_notes(path: Path = EVAL_FILE, check_frozen: bool = True) -> list[dict]:
    path = Path(path)
    hf = hash_file_for(path)
    if check_frozen and hf.exists():
        if hf.read_text().strip() != file_hash(path):
            print(f"WARNING: {path.name} changed since it was frozen. Results aren't comparable.")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(coder: Callable[[str], dict], notes: list[dict], verbose: bool = False) -> pd.DataFrame:
    rows = []
    for i, n in enumerate(notes, 1):
        if verbose:
            print(f"\r{i}/{len(notes)} {n['id']}", end="", flush=True)
        try:
            out = coder(n["note"])
        except Exception as e:  # one bad API call shouldn't kill the whole exam
            print(f"\n[{n['id']}] failed: {type(e).__name__}: {e}")
            out = {"codes": [], "candidates": []}
        pred, gold = set(out["codes"]), set(n["gold"])
        cand = set(out.get("candidates", out["codes"]))
        rows.append({
            "id": n["id"],
            "case_type": n["case_type"],
            "note": n["note"],
            "gold": sorted(gold),
            "pred": sorted(pred),
            "tp": len(pred & gold),
            "fp": len(pred - gold),
            "fn": len(gold - pred),
            "missed": sorted(gold - pred),
            "extra": sorted(pred - gold),
            "safety_errors": sorted(pred & set(n["must_not"])),
            "invalid": sorted(c for c in pred if not (cm.is_valid_item(c) and cm.is_leaf(c))),
            "exact": pred == gold,
            "pool_hits": len(gold & cand),
            "n_gold": len(gold),
        })
    if verbose:
        print()
    return pd.DataFrame(rows)


def _prf(df: pd.DataFrame) -> dict:
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "notes": len(df),
        "precision": round(p, 3),
        "recall": round(r, 3),
        "f1": round(f1, 3),
        "exact_match": round(df.exact.mean(), 3),
        "safety_errors": int(df.safety_errors.str.len().sum()),
        "invalid_codes": int(df.invalid.str.len().sum()),
        "pool_recall": round(df.pool_hits.sum() / df.n_gold.sum(), 3),
    }


def summarize(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    overall = pd.Series(_prf(df), name="overall")
    by_type = pd.DataFrame({t: _prf(g) for t, g in df.groupby("case_type")}).T
    return overall, by_type.sort_values("f1")
