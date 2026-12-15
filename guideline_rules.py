"""Deterministic coding-guideline checks, applied AFTER the LLM picks codes.

Idea: rules for what's certain, AI for what needs judgement. Some coding rules
are fixed facts, not judgement calls:

  - Hypertension + CKD          -> I12.x, never I10         (guideline presumes the link)
  - Hypertension + heart failure -> I11.0, never I10
  - Hypertension + CKD + HF     -> I13.x
  - E11.9 "without complications" can't sit next to another E11 code

The prompt tells the LLM these rules, and it still slipped once (N35). So we
enforce them in code. Every change is logged with a reason, so a human can see
exactly what the rule layer did and why.
"""

from __future__ import annotations

CKD_EARLY = {"N18.1", "N18.2", "N18.30", "N18.31", "N18.32", "N18.4", "N18.9"}  # stage 1-4 / unspecified
CKD_LATE = {"N18.5", "N18.6"}                                                     # stage 5 / ESRD
HYPERTENSIVE = {"I10", "I11.0", "I11.9", "I12.0", "I12.9", "I13.0", "I13.10", "I13.11", "I13.2"}


def _has_hf(codes: set[str]) -> bool:
    return any(c.startswith("I50.") for c in codes)


def apply_guideline_rules(codes: list[str]) -> tuple[list[str], list[dict]]:
    """Return (fixed codes, list of changes). Order of the input is kept where possible."""
    out = list(dict.fromkeys(codes))  # dedupe, keep order
    s = set(out)
    changes: list[dict] = []

    def replace(old_set: set[str], new: str, reason: str):
        nonlocal out, s
        removed = [c for c in out if c in old_set and c != new]
        if not removed and new in s:
            return
        idx = min((out.index(c) for c in removed), default=len(out))
        out = [c for c in out if c not in old_set or c == new]
        if new not in out:
            out.insert(min(idx, len(out)), new)
        s = set(out)
        changes.append({"removed": removed, "added": new, "reason": reason})

    # --- hypertension combinations -------------------------------------------
    if s & HYPERTENSIVE:
        ckd_early, ckd_late, hf = bool(s & CKD_EARLY), bool(s & CKD_LATE), _has_hf(s)
        if hf and ckd_late:
            replace(HYPERTENSIVE, "I13.2", "Hypertension + heart failure + CKD stage 5/ESRD -> I13.2")
        elif hf and ckd_early:
            replace(HYPERTENSIVE, "I13.0", "Hypertension + heart failure + CKD stage 1-4 -> I13.0")
        elif ckd_late:
            replace(HYPERTENSIVE, "I12.0", "Hypertension + CKD stage 5/ESRD -> I12.0")
        elif ckd_early:
            replace(HYPERTENSIVE, "I12.9", "Hypertension + CKD stage 1-4 -> I12.9")
        elif hf:
            replace(HYPERTENSIVE, "I11.0", "Hypertension + heart failure -> I11.0")

    # --- diabetes + CKD: guideline presumes the link -> combination code --------
    if s & (CKD_EARLY | CKD_LATE):
        for dm in ("E10", "E11"):
            plain, combo = f"{dm}.9", f"{dm}.22"
            if plain in s and combo not in s:
                replace({plain}, combo, f"Diabetes + CKD -> {combo} (guideline presumes the link)")

    # --- diabetes: 'without complications' contradicts any complication code ----
    for dm in ("E10", "E11", "E13"):
        plain = f"{dm}.9"
        if plain in s and any(c.startswith(dm + ".") and c != plain for c in s):
            out = [c for c in out if c != plain]
            s = set(out)
            changes.append({"removed": [plain], "added": None,
                            "reason": f"{plain} ('without complications') conflicts with another {dm} complication code"})
    return out, changes
