"""Display helpers for the Streamlit demo: note highlighting and the saved evaluation results."""

from __future__ import annotations

import html
import re

import pandas as pd

# status -> (label, background colour)
STATUS_STYLE = {
    "current":   ("coded: current",  "#c8f2d0"),
    "history":   ("coded: history",  "#e3d7fb"),
    "family":    ("coded: family",   "#cfe4fb"),
    "negated":   ("not coded: negated",   "#fbd0d0"),
    "uncertain": ("not coded: uncertain", "#fbe7b8"),
}


def legend_html() -> str:
    chips = "".join(
        f'<span style="background:{bg};padding:2px 8px;border-radius:6px;margin-right:6px;'
        f'font-size:0.85em;color:#222">{label}</span>'
        for label, bg in STATUS_STYLE.values()
    )
    return f'<span style="margin-left:6px">{chips}</span>'


def _find(note_lower: str, phrase: str, taken: list[tuple[int, int]]) -> tuple[int, int] | None:
    """First occurrence of phrase (case-insensitive) that doesn't overlap an already-coloured span."""
    phrase = (phrase or "").strip().lower()
    if not phrase:
        return None
    for m in re.finditer(re.escape(phrase), note_lower):
        s, e = m.span()
        if all(e <= a or s >= b for a, b in taken):
            return s, e
    return None


def highlight_note(note: str, mentions: list[dict]) -> str:
    """Return the note as HTML, each mention coloured by its status.

    Uses the LLM's evidence quote; falls back to the mention text if the quote
    isn't found verbatim. Overlapping spans are skipped so the text stays readable.
    """
    low = note.lower()
    spans: list[tuple[int, int, str, str]] = []
    taken: list[tuple[int, int]] = []
    for m in mentions:
        status = m.get("status", "")
        if status not in STATUS_STYLE:
            continue
        hit = _find(low, m.get("evidence", ""), taken) or _find(low, m.get("text", ""), taken)
        if hit:
            taken.append(hit)
            spans.append((hit[0], hit[1], status, m.get("text", "")))
    spans.sort()

    out, pos = [], 0
    for s, e, status, text in spans:
        label, bg = STATUS_STYLE[status]
        out.append(html.escape(note[pos:s]))
        out.append(
            f'<mark title="{html.escape(text)}: {label}" style="background:{bg};padding:1px 3px;'
            f'border-radius:4px;color:#222">{html.escape(note[s:e])}</mark>'
        )
        pos = e
    out.append(html.escape(note[pos:]))
    return ('<div style="font-size:1.05em;line-height:1.9;padding:10px 12px;border:1px solid #ddd;'
            'border-radius:8px">' + "".join(out) + "</div>")


# ---- saved evaluation results (from results/RESULTS.md) -------------------------
COLS = ["precision", "recall", "f1", "exact_match", "safety_errors", "invalid_codes", "pool_recall"]

HELD_OUT = pd.DataFrame(
    [
        ["Rules + search", 0.488, 0.656, 0.560, 0.30, 6, 0, 0.875],
        ["LLM only", 0.688, 0.688, 0.688, 0.50, 1, 5, 0.688],
        ["RAG v1", 0.935, 0.906, 0.921, 0.85, 0, 0, 0.938],
        ["RAG v1 + guideline rules", 0.935, 0.906, 0.921, 0.85, 0, 0, 0.938],
        ["RAG + dense search", 0.909, 0.938, 0.923, 0.90, 0, 0, 0.969],
        ["RAG v2 (dense + rules)", 0.909, 0.938, 0.923, 0.90, 0, 0, 0.969],
    ],
    columns=["approach", *COLS],
).set_index("approach")

DEVELOPMENT = pd.DataFrame(
    [
        ["Rules + search", 0.529, 0.743, 0.618, 0.283, 12, 0, 0.946],
        ["LLM only", 0.732, 0.703, 0.717, 0.609, 6, 9, 0.703],
        ["RAG v1", 0.945, 0.932, 0.939, 0.891, 3, 0, 0.973],
        ["RAG v1 + guideline rules", 0.986, 0.973, 0.980, 0.957, 0, 0, 0.973],
        ["RAG + dense search", 0.973, 0.973, 0.973, 0.957, 2, 0, 1.000],
        ["RAG v2 (dense + rules)", 1.000, 1.000, 1.000, 1.000, 0, 0, 1.000],
    ],
    columns=["approach", *COLS],
).set_index("approach")

HEADLINE = HELD_OUT.loc[["Rules + search", "LLM only", "RAG v2 (dense + rules)"]].rename(
    index={"RAG v2 (dense + rules)": "RAG (ours)"}
)


# ---- screenshot-friendly result tables --------------------------------------------
PAGE_CSS = """
<style>
.block-container {max-width: 1240px; padding-top: 3rem; padding-bottom: 2rem;}
.hero h1 {font-size: 1.9rem; margin: 0 0 2px 0; padding: 0;}
.hero p {color: #555; font-size: 0.98rem; margin: 0 0 4px 0;}
h3 {margin-top: 0.4rem !important;}
.codes {width:100%; border-collapse:collapse; font-size:1rem; margin:4px 0 10px 0;}
.codes th {text-align:left; font-weight:600; font-size:0.8rem; color:#666; text-transform:uppercase;
           letter-spacing:.03em; border-bottom:2px solid #e5e5e5; padding:6px 8px;}
.codes td {vertical-align:top; padding:7px 8px; border-bottom:1px solid #eee; line-height:1.35;}
.codes td.code {font-family:ui-monospace,Menlo,Consolas,monospace; font-weight:700; white-space:nowrap;}
.codes .ev {color:#555; font-style:italic;}
.pill {display:inline-block; padding:1px 8px; border-radius:10px; font-size:0.78rem; font-weight:600;}
.summary {font-size:0.92rem; padding:5px 10px; border-radius:8px; margin:2px 0 6px 0;}
.colhead {margin:6px 0 4px 0;}
.colhead b {font-size:1.3rem;}
.colhead span {color:#777; font-size:0.88rem; margin-left:8px;}
</style>
"""

CONF_STYLE = {"high": ("#d6f5dc", "#17663a"), "medium": ("#fff1c9", "#7a5a00"), "low": ("#fde2e2", "#9b1c1c")}


def _pill(text: str, bg: str, fg: str) -> str:
    return f'<span class="pill" style="background:{bg};color:{fg}">{html.escape(text)}</span>'


def rag_table_html(suggestions: list[dict]) -> str:
    rows = []
    for s in suggestions:
        conf = s.get("confidence", "medium")
        bg, fg = CONF_STYLE.get(conf, CONF_STYLE["medium"])
        ev = str(s.get("evidence") or "").strip().strip("\"'“”‘’").strip()
        note = ""
        if "set by guideline rule" in s.get("flags", []):
            note = _pill("guideline rule", "#e8e3fb", "#4b2c91")
        elif s.get("flags"):
            note = _pill("review", "#fde2e2", "#9b1c1c")
        rows.append(
            f'<tr><td class="code">{html.escape(s["code"])}</td>'
            f'<td>{html.escape(s.get("description", ""))}</td>'
            f'<td class="ev">{html.escape(ev) if ev else "-"}</td>'
            f'<td>{_pill(conf, bg, fg)} {note}</td></tr>'
        )
    return ('<table class="codes"><tr><th>Code</th><th>Description</th><th>Evidence</th><th>Confidence</th></tr>'
            + "".join(rows) + "</table>")


def llm_only_table_html(rows: list[dict], rag_codes: set[str] | None = None) -> str:
    out = []
    for r in rows:
        ok = r["ok"]
        verdict = _pill("✓ real, billable", "#d6f5dc", "#17663a") if ok else _pill("✗ " + r["problem"], "#fde2e2", "#9b1c1c")
        if ok and rag_codes is not None and r["code"] not in rag_codes:
            verdict += " " + _pill("≠ RAG", "#fff1c9", "#7a5a00")
        out.append(f'<tr><td class="code">{html.escape(r["code"])}</td>'
                   f'<td>{html.escape(r["description"])}</td><td>{verdict}</td></tr>')
    return ('<table class="codes"><tr><th>Code</th><th>Description</th><th>Codebook check</th></tr>'
            + "".join(out) + "</table>")


def summary_html(text: str, good: bool) -> str:
    bg, fg = ("#eaf7ee", "#17663a") if good else ("#fdecec", "#9b1c1c")
    return f'<div class="summary" style="background:{bg};color:{fg}">{text}</div>'


def col_head_html(title: str, sub: str) -> str:
    return f'<div class="colhead"><b>{html.escape(title)}</b><span>{html.escape(sub)}</span></div>'
