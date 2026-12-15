"""Streamlit demo: paste a clinical note, get suggested ICD-10-CM codes with evidence.

Run locally:   streamlit run app.py
Settings come from environment variables or Streamlit secrets:
  LLM_BASE_URL, LLM_API_KEY, LLM_MODEL   (see .env.example)
  DAILY_LIMIT    max new notes analysed per day across all visitors (default 100)
  SESSION_LIMIT  max new notes per browser session (default 15)
  USE_DENSE      "1" to add meaning search (slow first start; needs sentence-transformers)

Without an API key the app still works in "rules only" mode, so the demo never breaks.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from icd_suggester.baseline import rule_based_coder  # noqa: E402
from icd_suggester.codebook import load_codebook  # noqa: E402
from icd_suggester.guideline_rules import apply_guideline_rules  # noqa: E402
from icd_suggester.pipeline import check_code  # noqa: E402
from icd_suggester.retrieval import BM25Retriever  # noqa: E402
import importlib  # noqa: E402

import ui_helpers  # noqa: E402

importlib.reload(ui_helpers)  # a hot redeploy can otherwise keep an older ui_helpers in memory
from ui_helpers import (  # noqa: E402
    DEVELOPMENT, HEADLINE, HELD_OUT, PAGE_CSS, highlight_note, legend_html,
    col_head_html, llm_only_table_html, rag_table_html, summary_html,
)

MAX_CHARS = 1500
GITHUB = "https://github.com/rashmiaselvam/icd10-code-suggester"
EXAMPLES = {
    "Headline: negation, history, family, rule-out":
        "58M c/o chest pain. Denies SOB. H/o MI 2019. FHx DM. R/o pneumonia.",
    "Combination codes: diabetes + CKD + hypertension":
        "65F with T2DM, HTN, CKD stage 3a. Here for medication review.",
    "Symptoms vs confirmed diagnosis":
        "Cough, fever and productive sputum; CXR confirms community acquired pneumonia.",
    "Everything at once":
        "72M k/c/o COPD, HTN. Ex-smoker. Here for routine follow-up. Denies chest pain. FHx lung cancer.",
    "Laterality + encounter type":
        "Sprained right ankle playing football 2 days ago, first visit for this injury.",
}


# ---- settings ------------------------------------------------------------------
def setting(name: str, default: str = "") -> str:
    """Environment variable first, then Streamlit secrets (used on Streamlit Cloud)."""
    if os.getenv(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


for _k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
    if setting(_k):
        os.environ[_k] = setting(_k)

HAS_LLM = bool(setting("LLM_API_KEY"))
DAILY_LIMIT = int(setting("DAILY_LIMIT", "100"))
SESSION_LIMIT = int(setting("SESSION_LIMIT", "15"))
USE_DENSE = setting("USE_DENSE", "0") == "1"
USAGE_FILE = Path(os.getenv("USAGE_FILE", "/tmp/icd_demo_usage.json"))


# ---- usage caps: protect the API bill ------------------------------------------
def _usage() -> dict:
    try:
        u = json.loads(USAGE_FILE.read_text())
    except Exception:
        u = {}
    today = dt.date.today().isoformat()
    return u if u.get("date") == today else {"date": today, "count": 0}


def quota_left() -> int:
    return max(0, DAILY_LIMIT - _usage()["count"])


def spend_one():
    u = _usage()
    u["count"] += 1
    try:
        USAGE_FILE.write_text(json.dumps(u))
    except Exception:
        pass


# ---- heavy objects, built once per server --------------------------------------
@st.cache_resource(show_spinner="Loading the ICD-10-CM codebook (first start takes ~40 s)...")
def load_engine():
    codebook = load_codebook()
    bm25 = BM25Retriever(codebook)
    suggester = None
    if HAS_LLM:
        from icd_suggester.llm import LLM
        from icd_suggester.pipeline import Suggester

        dense = None
        if USE_DENSE:
            from icd_suggester.retrieval import DenseRetriever
            dense = DenseRetriever(codebook)
        llm = LLM(max_retries=4)
        suggester = Suggester(bm25, llm, dense=dense, use_rules=True)
    return codebook, bm25, suggester


def is_cached(suggester, note: str) -> bool:
    """True if this note's answers are already saved, so analysing it costs nothing."""
    from icd_suggester.llm import EXTRACT_PROMPT
    return suggester.llm._cache_path(EXTRACT_PROMPT.format(note=note)).exists()


def llm_only_rows(raw_codes: list[str]) -> list[dict]:
    rows = []
    for c in raw_codes:
        problem = check_code(c)
        if c in codebook:
            desc = codebook[c].description
        else:
            import simple_icd_10_cm as cm
            desc = cm.get_description(c) if cm.is_valid_item(c) else "(no such code exists)"
        rows.append({"code": c, "description": desc, "ok": problem is None,
                     "problem": (problem or "").replace(" (hallucinated)", "").replace(" (a category, not a leaf)", "")})
    return rows


def suggest_flow(note: str, compare: bool):
    """Everything that happens after the button click. Uses return, not st.stop(), so the other tabs still render."""
    note = note.strip()

    # ---------- rules-only mode (no key) ----------
    if suggester is None:
        out = rule_based_coder(note, bm25)
        codes, _ = apply_guideline_rules(out["codes"])
        st.markdown("**How the rules read your note**")
        st.markdown(legend_html(), unsafe_allow_html=True)
        st.markdown(highlight_note(note, [{"text": m.text, "status": m.status} for m in out["mentions"]]),
                    unsafe_allow_html=True)
        st.subheader("Suggested codes (rules + search baseline)")
        st.dataframe(pd.DataFrame([{"code": c, "description": codebook[c].description} for c in codes]),
                     hide_index=True, width="stretch")
        return

    # ---------- RAG mode: check the caps first ----------
    free = is_cached(suggester, note)
    if not free:
        if st.session_state.session_count >= SESSION_LIMIT:
            st.error(f"Session limit reached ({SESSION_LIMIT} new notes). The examples still work.")
            return
        if quota_left() <= 0:
            st.error("Today's demo limit is used up. Try the examples (they're free), or come back tomorrow.")
            return

    with st.spinner("Reading the note, searching the codebook, choosing codes..."):
        try:
            out = suggester.rag(note)
            raw_only = suggester.llm_only(note)["codes"] if compare else None
        except Exception as e:
            st.error(f"The model call failed ({type(e).__name__}). Please try again in a minute.")
            return
    if not free:
        spend_one()
        st.session_state.session_count += 1

    # 1. the highlighted note
    st.markdown("**How the AI read your note** " + legend_html(), unsafe_allow_html=True)
    st.markdown(highlight_note(note, out["mentions"]), unsafe_allow_html=True)

    # 2. the codes
    def show_rag():
        if out["suggestions"]:
            st.markdown(rag_table_html(out["suggestions"]), unsafe_allow_html=True)
            df = pd.DataFrame(out["suggestions"])
            df["flags"] = df["flags"].apply(lambda f: "; ".join(f))
            st.download_button("Download as CSV", df.to_csv(index=False), "suggested_codes.csv", "text/csv")
        else:
            st.info("No codable conditions found.")

    n_rej = len(out["rejected"])
    if compare:
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown(col_head_html("RAG (ours)", "picked only from search results, then checked"),
                        unsafe_allow_html=True)
            st.markdown(summary_html(
                f"{len(out['codes'])} codes, all real and billable"
                + (f" · {n_rej} bad pick{'s' if n_rej != 1 else ''} blocked by guardrails" if n_rej else ""),
                True), unsafe_allow_html=True)
            show_rag()
        with right:
            st.markdown(col_head_html("LLM only", "same model, no codebook, no guardrails"),
                        unsafe_allow_html=True)
            if raw_only:
                rows = llm_only_rows(raw_only)
                bad = sum(not r["ok"] for r in rows)
                rag_set = set(out["codes"])
                differ = sum(r["ok"] and r["code"] not in rag_set for r in rows)
                parts = [f"{bad} of {len(rows)} codes not billable or not real" if bad
                         else f"{len(rows)} codes, all exist in the codebook"]
                if differ:
                    parts.append(f"{differ} differ{'s' if differ == 1 else ''} from RAG")
                st.markdown(summary_html(" · ".join(parts), bad == 0 and differ == 0), unsafe_allow_html=True)
                st.markdown(llm_only_table_html(rows, rag_set), unsafe_allow_html=True)
            else:
                st.info("No codes returned.")
    else:
        st.subheader("Suggested codes")
        show_rag()

    if out["suggestions"]:
        with st.expander("Why each code (rationale)"):
            for x in out["suggestions"]:
                st.markdown(f"**{x['code']}**: {x.get('rationale') or '-'}")

    # 3. the reasoning trail
    with st.expander("How it decided", expanded=False):
        st.markdown("**1. What the LLM read in the note.** Only *current*, *history* and *family* items get coded.")
        st.dataframe(pd.DataFrame(out["mentions"]), hide_index=True, width="stretch")
        st.markdown(f"**2. Search** put **{len(out['candidates'])}** real, billable candidate codes on the table.")
        st.markdown("**3. Guardrails** (real code? billable? from the candidates?)")
        if out["rejected"]:
            st.dataframe(pd.DataFrame(out["rejected"])[["code", "reason"]], hide_index=True)
        else:
            st.write("Nothing rejected: every pick passed.")
        st.markdown("**4. Guideline rules** (e.g. hypertension + CKD → I12.x)")
        if out.get("rule_changes"):
            for ch in out["rule_changes"]:
                st.write(f"Removed {ch['removed']} → added {ch['added'] or '-'}: {ch['reason']}")
        else:
            st.write("No changes needed.")


# ---- page ------------------------------------------------------------------------
st.set_page_config(page_title="ICD-10-CM Code Suggester", page_icon="🩺", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(PAGE_CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>🩺 ICD-10-CM Code Suggester</h1>'
    '<p>Clinical note in, billing codes out. An LLM picks codes <b>only from 74,000+ real codes that search '
    'retrieved</b>, guardrails reject anything invalid, and every code comes with an evidence quote.</p></div>',
    unsafe_allow_html=True,
)

codebook, bm25, suggester = load_engine()

with st.sidebar:
    st.header("About")
    st.markdown(
        "**Pipeline:** read (LLM) → search (BM25" + (" + embeddings" if USE_DENSE else "")
        + ") → choose (LLM, candidates only) → guardrails → guideline rules.\n\n"
        "**On 20 unseen notes:** F1 0.92, 90% exact match, 0 safety errors, "
        "0 invalid codes. An LLM alone produced 5 invalid codes.\n\n"
        "Suggestions are for review by a certified coder. Synthetic notes only: "
        "**never paste real patient information.**"
    )
    if HAS_LLM:
        st.markdown(f"**Model:** `{setting('LLM_MODEL', 'openai/gpt-oss-120b')}`")
        st.markdown(f"**New notes left today:** {quota_left()} / {DAILY_LIMIT}")
    else:
        st.warning("No API key configured: running in **rules only** mode (the baseline).")
    st.markdown(f"[Code & full results on GitHub]({GITHUB})")

tab_suggest, tab_results, tab_search = st.tabs(["🩺 Suggest codes", "📊 Results", "🔎 Search the codebook"])

# =========================== TAB 1: suggest codes ===========================
with tab_suggest:
    left_in, right_in = st.columns([3, 1.25], gap="medium")
    with right_in:
        choice = st.selectbox("Example", ["(write my own)", *EXAMPLES], index=1)
        compare = st.checkbox(
            "Compare with LLM only",
            value=suggester is not None, disabled=suggester is None,
            help="Also ask the same model with no codebook and no guardrails (one extra call).",
        )
    with left_in:
        note = st.text_area(
            "Clinical note", value=EXAMPLES.get(choice, ""), height=96, max_chars=MAX_CHARS,
            placeholder="e.g. 62 yo F, known HTN and T2DM. Presents with dysuria x 3 days, no fever. Suspected UTI.",
        )
    with right_in:
        clicked = st.button("Suggest codes", type="primary", disabled=not note.strip(), width="stretch")

    if "session_count" not in st.session_state:
        st.session_state.session_count = 0

    if clicked:
        suggest_flow(note, compare)


# =========================== TAB 2: results ===========================
with tab_results:
    st.subheader("How well does it work?")
    st.markdown(
        "Three approaches on the **same frozen exam of 20 notes the system had never seen**. "
        "Model: `gpt-oss-120b`. Higher is better on the left, lower is better on the right."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Accuracy**")
        st.bar_chart(HEADLINE[["f1", "exact_match"]], stack=False, height=280)
    with c2:
        st.markdown("**Errors** (count)")
        st.bar_chart(HEADLINE[["safety_errors", "invalid_codes"]], stack=False, height=280)

    with st.expander("What the metrics mean"):
        st.markdown(
            "- **F1**: one score balancing *precision* (how much of what we suggested was right) and "
            "*recall* (how much of what was right we found)\n"
            "- **exact match**: share of notes where the code set was perfect\n"
            "- **safety errors**: coding something the note rules out, e.g. a denied symptom, "
            "a ruled-out disease, or a relative's condition\n"
            "- **invalid codes**: codes that don't exist or can't be billed (hallucinations)\n"
            "- **pool recall**: how often search put the right code in the candidate list"
        )

    st.markdown("**Held-out exam (20 unseen notes): every version, one fix at a time**")
    st.dataframe(HELD_OUT, width="stretch")
    st.markdown("**Development exam (46 notes)**. Used to design the fixes, so the last row is optimistic.")
    st.dataframe(DEVELOPMENT, width="stretch")
    st.caption(
        "The perfect score on the development exam vs 0.92 on unseen notes is why the project keeps a "
        f"frozen held-out test. Full error analysis: [results/RESULTS.md]({GITHUB}/blob/main/results/RESULTS.md)"
    )

# =========================== TAB 3: codebook search ===========================
with tab_search:
    st.subheader("Search the codebook")
    st.markdown(
        "This is the search step on its own: keyword search (BM25) over all 74,000+ billable codes, "
        "with clinical shorthand expanded (HTN → hypertension). No AI involved, so it's free and instant."
    )
    q = st.text_input("Search for", value="HTN")
    boost = st.checkbox(
        "Exact-term boost (uses ICD-10-CM conventions: (brackets) are optional words, NOS = default code)",
        value=True,
        help="Untick to see plain BM25. For 'HTN' it ranks pulmonary hypertension above I10.",
    )
    if q.strip():
        hits = bm25.search(q, 10, use_exact=boost)
        st.dataframe(pd.DataFrame([{"rank": i + 1, "code": h.code, "description": h.description,
                                    "score": round(h.score, 2)} for i, h in enumerate(hits)]),
                     hide_index=True, width="stretch")
