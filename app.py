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

from icd_suggester.baseline import rule_based_coder  # noqa: E402
from icd_suggester.codebook import load_codebook  # noqa: E402
from icd_suggester.guideline_rules import apply_guideline_rules  # noqa: E402
from icd_suggester.retrieval import BM25Retriever  # noqa: E402

MAX_CHARS = 1500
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


# ---- page ------------------------------------------------------------------------
st.set_page_config(page_title="ICD-10-CM Code Suggester", page_icon="🩺", layout="wide")
st.title("🩺 ICD-10-CM Code Suggester")
st.caption(
    "Paste a short outpatient note. The system reads it, searches 74,000+ billable codes, "
    "and an LLM picks codes **only from the search results**. Guardrails reject anything that "
    "isn't a real, billable, retrieved code, and every suggestion comes with an evidence quote."
)

codebook, bm25, suggester = load_engine()

with st.sidebar:
    st.header("About")
    st.markdown(
        "**Pipeline:** read (LLM) → search (BM25" + (" + embeddings" if USE_DENSE else "")
        + ") → choose (LLM, candidates only) → guardrails → guideline rules.\n\n"
        "**Results on 20 unseen notes:** F1 0.92, 90% exact match, 0 safety errors, "
        "0 invalid codes (an LLM alone produced 5 invalid codes).\n\n"
        "Suggestions are for review by a certified coder. Synthetic notes only: "
        "**never paste real patient information.**"
    )
    if HAS_LLM:
        st.markdown(f"**Model:** `{setting('LLM_MODEL', 'openai/gpt-oss-120b')}`")
        st.markdown(f"**New notes left today:** {quota_left()} / {DAILY_LIMIT}")
    else:
        st.warning("No API key configured: running in **rules only** mode (the baseline).")
    st.markdown("[Code & full results on GitHub](https://github.com/rashmiaselvam/icd10-code-suggester)")

choice = st.selectbox("Try an example, or write your own below:", ["(write my own)", *EXAMPLES])
default = EXAMPLES.get(choice, "")
note = st.text_area("Clinical note", value=default, height=140, max_chars=MAX_CHARS,
                    placeholder="e.g. 62 yo F, known HTN and T2DM. Presents with dysuria x 3 days, no fever. Suspected UTI.")

if "session_count" not in st.session_state:
    st.session_state.session_count = 0

if st.button("Suggest codes", type="primary", disabled=not note.strip()):
    note = note.strip()

    # ---------- rules-only mode (no key) ----------
    if suggester is None:
        out = rule_based_coder(note, bm25)
        codes, _ = apply_guideline_rules(out["codes"])
        st.subheader("Suggested codes (rules + search baseline)")
        st.dataframe(pd.DataFrame([{"code": c, "description": codebook[c].description} for c in codes]),
                     hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame([{"mention": m.text, "status": m.status} for m in out["mentions"]]),
                     hide_index=True)
        st.stop()

    # ---------- RAG mode: check the caps first ----------
    free = is_cached(suggester, note)
    if not free:
        if st.session_state.session_count >= SESSION_LIMIT:
            st.error(f"Session limit reached ({SESSION_LIMIT} new notes). The examples still work.")
            st.stop()
        if quota_left() <= 0:
            st.error("Today's demo limit is used up. Try the examples (they're free), or come back tomorrow.")
            st.stop()

    with st.spinner("Reading the note, searching the codebook, choosing codes..."):
        try:
            out = suggester.rag(note)
        except Exception as e:
            st.error(f"The model call failed ({type(e).__name__}). Please try again in a minute.")
            st.stop()
    if not free:
        spend_one()
        st.session_state.session_count += 1

    st.subheader("Suggested codes")
    if out["suggestions"]:
        df = pd.DataFrame(out["suggestions"])
        df["flags"] = df["flags"].apply(lambda f: "; ".join(f))
        st.dataframe(df[["code", "description", "evidence", "confidence", "rationale", "flags"]],
                     hide_index=True, width="stretch")
    else:
        st.info("No codable conditions found.")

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
