"""Fast checks for the parts that don't need an LLM. Run: pytest -q"""

import pytest

from icd_suggester.context import combination_queries, extract_mentions
from icd_suggester.guideline_rules import apply_guideline_rules
from icd_suggester.normalize import expand
from icd_suggester.pipeline import check_code, evidence_in_note, normalize_code


# ---- normalize ----------------------------------------------------------------
def test_expands_abbreviations():
    assert expand("known HTN, T2DM") == "known hypertension, type 2 diabetes mellitus"


def test_whole_words_only():
    assert expand("migraine") == "migraine"          # 'mi' must not expand inside a word
    assert "r/o" in expand("r/o pneumonia")          # no single-letter expansions


# ---- context (NegEx-style rules) ----------------------------------------------
def statuses(note):
    return {m.text: m.status for m in extract_mentions(note)}


def test_headline_note():
    s = statuses("58M c/o chest pain. Denies SOB. H/o MI 2019. FHx DM. R/o pneumonia.")
    assert s == {"chest pain": "current", "SOB": "negated", "MI": "history",
                 "DM": "family", "pneumonia": "uncertain"}


def test_but_ends_negation():
    s = statuses("Denies fever but has cough.")
    assert s["fever"] == "negated" and s["cough"] == "current"


def test_list_inherits_status():
    s = statuses("No fever or chills.")
    assert s["fever"] == s["chills"] == "negated"


def test_meds_and_vitals_skipped():
    texts = [m.text for m in extract_mentions("Known HTN, on metformin 500 mg. BP 150/90.")]
    assert texts == ["HTN"]


def test_combination_queries():
    qs = combination_queries(["T2DM", "CKD stage 4", "HTN"])
    assert "type 2 diabetes mellitus with diabetic chronic kidney disease" in qs
    assert "hypertensive chronic kidney disease" in qs


# ---- guardrails ---------------------------------------------------------------
@pytest.mark.parametrize("raw, expected", [("e1122", "E11.22"), ("E11.22 - Type 2", "E11.22"),
                                           ("z833", "Z83.3"), ("I10", "I10")])
def test_normalize_code(raw, expected):
    assert normalize_code(raw) == expected


def test_check_code():
    pool = {"R07.9"}
    assert check_code("R07.9", pool) is None
    assert "hallucinated" in check_code("I21.99", pool)
    assert "not billable" in check_code("E11", pool)
    assert "candidate" in check_code("J18.9", pool)


def test_evidence_check():
    note = "58M c/o  chest pain."
    assert evidence_in_note("c/o chest pain", note)
    assert not evidence_in_note("severe chest pain", note)


# ---- guideline rules ----------------------------------------------------------
@pytest.mark.parametrize("codes, expected", [
    (["E11.22", "I10", "N18.31"], ["E11.22", "I12.9", "N18.31"]),
    (["I10", "I50.9"], ["I11.0", "I50.9"]),
    (["I10", "N18.2", "I50.22"], ["I13.0", "N18.2", "I50.22"]),
    (["I10", "N18.6"], ["I12.0", "N18.6"]),
    (["E11.9", "E11.22", "N18.32"], ["E11.22", "N18.32"]),
    (["E11.9", "I12.9", "N18.31"], ["E11.22", "I12.9", "N18.31"]),
    (["E11.9", "I10", "N18.4"], ["E11.22", "I12.9", "N18.4"]),
    (["I10", "E78.5"], ["I10", "E78.5"]),           # nothing to change
])
def test_guideline_rules(codes, expected):
    assert apply_guideline_rules(codes)[0] == expected
