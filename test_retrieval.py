"""Search checks. Builds the codebook cache on first run (~30-40 s)."""

import pytest

from icd_suggester.retrieval import BM25Retriever


@pytest.fixture(scope="module")
def r():
    return BM25Retriever()


@pytest.mark.parametrize("query, code", [
    ("HTN", "I10"), ("heart attack", "I21.9"), ("UTI", "N39.0"), ("T2DM", "E11.9"),
    ("chest pain", "R07.9"), ("afib", "I48.91"),
    ("type 2 diabetes with diabetic chronic kidney disease", "E11.22"),
    ("family history of diabetes", "Z83.3"), ("old myocardial infarction", "I25.2"),
])
def test_top_hit(r, query, code):
    assert r.search(query, 5)[0].code == code


def test_exact_boost_fixes_htn(r):
    assert r.search("HTN", 3, use_exact=False)[0].code != "I10"   # plain BM25 gets it wrong
    assert r.search("HTN", 3)[0].code == "I10"                    # the boost fixes it
