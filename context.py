"""Rule-based extraction of diagnosis mentions + their context (NegEx-style).

The point: "denies SOB", "h/o MI", "FHx DM" and "r/o pneumonia" all contain a
disease word, and none of them should be coded as that disease. Each mention
gets a status:

  current    -> code the condition
  history    -> code a personal-history code (e.g. old MI -> I25.2)
  family     -> code a family-history code (e.g. FHx DM -> Z83.3)
  negated    -> don't code
  uncertain  -> don't code (outpatient rule: code the symptoms instead)

This is the fallback / baseline. The LLM extractor (llm.py) does the same job
with better handling of messy phrasing. Keeping both lets us measure the gap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .normalize import expand

CODABLE = {"current", "history", "family"}

# Trigger phrases. Order inside a list doesn't matter; the closest trigger before
# a mention wins. Regexes are matched case-insensitively on the raw sentence.
TRIGGERS: dict[str, list[str]] = {
    "family": [
        r"fhx?\b:?", r"family history( of)?", r"\bfh\b", r"(mother|father|mom|dad|brother|sister|"
        r"sibling|parent|grandmother|grandfather|uncle|aunt)s?( has| had| with)?",
    ],
    "history": [
        r"no longer", r"h/o", r"hx of", r"(past |personal )?history of", r"s/p", r"status post", r"\bprior\b",
        r"\bprevious\b", r"\bformer\b", r"\bex-", r"\bquit\b", r"\bremote\b", r"\bhealed\b",
    ],
    "negated": [
        r"\bdenies\b", r"\bdenied\b", r"\bno\b", r"\bnot\b", r"negative for", r"\bwithout\b",
        r"absence of", r"free of", r"ruled out", r"\bneg\b",
    ],
    "uncertain": [
        r"r/o", r"rule out", r"\bpossible\b", r"\bpossibly\b", r"\bprobable\b", r"\bsuspected\b",
        r"\bsuspect\b", r"\bquery\b", r"\?\s*", r"\bquestionable\b", r"concern for",
        r"cannot exclude", r"\bversus\b", r"\bvs\.?\b", r"\blikely\b",
    ],
    # "Resets" the scope back to current: "known HTN", "c/o cough", "diagnosed with ..."
    "current": [
        r"k/c/o", r"\bknown\b", r"c/o", r"complains of", r"presents with", r"presenting with",
        r"diagnosed with", r"\bdx\b:?", r"assessment:?", r"impression:?", r"\bpmh\b:?", r"\bhas\b",
    ],
}

# Words that end a trigger's reach: "denies fever but has cough" -> cough is current.
TERMINATORS = r"\bbut\b|\bhowever\b|\balthough\b|\bexcept\b|\bstill\b|\bnow\b"

# Noise to strip from a mention before searching.
FILLER = [
    r"\b\d{1,3}\s*-?\s*(y/?o|yo|yr|year[s]?[- ]old)\b", r"\b\d{1,3}\s*[mf]\b", r"\bmale\b",
    r"\bfemale\b", r"\bpt\b", r"\bpatient\b", r"\bhere\b", r"\btoday\b", r"\bfor\b\s+\d+\s+\w+",
    r"\bx\s*\d+\s*(days?|weeks?|months?|years?|d|wk|mo|yr)s?\b", r"\b(since|in|from)\s+\d{4}\b",
    r"\b(mild|moderate|severe|chronic stable|stable|ongoing|recurrent|new|acute onset)\b",
    r"\b(19|20)\d{2}\b", r"\bfollow[- ]?up\b", r"\bvisit\b", r"\bseen\b", r"\bcomes in\b", r"\breports\b",
]

MED_HINT = re.compile(r"\b(on|taking|started|continue|cont|rx)\b|\bmg\b|\btabs?\b", re.I)
VITAL_HINT = re.compile(r"\d+/\d+|\b(bp|hr|rr|spo2|temp|bmi|a1c|hba1c|egfr|troponin)\b\s*[:=]?\s*[\d.]+", re.I)

_TRIGGER_RES = {s: [re.compile(p, re.I) for p in pats] for s, pats in TRIGGERS.items()}
_ALL_TRIGGERS = re.compile("|".join(f"(?:{p})" for pats in TRIGGERS.values() for p in pats), re.I)
_FILLER_RE = re.compile("|".join(FILLER), re.I)


@dataclass
class Mention:
    text: str                 # cleaned mention, e.g. "MI"
    status: str               # current | history | family | negated | uncertain
    evidence: str             # the sentence it came from
    queries: list[str] = field(default_factory=list)  # what we'll search the codebook for

    @property
    def codable(self) -> bool:
        return self.status in CODABLE


def split_sentences(note: str) -> list[str]:
    note = re.sub(r"\b(y\.o\.|e\.g\.|i\.e\.|dr\.)", lambda m: m.group(0).replace(".", ""), note, flags=re.I)
    parts = re.split(r"[.;]+(?=\s|$)|\n+|(?<=[a-z])\s*:\s+(?=[A-Z])", note)
    return [p.strip() for p in parts if p and p.strip()]


def _status_events(sentence: str) -> list[tuple[int, int, str]]:
    """All (start, end, status) trigger hits + terminators in a sentence, in order."""
    events = []
    for status, regs in _TRIGGER_RES.items():
        for r in regs:
            for m in r.finditer(sentence):
                events.append((m.start(), m.end(), status))
    for m in re.finditer(TERMINATORS, sentence, re.I):
        events.append((m.start(), m.end(), "current"))
    # Longest match first at the same position, so "family history of" beats "history of".
    events.sort(key=lambda e: (e[0], -(e[1] - e[0])))
    kept, last_end = [], -1
    for e in events:
        if e[0] >= last_end:
            kept.append(e)
            last_end = e[1]
    return kept


_EDGE_STOP = {"is", "a", "an", "the", "was", "are", "were", "of", "to", "his", "her", "he", "she",
              "their", "in", "at", "with", "on", "also", "some", "any", "had", "have"}


def _clean(text: str) -> str:
    text = _ALL_TRIGGERS.sub(" ", text)
    text = _FILLER_RE.sub(" ", text)
    text = re.sub(r"[()\[\]\"'.]", " ", text)
    words = re.sub(r"\s+", " ", text).strip(" ,-:/").split()
    while words and words[0].lower() in _EDGE_STOP:
        words.pop(0)
    while words and words[-1].lower() in _EDGE_STOP:
        words.pop()
    return " ".join(words)


def _items(segment: str) -> list[str]:
    """Split a list like 'HTN, T2DM and HLD' into items. 'with' is kept on purpose:
    'T2DM with CKD' should stay together so we search for the combination code."""
    return [p for p in re.split(r",|\band\b|\bor\b|\+|&", segment, flags=re.I) if p.strip()]


def history_queries(text: str) -> list[str]:
    t = expand(text).lower()
    qs = [f"personal history of {t}"]
    if "myocardial infarction" in t:
        qs.append("old myocardial infarction")
    if "nicotine" in t or "smok" in t or "tobacco" in t:
        qs.append("personal history of nicotine dependence")
    if "cerebral infarction" in t or "transient ischemic" in t:
        qs.append("personal history of cerebral infarction without residual deficits")
    return qs


def extract_mentions(note: str) -> list[Mention]:
    mentions: list[Mention] = []
    for sent in split_sentences(note):
        events = _status_events(sent)
        # Build (segment_text, status) spans between trigger events.
        spans, cursor, status = [], 0, "current"
        for start, end, st in events:
            if start > cursor:
                spans.append((sent[cursor:start], status))
            status, cursor = st, end
        spans.append((sent[cursor:], status))

        for seg, st in spans:
            for raw in _items(seg):
                if MED_HINT.search(raw) or VITAL_HINT.search(raw):
                    continue
                text = _clean(raw)
                if len(text) < 2 or not re.search(r"[a-z]", text, re.I):
                    continue
                m = Mention(text=text, status=st, evidence=sent)
                if st == "current":
                    m.queries = [text]
                elif st == "history":
                    m.queries = history_queries(text)
                elif st == "family":
                    m.queries = [f"family history of {expand(text).lower()}"]
                mentions.append(m)
    return mentions


# ---- combination codes -------------------------------------------------------
# ICD-10-CM wants ONE code when two conditions are linked: diabetes + CKD -> E11.22,
# not E11.9 + something. The guidelines also *presume* some links even when the
# doctor doesn't write "due to": diabetes with CKD/neuropathy, hypertension with
# CKD or heart failure. These queries make sure the combination codes reach the
# candidate list.
DIABETES_COMPLICATIONS = {
    "chronic kidney disease": "diabetic chronic kidney disease",
    "nephropathy": "diabetic nephropathy",
    "neuropathy": "diabetic neuropathy",
    "polyneuropathy": "diabetic polyneuropathy",
    "retinopathy": "diabetic retinopathy",
    "hyperglycemia": "hyperglycemia",
    "gastroparesis": "diabetic autonomic neuropathy gastroparesis",
    "foot ulcer": "foot ulcer",
    "peripheral vascular disease": "diabetic peripheral angiopathy",
}


def combination_queries(condition_texts: list[str]) -> list[str]:
    texts = [expand(t).lower() for t in condition_texts]
    blob = " | ".join(texts)
    qs = []
    has_dm = "diabetes" in blob
    dm_type = "type 1" if "type 1" in blob else "type 2"
    if has_dm:
        for key, phrase in DIABETES_COMPLICATIONS.items():
            if key in blob:
                qs.append(f"{dm_type} diabetes mellitus with {phrase}")
    has_htn = "hypertension" in blob
    has_ckd = "chronic kidney disease" in blob
    has_hf = "heart failure" in blob
    if has_htn and has_ckd and has_hf:
        qs.append("hypertensive heart and chronic kidney disease with heart failure")
    elif has_htn and has_ckd:
        qs.append("hypertensive chronic kidney disease")
    elif has_htn and has_hf:
        qs.append("hypertensive heart disease with heart failure")
    return qs
