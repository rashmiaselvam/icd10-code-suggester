"""Clinical shorthand -> codebook vocabulary.

Doctors write "HTN", "T2DM", "renal". The codebook says "hypertension",
"type 2 diabetes mellitus", "kidney". Expanding these before search closes
a big part of the vocabulary gap for almost no cost.
"""

from __future__ import annotations

import re

# Keys are matched as whole words, case-insensitive.
ABBREVIATIONS: dict[str, str] = {
    # cardio
    "htn": "hypertension",
    "cad": "coronary artery disease atherosclerotic heart disease",
    "mi": "myocardial infarction",
    "nstemi": "non-ST elevation myocardial infarction",
    "stemi": "ST elevation myocardial infarction",
    "chf": "congestive heart failure",
    "hf": "heart failure",
    "afib": "atrial fibrillation",
    "af": "atrial fibrillation",
    "a-fib": "atrial fibrillation",
    "pvd": "peripheral vascular disease",
    "pad": "peripheral arterial disease peripheral vascular disease",
    "dvt": "deep vein thrombosis",
    "pe": "pulmonary embolism",
    "hld": "hyperlipidemia",
    "tia": "transient ischemic attack",
    "cva": "cerebral infarction stroke",
    # endocrine
    "dm": "diabetes mellitus",
    "dm2": "type 2 diabetes mellitus",
    "t2dm": "type 2 diabetes mellitus",
    "t2d": "type 2 diabetes mellitus",
    "dm1": "type 1 diabetes mellitus",
    "t1dm": "type 1 diabetes mellitus",
    "iddm": "type 1 diabetes mellitus",
    "niddm": "type 2 diabetes mellitus",
    "pcos": "polycystic ovarian syndrome",
    "pcod": "polycystic ovarian syndrome",
    # renal / GU
    "ckd": "chronic kidney disease",
    "aki": "acute kidney failure",
    "uti": "urinary tract infection",
    "bph": "benign prostatic hyperplasia",
    "esrd": "end stage renal disease",
    # pulm
    "copd": "chronic obstructive pulmonary disease",
    "sob": "shortness of breath",
    "doe": "dyspnea on exertion shortness of breath",
    "uri": "upper respiratory infection",
    "urti": "upper respiratory infection",
    "osa": "obstructive sleep apnea",
    "cap": "community acquired pneumonia",
    "covid": "COVID-19",
    "covid-19": "COVID-19",
    # GI
    "gerd": "gastro-esophageal reflux disease",
    "ibs": "irritable bowel syndrome",
    "rlq": "right lower quadrant",
    "n/v": "nausea with vomiting",
    # MSK / neuro / psych
    "oa": "osteoarthritis",
    "ra": "rheumatoid arthritis",
    "lbp": "low back pain",
    "gad": "generalized anxiety disorder",
    "mdd": "major depressive disorder",
    "adhd": "attention-deficit hyperactivity disorder",
    # misc
    "ida": "iron deficiency anemia",
    "vit": "vitamin",
    "om": "otitis media",
    "aom": "acute otitis media",
    "uti's": "urinary tract infection",
    # laterality
    "rt": "right",
    "lt": "left",
}

# Lay / adjective forms -> codebook wording
SYNONYMS: dict[str, str] = {
    "heart attack": "myocardial infarction",
    "high blood pressure": "hypertension",
    "high bp": "hypertension",
    "high cholesterol": "hyperlipidemia",
    "sugar": "diabetes mellitus",
    "renal": "kidney",
    "kidney stone": "calculus of kidney",
    "renal stone": "calculus of kidney",
    "acid reflux": "gastro-esophageal reflux disease",
    "pink eye": "conjunctivitis",
    "flu": "influenza",
    "stroke": "cerebral infarction",
    "smoker": "nicotine dependence cigarettes",
    "smokes": "nicotine dependence cigarettes",
    "low vitamin d": "vitamin D deficiency",
    "underactive thyroid": "hypothyroidism",
    "breathlessness": "shortness of breath",
    "dyspnea": "shortness of breath",
    "burning micturition": "dysuria",
    "painful urination": "dysuria",
    "throat infection": "acute pharyngitis",
    "sore throat": "acute pharyngitis",
    "ear infection": "otitis media",
    "loose stools": "diarrhea",
    "giddiness": "dizziness and giddiness",
    "tiredness": "fatigue",
}

_ABBR_RE = re.compile(
    r"(?<![\w-])(" + "|".join(re.escape(k) for k in sorted(ABBREVIATIONS, key=len, reverse=True)) + r")(?![\w-])",
    re.IGNORECASE,
)
_SYN_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(SYNONYMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def expand(text: str) -> str:
    """Replace abbreviations and lay terms. 'known HTN, T2DM' -> 'known hypertension, type 2 diabetes mellitus'."""
    text = _SYN_RE.sub(lambda m: SYNONYMS[m.group(1).lower()], text)
    text = _ABBR_RE.sub(lambda m: ABBREVIATIONS[m.group(1).lower()], text)
    text = re.sub(r"\bdiabetes\b(?!\s+mellitus)", "diabetes mellitus", text, flags=re.I)
    return text


def expand_for_search(text: str) -> str:
    """Keep the original words AND add the expansions, so 'high blood pressure'
    still matches a code that lists 'high blood pressure' as a synonym."""
    expanded = expand(text)
    return text if expanded == text else f"{text} {expanded}"
