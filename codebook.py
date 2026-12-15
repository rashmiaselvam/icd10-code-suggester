"""Load the ICD-10-CM codebook into a flat table of billable codes.

The data comes from the `simple_icd_10_cm` package, which ships the official
CMS ICD-10-CM tabular list. No download needed, so this works offline, in
Colab and on Hugging Face Spaces.

Each row = one billable (leaf) code with:
  - description        official long description
  - synonyms           inclusion terms + "includes" notes (e.g. I10 -> "high blood pressure")
  - notes              "use additional code" / "code first" / "excludes1" notes,
                       collected up the hierarchy to the 3-character category,
                       because that's where CMS usually writes them
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from functools import lru_cache
from pathlib import Path

import simple_icd_10_cm as cm

DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "data" / "codebook.json"


@dataclass
class CodeEntry:
    code: str
    description: str
    synonyms: list[str] = field(default_factory=list)
    use_additional: list[str] = field(default_factory=list)
    code_first: list[str] = field(default_factory=list)
    excludes1: list[str] = field(default_factory=list)

    def search_text(self) -> str:
        """Text the search index sees. Description is repeated to weight it above synonyms."""
        return " ".join([self.description, self.description, *self.synonyms])

    def notes_text(self) -> str:
        parts = []
        if self.use_additional:
            parts.append("Use additional code: " + "; ".join(self.use_additional))
        if self.code_first:
            parts.append("Code first: " + "; ".join(self.code_first))
        if self.excludes1:
            parts.append("Excludes1: " + "; ".join(self.excludes1[:3]))
        return " | ".join(parts)


def _lineage(code: str) -> list[str]:
    """The code itself plus ancestors down to (and including) the 3-char category."""
    chain = [code]
    for anc in cm.get_ancestors(code):
        if cm.is_chapter_or_block(anc):
            break
        chain.append(anc)
    return chain


def _as_list(x) -> list[str]:
    """simple_icd_10_cm returns a list for some notes and a single string for others."""
    if not x:
        return []
    return [x] if isinstance(x, str) else list(x)


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for it in items:
        key = it.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(it.strip())
    return out


def build_codebook() -> list[CodeEntry]:
    entries = []
    for code in cm.get_all_codes(with_dots=True):
        if not cm.is_leaf(code):
            continue
        lineage = _lineage(code)
        synonyms = _as_list(cm.get_inclusion_term(code)) + _as_list(cm.get_includes(code))
        use_add, code_first, excl = [], [], []
        for c in lineage:
            use_add += _as_list(cm.get_use_additional_code(c))
            code_first += _as_list(cm.get_code_first(c))
            excl += _as_list(cm.get_excludes1(c))
        entries.append(
            CodeEntry(
                code=code,
                description=cm.get_description(code),
                synonyms=_dedupe(synonyms),
                use_additional=_dedupe(use_add),
                code_first=_dedupe(code_first),
                excludes1=_dedupe(excl),
            )
        )
    return entries


@lru_cache(maxsize=1)
def load_codebook(cache_path: str | Path = DEFAULT_CACHE) -> dict[str, CodeEntry]:
    """Return {code: CodeEntry}. Builds and caches to JSON on first call (~30 s)."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        rows = json.loads(cache_path.read_text())
        entries = [CodeEntry(**r) for r in rows]
    else:
        entries = build_codebook()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps([asdict(e) for e in entries]))
    return {e.code: e for e in entries}


def is_billable(code: str) -> bool:
    return cm.is_valid_item(code) and cm.is_leaf(code)


def is_real_code(code: str) -> bool:
    return cm.is_valid_item(code)
