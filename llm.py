"""LLM calls: extract mentions, choose codes from candidates, and the LLM-only baseline.

Works with any OpenAI-compatible endpoint, configured by environment variables:

  LLM_BASE_URL   e.g. https://api.groq.com/openai/v1   (Groq, free tier)
                      http://localhost:11434/v1        (Ollama, runs locally: no data leaves the machine)
                      https://api.openai.com/v1        (OpenAI)
  LLM_API_KEY    your key ("ollama" for Ollama)
  LLM_MODEL      e.g. llama-3.3-70b-versatile, llama3.1:8b, gpt-4o-mini
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "llm_cache"

SYSTEM = (
    "You are a certified medical coding assistant for ICD-10-CM (US, outpatient setting). "
    "You are careful, literal, and never assume facts the note does not state. "
    "Always reply with a single JSON object and nothing else."
)

EXTRACT_PROMPT = """Read the clinical note and list every condition, symptom or relevant history it mentions.

For each, return:
- "text": the phrase as written in the note
- "status": one of
    "current"   - the patient has it now (including chronic conditions like "known HTN")
    "history"   - resolved/past condition of the patient ("h/o MI", "former smoker", "s/p breast cancer")
    "family"    - a relative has it ("FHx DM", "mother had stroke")
    "negated"   - explicitly absent ("denies SOB", "no fever")
    "uncertain" - suspected, possible, or being ruled out ("r/o pneumonia", "?UTI")
- "evidence": the shortest exact quote from the note that supports it
- "search_query": how ICD-10-CM would word it. Expand abbreviations. Include type, stage, laterality
  and, for injuries, the encounter (initial / subsequent). Examples:
    "known HTN"           -> "essential hypertension"
    "h/o MI"              -> "old myocardial infarction"
    "former smoker"       -> "personal history of nicotine dependence"
    "FHx DM"              -> "family history of diabetes mellitus"
    "T2DM with CKD 3b"    -> "type 2 diabetes mellitus with diabetic chronic kidney disease"
                             (and list "chronic kidney disease stage 3b" as its own item)

Rules:
- Coding guidelines presume a link between diabetes and CKD/neuropathy, and between hypertension
  and CKD or heart failure, even if the note doesn't say "due to". Phrase search_query accordingly.
- Skip symptoms that are part of a confirmed diagnosis (cough when pneumonia is confirmed).
  If the diagnosis is only uncertain, keep the symptoms as "current".
- Skip medications, vitals, labs and procedures.

Return: {{"mentions": [{{"text": ..., "status": ..., "evidence": ..., "search_query": ...}}]}}

NOTE:
\"\"\"{note}\"\"\""""

SELECT_PROMPT = """Choose the final ICD-10-CM codes for this note.

NOTE:
\"\"\"{note}\"\"\"

CONDITIONS TO CODE (already filtered: negated and uncertain items removed):
{conditions}

CANDIDATE CODES (you may ONLY choose from this list):
{candidates}

Rules:
1. Only use codes from the candidate list. If no candidate fits a condition, put it in "unmatched".
2. Pick the most specific code the note supports. Do not assume details that aren't written
   (if laterality or stage isn't stated, use the unspecified code).
3. Use a combination code when one exists for linked conditions (type 2 diabetes + CKD -> E11.22,
   not E11.9). Then follow its "Use additional code" note (e.g. also code the CKD stage N18.x).
   Hypertension + CKD -> I12.9 (+ N18.x). Hypertension + heart failure -> I11.0 (+ I50.x).
4. One code per condition. Don't code symptoms that are part of a confirmed diagnosis.
5. "evidence" must be an exact quote from the note.

Return: {{"codes": [{{"code": ..., "condition": ..., "evidence": ..., "confidence": "high|medium|low",
"rationale": "<one short sentence>"}}], "unmatched": [...]}}"""

LLM_ONLY_PROMPT = """Assign ICD-10-CM diagnosis codes (billable, most specific supported) to this outpatient note.
Don't code negated or uncertain conditions, medications, or symptoms integral to a confirmed diagnosis.

NOTE:
\"\"\"{note}\"\"\"

Return: {{"codes": [{{"code": ..., "condition": ..., "evidence": ..., "confidence": "high|medium|low"}}]}}"""


def parse_json(text: str) -> dict:
    """Models sometimes wrap JSON in ```fences``` or chatter. Pull out the first {...} block."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object in model output: {text[:200]}")
    return json.loads(text[start : end + 1])


class LLM:
    """Thin wrapper around an OpenAI-compatible chat API.

    Two practical extras:
      - cache:  every answer is saved to data/llm_cache/, keyed by (model, prompt).
                Re-running the evaluation costs nothing and gives identical results.
      - retry:  free tiers have per-minute limits; on a rate-limit error we wait and retry.
    """

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, cache: bool = True, max_retries: int = 6):
        from openai import OpenAI

        self.model = model or os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self.client = OpenAI(
            base_url=base_url or os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
            api_key=api_key or os.getenv("LLM_API_KEY", "missing-key"),
        )
        self.cache = cache
        self.max_retries = max_retries
        self.calls = 0  # real API calls made (cache hits not counted)

    def _cache_path(self, prompt: str) -> Path:
        key = hashlib.sha256(f"{self.model}\n{SYSTEM}\n{prompt}".encode()).hexdigest()[:24]
        return CACHE_DIR / f"{key}.json"

    def _create(self, messages: list[dict], json_mode: bool):
        from openai import RateLimitError

        kwargs = {"model": self.model, "messages": messages, "temperature": 0}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(self.max_retries):
            try:
                return self.client.chat.completions.create(**kwargs)
            except RateLimitError:
                wait = min(60, 5 * 2 ** attempt)
                print(f"[llm] rate limited, waiting {wait}s")
                time.sleep(wait)
        raise RuntimeError("Gave up after repeated rate-limit errors")

    def ask_json(self, prompt: str) -> dict:
        path = self._cache_path(prompt)
        if self.cache and path.exists():
            return json.loads(path.read_text())

        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        try:
            resp = self._create(messages, json_mode=True)
        except Exception as e:
            if "response_format" not in str(e) and "json" not in str(e).lower():
                raise
            # Some servers don't support JSON mode; the prompt still asks for JSON.
            resp = self._create(messages, json_mode=False)
        self.calls += 1
        result = parse_json(resp.choices[0].message.content)
        if self.cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result))
        return result

    # -- the three jobs ------------------------------------------------------
    def extract(self, note: str) -> list[dict]:
        return self.ask_json(EXTRACT_PROMPT.format(note=note)).get("mentions", [])

    def select(self, note: str, conditions: str, candidates: str) -> dict:
        return self.ask_json(SELECT_PROMPT.format(note=note, conditions=conditions, candidates=candidates))

    def code_directly(self, note: str) -> list[dict]:
        return self.ask_json(LLM_ONLY_PROMPT.format(note=note)).get("codes", [])
