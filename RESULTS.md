# Results

Model: `openai/gpt-oss-120b` via OpenRouter, temperature 0. Search: BM25 (+ `BAAI/bge-small-en-v1.5` embeddings where noted).
All numbers come from the frozen answer keys in `data/` (fingerprints in the `.sha256` files).

## Metrics

| Metric | Meaning |
|---|---|
| precision | Of the codes suggested, the share that were right |
| recall | Of the right codes, the share that were found |
| F1 | Balance of precision and recall |
| exact_match | Share of notes where the code set was exactly right |
| safety_errors | Codes from the note's `must_not` list (a negated, ruled-out or relative's condition coded as the patient's own) |
| invalid_codes | Suggested codes that don't exist or aren't billable (hallucinations) |
| pool_recall | Share of right codes present in the retrieved candidate list (the ceiling for the LLM step) |

## 1. Held-out exam: 20 unseen notes (`data/eval_notes_fresh.jsonl`)

Written and frozen before the Phase 5 fixes were run.

| | precision | recall | F1 | exact_match | safety_errors | invalid_codes | pool_recall |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Rules + search | 0.488 | 0.656 | 0.560 | 0.30 | 6 | 0 | 0.875 |
| LLM only | 0.688 | 0.688 | 0.688 | 0.50 | 1 | **5** | 0.688 |
| RAG v1 (Phase 4) | 0.935 | 0.906 | 0.921 | 0.85 | 0 | 0 | 0.938 |
| + guideline rules | 0.935 | 0.906 | 0.921 | 0.85 | 0 | 0 | 0.938 |
| + dense search | 0.909 | 0.938 | 0.923 | 0.90 | 0 | 0 | 0.969 |
| **RAG v2 (dense + rules)** | **0.909** | **0.938** | **0.923** | **0.90** | **0** | **0** | **0.969** |

## 2. Development exam: 46 notes (`data/eval_notes.jsonl`, answer key v1.1)

Used for error analysis and to design the Phase 5 fixes, so the RAG v2 row is optimistic.

| | precision | recall | F1 | exact_match | safety_errors | invalid_codes | pool_recall |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Rules + search | 0.529 | 0.743 | 0.618 | 0.283 | 12 | 0 | 0.946 |
| LLM only | 0.732 | 0.703 | 0.717 | 0.609 | 6 | **9** | 0.703 |
| RAG v1 (Phase 4) | 0.945 | 0.932 | 0.939 | 0.891 | 3 | 0 | 0.973 |
| + guideline rules | 0.986 | 0.973 | 0.980 | 0.957 | 0 | 0 | 0.973 |
| + dense search | 0.973 | 0.973 | 0.973 | 0.957 | 2 | 0 | 1.000 |
| RAG v2 (dense + rules) | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 1.000 |

## 3. Search only: is the right code in the candidate pool?

| | BM25 only | BM25 + dense |
|:--|--:|--:|
| Development exam (46) | 0.973 | 1.000 |
| Held-out exam (20) | 0.938 | 0.969 |

## 4. Findings

1. **RAG beats both baselines on every metric**, on both exams, and produces **zero invalid codes** by design. The LLM alone invented or misused 9 codes on 46 notes and 5 on 20.
2. **It generalises:** F1 0.94 on the development exam vs 0.92 on unseen notes (RAG v1).
3. **Meaning search** raises recall and pool recall but slightly lowers precision: more candidates means more chances to add a wrong extra code.
4. **Guideline rules** removed all remaining safety errors on the development exam (HTN + CKD → I12.9) and changed nothing on the held-out exam, where the LLM was already right. A safety net, not an accuracy booster.
5. **Tuning vs testing:** the Phase 5 fixes scored a perfect 1.00 on the exam they were designed from, and a modest gain (exact match 85% → 90%) on unseen notes.

## 5. Error analysis (Phase 4, development exam)

Each miss was classified by whether the right code was in the candidate pool:

| Note | Missed | Cause | Fix |
|---|---|---|---|
| N35 | I12.9 (chose I10) | choosing: forgot the HTN + CKD rule | guideline rule layer |
| N41 | M10.071 | search: "big toe" vs codebook "ankle and foot" | meaning search |
| N42 | J18.9 | search: stemming turned "community" into the same root as "communication" | meaning search |
| N13, N26 | R05.9 | **answer-key error**: the model chose R05.1 *acute cough*, more specific given the stated duration | label fix v1.1 |

See `data/LABEL_CHANGES.md`. The v1 key is kept in `data/eval_notes_v1.jsonl`; the fix was applied to every matching note, and it lowered the rules baseline.

## 6. Run-to-run notes

An earlier Phase 4 run on Groq (same model, a slightly different answer-key file) gave RAG F1 0.95 / 2 safety errors / 0 invalid codes, consistent with the table above.
