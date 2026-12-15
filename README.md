# ICD-10-CM Code Suggester (LLM + RAG)

Turns a free-text clinical note into suggested **ICD-10-CM diagnosis codes**, each with an evidence quote from the note. The design rule: the AI never invents a code, and a human coder stays in charge.

**Live demo:** [icd10-code-suggester.streamlit.app](https://icd10-code-suggester.streamlit.app/) · **Results:** [results/RESULTS.md](results/RESULTS.md)

> On 20 unseen notes: **F1 0.92, 90% exact match, 0 safety errors, 0 invalid codes**.
> An LLM on its own produced 5 invalid codes on the same notes, and a rules + search baseline made 6 safety errors.

---

## The problem

Doctors write notes in shorthand (*"58M c/o CP, denies SOB, h/o MI, FHx DM, r/o PNA"*). Insurers, registries and researchers need structured codes: 74,000+ billable ICD-10-CM codes. Trained coders translate one into the other by hand.

It's harder than keyword matching:
- **Context:** "denies SOB", "h/o MI", "FHx DM" and "r/o pneumonia" all contain a disease word, and none should be coded as the patient's current disease.
- **Vocabulary gap:** "heart attack" vs *acute myocardial infarction*; "big toe" vs *ankle and foot*.
- **Specificity and combination rules:** type 2 diabetes + CKD is one code (E11.22) plus the stage; injuries need an encounter character.
- **Trust:** a confident wrong code is a compliance problem. LLMs alone make up plausible-looking codes.

## How it works

```mermaid
flowchart LR
    A[Clinical note] --> B[1. READ<br/>LLM labels each condition:<br/>current / history / family /<br/>negated / uncertain]
    B --> C[2. SEARCH<br/>BM25 + embeddings over<br/>74k billable codes<br/>→ ≤80 candidates]
    C --> D[3. CHOOSE<br/>LLM picks codes ONLY<br/>from candidates,<br/>with evidence quotes]
    D --> E[4. GUARD<br/>real? billable? retrieved?<br/>quote in note?]
    E --> F[5. RULES<br/>coding guidelines in code<br/>e.g. HTN + CKD → I12.x]
    F --> G[Suggestions for<br/>a human coder]
```

An **open-book exam**: the LLM may only answer from the pages search hands it, and an examiner checks every answer.

| Guardrail | Catches |
|---|---|
| Code must exist in the official codebook | hallucinated codes |
| Code must be billable (a leaf, not a category) | "E11" instead of "E11.9" |
| Code must be in the retrieved candidates | codes pulled from the model's memory |
| Evidence quote must appear in the note | made-up justifications → flagged *low confidence, review* |
| Guideline rules (deterministic) | forgotten fixed rules: HTN + CKD → I12.x, HTN + HF → I11.0, E11.9 next to a complication code |

## Results

Full tables, metrics and error analysis: **[results/RESULTS.md](results/RESULTS.md)**.

**Held-out exam (20 notes, frozen before the final fixes were run):**

| | F1 | Exact match | Safety errors | Invalid codes |
|:--|--:|--:|--:|--:|
| Rules + search (no LLM) | 0.56 | 30% | 6 | 0 |
| LLM only (no codebook) | 0.69 | 50% | 1 | **5** |
| RAG v1 | 0.92 | 85% | 0 | 0 |
| **RAG v2** (+ embeddings + guideline rules) | **0.92** | **90%** | **0** | **0** |

**Development exam (46 notes):** RAG v1 F1 0.94 with 3 safety errors; rules + search F1 0.62 with 12; LLM only 9 invalid codes. RAG v2 scores 1.00 there, but the fixes were designed from that exam's mistakes, so the held-out number is the one to trust.

**What each piece is worth** (ablation, held-out exam):
- **Embeddings:** recall 0.91 → 0.94 and pool recall 0.94 → 0.97, but precision 0.94 → 0.91. More candidates means more chances for a wrong extra code.
- **Guideline rules:** no change on the held-out exam (the LLM was already right) and all 3 safety errors removed on the development exam. Insurance, not an accuracy booster.

**Error analysis found label errors too:** two "misses" were the model choosing *R05.1 acute cough* over our *R05.9 cough, unspecified*. The model was right (the note states the duration), so the answer key was corrected, versioned and logged ([data/LABEL_CHANGES.md](data/LABEL_CHANGES.md)). The fix was applied to every matching note, and it *lowered* the baseline's score.

## Design decisions

- **RAG instead of fine-tuning:** no labelled training data needed; the codebook updates every October and is simply reloaded; every answer is traceable to a source code.
- **BM25 first, embeddings second:** keyword search is free, fast and explainable. An *exact-term boost* uses ICD-10-CM's own conventions ((parentheses) = optional words, *NOS* = default code), so "HTN" finds I10 rather than pulmonary hypertension. Embeddings were added only after error analysis showed vocabulary-gap misses, and their effect was measured.
- **Two LLM calls (read, then choose):** each step can be inspected and tested on its own, with search in between.
- **Rules for what's certain, AI for what needs judgement:** fixed coding guidelines are enforced in code, not left to the prompt.
- **Provider-agnostic:** any OpenAI-compatible API (OpenRouter, Groq, OpenAI) or a **local model via Ollama**, so real patient notes never have to leave the machine. See `notebooks/phase4_local_qwen.ipynb`.
- **Honest evaluation:** frozen answer keys with SHA-256 fingerprints, `must_not` lists to surface dangerous errors, results by case type, and a held-out exam.

## Limitations

- **Synthetic, short notes** (66 in total), written by the author. Gold codes were not reviewed by a certified coder. Real notes are longer and messier.
- **Small test sets:** one code flipping moves held-out recall by about 3%.
- **Post-evaluation change:** a diabetes + CKD guideline rule (E11.9 → E11.22) was added after demo testing and is not reflected in the published scores yet.
- **Scope:** outpatient diagnosis codes only. No procedure codes, sequencing, external-cause codes, or medication-use Z codes.
- **Model hosting:** the same model on different hosts can give slightly different answers. Runs are cached for reproducibility.
- **Privacy:** cloud LLM APIs must not receive real patient data without an appropriate agreement (HIPAA BAA). Use the local Ollama setup for that.

## Next steps

- Validate on **MIMIC-IV-Note** (requires PhysioNet credentialing).
- Have a certified coder review the answer keys and the model's suggestions.
- Larger held-out set with per-case-type confidence intervals.
- Inpatient rules and code sequencing.

## Repository layout

```
app.py                      Streamlit demo (with cost caps)
src/icd_suggester/
  codebook.py               loads 74k billable codes from the official CMS tabular list
  normalize.py              clinical shorthand → codebook wording
  retrieval.py              BM25 with exact-term boost, embeddings, hybrid
  context.py                NegEx-style rules: current / negated / history / family / uncertain
  baseline.py               rules + search coder (no LLM)
  llm.py                    prompts, JSON parsing, cache, rate-limit retry
  pipeline.py               RAG coder + guardrails
  guideline_rules.py        deterministic coding-guideline checks
  evaluate.py               scorer, freezing, metrics
data/
  eval_notes.jsonl          development exam, 46 notes (answer key v1.1)
  eval_notes_v1.jsonl       original answer key, kept for transparency
  eval_notes_fresh.jsonl    held-out exam, 20 notes
  LABEL_CHANGES.md          what changed between answer-key versions, and why
notebooks/                  the project phase by phase (Colab-ready)
results/RESULTS.md          all tables + error analysis
scripts/evaluate.py         run the exam from the command line
tests/                      pytest suite (no API key needed)
```

## Run it

```bash
pip install -r requirements.txt
pytest -q                                   # 29 tests, no API key needed
python scripts/evaluate.py --exam fresh     # rules baseline, no key needed

cp .env.example .env                        # add your key, then:
set -a; source .env; set +a
python scripts/evaluate.py --llm --exam fresh
streamlit run app.py
```

Or open the notebooks in Google Colab, in order: `phase1` → `phase5`.

## Data source

ICD-10-CM Tabular List, **CMS April 1, 2026 release**, as bundled in [`simple_icd_10_cm`](https://github.com/StefanoTrv/simple_icd_10_CM) 1.5.0. The codebook is rebuilt locally on first run.

---

*Suggestions are for review by a certified medical coder. This is a portfolio project, not a medical device. Never enter real patient information into the demo.*
