# Offline benchmark

Compares Gemini's requirement classifications with **independently reviewed reference labels**. It is offline: no network calls, no API credits, and it never changes the Actor.

> **No project quality scores exist yet.** All reference data in `data/` (47 requirements, 20 queue labels) is `pending_human_certification`, so the scorer refuses to produce metrics from it. The synthetic fixture in `fixtures/` verifies the arithmetic only - it is not project performance.

## Rules the tool enforces

- Only rows with `certification_status: "human_certified"` are scored. `pending_human_certification` rows are counted and reported but **never scored**.
- A `human_certified` row must name the person in `reviewer`. Do not certify labels you generated with an AI, or labels nobody has checked against the job text.
- With zero eligible rows the report contains **no metrics** (`"metrics": null`), not zeros.
- The synthetic fixture uses `certification_status: "synthetic_fixture"`. It is scored only with `--allow-synthetic`, cannot be mixed with real rows, and the report is stamped "NOT project performance".

## Reference file (JSONL, one object per line)

| Field | Required | Meaning |
|---|---|---|
| `job_id` | yes | Greenhouse job ID (compared as text). |
| `requirement_id` | yes | Your unique ID for the requirement within the job. |
| `requirement` | yes | The requirement in words. |
| `reference_label` | yes | `mandatory`, `preferred`, `not_mentioned` or `ambiguous`. |
| `evidence_quote` | yes* | Exact quote from the job text (*may be empty for `not_mentioned`). |
| `certification_status` | yes | `pending_human_certification` or `human_certified`. (`review_status` is accepted as an older alias.) An annotation status such as `Labeled` is **not** a certification and is rejected. |
| `reviewer` | for `human_certified` | Who certified the label. |
| `notes` | no | Free text. |

Placeholder illustration (not real data):

```json
{"job_id": "123", "requirement_id": "R1", "requirement": "Experience with <skill>", "reference_label": "mandatory", "evidence_quote": "<exact quote>", "certification_status": "pending_human_certification"}
```

### Adding reviewed labels

1. Read the original job text, not Gemini's output. Decide each label from the actual wording ("required", "a plus", alternatives, and so on).
2. Add rows as `pending_human_certification`.
3. A second person (or you, after a separate review pass) checks each row against the job text and only then sets `human_certified` and fills `reviewer`.
4. Keep ambiguous cases as `ambiguous` rather than forcing a label.

## Predictions

Convert a saved `GEMINI_ANALYSIS` record (download it from the run's Key-value Store):

```bash
python -m benchmark.benchmark extract --gemini-analysis GEMINI_ANALYSIS.json --output predictions.jsonl
```

Or write JSONL yourself: `{"job_id": ..., "requirement": "...", "predicted_label": "mandatory|preferred|not_mentioned|ambiguous"}`.

## Matching names

A reference row matches a prediction only if the **normalized names are identical** (case, punctuation and extra spaces are ignored) or an explicit mapping says so. There is no fuzzy matching: "Python" and "Python programming" are different until you map them.

Mapping file (JSON):

```json
{"mappings": [{"requirement_id": "R1", "predicted_names": ["Python"]}]}
```

Add `"job_id"` to limit a mapping to one job. Unmapped near-matches are reported as unmatched predictions so you can decide.

## Run

```bash
python -m benchmark.benchmark score --reference reference.jsonl --predictions predictions.jsonl --mapping mapping.json --output report.json
```

Verify the metric code on the synthetic fixture (not a quality result):

```bash
python -m benchmark.benchmark score --allow-synthetic \
  --reference benchmark/fixtures/synthetic_reference.jsonl \
  --predictions benchmark/fixtures/synthetic_predictions.jsonl \
  --mapping benchmark/fixtures/synthetic_mapping.json
```

## How rows are scored

- **No prediction** for a reference row is scored as a prediction of `not_mentioned` (Gemini treated it as not a requirement). It is also counted separately as `no_prediction` so omissions stay visible.
- **Conflicting predictions** (the same requirement in both mandatory and preferred) count as wrong and add no false positive to any class.
- **Unmatched predictions** (Gemini items absent from the reference) are listed but **not scored**: a reference inventory is never assumed to be exhaustive, so precision describes only the referenced requirements.
- Per class: `precision = TP/(TP+FP)` (null if never predicted), `recall = TP/(TP+FN)` (null if no reference rows), `F1 = 2TP/(2TP+FP+FN)` (null if undefined).
- **Aggregate:** `macro_f1` is the unweighted mean F1 over classes with at least one reference row (`macro_f1_classes_included` lists them). `accuracy` is correct rows divided by scored rows.
- With few reference rows these numbers are very noisy. Report the row counts alongside any score.

## Reference data in `data/`

| File | Contents |
|---|---|
| `requirement_inventory.jsonl` | The 47 source-derived requirements (`AAI-01`..`BEP-08`) with exact source evidence, job IDs, and `audited_gemini_coverage` (direct / partial / not_emitted for the saved baseline run). All `pending_human_certification`. |
| `queue_reference_labels.jsonl` | The 20 independent reference labels (`Q01`..`Q20`). `inventory_requirement_id` links to an inventory row only where the quote appears in exactly one row. All `pending_human_certification`. |
| `baseline_gemini_analysis.json` | The saved Gemini output (build 0.1.3, 3 jobs) in `GEMINI_ANALYSIS` shape. |
| `coverage_mappings_gitlab_baseline.json` | Explicit scope judgements for the 6 Partial requirements (from the AI-assisted audit; AAI-16 reclassified from Direct to Partial by project review). |

Rows must never be set to `human_certified` by a script. A person does it in the data file, naming themselves in `reviewer`.

## Offline coverage audit

```bash
python -m benchmark.coverage --analysis GEMINI_ANALYSIS.json   --mapping benchmark/data/coverage_mappings_gitlab_baseline.json   --output benchmark/reports/coverage.json --summary-output benchmark/reports/coverage.txt
```

It reports, per requirement, whether the Gemini output represents it: `direct`, `partial`, `not_emitted`, `uncertain` (could not be matched confidently) or `not_analyzed` (job missing from the analysis). Matching uses normalized quoted-text equality or containment, or an explicit mapping. Shared words alone are listed as `uncertain` candidates and never accepted. It is a source-coverage audit, **not** an accuracy score: no precision, recall, F1 or accuracy is calculated, and it never changes a Gemini result.

Re-run the same 3 jobs after a new build and compare `totals` and `omissions_audit` with the baseline. Differences from the workbook's AI-assisted audit are listed for a person to adjudicate.

## Baseline (saved build 0.1.3 run, 3 jobs, 47 requirements)

| Job | Direct | Partial | Not emitted |
|---|---:|---:|---:|
| Applied AI Engineer (AAI) | 11 | 2 | 6 |
| Senior Applied AI Engineer (SAI) | 16 | 2 | 2 |
| Backend Engineer (Python) (BEP) | 4 | 2 | 2 |
| **Total** | **31** | **6** | **10** |

These are descriptive coverage judgements from an AI-assisted review, **pending human certification**. They are not accuracy figures. Compare a new run's `totals` and `omissions_audit` with this table.

## Before-versus-after comparison

```bash
python -m benchmark.compare --new-analysis GEMINI_ANALYSIS.json \
  --export research/source/dataset_ai-job-market-intelligence_2026-11-30_04-26-53-033.json \
  --output benchmark/reports/compare.json --summary-output benchmark/reports/compare.txt
```

Compares the new analysis with `data/baseline_gemini_analysis.json` against the 47 requirements. It reports baseline and new direct/partial/not-emitted counts (overall and per job), which requirements improved or regressed (changes involving `uncertain` are listed for a person to decide), new Gemini items that the inventory does not support or labels differently, items that disappeared, the coverage-review warnings, and any job missing from either analysis. `--export` supplies the original job descriptions so evidence can be verified and the evaluator run offline. It is descriptive, not an accuracy score, and Gemini's `coverage_review` is shown separately and never accepted as correct.
