# Measured results

All numbers below come from real runs of the deployed Actor (Apify, model `gemini-3.5-flash-lite`) and from the offline tools in `benchmark/`. Nothing here is estimated.

## 1. Source-requirement coverage (GitLab, 3 jobs, 47 requirements)

The reference set is 47 requirements taken from three GitLab job descriptions and labelled by a human reviewer (`human_certified`, reviewer `charan`). The offline audit (`python -m benchmark.compare`) reports whether Gemini's output *represents* each requirement. This is **coverage, not accuracy**.

| Run | Prompt | Direct | Partial | Not emitted |
|---|---|---|---|---|
| Baseline (build 0.1.3) | single pass | 31 (66%) | 6 | 10 |
| Run 1 | two-pass coverage review | 44 (94%) | 2 | 1 |
| Run 2 (same jobs, later the same day) | two-pass coverage review | 40 (85%) | 6 | 1 |

- Both runs improved on the baseline and neither regressed any requirement.
- The figure moves between runs: in run 2 Gemini sometimes quoted only the first sentence of a compound requirement, which the audit counts as partial. Quote a range, not a single number.
- Run 1's output was not stored in this repository; run 2's report is in `coverage_comparison_run2.txt`.
- AAI-01 and SAI-01 are partial in both runs, and BEP-04 is not emitted in both.

## 2. Does it generalise? (Anthropic board, 630 jobs)

| | |
|---|---|
| Jobs collected | 630 |
| AI analyses | 3 (automatic selection picked three ML roles) |
| Evaluation | 3 `passed_with_warnings`, 0 failed |
| Run cost / time | about $0.005 / 20 s |

No accuracy was measured on this board (no certified labels exist for it). The point is that the same Actor runs cleanly on a different, larger company without code changes.

## 3. Cost and speed

A 3-job GitLab run (242 jobs) cost about $0.002 and took 18 seconds on Apify.

## 4. What is and is not certified

- Human-certified: the 47 inventory labels and 20 queue labels.
- Not certified: the 8 explicit coverage mappings, all Gemini output, and Gemini's own `coverage_review` (an AI self-review).
- The automated evaluation checks structure and that quoted evidence exists in the job text. It does not check semantic correctness, and every result is flagged `human_review_required`.

## 5. Reproduce

```bash
pip install -r requirements-dev.txt
python -m pytest
python -m benchmark.compare --new-analysis GEMINI_ANALYSIS.json --export <dataset-export>.json
```
Run the Actor with `job_ids_for_ai` set to the same job IDs to compare runs on identical jobs.
