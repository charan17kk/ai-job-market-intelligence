# AI Job Market Intelligence

[![CI](https://github.com/charan17kk/ai-job-market-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/charan17kk/ai-job-market-intelligence/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Turn a company's public Greenhouse job board into a clear picture of **which technical skills employers are asking for** - with optional Gemini AI analysis of individual job descriptions and automated evidence checks on the AI's output.

## Try it

Run it on the Apify Store: [apify.com/charan3214/ai-job-market-intelligence](https://apify.com/charan3214/ai-job-market-intelligence)

## Demo video

[Watch the 60-second demo on YouTube](https://youtu.be/q0ht7NOpZH0)

## Results at a glance

Measured on real Apify runs with `gemini-3.5-flash-lite` (details and caveats in [docs/RESULTS.md](docs/RESULTS.md)):

- **Coverage:** on 3 GitLab jobs and 47 human-certified requirements, the two-pass prompt raised direct source-requirement coverage from 31/47 (66%) to 40-44/47 (85-94%) across two live runs, with no regressions. This is coverage, not accuracy.
- **Generalises:** the same Actor ran cleanly on Anthropic's 630-job board (3 AI analyses, no failures).
- **Cheap and fast:** about $0.002-0.005 and 18-20 seconds per run.
- **Tested:** 448 offline tests (no network, no API keys); 438 run in CI and 10 need local-only research data.

## What it does

1. Collects every published job from a company's Greenhouse job board.
2. Cleans the job descriptions and detects technical skills (languages, databases, cloud, frameworks, AI/ML, LLM and agent technologies).
3. Calculates skill statistics across all jobs, overall and per department.
4. *(Optional)* Sends a small, configurable number of jobs to Google Gemini for structured analysis: mandatory vs preferred skills, experience expectations, responsibilities, AI/ML focus and a plain-English summary.
5. Automatically checks each AI analysis (structure, quoted evidence, duplicate classifications) and tells you honestly what still needs a human.

## The problem it solves

Recruiters, career consultants, training institutes and job seekers otherwise browse career pages by hand to learn what skills are in demand. This Actor does that collection and first-pass analysis in one run and returns structured data you can filter, chart or export.

## Who should use it

- Recruiters and talent teams benchmarking competitors' hiring.
- Training institutes and career coaches shaping curricula and advice.
- Job seekers researching a target company.
- Analysts tracking hiring trends over repeated runs.

## Getting started

1. Open the Actor on Apify and enter a **Greenhouse board token**.
2. Leave **Analyze jobs with Gemini AI** on (needs a key, see below) or turn it off for statistics only.
3. Click **Start**, then open the **Output** tab.

### Finding a board token

Open the company's Greenhouse job board. The token is the last part of the URL:

`https://boards.greenhouse.io/`**`gitlab`** -> token is `gitlab`

(Some companies embed Greenhouse in their own site; the token is then visible in links such as `job-boards.greenhouse.io/<token>/jobs/...`.)

### Gemini API key

AI analysis needs a Google Gemini API key from [Google AI Studio](https://aistudio.google.com/). In Apify Console, open the Actor -> **Settings** -> **Environment variables**, add `GEMINI_API_KEY`, and tick **Secret**. The key is read only from that environment variable; it is never part of the input, the source code, the logs or the outputs. Without a key, the Actor still collects jobs and statistics and records that AI analysis was skipped.

## Input

| Field | Default | Meaning |
|---|---|---|
| `board_token` | - (required) | Greenhouse company identifier, e.g. `gitlab`. |
| `enable_gemini` | `true` | Run Gemini analysis on a few jobs. |
| `max_jobs_for_ai` | `3` | How many jobs Gemini analyzes (0-10). Most AI-related jobs are chosen first. |
| `job_ids_for_ai` | `[]` | **Testing only.** Leave empty for normal use. To compare two runs on exactly the same jobs, list the Greenhouse job IDs to analyze (at most 10, analyzed in the order given, never more than `max_jobs_for_ai`). IDs not on the board are reported and skipped; there is no fallback to automatic selection. `GEMINI_ANALYSIS.selection` records which mode was used. |

```json
{
    "board_token": "gitlab",
    "enable_gemini": true,
    "max_jobs_for_ai": 3
}
```

## Output

| Where | Name | Contents |
|---|---|---|
| Dataset | job records | One record per job: title, location, departments, offices, URL, descriptions, detected `skills`, `skill_count`, and `gemini_analysis` / `gemini_evaluation` (null unless the job was AI-analyzed). |
| Key-value Store | `SKILL_SUMMARY` | Skill frequency across all jobs, jobs with detected skills, and top skills per department. |
| Key-value Store | `GEMINI_ANALYSIS` | The AI analyses (or the reason it was skipped/failed) with per-job errors. |
| Key-value Store | `EVALUATION_REPORT` | Automated checks for every AI analysis. |

**Reading `SKILL_SUMMARY`:** `percentage = job_count / jobs_analyzed`, where `jobs_analyzed` is *all* collected jobs (stated in `percentage_basis`). A detected skill means the word appears in the job text; it does **not** mean the skill is mandatory.

Example `SKILL_SUMMARY` excerpt:

```json
{
    "company": "gitlab",
    "jobs_analyzed": 244,
    "jobs_with_detected_skills": 90,
    "percentage_basis": "percentage = job_count / jobs_analyzed (all collected jobs)",
    "skills": [{"skill": "Python", "job_count": 21, "percentage": 8.6}]
}
```

*(Numbers above are illustrative of the format, not a stored result.)*

Example `gemini_analysis` (one job):

```json
{
    "role_title": "Applied AI Engineer",
    "mandatory_skills": [
        {"skill": "Python", "category": "technical_skills", "evidence": "5+ years of Python experience"}
    ],
    "preferred_skills": [
        {"skill": "AWS", "category": "platforms_infrastructure", "evidence": "Experience with AWS is a plus"}
    ],
    "experience_expectations": "5+ years",
    "responsibilities": ["Build LLM-powered features"],
    "ai_ml_focus": "LLM applications",
    "summary": "Builds and ships LLM features.",
    "unclear_requirements": [],
    "coverage_review": {
        "review_status": "ai_self_review",
        "human_review_required": true,
        "sections_reviewed": ["What you'll bring"],
        "requirements_added_after_review": [],
        "unclassified_statements": [
            {
                "requirement": "Comfort working across the stack",
                "source_evidence": "<exact quotation from the job description>",
                "source_section": "What you'll bring",
                "reason": "Unclear whether this is required or optional.",
                "suggested_classification": "undetermined"
            }
        ]
    }
}
```

`mandatory_skills` / `preferred_skills` hold candidate requirements (including non-technical ones such as communication or ownership when the advertisement states them); the field names are kept for compatibility. `category` is one of `technical_skills`, `ai_ml`, `engineering_practices`, `platforms_infrastructure`, `business_domain`, `problem_solving`, `communication_collaboration`, `ownership_leadership`, `other`. Alternatives such as "Python, JavaScript/TypeScript, or similar" stay a single requirement.

`coverage_review` is Gemini's **own** second pass over the qualification sections. It is an AI self-review to help a person find omissions; it is **not proof of completeness**, and an empty `unclassified_statements` list does not mean nothing was missed.
- `review_status` (always `ai_self_review`) and `human_review_required` (always `true`) are added by the Actor, not by Gemini.
- `sections_reviewed`: the headings Gemini says it examined (never empty).
- `requirements_added_after_review`: requirements Gemini found in the second pass **and already added** to `mandatory_skills`/`preferred_skills`. Each names an entry in those lists (the evidence quote is not repeated).
- `unclassified_statements`: qualifications the advertisement states but Gemini could not confidently classify, each with an exact `source_evidence` quote, `source_section`, `reason` and `suggested_classification` (`mandatory`, `preferred`, `ambiguous` or `undetermined`).

Analyses stored before `category` and `coverage_review` existed are still valid; the evaluation notes their absence instead of treating them as reviewed. If Gemini's response is cut off at the output limit or is not valid JSON, the job is **not** saved as an analysis: it is listed under `errors` in `GEMINI_ANALYSIS` with a `failure_kind` such as `truncated_output` or `invalid_json`, and the rest of the run continues.

## How the AI evaluation works

Each Gemini analysis is checked automatically, and the result is saved on the job record (`gemini_evaluation`) and in `EVALUATION_REPORT`:

| Check | What it proves | What it does *not* prove |
|---|---|---|
| **Structural validation** | All required fields exist with the right types. | That the content is right. |
| **Evidence verification** | Each quoted evidence string appears in the job text sent to Gemini (case/whitespace/quote-style tolerant; `...` allowed to skip text). | That the skill is classified correctly - a real quote can still support the wrong label. |
| **Classification consistency** | No duplicate or conflicting skills, and *heuristic flags* for review: preference wording ("a plus", "preferred") inside a mandatory item, mandatory wording inside a preferred item, evidence sitting under a responsibilities or nice-to-have heading, one "X, Y, or similar" quote split into several requirements. | Which label is right. These are cues for a reviewer, not verdicts. |
| **Categories** | Each requirement has a valid `category`. | That the category is the best one. |
| **Placeholders** | No "Not specified"/"N/A"/"None" in `unclear_requirements`, skill names, evidence or coverage entries. | - |
| **Coverage review** | The review is well formed with a valid status, names sections that exist in the job text, every added-after-review requirement really is in the main lists, suggested classifications are valid, quotations exist in the job text, and there are no duplicate or placeholder entries. Reported unclassified statements are surfaced as `potential_omissions_reported`. | That nothing was missed or that the additions are right: it is an AI self-review, and every flagged entry needs a person. |
| **Completeness** | Which fields say "Not specified" and how many genuine unclear requirements Gemini reported. | - |
| **Semantic correctness** | *Not evaluated.* | - |

`status` is one of `passed_automated_checks`, `passed_with_warnings` (see the `warnings` codes) or `failed_automated_checks`. `human_review_required` is **always true**. No accuracy, precision, recall or F1 is reported, because the Actor cannot know ground truth at run time. Offline, [`benchmark/`](benchmark/README.md) scores and audits output against a reference set that a named human reviewer has certified (47 requirements from three GitLab jobs); it only scores rows with a named reviewer, and Gemini output, the coverage mappings and the coverage self-review remain uncertified. Analyses that fail structural validation are not stored in `GEMINI_ANALYSIS`.

## Security and reliability

- The job text is treated as untrusted data: instructions are sent as a Gemini system instruction, the job text is delimited, and the model is told to ignore instructions inside it. This reduces, but cannot eliminate, prompt-injection risk, which is why outputs are validated before storing.
- Gemini and Greenhouse requests use timeouts and a bounded number of retries with exponential backoff (honouring `Retry-After`). Authentication or invalid-request errors are not retried.
- A Gemini failure never stops the job collection or statistics.

## Known limitations

- Greenhouse boards only (public Job Board API).
- Skill detection is keyword-based: it can miss synonyms and can still match a keyword used in a different sense. It reflects mentions, not requirement status.
- Only the first 18,000 characters of a job description are sent to Gemini.
- Skills are detected in the role section (from "An overview of this role" when present), so skills mentioned only in other sections are not counted.
- Statistics describe a single snapshot; the Actor does not store history itself (compare runs to see trends).
- Gemini output is non-deterministic and must be reviewed by a person.

## Usage and cost

- The Actor makes one Greenhouse request per run (plus retries on temporary errors).
- Gemini calls are limited to `max_jobs_for_ai` (default 3, maximum 10), one request per job, so the cost is small and predictable. Check current Gemini pricing and your quota for the model `gemini-3.5-flash-lite` in Google AI Studio.
- Apify platform usage applies as usual; a run is typically short because it makes few requests.

## Architecture

```mermaid
flowchart LR
    A[Input: board_token] --> B[Greenhouse Job Board API]
    B --> C[Clean HTML and build job records]
    C --> D[Skill detection]
    D --> E[Skill statistics]
    C --> F{Gemini enabled and key set?}
    F -- yes --> G[Gemini analysis of top N jobs]
    G --> H[Automated evaluation]
    E --> I[(Key-value Store: SKILL_SUMMARY)]
    G --> J[(Key-value Store: GEMINI_ANALYSIS)]
    H --> K[(Key-value Store: EVALUATION_REPORT)]
    C --> L[(Dataset: job records)]
    H --> L
```

**Stack:** Python, Apify SDK, BeautifulSoup, httpx2, Google Gemini API (`gemini-3.5-flash-lite`).

**Code layout:** `src/jobs.py` (collection and cleaning), `src/skills.py` (skill dictionary), `src/analytics.py` (statistics), `src/gemini.py` (Gemini client), `src/evaluation.py` (automated checks), `src/main.py` (workflow), `benchmark/` (offline scoring against human-certified labels), `tests/` (mocked unit tests).

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest        # unit tests; no network or Gemini credits used
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/` | The Actor (uploaded to Apify). |
| `.actor/` | Actor configuration, input/output/dataset schemas, Dockerfile. |
| `tests/` | Offline tests (mocked HTTP and Gemini). |
| `benchmark/` | Offline coverage audit, before/after comparison and scoring tools, plus the certified reference data. |
| `docs/` | Measured results and sample outputs. |

`tests/`, `benchmark/`, `tools/`, `docs/` and `.github/` stay in the GitHub project but are excluded from the Apify upload by `.actorignore`.

## License

MIT - see [LICENSE](LICENSE).
