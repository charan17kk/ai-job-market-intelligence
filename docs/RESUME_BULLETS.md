# Resume / LinkedIn text (use only these claims)

**Project line**
AI Job Market Intelligence - Apify Actor (Python, Gemini API) | github.com/charan17kk/ai-job-market-intelligence

**Bullets (pick 2-3)**
- Built and deployed an Apify Actor that collects Greenhouse job postings, detects in-demand skills and analyses jobs with Gemini; ran it on two companies (GitLab, 242 jobs; Anthropic, 630 jobs) at about $0.002-0.005 and under 20 seconds per run.
- Designed an offline requirement-coverage audit against 47 human-certified requirements and a two-pass prompt that raised direct coverage from 66% to 85-94% across two live runs, with no regressions.
- Added automated evaluation of every LLM output (schema, quoted-evidence verification, classification heuristics) and prompt-injection defences; 438 mocked tests run in CI.

**One-line version**
Built an Apify Actor that analyses job postings with Gemini; a two-pass prompt and offline coverage audit raised requirement coverage from 66% to 85-94% on a human-certified set; 438 tests run in CI.

**Do not claim:** accuracy, precision, recall or F1; that the AI self-review proves completeness; results on companies other than GitLab beyond "ran cleanly".

**Interview answer to "what did you learn?"**
Measure omissions, not only errors; keep the evaluator independent of the model; and state exactly what each automated check does not prove.
