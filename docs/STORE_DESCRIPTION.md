# Apify Store listing (draft)

**Title:** AI Job Market Intelligence

**Short description (one line):** Collect a company's public Greenhouse jobs, detect in-demand technical skills, and get Gemini analysis with automated evidence checks.

**Description:**
Point it at any company that hosts jobs on Greenhouse (for example `gitlab` or `anthropic`) and get:

- every published job as structured data (title, location, departments, URL, cleaned description);
- the technical skills each job mentions, and skill statistics across the whole board;
- optional Gemini analysis of a few jobs: mandatory vs preferred requirements, experience expectations, responsibilities, AI/ML focus and a summary, each requirement backed by an exact quotation from the job text;
- an automated evaluation of every AI analysis that tells you what was verified and what still needs a human.

**Good for:** recruiters benchmarking competitors, training institutes shaping curricula, job seekers researching a company, analysts tracking hiring over repeated runs.

**Honest limits:** Greenhouse boards only; skill detection is keyword-based; AI output is non-deterministic and flagged for human review; the evaluation checks structure and quoted evidence, not semantic correctness.

**Setup:** add your own Gemini API key as a secret environment variable named `GEMINI_API_KEY` (optional: without it you still get jobs and statistics).

**Suggested pricing:** pay per run or free tier; a 3-job run costs about $0.002-0.005 in platform plus Gemini usage.

**Categories:** Jobs, AI, Lead generation (pick what the Store offers).
