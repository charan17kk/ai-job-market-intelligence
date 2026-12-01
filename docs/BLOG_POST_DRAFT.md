# The model quietly dropped 10 of 47 requirements: how I measured and fixed it

I built an Apify Actor that collects job postings from Greenhouse and asks Gemini to split each into mandatory and preferred requirements. It worked, and the output looked right. The question I could not answer was how much it left out.

## Measuring omissions
I took three GitLab postings and wrote down every requirement they contain: 47 in all, each with the exact source quote. After a human review, those became the reference set. Then I wrote an offline audit that checks, for each of the 47, whether Gemini's output represents it. The first result was uncomfortable: 31 direct, 6 partial, 10 not emitted. Two thirds coverage.

## Two changes
1. **A two-pass prompt.** Pass 1 extracts requirements. Pass 2 re-reads the qualification sections, adds anything missed, and lists statements it cannot classify. The review is stored as an AI self-review and is never trusted by the evaluator.
2. **A safer audit.** Matching on quoted evidence, not shared words, so the audit cannot flatter the model. Several output entries can together cover one compound requirement, and `'` versus `"` no longer causes false failures.

## Results
Two live runs on the same three jobs: 44 and 40 of 47 requirements directly represented (94% and 85%), no regressions. The spread matters: the model sometimes quotes only the first sentence of a compound requirement. I report a range, and I call it coverage, not accuracy.

The same Actor ran on Anthropic's 630-job board with no changes: three analyses, no failures, about half a cent.

## What I would not claim
- Accuracy. The audit measures whether a requirement is represented, not whether the label (mandatory or preferred) is right.
- That the model's self-review proves completeness. It cannot.
- That three jobs is a benchmark. It is a start.

## What I learned
- Evaluate omissions, not just errors. A fluent answer hides what is missing.
- Keep the evaluator independent of the thing it evaluates.
- Treat job text as untrusted input: system instruction, delimiters and output validation.
- Write down what each check does not prove.

Code, tests and results: https://github.com/charan17kk/ai-job-market-intelligence
