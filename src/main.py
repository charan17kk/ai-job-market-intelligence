"""AI Job Market Intelligence - Apify Actor workflow."""

from __future__ import annotations

import os
import re

from apify import Actor

from .analytics import build_skill_summary
from .evaluation import build_evaluation_report, evaluate_gemini_analysis
from .gemini import (
    GEMINI_MODEL,
    GeminiAnalysisError,
    analyze_job_with_gemini,
    get_source_text,
)
from .jobs import (
    GreenhouseError,
    build_job_records,
    fetch_greenhouse_jobs,
    validate_board_token,
)
from .skills import AI_SKILLS

DEFAULT_MAX_JOBS_FOR_AI = 3
MAX_JOBS_FOR_AI_LIMIT = 10

_AI_TITLE = re.compile(
    r"\b(ai|ml|machine learning|llm|generative|nlp|data scien\w*)\b",
    re.IGNORECASE,
)


def parse_actor_input(raw: object) -> dict:
    """Validate Actor input and apply defaults. Raises ValueError."""
    raw = raw if isinstance(raw, dict) else {}

    enable = raw.get("enable_gemini", True)
    if not isinstance(enable, bool):
        raise ValueError("'enable_gemini' must be true or false.")

    limit = raw.get("max_jobs_for_ai", DEFAULT_MAX_JOBS_FOR_AI)
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("'max_jobs_for_ai' must be a whole number.")

    return {
        "board_token": validate_board_token(raw.get("board_token")),
        "enable_gemini": enable,
        "max_jobs_for_ai": max(0, min(limit, MAX_JOBS_FOR_AI_LIMIT)),
        "job_ids_for_ai": parse_job_ids(raw.get("job_ids_for_ai")),
    }


def parse_job_ids(value: object) -> list[str]:
    """Optional, test-only list of Greenhouse job IDs. Empty list = normal selection."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("'job_ids_for_ai' must be a list of Greenhouse job IDs.")
    if len(value) > MAX_JOBS_FOR_AI_LIMIT:
        raise ValueError(
            f"'job_ids_for_ai' may list at most {MAX_JOBS_FOR_AI_LIMIT} job IDs."
        )

    ids: list[str] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, str)):
            raise ValueError("'job_ids_for_ai' entries must be job IDs (digits).")
        text = str(item).strip()
        if not re.fullmatch(r"\d{1,20}", text):
            raise ValueError(f"Invalid job ID in 'job_ids_for_ai': {text[:30]!r}.")
        if text not in ids:
            ids.append(text)
    return ids


def select_jobs_for_ai(records: list[dict], limit: int) -> list[dict]:
    """Pick the jobs most relevant to AI/ML (stable, deterministic)."""
    candidates = [r for r in records if get_source_text(r).strip()]

    def rank(record: dict) -> tuple[int, int, int]:
        ai_skills = sum(1 for s in record["skills"] if s in AI_SKILLS)
        return (
            0 if _AI_TITLE.search(record["title"]) else 1,
            -ai_skills,
            -record["skill_count"],
        )

    return sorted(candidates, key=rank)[:limit]


def select_jobs_by_ids(records: list[dict], job_ids: list[str]) -> tuple[list[dict], list[str]]:
    """Exactly the requested jobs, in the requested order, plus IDs that were not usable.

    An ID is unusable if no collected job has it or the job has no description.
    There is never a silent fallback to automatic selection.
    """
    by_id = {str(r["job_id"]): r for r in records if get_source_text(r).strip()}
    selected = [by_id[i] for i in job_ids if i in by_id]
    missing = [i for i in job_ids if i not in by_id]
    return selected, missing


def _gemini_report(company: str, status: str, **fields) -> dict:
    report = {
        "company": company,
        "model": GEMINI_MODEL,
        "status": status,
        "reason": None,
        "jobs_requested": 0,
        "jobs_analyzed": 0,
        "jobs_failed": 0,
        "analyses": [],
        "errors": [],
        "selection": {
            "mode": "automatic",
            "requested_job_ids": [],
            "missing_job_ids": [],
            "ignored_over_limit_job_ids": [],
            "selected_job_ids": [],
        },
    }
    report.update(fields)
    return report


async def run_gemini_stage(
    records: list[dict],
    company: str,
    enable: bool,
    max_jobs: int,
    api_key: str | None,
    log,
    job_ids: list[str] | None = None,
) -> tuple[dict, dict]:
    """Analyze selected jobs, evaluate each result, and attach it to records.

    Returns (GEMINI_ANALYSIS report, EVALUATION_REPORT). Gemini failures are
    logged and recorded but never raised, so non-AI output is always kept.
    """

    job_ids = list(job_ids or [])
    selection = {
        "mode": "job_id_override" if job_ids else "automatic",
        "requested_job_ids": job_ids,
        "missing_job_ids": [],
        "ignored_over_limit_job_ids": [],
        "selected_job_ids": [],
    }

    def skipped(reason: str) -> tuple[dict, dict]:
        log.warning(f"Skipping Gemini analysis: {reason}")
        return (
            _gemini_report(company, "skipped", reason=reason, selection=selection),
            build_evaluation_report(company, GEMINI_MODEL, [], "skipped", reason),
        )

    if not enable:
        return skipped("Gemini analysis is disabled in the Actor input.")
    if max_jobs <= 0:
        return skipped("'max_jobs_for_ai' is 0.")
    if not api_key:
        return skipped("GEMINI_API_KEY environment variable is not set.")

    if job_ids:
        selected, missing = select_jobs_by_ids(records, job_ids)
        selection["missing_job_ids"] = missing
        if missing:
            log.warning(
                "Requested job ID(s) not found among the collected jobs (or without a "
                f"description): {', '.join(missing)}."
            )
        if not selected:
            return skipped(
                "None of the job IDs in 'job_ids_for_ai' were found; "
                "no fallback to automatic selection was made."
            )
        if len(selected) > max_jobs:
            selection["ignored_over_limit_job_ids"] = [str(j["job_id"]) for j in selected[max_jobs:]]
            log.warning(
                f"'max_jobs_for_ai' is {max_jobs}; ignoring job ID(s) "
                f"{', '.join(selection['ignored_over_limit_job_ids'])}."
            )
            selected = selected[:max_jobs]
        log.info("Using the job IDs from 'job_ids_for_ai' (testing override).")
    else:
        selected = select_jobs_for_ai(records, max_jobs)

        if not selected:
            return skipped("No jobs with a description were available.")

    selection["selected_job_ids"] = [str(j["job_id"]) for j in selected]

    analyses: list[dict] = []
    evaluations: list[dict] = []
    errors: list[dict] = []
    failed_jobs = 0

    for index, job in enumerate(selected):
        ident = {
            "job_id": job["job_id"],
            "job_title": job["title"],
            "job_url": job["job_url"],
        }
        log.info(f"Sending job to Gemini: {job['title']}")

        try:
            analysis = await analyze_job_with_gemini(job, api_key, log)
        except GeminiAnalysisError as error:
            log.error(f"Gemini analysis failed for '{job['title']}': {error}")
            errors.append({**ident, "error": str(error), "failure_kind": error.kind})
            failed_jobs += 1

            if error.permanent:
                skipped_count = len(selected) - index - 1
                if skipped_count:
                    log.error(
                        f"Permanent Gemini error; not attempting the "
                        f"remaining {skipped_count} job(s)."
                    )
                    errors.append(
                        {
                            **ident,
                            "failure_kind": "not_attempted",
                            "error": f"{skipped_count} further job(s) not attempted "
                            f"after a permanent error.",
                        }
                    )
                break
            continue

        evaluation = evaluate_gemini_analysis(analysis, get_source_text(job))
        evaluations.append({**ident, "evaluation": evaluation})
        log.info(f"Gemini evaluation for '{job['title']}': {evaluation['status']}")

        if evaluation["status"] == "failed_automated_checks":
            # Do not store output that fails structural validation.
            failed_jobs += 1
            errors.append(
                {
                    **ident,
                    "failure_kind": "structure_invalid",
                    "error": "Gemini output failed structural validation: "
                    + "; ".join(
                        evaluation["checks"]["structural_validation"]["errors"]
                    ),
                }
            )
            continue

        job["gemini_analysis"] = analysis
        job["gemini_evaluation"] = evaluation
        analyses.append({**ident, "analysis": analysis})

    status = (
        "completed" if analyses and not failed_jobs else "partial" if analyses else "failed"
    )

    gemini_report = _gemini_report(
        company,
        status,
        jobs_requested=len(selected),
        jobs_analyzed=len(analyses),
        jobs_failed=failed_jobs,
        analyses=analyses,
        errors=errors,
        selection=selection,
    )
    evaluation_report = build_evaluation_report(
        company, GEMINI_MODEL, evaluations, status
    )

    return gemini_report, evaluation_report


async def main() -> None:
    async with Actor:
        # STEP 1: Receive and validate input.
        try:
            config = parse_actor_input(await Actor.get_input())
        except ValueError as error:
            Actor.log.error(f"Invalid input: {error}")
            await Actor.set_status_message(f"Invalid input: {error}", is_terminal=True)
            raise

        board_token = config["board_token"]

        # STEP 2: Collect jobs from Greenhouse.
        Actor.log.info(f"Collecting jobs from {board_token}")

        try:
            jobs = await fetch_greenhouse_jobs(board_token, Actor.log)
        except GreenhouseError as error:
            Actor.log.error(str(error))
            await Actor.set_status_message(str(error), is_terminal=True)
            raise

        Actor.log.info(f"Received {len(jobs)} job listings.")

        # STEP 3: Clean and organize job records.
        records = build_job_records(jobs, board_token)

        # STEP 4: Gemini analysis + automated evaluation (failures never abort).
        gemini_report, evaluation_report = await run_gemini_stage(
            records,
            board_token,
            config["enable_gemini"],
            config["max_jobs_for_ai"],
            os.getenv("GEMINI_API_KEY"),
            Actor.log,
            job_ids=config["job_ids_for_ai"],
        )

        # STEP 5: Save individual job records.
        if records:
            await Actor.push_data(records)

        # STEP 6: Save reports in the Key-value Store.
        key_value_store = await Actor.open_key_value_store()

        if records:
            skill_summary = build_skill_summary(records, board_token)

            await key_value_store.set_value(
                "SKILL_SUMMARY", skill_summary, content_type="application/json"
            )

            Actor.log.info("TOP SKILLS IN THIS JOB MARKET:")
            for item in skill_summary["skills"][:10]:
                Actor.log.info(
                    f'{item["skill"]}: {item["job_count"]} jobs '
                    f'({item["percentage"]}% of all jobs)'
                )
        else:
            Actor.log.warning("No jobs were collected.")

        await key_value_store.set_value(
            "GEMINI_ANALYSIS", gemini_report, content_type="application/json"
        )
        await key_value_store.set_value(
            "EVALUATION_REPORT", evaluation_report, content_type="application/json"
        )

        if gemini_report["analyses"]:
            Actor.log.info("Gemini analysis and evaluation saved to Key-value Store.")

        Actor.log.info(
            f"Finished. Jobs processed: {len(records)}; AI analyses: "
            f"{gemini_report['jobs_analyzed']} (status: {gemini_report['status']})."
        )
        await Actor.set_status_message(
            f"Processed {len(records)} jobs; AI status: {gemini_report['status']}."
        )
