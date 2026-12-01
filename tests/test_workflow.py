"""Workflow tests: input parsing, job selection and the Gemini+evaluation stage."""

import asyncio

import pytest

from src import main as workflow
from src.gemini import GeminiAnalysisError
from src.jobs import build_job_record
from src.main import parse_actor_input, run_gemini_stage, select_jobs_for_ai

from .conftest import skill_item, valid_analysis


def make_record(job_id, title, text, skills=None):
    record = build_job_record(
        {"id": job_id, "title": title, "content": text, "absolute_url": f"u/{job_id}"},
        "acme",
    )
    if skills is not None:
        record["skills"] = skills
        record["skill_count"] = len(skills)
    return record


def stage(records, **kwargs):
    args = {"company": "acme", "enable": True, "max_jobs": 3, "api_key": "k", "log": kwargs.pop("log")}
    args.update(kwargs)
    return asyncio.run(run_gemini_stage(records, **args))


# --- Input parsing ----------------------------------------------------------

def test_input_defaults():
    config = parse_actor_input({"board_token": " gitlab "})
    assert config == {"board_token": "gitlab", "enable_gemini": True, "max_jobs_for_ai": 3,
                      "job_ids_for_ai": []}   # empty = normal automatic selection


def test_input_clamps_ai_job_count():
    assert parse_actor_input({"board_token": "a", "max_jobs_for_ai": 99})["max_jobs_for_ai"] == 10
    assert parse_actor_input({"board_token": "a", "max_jobs_for_ai": -4})["max_jobs_for_ai"] == 0


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        {"board_token": "bad token!"},
        {"board_token": "a", "enable_gemini": "yes"},
        {"board_token": "a", "max_jobs_for_ai": "3"},
        {"board_token": "a", "max_jobs_for_ai": True},
    ],
)
def test_invalid_input_rejected(raw):
    with pytest.raises(ValueError):
        parse_actor_input(raw)


# --- Job selection ----------------------------------------------------------

def test_selection_prefers_ai_titles_then_ai_skills_and_respects_limit():
    records = [
        make_record(1, "Accountant", "text", ["SQL"]),
        make_record(2, "Backend Dev", "text", ["Python", "LLMs", "RAG"]),
        make_record(3, "Applied AI Engineer", "text", []),
        make_record(4, "Empty", "", []),
    ]
    picked = [r["job_id"] for r in select_jobs_for_ai(records, 2)]
    assert picked == [3, 2]


def test_ai_title_regex_avoids_substring_false_positives():
    records = [
        make_record(1, "Maintenance Lead", "text", []),
        make_record(2, "ML Engineer", "text", []),
    ]
    assert select_jobs_for_ai(records, 1)[0]["job_id"] == 2


# --- Gemini stage -----------------------------------------------------------

def test_missing_api_key_skips_without_calling_gemini(log, monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("must not be called")

    monkeypatch.setattr(workflow, "analyze_job_with_gemini", boom)
    gemini_report, evaluation = stage([make_record(1, "AI", "Python")], api_key=None, log=log)

    assert gemini_report["status"] == "skipped"
    assert "GEMINI_API_KEY" in gemini_report["reason"]
    assert evaluation["status"] == "skipped"
    assert evaluation["evaluations"] == []


@pytest.mark.parametrize("kwargs", [{"enable": False}, {"max_jobs": 0}])
def test_disabled_or_zero_skips(log, kwargs):
    gemini_report, _ = stage([make_record(1, "AI", "Python")], log=log, **kwargs)
    assert gemini_report["status"] == "skipped"


def test_success_connects_evaluator_and_attaches_results(log, monkeypatch):
    records = [make_record(1, "AI Engineer", "We need 5+ years of Python experience.")]

    async def fake(job, key, log=None):
        return valid_analysis(
            mandatory_skills=[skill_item("Python", "5+ years of Python experience")],
            preferred_skills=[],
        )

    monkeypatch.setattr(workflow, "analyze_job_with_gemini", fake)
    gemini_report, evaluation = stage(records, log=log)

    assert gemini_report["status"] == "completed"
    assert gemini_report["jobs_analyzed"] == 1
    assert records[0]["gemini_analysis"]["role_title"] == "Applied AI Engineer"
    assert records[0]["gemini_evaluation"]["status"] == "passed_automated_checks"
    assert evaluation["jobs_evaluated"] == 1
    assert evaluation["evaluations"][0]["job_id"] == 1
    assert evaluation["human_review_required"] is True


def test_fabricated_evidence_is_reported_in_evaluation(log, monkeypatch):
    records = [make_record(1, "AI Engineer", "We need Python.")]

    async def fake(job, key, log=None):
        return valid_analysis()  # evidence not present in the job text

    monkeypatch.setattr(workflow, "analyze_job_with_gemini", fake)
    _, evaluation = stage(records, log=log)
    assert records[0]["gemini_evaluation"]["status"] == "passed_with_warnings"
    assert evaluation["results_by_status"] == {"passed_with_warnings": 1}


def test_structurally_invalid_output_is_not_stored(log, monkeypatch):
    records = [make_record(1, "AI Engineer", "Python")]

    async def fake(job, key, log=None):
        return {"role_title": "only this"}

    monkeypatch.setattr(workflow, "analyze_job_with_gemini", fake)
    gemini_report, evaluation = stage(records, log=log)

    assert records[0]["gemini_analysis"] is None
    assert gemini_report["status"] == "failed"
    assert gemini_report["jobs_failed"] == 1
    assert evaluation["results_by_status"] == {"failed_automated_checks": 1}


def test_gemini_failure_does_not_raise_and_other_jobs_continue(log, monkeypatch):
    records = [
        make_record(1, "AI Engineer", "We need 5+ years of Python experience."),
        make_record(2, "ML Engineer", "We need 5+ years of Python experience."),
    ]
    calls = []

    async def fake(job, key, log=None):
        calls.append(job["job_id"])
        if len(calls) == 1:
            raise GeminiAnalysisError("Gemini API error 503 after 5 attempts")
        return valid_analysis(
            mandatory_skills=[skill_item("Python", "5+ years of Python experience")],
            preferred_skills=[],
        )

    monkeypatch.setattr(workflow, "analyze_job_with_gemini", fake)
    gemini_report, _ = stage(records, log=log)

    assert gemini_report["status"] == "partial"
    assert gemini_report["jobs_analyzed"] == 1
    assert gemini_report["jobs_failed"] == 1
    assert "503" in gemini_report["errors"][0]["error"]
    assert len(calls) == 2
    assert "Gemini analysis failed" in log.text()


def test_permanent_error_stops_remaining_calls(log, monkeypatch):
    records = [make_record(i, "AI Engineer", "Python") for i in range(1, 4)]
    calls = []

    async def fake(job, key, log=None):
        calls.append(1)
        raise GeminiAnalysisError("401 not retryable", permanent=True)

    monkeypatch.setattr(workflow, "analyze_job_with_gemini", fake)
    gemini_report, _ = stage(records, log=log)

    assert len(calls) == 1
    assert gemini_report["status"] == "failed"
    assert gemini_report["jobs_failed"] == 1


def test_api_key_never_logged(log, monkeypatch):
    async def fake(job, key, log=None):
        raise GeminiAnalysisError("failure")

    monkeypatch.setattr(workflow, "analyze_job_with_gemini", fake)
    stage([make_record(1, "AI", "Python")], api_key="TOP-SECRET-KEY", log=log)
    assert "TOP-SECRET-KEY" not in log.text()
