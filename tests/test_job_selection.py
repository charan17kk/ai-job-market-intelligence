"""Job selection: the normal automatic logic and the optional test-only job-ID override.

The snapshot tests use the saved 244-job export under research/ (local-only); they are
skipped, with a reason, where that file is absent.
"""

import asyncio
import json
import random
from pathlib import Path

import pytest

from src import main as workflow
from src.jobs import build_job_record, extract_role_description
from src.main import parse_actor_input, parse_job_ids, select_jobs_by_ids, select_jobs_for_ai
from src.skills import extract_skills

from .conftest import skill_item, valid_analysis

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = sorted((ROOT / "research" / "source").glob("dataset_ai-job-market-intelligence_*.json"))
BASELINE_IDS = [8940982002, 8556658002, 8704363002]   # baseline run, in baseline order

needs_export = pytest.mark.skipif(not EXPORTS, reason="the 244-job export under research/ is local-only")


def rebuild(record):
    """Re-derive skills exactly as production does today (current skill dictionary)."""
    role = extract_role_description(record["description"])
    skills = extract_skills(record["title"], role)
    return {**record, "role_description": role, "skills": skills, "skill_count": len(skills)}


@pytest.fixture(scope="module")
def snapshot():
    return json.loads(EXPORTS[0].read_text(encoding="utf-8"))


# --- 1. Normal selection on the saved 244-job snapshot -----------------------------

@needs_export
def test_normal_selection_picks_the_three_baseline_jobs_from_the_saved_export(snapshot):
    assert len(snapshot) == 244
    for records in (snapshot, [rebuild(r) for r in snapshot]):   # stored skills, and current dictionary
        picked = [r["job_id"] for r in select_jobs_for_ai(records, 3)]
        assert picked == BASELINE_IDS


@needs_export
def test_the_selected_set_does_not_depend_on_the_order_jobs_arrive_in(snapshot):
    records = [rebuild(r) for r in snapshot]
    for seed in range(20):
        shuffled = records[:]
        random.Random(seed).shuffle(shuffled)
        assert {r["job_id"] for r in select_jobs_for_ai(shuffled, 3)} == set(BASELINE_IDS)


@needs_export
def test_normal_selection_is_only_deterministic_for_the_same_board_not_guaranteed_live(snapshot):
    """Documents why the override exists: a changed board can change the choice."""
    records = [rebuild(r) for r in snapshot]
    newcomer = build_job_record(
        {"id": 1, "title": "Principal AI Engineer", "content": "<p>Python LLMs RAG machine learning "
         "generative AI AWS Docker Kubernetes SQL PyTorch TensorFlow</p>"}, "gitlab")
    changed = select_jobs_for_ai(records + [newcomer], 3)
    assert [r["job_id"] for r in changed] != BASELINE_IDS
    assert 1 in [r["job_id"] for r in changed]
    # ...but the override reproduces the baseline selection regardless.
    forced, missing = select_jobs_by_ids(records + [newcomer], [str(i) for i in BASELINE_IDS])
    assert [r["job_id"] for r in forced] == BASELINE_IDS and missing == []


# --- 2. The override: input parsing -------------------------------------------------

def test_default_input_keeps_production_behaviour():
    config = parse_actor_input({"board_token": "gitlab"})
    assert config["job_ids_for_ai"] == []
    assert config["max_jobs_for_ai"] == 3 and config["enable_gemini"] is True


@pytest.mark.parametrize("value, expected", [
    (None, []),
    ([], []),
    (["8940982002", 8556658002], ["8940982002", "8556658002"]),
    ([" 8940982002 ", "8940982002", 8940982002], ["8940982002"]),       # trimmed and de-duplicated
])
def test_valid_job_id_lists(value, expected):
    assert parse_job_ids(value) == expected
    assert parse_actor_input({"board_token": "gitlab", "job_ids_for_ai": value})["job_ids_for_ai"] == expected


@pytest.mark.parametrize("value", ["8940982002", {"a": 1}, 5, [True], [1.5], [None], [["1"]],
                                   ["abc"], ["12 34"], ["-5"], [""], ["1" * 21],
                                   [str(i) for i in range(11)]])
def test_invalid_job_id_lists_are_rejected(value):
    with pytest.raises(ValueError):
        parse_job_ids(value)


# --- 3. The override: selection ------------------------------------------------------

def rec(job_id, title, text="We need Python.", skills=None):
    record = build_job_record({"id": job_id, "title": title, "content": text, "absolute_url": f"u/{job_id}"}, "acme")
    if skills is not None:
        record["skills"], record["skill_count"] = skills, len(skills)
    return record


def test_select_by_ids_keeps_the_requested_order_and_reports_what_is_missing():
    records = [rec(1, "A"), rec(2, "B"), rec(3, "C")]
    selected, missing = select_jobs_by_ids(records, ["3", "1", "99"])
    assert [r["job_id"] for r in selected] == [3, 1]
    assert missing == ["99"]


def test_a_requested_job_without_a_description_is_reported_not_silently_replaced():
    records = [rec(1, "A", text=""), rec(2, "B")]
    selected, missing = select_jobs_by_ids(records, ["1", "2"])
    assert [r["job_id"] for r in selected] == [2] and missing == ["1"]


def stage(records, log, job_ids=None, max_jobs=3, enable=True, api_key="k"):
    return asyncio.run(workflow.run_gemini_stage(records, "acme", enable, max_jobs, api_key, log, job_ids=job_ids))


@pytest.fixture
def analyzed(monkeypatch):
    """Records which job IDs were sent to (fake) Gemini, in order."""
    sent = []

    async def fake(job, key, log=None):
        sent.append(job["job_id"])
        return valid_analysis(
            mandatory_skills=[skill_item("Python", "We need Python")], preferred_skills=[])

    monkeypatch.setattr(workflow, "analyze_job_with_gemini", fake)
    return sent


def board():
    return [
        rec(1, "Accountant", skills=["SQL"]),
        rec(2, "Applied AI Engineer", skills=["Python", "LLMs", "RAG", "Machine Learning"]),
        rec(3, "Marketing Manager", skills=[]),
        rec(4, "ML Engineer", skills=["Python", "PyTorch", "Machine Learning"]),
    ]


def test_override_analyzes_exactly_the_requested_jobs_in_order_ignoring_the_ranking(log, analyzed):
    report, evaluation = stage(board(), log, job_ids=["3", "1"])
    assert analyzed == [3, 1]                       # low-ranked jobs, requested order
    assert report["jobs_analyzed"] == 2
    assert report["selection"] == {
        "mode": "job_id_override", "requested_job_ids": ["3", "1"], "missing_job_ids": [],
        "ignored_over_limit_job_ids": [], "selected_job_ids": ["3", "1"]}
    assert [a["job_id"] for a in report["analyses"]] == [3, 1]
    assert "testing override" in log.text()


def test_without_ids_selection_is_unchanged_and_recorded_as_automatic(log, analyzed):
    records = board()
    expected = [r["job_id"] for r in select_jobs_for_ai(records, 3)]
    report, _ = stage(records, log)
    assert analyzed == expected
    assert report["selection"]["mode"] == "automatic"
    assert report["selection"]["requested_job_ids"] == []
    assert report["selection"]["selected_job_ids"] == [str(i) for i in expected]
    analyzed.clear()
    stage(records, log, job_ids=[])
    assert analyzed == expected                     # an empty list is the same as not passing it


def test_override_never_exceeds_max_jobs_for_ai_and_says_what_it_ignored(log, analyzed):
    report, _ = stage(board(), log, job_ids=["1", "2", "3", "4"], max_jobs=2)
    assert analyzed == [1, 2]
    assert report["selection"]["ignored_over_limit_job_ids"] == ["3", "4"]
    assert "ignoring job ID(s) 3, 4" in log.text()


def test_override_reports_missing_ids_and_analyzes_the_rest(log, analyzed):
    report, _ = stage(board(), log, job_ids=["999", "2"])
    assert analyzed == [2]
    assert report["selection"]["missing_job_ids"] == ["999"]
    assert "999" in log.text()


def test_override_with_no_usable_ids_skips_and_never_falls_back_to_automatic_selection(log, analyzed):
    report, evaluation = stage(board(), log, job_ids=["999", "998"])
    assert analyzed == []                           # no Gemini calls, no silent substitution
    assert report["status"] == "skipped" and "no fallback" in report["reason"]
    assert report["selection"]["mode"] == "job_id_override"
    assert report["selection"]["missing_job_ids"] == ["999", "998"]
    assert evaluation["status"] == "skipped"


@pytest.mark.parametrize("kwargs", [{"enable": False}, {"max_jobs": 0}, {"api_key": None}])
def test_existing_skip_rules_still_apply_with_an_override(log, analyzed, kwargs):
    report, _ = stage(board(), log, job_ids=["2"], **kwargs)
    assert analyzed == [] and report["status"] == "skipped"
    assert report["selection"]["requested_job_ids"] == ["2"]


@needs_export
def test_override_reproduces_the_exact_baseline_selection_on_the_saved_export(log, analyzed, snapshot):
    records = [rebuild(r) for r in snapshot]
    report, _ = stage(records, log, job_ids=[str(i) for i in BASELINE_IDS])
    assert analyzed == BASELINE_IDS
    assert report["selection"]["selected_job_ids"] == [str(i) for i in BASELINE_IDS]
    assert report["selection"]["missing_job_ids"] == []


def test_the_override_input_is_optional_and_defaults_to_empty():
    schema = json.loads((ROOT / ".actor" / "input_schema.json").read_text(encoding="utf-8"))
    prop = schema["properties"]["job_ids_for_ai"]
    assert prop["type"] == "array" and prop["default"] == [] and prop["maxItems"] == 10
    assert "testing only" in prop["title"].lower()
    assert schema["required"] == ["board_token"]
    for original in ("board_token", "enable_gemini", "max_jobs_for_ai"):
        assert original in schema["properties"]
    assert schema["properties"]["max_jobs_for_ai"]["default"] == 3
