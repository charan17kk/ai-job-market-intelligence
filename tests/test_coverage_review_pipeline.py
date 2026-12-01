"""Tests for the structured coverage review end to end: prompt, parsing, evaluator,
Actor stage, schemas, the offline coverage audit and the before-versus-after
comparison. All Gemini outputs are hand-written fixtures; nothing here measures
real model quality and no live API is called."""

import asyncio
import copy
import hashlib
import json
import re
import socket
from pathlib import Path

import httpx2
import jsonschema
import pytest

from benchmark import compare as cmp
from benchmark import coverage as cov
from src import gemini
from src import main as workflow
from src.evaluation import SUGGESTED_CLASSIFICATIONS, evaluate_gemini_analysis
from src.gemini import GeminiAnalysisError, analyze_job_with_gemini, build_request_payload, parse_gemini_response
from src.jobs import build_job_record

from .conftest import (coverage_review, gemini_ok, legacy_analysis, skill_item, unclassified_item,
                       valid_analysis)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "benchmark" / "data"

SOURCE = (
    "What you'll bring\n"
    "5+ years of software engineering experience\n"
    "Strong written and verbal communication with cross-functional partners\n"
    "Comfort working across the stack in a mature codebase\n"
    "Nice to have\n"
    "Experience with Kubernetes is a plus\n"
)
SECTIONS = ["What you'll bring", "Nice to have"]
ENG = "5+ years of software engineering experience"
COMM = "Strong written and verbal communication with cross-functional partners"
STACK = "Comfort working across the stack in a mature codebase"
K8S = "Experience with Kubernetes is a plus"


def analysis_with(review, mandatory=None, preferred=None, **extra):
    return valid_analysis(
        mandatory_skills=mandatory if mandatory is not None else [
            skill_item("Software engineering experience", ENG, "engineering_practices"),
            skill_item("Cross-functional communication", COMM, "communication_collaboration"),
        ],
        preferred_skills=preferred if preferred is not None else [
            skill_item("Kubernetes", K8S, "platforms_infrastructure")],
        coverage_review=review,
        **extra,
    )


def evaluate(analysis, source=SOURCE):
    return evaluate_gemini_analysis(analysis, source)


def cr(result):
    return result["checks"]["coverage_review"]


# === 1-3. Successful reviews, additions and genuine unclassified statements ====

def test_successful_coverage_review_with_nothing_left_over_is_clean():
    result = evaluate(analysis_with(coverage_review(sections=SECTIONS)))
    assert result["status"] == "passed_automated_checks"
    assert result["warnings"] == []
    assert cr(result)["status"] == "provided"
    assert cr(result)["well_formed"] is True
    assert cr(result)["review_status"] == "ai_self_review"
    assert cr(result)["review_status_valid"] and cr(result)["human_review_required_valid"]


def test_requirement_added_after_review_that_is_in_the_main_list_is_accepted():
    review = coverage_review(sections=SECTIONS, added=[
        {"requirement": "Cross-functional communication", "added_to": "mandatory"}])
    result = evaluate(analysis_with(review))
    assert result["status"] == "passed_automated_checks"
    assert cr(result)["added_after_review_reported"] == 1
    assert cr(result)["requirements_added_after_review"][0]["found_in_main_list"] is True
    assert cr(result)["added_missing_from_main_lists"] == []


def test_genuine_unclassified_statement_is_surfaced_for_human_review_not_hidden():
    review = coverage_review(sections=SECTIONS, unclassified=[unclassified_item(
        "Comfort working across the stack", STACK, reason="Unclear whether required or optional.",
        source_section="What you'll bring", suggested="undetermined")])
    result = evaluate(analysis_with(review))
    assert result["warnings"] == ["potential_omissions_reported"]
    assert result["status"] == "passed_with_warnings"
    assert cr(result)["unclassified_statements_reported"] == 1
    assert cr(result)["evidence_found_in_source"] == 1
    assert cr(result)["unclassified_statements"][0]["suggested_classification"] == "undetermined"


@pytest.mark.parametrize("suggested", SUGGESTED_CLASSIFICATIONS)
def test_every_documented_suggested_classification_is_valid(suggested):
    review = coverage_review(sections=SECTIONS, unclassified=[unclassified_item(
        "Comfort working across the stack", STACK, source_section="What you'll bring", suggested=suggested)])
    assert "coverage_invalid_suggested_classification" not in evaluate(analysis_with(review))["warnings"]


# === 4-7. Questionable entries are flagged ====================================

def test_fabricated_unclassified_evidence_is_flagged():
    review = coverage_review(sections=SECTIONS, unclassified=[unclassified_item(
        "PhD required", "A PhD is required for this role", source_section="What you'll bring")])
    result = evaluate(analysis_with(review))
    assert "coverage_evidence_not_found_in_source" in result["warnings"]
    assert cr(result)["evidence_not_found_in_source"][0]["requirement"] == "PhD required"


@pytest.mark.parametrize("suggested", ["maybe", "required", "", None, 7])
def test_invalid_suggested_classification_is_flagged(suggested):
    review = coverage_review(sections=SECTIONS, unclassified=[unclassified_item(
        "Comfort working across the stack", STACK, source_section="What you'll bring", suggested=suggested)])
    result = evaluate(analysis_with(review))
    assert "coverage_invalid_suggested_classification" in result["warnings"]
    assert result["status"] == "passed_with_warnings"


def test_duplicate_requirements_in_the_main_lists_are_flagged():
    mandatory = [skill_item("Software engineering experience", ENG, "engineering_practices"),
                 skill_item("software engineering experience", ENG, "engineering_practices")]
    result = evaluate(analysis_with(coverage_review(sections=SECTIONS), mandatory=mandatory))
    assert "duplicate_or_conflicting_requirements" in result["warnings"]


def test_duplicate_entries_inside_the_coverage_review_are_flagged():
    item = unclassified_item("Comfort working across the stack", STACK, source_section="What you'll bring")
    review = coverage_review(
        sections=SECTIONS,
        added=[{"requirement": "Cross-functional communication", "added_to": "mandatory"},
               {"requirement": "cross-functional communication", "added_to": "mandatory"}],
        unclassified=[item, copy.deepcopy(item)])
    result = evaluate(analysis_with(review))
    assert "coverage_duplicate_entries" in result["warnings"]
    wheres = {d["where"] for d in cr(result)["duplicate_entries"]}
    assert wheres == {"requirements_added_after_review", "unclassified_statements"}


def test_requirement_claimed_as_added_but_absent_from_the_main_lists_is_flagged():
    review = coverage_review(sections=SECTIONS, added=[{"requirement": "Mentoring", "added_to": "mandatory"}])
    result = evaluate(analysis_with(review))
    assert "coverage_added_requirement_missing_from_lists" in result["warnings"]
    assert cr(result)["added_missing_from_main_lists"] == [{"requirement": "Mentoring", "added_to": "mandatory"}]
    assert cr(result)["requirements_added_after_review"][0]["found_in_main_list"] is False


def test_requirement_added_to_the_wrong_list_is_flagged():
    review = coverage_review(sections=SECTIONS, added=[{"requirement": "Kubernetes", "added_to": "mandatory"}])
    result = evaluate(analysis_with(review))
    assert "coverage_added_requirement_missing_from_lists" in result["warnings"]
    assert cr(result)["added_in_other_list"] == [{"requirement": "Kubernetes", "added_to": "mandatory"}]


def test_a_statement_both_added_and_left_unclassified_is_a_contradiction_flag():
    review = coverage_review(
        sections=SECTIONS,
        added=[{"requirement": "Cross-functional communication", "added_to": "mandatory"}],
        unclassified=[unclassified_item("Cross-functional communication", COMM, source_section="What you'll bring")])
    assert "coverage_overlaps_classified_requirements" in evaluate(analysis_with(review))["warnings"]


@pytest.mark.parametrize("review_status, human", [("final", True), (None, True), ("ai_self_review", False),
                                                  ("ai_self_review", "yes"), ("ai_self_review", None)])
def test_invalid_review_status_or_human_review_flag_is_flagged(review_status, human):
    review = coverage_review(sections=SECTIONS)
    review["review_status"], review["human_review_required"] = review_status, human
    result = evaluate(analysis_with(review))
    assert "coverage_review_invalid_status" in result["warnings"]
    assert cr(result)["status"] == "malformed"


def test_unstamped_review_is_flagged_not_assumed_to_be_a_self_review():
    result = evaluate(analysis_with(coverage_review(sections=SECTIONS, stamped=False)))
    assert "coverage_review_invalid_status" in result["warnings"]


@pytest.mark.parametrize("bad_entry", [
    {"requirement": "x"},
    {"requirement": "x", "added_to": "required"},
    {"added_to": "mandatory"},
    "text",
])
def test_malformed_added_entries_are_flagged(bad_entry):
    review = coverage_review(sections=SECTIONS)
    review["requirements_added_after_review"] = [bad_entry]
    result = evaluate(analysis_with(review))
    assert "coverage_review_malformed" in result["warnings"]
    assert checks_ok(result)


def checks_ok(result):  # structural validity of the analysis itself is unaffected
    return result["checks"]["structural_validation"]["passed"] is True


@pytest.mark.parametrize("missing_field", ["requirement", "source_evidence", "source_section", "reason"])
def test_unclassified_entries_missing_required_fields_are_flagged(missing_field):
    item = unclassified_item("Comfort working across the stack", STACK, source_section="What you'll bring")
    del item[missing_field]
    review = coverage_review(sections=SECTIONS, unclassified=[item])
    result = evaluate(analysis_with(review))
    assert "coverage_review_malformed" in result["warnings"]
    assert checks_ok(result)


def test_unclassified_section_not_in_the_source_is_flagged():
    item = unclassified_item("Comfort working across the stack", STACK, source_section="Imaginary Heading")
    result = evaluate(analysis_with(coverage_review(sections=SECTIONS, unclassified=[item])))
    assert "coverage_sections_not_found_in_source" in result["warnings"]


def test_placeholder_entries_in_the_review_are_flagged():
    review = coverage_review(sections=SECTIONS, added=[{"requirement": "N/A", "added_to": "mandatory"}],
                             unclassified=[unclassified_item("None", "Not specified")])
    assert "coverage_placeholder_entries" in evaluate(analysis_with(review))["warnings"]


def test_the_earlier_field_names_are_still_understood_but_flagged_as_incomplete():
    review = coverage_review(sections=SECTIONS)
    review["unclassified_statements"] = [{"statement": "Stack comfort", "evidence": STACK, "reason": "unsure"}]
    result = evaluate(analysis_with(review))
    assert checks_ok(result)
    assert "coverage_review_malformed" in result["warnings"]       # no source_section/suggested_classification
    assert cr(result)["evidence_checked"] == 0                     # incomplete entries are not trusted


# === Honesty boundaries stay in place ==========================================

def test_semantic_correctness_and_human_review_stay_unevaluated_and_required():
    result = evaluate(analysis_with(coverage_review(sections=SECTIONS)))
    assert result["human_review_required"] is True
    assert result["checks"]["semantic_correctness"]["status"] == "not_evaluated"
    assert "cannot prove" in cr(result)["note"]


def test_no_accuracy_claims_anywhere_in_the_evaluation():
    review = coverage_review(sections=SECTIONS, unclassified=[unclassified_item(
        "Stack comfort", STACK, source_section="What you'll bring")])
    flat = json.dumps(evaluate(analysis_with(review))).lower()
    for word in ("precision", "recall", '"f1"', "accuracy"):
        assert word not in flat


# === 8. Older records ==========================================================

def test_an_old_record_without_a_coverage_review_does_not_crash_and_is_not_treated_as_reviewed():
    result = evaluate(legacy_analysis(), "We need 5+ years of Python experience. Experience with AWS is a plus.")
    assert checks_ok(result)
    assert cr(result)["provided"] is False
    assert cr(result)["status"] == "not_provided"
    assert "coverage_review_not_provided" in result["warnings"]
    assert result["status"] == "passed_with_warnings"
    assert result["human_review_required"] is True


@pytest.mark.parametrize("review", [None, [], "done", 5, {}])
def test_non_object_or_empty_reviews_do_not_crash(review):
    analysis = analysis_with(review)
    result = evaluate(analysis)
    assert checks_ok(result)
    assert cr(result)["status"] == "malformed"


# === 9-10. Truncated JSON, token cap, failure kinds, retry behaviour ============

JOB = {"title": "AI Engineer", "location": "Remote", "role_description": "Python needed."}
KEY = "SECRET-TEST-KEY-123"


def run_analyze():
    return asyncio.run(analyze_job_with_gemini(JOB, KEY, None))


def test_truncated_response_over_http_is_not_retried_and_not_saved(mock_http, no_sleep):
    calls = []

    def handler(request):
        calls.append(1)
        text = json.dumps(valid_analysis())[:200]
        return httpx2.Response(200, json={"candidates": [{"finishReason": "MAX_TOKENS",
                                                          "content": {"parts": [{"text": text}]}}]})

    mock_http(gemini, handler)
    with pytest.raises(GeminiAnalysisError, match="truncated") as info:
        run_analyze()
    assert info.value.kind == "truncated_output"
    assert len(calls) == 1 and no_sleep == []


def test_truncated_but_parsable_text_is_still_rejected_over_http(mock_http, no_sleep):
    body = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": json.dumps(valid_analysis())}]}}]}
    mock_http(gemini, lambda request: httpx2.Response(200, json=body))
    with pytest.raises(GeminiAnalysisError, match="truncated"):
        run_analyze()


def test_failure_kinds_for_existing_retry_and_error_paths(mock_http, no_sleep):
    mock_http(gemini, lambda request: httpx2.Response(503, json={"error": {"message": "busy"}}))
    with pytest.raises(GeminiAnalysisError) as info:
        run_analyze()
    assert info.value.kind == "http_error" and not info.value.permanent
    assert len(no_sleep) == gemini.GEMINI_MAX_ATTEMPTS - 1          # retry behaviour unchanged

    mock_http(gemini, lambda request: httpx2.Response(401, json={"error": {"message": "bad key"}}))
    with pytest.raises(GeminiAnalysisError) as info:
        run_analyze()
    assert info.value.kind == "http_error" and info.value.permanent

    def timeout(request):
        raise httpx2.ReadTimeout("slow", request=request)

    mock_http(gemini, timeout)
    with pytest.raises(GeminiAnalysisError) as info:
        run_analyze()
    assert info.value.kind == "network_error"


def test_success_stamps_the_coverage_review_as_an_ai_self_review(mock_http, no_sleep):
    claimed = valid_analysis(coverage_review={**coverage_review(stamped=False),
                                              "review_status": "complete_and_verified",
                                              "human_review_required": False})
    mock_http(gemini, lambda request: httpx2.Response(200, json=gemini_ok(claimed)))
    result = run_analyze()
    assert result["coverage_review"]["review_status"] == "ai_self_review"
    assert result["coverage_review"]["human_review_required"] is True


def test_stamping_does_not_invent_a_review_when_gemini_returned_none(mock_http, no_sleep):
    analysis = valid_analysis()
    del analysis["coverage_review"]
    mock_http(gemini, lambda request: httpx2.Response(200, json=gemini_ok(analysis)))
    assert "coverage_review" not in run_analyze()


def make_record(job_id, title, text):
    return build_job_record({"id": job_id, "title": title, "content": text, "absolute_url": f"u/{job_id}"}, "acme")


def stage(records, log):
    return asyncio.run(workflow.run_gemini_stage(records, "acme", True, 3, "k", log))


def test_a_truncated_job_is_a_clear_failure_and_is_never_saved_as_an_analysis(log, monkeypatch):
    records = [make_record(1, "AI Engineer", "Python")]

    async def fake(job, key, log=None):
        raise GeminiAnalysisError("Gemini output was truncated", kind="truncated_output")

    monkeypatch.setattr(workflow, "analyze_job_with_gemini", fake)
    report, evaluation = stage(records, log)
    assert report["status"] == "failed" and report["jobs_failed"] == 1
    assert report["analyses"] == []
    assert report["errors"][0]["failure_kind"] == "truncated_output"
    assert records[0]["gemini_analysis"] is None and records[0]["gemini_evaluation"] is None


def test_structurally_invalid_output_is_a_clear_failure_and_not_saved(log, monkeypatch):
    records = [make_record(1, "AI Engineer", "Python")]

    async def fake(job, key, log=None):
        return {"role_title": "partial only"}

    monkeypatch.setattr(workflow, "analyze_job_with_gemini", fake)
    report, _ = stage(records, log)
    assert report["errors"][0]["failure_kind"] == "structure_invalid"
    assert records[0]["gemini_analysis"] is None


def test_a_review_with_problems_does_not_block_saving_the_analysis_but_is_flagged(log, monkeypatch):
    records = [make_record(1, "AI Engineer", "We need 5+ years of Python experience.")]

    async def fake(job, key, log=None):
        return valid_analysis(
            mandatory_skills=[skill_item("Python", "5+ years of Python experience")], preferred_skills=[],
            coverage_review=coverage_review(added=[{"requirement": "Ghost", "added_to": "mandatory"}]))

    monkeypatch.setattr(workflow, "analyze_job_with_gemini", fake)
    report, evaluation = stage(records, log)
    assert report["jobs_analyzed"] == 1
    assert "coverage_added_requirement_missing_from_lists" in records[0]["gemini_evaluation"]["warnings"]


# === Token reliability / prompt contract =======================================

def test_output_token_cap_is_inside_the_documented_model_limit_and_the_model_is_unchanged():
    assert 8192 <= gemini.MAX_OUTPUT_TOKENS <= 65536
    payload = build_request_payload(JOB)
    assert payload["generationConfig"]["maxOutputTokens"] == gemini.MAX_OUTPUT_TOKENS
    assert payload["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    assert gemini.GEMINI_MODEL == "gemini-3.5-flash-lite"


def test_prompt_describes_the_structured_coverage_review_and_keeps_it_compact():
    text = " ".join(gemini.SYSTEM_INSTRUCTION.split())
    for phrase in ("requirements_added_after_review", "unclassified_statements", "sections_reviewed",
                   "source_evidence", "source_section", "suggested_classification",
                   '"mandatory", "preferred", "ambiguous", "undetermined"',
                   "record it in requirements_added_after_review",
                   "Never add a duplicate of an entry that already exists",
                   "Never add a responsibility",
                   "Do not output review_status or human_review_required",
                   "Do not repeat the evidence quotation here",
                   "Keep the review compact", "(no heading)",
                   "AI self-review", "not proof that the analysis is complete or correct"):
        assert phrase in text, phrase


# === 11. Schema compatibility ==================================================

SCHEMA = json.loads((ROOT / ".actor" / "dataset_schema.json").read_text(encoding="utf-8"))
ORIGINAL_PROPERTIES = {"source", "board_token", "job_id", "title", "location", "updated_at", "job_url",
                       "description", "role_description", "skills", "skill_count", "departments",
                       "offices", "gemini_analysis", "gemini_evaluation"}
ORIGINAL_ANALYSIS_PROPERTIES = {"role_title", "mandatory_skills", "preferred_skills",
                                "experience_expectations", "responsibilities", "ai_ml_focus",
                                "summary", "unclear_requirements"}


def record_with(analysis):
    record = build_job_record({"id": 1, "title": "AI", "content": "Python", "departments": [{"name": "E"}]}, "acme")
    if analysis is not None:
        record["gemini_analysis"] = analysis
        record["gemini_evaluation"] = evaluate_gemini_analysis(analysis, "5+ years of Python experience Experience with AWS is a plus")
    return record


def test_old_and_new_records_all_validate_against_the_dataset_schema():
    jsonschema.Draft7Validator.check_schema(SCHEMA["fields"])
    review_with_data = coverage_review(
        sections=["(no heading)"],
        added=[{"requirement": "Python", "added_to": "mandatory"}],
        unclassified=[unclassified_item("x", "Experience with AWS is a plus", suggested="preferred")])
    phase2_shape = coverage_review(stamped=False)
    phase2_shape["unclassified_statements"] = [{"statement": "s", "evidence": "e", "reason": "r"}]
    for analysis in (None, legacy_analysis(), valid_analysis(),
                     valid_analysis(coverage_review=review_with_data),
                     valid_analysis(coverage_review=phase2_shape)):
        jsonschema.validate(record_with(analysis), SCHEMA["fields"])


def test_the_schema_keeps_every_existing_field_and_makes_nothing_new_required():
    props = SCHEMA["fields"]["properties"]
    assert ORIGINAL_PROPERTIES <= set(props)
    analysis_props = props["gemini_analysis"]["properties"]
    assert ORIGINAL_ANALYSIS_PROPERTIES <= set(analysis_props)
    assert "coverage_review" in analysis_props
    for node in (SCHEMA["fields"], props["gemini_analysis"], props["gemini_evaluation"],
                 analysis_props["coverage_review"]):
        assert "required" not in node
    review_props = analysis_props["coverage_review"]["properties"]
    assert {"review_status", "human_review_required", "sections_reviewed",
            "requirements_added_after_review", "unclassified_statements"} <= set(review_props)
    unclassified = review_props["unclassified_statements"]["items"]["properties"]
    assert unclassified["suggested_classification"]["enum"] == list(SUGGESTED_CLASSIFICATIONS)


def test_existing_views_are_unchanged_and_the_new_view_shows_the_coverage_review():
    views = SCHEMA["views"]
    assert {"overview", "ai_analyzed", "ai_review_flags"} <= set(views)
    fields = views["ai_review_flags"]["transformation"]["fields"]
    assert "gemini_analysis.coverage_review.unclassified_statements" in fields
    assert "gemini_evaluation.warnings" in fields
    assert views["overview"]["transformation"]["fields"] == [
        "title", "location", "departments", "skills", "skill_count", "job_url"]


def test_output_schema_and_storage_keys_are_unchanged():
    output = json.loads((ROOT / ".actor" / "output_schema.json").read_text(encoding="utf-8"))
    assert set(output["properties"]) == {"jobs", "skillSummary", "geminiAnalysis", "evaluationReport"}
    templates = {k: v["template"] for k, v in output["properties"].items()}
    assert templates["geminiAnalysis"].endswith("/records/GEMINI_ANALYSIS")
    assert templates["evaluationReport"].endswith("/records/EVALUATION_REPORT")
    assert templates["skillSummary"].endswith("/records/SKILL_SUMMARY")
    source = (ROOT / "src" / "main.py").read_text(encoding="utf-8")
    assert sorted(set(re.findall(r'set_value\(\s*"([A-Z_]+)"', source))) == [
        "EVALUATION_REPORT", "GEMINI_ANALYSIS", "SKILL_SUMMARY"]


def test_actor_configuration_files_are_otherwise_untouched():
    actor = json.loads((ROOT / ".actor" / "actor.json").read_text(encoding="utf-8"))
    assert actor["name"] == "ai-job-market-intelligence"
    assert actor["dockerfile"] == "./Dockerfile" and actor["input"] == "./input_schema.json"
    props = json.loads((ROOT / ".actor" / "input_schema.json").read_text(encoding="utf-8"))["properties"]
    assert set(props) == {"board_token", "enable_gemini", "max_jobs_for_ai", "job_ids_for_ai"}
    assert props["job_ids_for_ai"]["default"] == []          # default keeps production behaviour
    assert json.loads((ROOT / ".actor" / "input_schema.json").read_text(encoding="utf-8"))["required"] == ["board_token"]


# === 12. Offline coverage audit: no double counting ============================

def inv_row(rid, job, evidence, label="mandatory"):
    return {"job_id": job, "requirement_id": rid, "requirement": rid, "reference_label": label,
            "evidence_quote": evidence, "certification_status": "pending_human_certification"}


Q1 = "Strong proficiency in Python for backend services"
Q2 = "Clear written and verbal communication across teams"
Q3 = "Comfort working across the stack in a mature codebase"
Q4 = "Experience with Kubernetes is a plus"


def inventory4():
    return [inv_row("R1", "1", Q1), inv_row("R2", "1", Q2), inv_row("R3", "1", Q3), inv_row("R4", "1", Q4, "preferred")]


def analysis_doc(items_mand=(), items_pref=(), review=None, job=1):
    analysis = {"mandatory_skills": list(items_mand), "preferred_skills": list(items_pref)}
    if review is not None:
        analysis["coverage_review"] = review
    return {"company": "c", "model": "m", "analyses": [{"job_id": job, "analysis": analysis}]}


def item(skill, evidence):
    return {"skill": skill, "evidence": evidence}


def test_an_added_after_review_requirement_is_counted_once_through_the_main_lists():
    review = coverage_review(sections=["s"], added=[{"requirement": "Communication", "added_to": "mandatory"}])
    doc = analysis_doc([item("Python", Q1), item("Communication", Q2)], review=review)
    report = cov.audit_coverage(inventory4(), doc)
    assert sum(report["totals"].values()) == 4
    assert report["totals"]["direct"] == 2 and report["totals"]["not_emitted"] == 2
    added = report["gemini_self_review"]["by_job"]["1"]["added_after_review"][0]
    assert added["already_counted_in_main_lists"] is True
    assert added["inventory_requirement_ids"] == ["R2"] and added["supported_by_inventory"] is True
    assert report["gemini_self_review"]["totals"]["requirements_added_after_review"] == 1


def test_an_item_listed_in_both_lists_still_counts_the_requirement_once():
    doc = analysis_doc([item("Python", Q1)], [item("Python", Q1)])
    report = cov.audit_coverage(inventory4(), doc)
    assert sum(report["totals"].values()) == 4
    assert len([r for r in report["requirements"] if r["requirement_id"] == "R1"]) == 1
    row = next(r for r in report["requirements"] if r["requirement_id"] == "R1")
    assert row["status"] == "direct" and row["label_check"]["same"] is False   # flagged, not double counted


def test_unclassified_statements_are_never_counted_as_represented_or_accepted():
    review = coverage_review(sections=["s"], unclassified=[unclassified_item("Stack comfort", Q3, suggested="mandatory")])
    report = cov.audit_coverage(inventory4(), analysis_doc([item("Python", Q1)], review=review))
    row = next(r for r in report["requirements"] if r["requirement_id"] == "R3")
    assert row["status"] == "not_emitted"                       # the self-review does not upgrade it
    entry = report["gemini_self_review"]["by_job"]["1"]["unclassified_statements"][0]
    assert entry["counted_as_represented"] is False and entry["accepted_as_correct"] is False
    assert entry["inventory_requirement_ids"] == ["R3"]
    assert report["totals"]["direct"] == 1


def test_an_added_requirement_not_in_the_inventory_or_the_lists_is_reported_separately():
    review = coverage_review(sections=["s"], added=[{"requirement": "Mentoring", "added_to": "mandatory"},
                                                    {"requirement": "Docker", "added_to": "preferred"}])
    doc = analysis_doc([item("Python", Q1)], [item("Docker", "Docker is a plus")], review=review)
    added = {a["requirement"]: a for a in cov.audit_coverage(inventory4(), doc)["gemini_self_review"]["by_job"]["1"]["added_after_review"]}
    assert added["Mentoring"]["found_in_main_list"] is False
    assert added["Docker"]["found_in_main_list"] is True and added["Docker"]["supported_by_inventory"] is False


def test_jobs_without_a_coverage_review_are_listed():
    report = cov.audit_coverage(inventory4(), analysis_doc([item("Python", Q1)]))
    assert report["gemini_self_review"]["totals"]["jobs_without_coverage_review"] == ["1"]
    assert report["gemini_self_review"]["by_job"]["1"]["coverage_review_present"] is False


def test_the_self_review_section_makes_no_accuracy_claims_and_baseline_has_none_to_count():
    baseline = cov.load_analysis(DATA / "baseline_gemini_analysis.json")
    report = cov.audit_coverage(cov.load_inventory(DATA / "requirement_inventory.jsonl"), baseline,
                                cov.load_mappings(DATA / "coverage_mappings_gitlab_baseline.json"))
    assert report["scores"] is None
    assert report["totals"]["direct"] == 31 and report["totals"]["partial"] == 6
    assert report["gemini_self_review"]["totals"]["requirements_added_after_review"] == 0
    assert "NEVER accepted as correct" in report["gemini_self_review"]["note"]


# === 14. Before-versus-after comparison ========================================

def test_comparing_the_baseline_with_itself_shows_no_change_and_keeps_aai_16_partial():
    inventory = cov.load_inventory(DATA / "requirement_inventory.jsonl")
    base = cov.load_analysis(DATA / "baseline_gemini_analysis.json")
    maps = cov.load_mappings(DATA / "coverage_mappings_gitlab_baseline.json")
    report = cmp.compare_coverage(inventory, base, base, maps)
    assert report["totals"]["baseline"] == report["totals"]["new"]
    assert report["totals"]["baseline"] == {"direct": 31, "partial": 6, "not_emitted": 10, "uncertain": 0, "not_analyzed": 0}
    assert report["changes"]["improved"] == [] and report["changes"]["regressed"] == []
    assert report["changes"]["unchanged"] == 47
    aai16 = next(r for r in report["requirements"] if r["requirement_id"] == "AAI-16")
    assert aai16["baseline_status"] == aai16["new_status"] == "partial"
    assert report["scores"] is None
    assert "human-certified (reviewer: charan)" in report["reference_certification_notice"]


def test_improvements_and_regressions_are_reported_exactly_as_they_occur():
    inventory = inventory4()
    baseline = analysis_doc([item("Python", Q1)])                       # R1 direct; R2, R3, R4 not emitted
    new = analysis_doc([item("Communication", Q2), item("Stack", Q3)])  # R2, R3 direct; R1 lost
    report = cmp.compare_coverage(inventory, baseline, new)
    assert {e["requirement_id"] for e in report["changes"]["improved"]} == {"R2", "R3"}
    assert {e["requirement_id"] for e in report["changes"]["regressed"]} == {"R1"}
    assert report["changes"]["unchanged"] == 1                          # R4 stays not emitted
    assert report["totals"]["change"]["direct"] == 1 and report["totals"]["change"]["not_emitted"] == -1
    assert [d["skill"] for d in report["dropped_gemini_items"]] == ["Python"]


def test_a_partial_that_becomes_direct_counts_as_an_improvement():
    long_q = Q1 + ", including testing and deployment practices across environments"
    inventory = [inv_row("R1", "1", long_q)]
    baseline = analysis_doc([item("Python", Q1)])       # quote covers only part -> partial
    new = analysis_doc([item("Python", long_q)])
    report = cmp.compare_coverage(inventory, baseline, new)
    assert report["requirements"][0]["baseline_status"] == "partial"
    assert report["requirements"][0]["new_status"] == "direct"
    assert [e["requirement_id"] for e in report["changes"]["improved"]] == ["R1"]


def test_moves_involving_uncertain_are_left_for_a_person_not_called_improvements():
    inventory = [inv_row("R1", "1", "Experience with Kubernetes in production clusters at scale")]
    baseline = analysis_doc([])
    new = analysis_doc([item("Ops", "Kubernetes experience, production clusters, scale and reliability matter")])
    report = cmp.compare_coverage(inventory, baseline, new)
    assert report["requirements"][0]["new_status"] == "uncertain"
    assert [e["requirement_id"] for e in report["changes"]["needs_review"]] == ["R1"]
    assert report["changes"]["improved"] == [] and report["changes"]["regressed"] == []


def test_jobs_missing_from_either_analysis_are_reported_and_not_called_regressions():
    inventory = inventory4()
    baseline = analysis_doc([item("Python", Q1)])
    new = {"company": "c", "model": "m", "analyses": []}
    report = cmp.compare_coverage(inventory, baseline, new)
    assert report["jobs"]["missing_from_new"] == ["1"] and report["jobs"]["missing_from_baseline"] == []
    assert report["changes"]["regressed"] == []
    assert len(report["changes"]["not_comparable_job_missing"]) == 4
    flipped = cmp.compare_coverage(inventory, new, baseline)
    assert flipped["jobs"]["missing_from_baseline"] == ["1"]
    other_job = {"company": "c", "model": "m", "analyses": [{"job_id": 9, "analysis": {"mandatory_skills": [], "preferred_skills": []}}]}
    assert cmp.compare_coverage(inventory, baseline, other_job)["jobs"]["analysed_but_not_in_inventory"] == ["9"]


def test_new_items_that_are_unsupported_or_misclassified_are_flagged():
    inventory = inventory4()
    baseline = analysis_doc([item("Python", Q1)])
    new = analysis_doc([
        item("Python", Q1),
        item("Kubernetes", Q4),                                          # inventory says preferred
        item("Quantum computing", "Quantum computing expertise required"),  # nowhere in the inventory
    ])
    descriptions = {"1": {"job_id": 1, "description": f"{Q1}\n{Q4}"}}
    report = cmp.compare_coverage(inventory, baseline, new, descriptions=descriptions)
    items = report["new_gemini_items"]
    assert items["count"] == 2
    assert [i["skill"] for i in items["unsupported_by_inventory"]] == ["Quantum computing"]
    assert [i["skill"] for i in items["label_differs_from_inventory"]] == ["Kubernetes"]
    assert [i["skill"] for i in items["evidence_not_found_in_source"]] == ["Quantum computing"]
    assert items["evidence_checked_against_source"] is True


def test_evidence_is_not_checked_without_the_original_descriptions():
    report = cmp.compare_coverage(inventory4(), analysis_doc([]), analysis_doc([item("Python", Q1)]))
    assert report["new_gemini_items"]["evidence_checked_against_source"] is False
    assert report["new_gemini_items"]["items"][0]["evidence_found_in_source"] is None
    info = report["coverage_review"]["by_job"]["1"]
    assert info["evaluation_status"] == "not_run" and info["warnings"] is None


def test_coverage_review_warnings_are_reported_per_job_with_the_original_text():
    text = f"What you'll bring\n{Q1}\n{Q3}"
    review = coverage_review(sections=["What you'll bring"],
                             added=[{"requirement": "Ghost", "added_to": "mandatory"}],
                             unclassified=[unclassified_item("Stack", Q3, source_section="What you'll bring")])
    new = analysis_doc([item("Python", Q1)], review=review)
    new["analyses"][0]["analysis"].update({
        "role_title": "t", "experience_expectations": "Not specified", "responsibilities": [],
        "ai_ml_focus": "Not specified", "summary": "s", "unclear_requirements": []})
    report = cmp.compare_coverage(inventory4(), analysis_doc([]), new,
                                  descriptions={"1": {"job_id": 1, "description": text}})
    info = report["coverage_review"]["by_job"]["1"]
    assert info["coverage_review_present"] is True and info["added_after_review"] == 1
    assert "coverage_added_requirement_missing_from_lists" in info["warnings"]
    assert "potential_omissions_reported" in info["warnings"]
    assert report["coverage_review"]["warnings_by_job"]["1"] == info["warnings"]
    assert report["gemini_self_review"]["totals"]["unclassified_statements"] == 1


def test_comparison_report_is_machine_readable_summarised_and_makes_no_accuracy_claims(tmp_path):
    out, summary = tmp_path / "r.json", tmp_path / "s.txt"
    code = cmp.main(["--new-analysis", str(DATA / "baseline_gemini_analysis.json"),
                     "--output", str(out), "--summary-output", str(summary)])
    report = json.loads(out.read_text(encoding="utf-8"))
    text = summary.read_text(encoding="utf-8")
    assert code == 0 and report["report_type"] == "coverage_before_after" and report["scores"] is None
    for needle in ("BEFORE VERSUS AFTER", "Improved (0)", "Jobs missing from baseline", "human-certified (reviewer: charan)",
                   "No accuracy, precision, recall or F1 is reported."):
        assert needle in text, needle
    assert not {"accuracy", "precision", "recall", "f1", "macro_f1"} & set(_all_keys(report))


def _all_keys(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _all_keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from _all_keys(v)


def test_comparison_cli_reports_bad_input(tmp_path, capsys):
    assert cmp.main(["--new-analysis", str(tmp_path / "missing.json")]) == 2
    assert "Comparison error" in capsys.readouterr().err


def test_comparison_makes_no_external_calls_and_does_not_modify_its_inputs(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    base = cov.load_analysis(DATA / "baseline_gemini_analysis.json")
    before = copy.deepcopy(base)
    cmp.compare_coverage(cov.load_inventory(DATA / "requirement_inventory.jsonl"), base, base)
    assert base == before


# === 15. Certification safeguards ==================================================

def test_comparison_and_audit_never_change_or_create_certification():
    inventory = cov.load_inventory(DATA / "requirement_inventory.jsonl")
    inventory = copy.deepcopy(inventory)
    for row in inventory:                      # a pending inventory must stay pending, whatever the tools do
        row.pop("reviewer", None)
        row["certification_status"] = "pending_human_certification"
    base = cov.load_analysis(DATA / "baseline_gemini_analysis.json")
    report = cmp.compare_coverage(inventory, base, base)
    assert "human_certified" not in json.dumps(report).replace("human_certified rows", "")
    audit = cov.audit_coverage(inventory, base)
    assert audit["inventory"]["certification_status"] == {"pending_human_certification": 47}
    assert {r["certification_status"] for r in inventory} == {"pending_human_certification"}
    assert audit["scores"] is None


# === I. Deployment audit ============================================================

pathspec = pytest.importorskip("pathspec")
from tools.list_deployment_files import manifest  # noqa: E402

SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"-----BEGIN (RSA |EC |OPENSSH |)PRIVATE KEY-----"),
    re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}['\"]"),
    re.compile(r"apify_api_[A-Za-z0-9]{20,}"),
]
FAKE_VALUES = ("SECRET-TEST-KEY", "TOP-SECRET-KEY", "fake-key", "TEST-KEY")


def test_manifest_matches_the_files_actually_uploaded_and_is_accurate():
    m = manifest(ROOT)
    assert m["count"] == len(m["files"]) and m["same_if_actorignore_replaces_gitignore"] is True
    for entry in m["files"]:
        path = ROOT / entry["path"]
        assert path.stat().st_size == entry["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    paths = {e["path"] for e in m["files"]}
    assert not paths & set(m["present_locally_but_excluded"])
    for needed in (".actor/actor.json", ".actor/Dockerfile", ".actor/dataset_schema.json", ".actor/output_schema.json",
                   ".actor/input_schema.json", "requirements.txt", "src/main.py", "src/gemini.py", "src/evaluation.py"):
        assert needed in paths


def test_research_workbooks_and_raw_exports_stay_local():
    m = manifest(ROOT)
    uploaded = {e["path"] for e in m["files"]}
    assert not any(p.startswith(("research/", "tests/", "benchmark/", "tools/")) or p.endswith((".xlsx", ".xls"))
                   for p in uploaded)
    if (ROOT / "research").exists():
        assert any(p.startswith("research/") for p in m["present_locally_but_excluded"])


def test_no_api_keys_or_secrets_in_any_uploaded_file():
    leaks = []
    for entry in manifest(ROOT)["files"]:
        path = ROOT / entry["path"]
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                if not any(fake in match.group(0) for fake in FAKE_VALUES):
                    leaks.append((entry["path"], match.group(0)[:20]))
    assert leaks == []
    assert not any(Path(e["path"]).name.startswith(".env") for e in manifest(ROOT)["files"])


def test_actor_runtime_code_never_reads_benchmark_research_tests_or_tools():
    for path in (ROOT / "src").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(?m)^\s*(from|import)\s+(benchmark|tests|tools)\b", text), path.name
        for forbidden in ("benchmark/", "research/", "benchmark\\", "baseline_gemini_analysis"):
            assert forbidden not in text, (path.name, forbidden)


def test_the_47_item_inventory_stays_on_disk_and_in_the_benchmark_data():
    assert len((DATA / "requirement_inventory.jsonl").read_text(encoding="utf-8").splitlines()) == 47


def test_report_commands_create_their_output_folder(tmp_path):
    out = tmp_path / "new" / "reports" / "compare.json"
    summary = tmp_path / "new" / "reports" / "compare.txt"
    assert cmp.main(["--new-analysis", str(DATA / "baseline_gemini_analysis.json"),
                     "--output", str(out), "--summary-output", str(summary)]) == 0
    assert out.exists() and summary.exists()
    out2 = tmp_path / "other" / "coverage.json"
    assert cov.main(["--analysis", str(DATA / "baseline_gemini_analysis.json"), "--output", str(out2)]) == 0
    assert out2.exists()
