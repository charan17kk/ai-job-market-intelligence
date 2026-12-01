"""Tests for the offline source-coverage audit (benchmark/coverage.py).

It is a coverage audit, not an accuracy score. Hand-written fixtures here are
synthetic; the baseline tests use the saved real Gemini output from build 0.1.3
against the AI-assisted (uncertified) inventory."""

import copy
import json
import re
import socket
from pathlib import Path

import pytest

from benchmark import coverage as cov

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "benchmark" / "data"

NON_DIRECT_AUDITED = {
    "AAI-01", "AAI-10", "AAI-11", "AAI-12", "AAI-13", "AAI-14", "SAI-01", "SAI-12", "BEP-04", "BEP-08",
    "AAI-02", "AAI-16", "SAI-02", "SAI-11", "BEP-02", "BEP-05",
}


@pytest.fixture(scope="module")
def inventory():
    return cov.load_inventory(DATA / "requirement_inventory.jsonl")


@pytest.fixture(scope="module")
def baseline():
    return cov.load_analysis(DATA / "baseline_gemini_analysis.json")


@pytest.fixture(scope="module")
def mappings():
    return cov.load_mappings(DATA / "coverage_mappings_gitlab_baseline.json")


@pytest.fixture(scope="module")
def report(inventory, baseline, mappings):
    return cov.audit_coverage(inventory, baseline, mappings)


def by_id(report):
    return {r["requirement_id"]: r for r in report["requirements"]}


# --- Real baseline -----------------------------------------------------------

def test_every_inventory_requirement_is_reported_once(report):
    assert len(report["requirements"]) == 47
    assert report["inventory"]["unique_requirement_ids"] == 47
    assert report["inventory"]["certification_status"] == {"human_certified": 47}


def test_all_16_non_direct_requirements_appear_in_the_coverage_review(report):
    flagged = set(report["omissions_audit"]["requirement_ids"])
    assert flagged == NON_DIRECT_AUDITED
    assert report["omissions_audit"]["count"] == 16
    assert report["omissions_audit"]["by_status"] == {"partial": 6, "not_emitted": 10}
    assert report["differences_from_audited_coverage"]["audited_non_direct_not_flagged_here"] == []


def test_partial_and_missing_requirements_are_distinguished(report):
    rows = by_id(report)
    partial = {i for i, r in rows.items() if r["status"] == "partial"}
    missing = {i for i, r in rows.items() if r["status"] == "not_emitted"}
    assert partial == {"AAI-02", "AAI-16", "SAI-02", "SAI-11", "BEP-02", "BEP-05"}
    assert missing == {"AAI-01", "AAI-10", "AAI-11", "AAI-12", "AAI-13", "AAI-14",
                       "SAI-01", "SAI-12", "BEP-04", "BEP-08"}
    assert not partial & missing
    assert all(rows[i]["matched_items"] for i in partial)
    assert all(not rows[i]["matched_items"] for i in missing)


def test_aai_16_is_partial_and_the_baseline_has_no_remaining_disagreement(report):
    row = by_id(report)["AAI-16"]
    assert row["status"] == "partial"
    assert row["decided_by"] == "explicit_mapping"
    assert row["audited_gemini_coverage"] == "partial"
    diff = report["differences_from_audited_coverage"]
    assert diff["flagged_here_but_audited_direct"] == []
    assert diff["audited_non_direct_not_flagged_here"] == []
    assert diff["status_differs"] == []


def test_aai_16_is_partial_even_without_the_explicit_mapping(inventory, baseline):
    # Evidence alone agrees: Gemini's quote covers only part of the source unit.
    row = by_id(cov.audit_coverage(inventory, baseline, {}))["AAI-16"]
    assert row["status"] == "partial" and row["decided_by"] == "evidence_match"


def test_baseline_per_job_totals_match_the_agreed_table(report):
    expected = {"8940982002": (11, 2, 6), "8556658002": (16, 2, 2), "8704363002": (4, 2, 2)}
    for job, (direct, partial, missing) in expected.items():
        counts = report["by_job"][job]
        assert (counts["direct"], counts["partial"], counts["not_emitted"]) == (direct, partial, missing)
        assert counts["uncertain"] == 0 and counts["not_analyzed"] == 0


def test_a_disagreement_with_the_audit_is_reported_not_hidden():
    row = req()
    row["audited_gemini_coverage"] = "direct"        # the audit says direct ...
    result = cov.audit_coverage([row], analysis([]))  # ... but nothing was emitted
    diff = result["differences_from_audited_coverage"]
    assert diff["flagged_here_but_audited_direct"] == ["R1"]
    assert diff["status_differs"] == [{"requirement_id": "R1", "tool": "not_emitted", "audited": "direct"}]


def test_certification_status_is_visible_in_the_report_and_the_summary(report):
    assert report["inventory"]["certification_status"] == {"human_certified": 47}
    notice = report["reference_certification_notice"]
    assert "human-certified (reviewer: charan)" in notice
    assert "mappings" in notice and "AI-assisted" in notice     # mappings/Gemini output are still not certified
    assert all(r["certification_status"] == "human_certified" for r in report["requirements"])
    assert "human-certified (reviewer: charan)" in cov.format_summary(report)


def test_the_notice_never_claims_certification_the_rows_do_not_have():
    pending = [{"certification_status": "pending_human_certification"}]
    assert "NOT human-certified" in cov.certification_notice(pending)
    unnamed = [{"certification_status": "human_certified"}]            # no reviewer named
    assert "NOT human-certified" in cov.certification_notice(unnamed)
    mixed = [{"certification_status": "human_certified", "reviewer": "x"}, pending[0]]
    assert "NOT human-certified" in cov.certification_notice(mixed)


def test_totals_by_job_add_up(report):
    assert sum(report["totals"].values()) == 47
    assert report["totals"] == {"direct": 31, "partial": 6, "not_emitted": 10, "uncertain": 0, "not_analyzed": 0}
    assert report["totals"]["direct"] + report["totals"]["partial"] + report["totals"]["not_emitted"] == 47
    for job, counts in report["by_job"].items():
        assert counts["requirements"] == sum(counts[s] for s in cov.STATUSES)


def test_evidence_matches_are_reported_with_the_matched_gemini_item(report):
    row = by_id(report)["AAI-03"]
    assert row["status"] == "direct" and row["evidence_match"] is True
    assert row["matched_items"][0]["evidence_match"] == "exact"
    assert row["matched_items"][0]["gemini_label"] == "mandatory"
    assert row["label_check"]["informational_only"] is True


def test_every_gemini_item_in_the_baseline_relates_to_an_inventory_requirement(report):
    assert report["unmatched_gemini_items"] == []


# --- Equivalent wording and uncertain matches --------------------------------

def req(rid="R1", job="1", evidence="Experience with Kubernetes in production", label="mandatory"):
    return {"job_id": job, "requirement_id": rid, "requirement": "x", "reference_label": label,
            "evidence_quote": evidence, "certification_status": "pending_human_certification"}


def analysis(items, job=1, preferred=()):
    return {"company": "c", "model": "m", "analyses": [{"job_id": job, "analysis": {
        "mandatory_skills": items, "preferred_skills": list(preferred)}}]}


def item(skill, evidence):
    return {"skill": skill, "evidence": evidence}


def test_equivalent_wording_without_a_mapping_is_not_accepted():
    # Same idea, different quoted words: the tool must not assume equivalence.
    result = cov.audit_coverage([req()], analysis([item("K8s", "Hands-on k8s operations in production")]))
    assert result["requirements"][0]["status"] != "direct"


def test_equivalent_wording_is_accepted_via_an_explicit_mapping(tmp_path):
    mapping_file = tmp_path / "m.json"
    mapping_file.write_text(json.dumps({"mappings": [
        {"requirement_id": "R1", "gemini_skills": ["K8s"], "status": "direct",
         "note": "same skill, different wording"}]}), encoding="utf-8")
    result = cov.audit_coverage([req()], analysis([item("K8s", "Hands-on k8s operations")]),
                                cov.load_mappings(mapping_file))
    row = result["requirements"][0]
    assert row["status"] == "direct"
    assert row["decided_by"] == "explicit_mapping"
    assert row["note"] == "same skill, different wording"


def test_mapping_naming_a_skill_that_is_not_in_the_analysis_is_uncertain_not_accepted(tmp_path):
    mapping_file = tmp_path / "m.json"
    mapping_file.write_text(json.dumps({"mappings": [
        {"requirement_id": "R1", "gemini_skills": ["Not there"], "status": "direct"}]}), encoding="utf-8")
    result = cov.audit_coverage([req()], analysis([item("Python", "Python")]), cov.load_mappings(mapping_file))
    row = result["requirements"][0]
    assert row["status"] == "uncertain"
    assert row["decided_by"] == "explicit_mapping_unresolved"
    assert result["needs_human_decision"] == ["R1"]


def test_shared_words_alone_are_listed_as_uncertain_never_accepted():
    source = "Experience with Kubernetes in production clusters at scale"
    result = cov.audit_coverage([req(evidence=source)], analysis(
        [item("Cluster ops", "Kubernetes experience, production clusters, scale and reliability matter")]))
    row = result["requirements"][0]
    assert row["status"] == "uncertain"
    assert row["decided_by"] == "shared_words_only"
    assert row["candidate_items"] and not row["matched_items"]


def test_similar_but_materially_different_requirements_are_not_merged():
    inventory = [
        req("R1", evidence="Experience building production Python backend applications"),
        req("R2", evidence="Familiarity with Python scripting for data analysis"),
    ]
    result = cov.audit_coverage(inventory, analysis(
        [item("Python backend", "Experience building production Python backend applications")]))
    rows = {r["requirement_id"]: r for r in result["requirements"]}
    assert rows["R1"]["status"] == "direct"
    assert rows["R2"]["status"] != "direct"


def test_partial_quote_overlap_is_partial_not_direct():
    long_quote = ("You can build working solutions end-to-end, write clean and maintainable code, and debug "
                  "effectively. Whether your skills were honed in a traditional engineering role or elsewhere, "
                  "what matters is that you can deliver production-quality work independently.")
    result = cov.audit_coverage([req(evidence=long_quote)], analysis(
        [item("Coding", "You can build working solutions end-to-end, write clean and maintainable code, and debug effectively.")]))
    row = result["requirements"][0]
    assert row["status"] == "partial" and row["decided_by"] == "evidence_match"


def test_normalization_ignores_case_whitespace_quotes_and_trailing_punctuation():
    result = cov.audit_coverage([req(evidence="You’re comfortable with  “APIs”.")], analysis(
        [item("APIs", "you're comfortable with \"apis\"")]))
    assert result["requirements"][0]["status"] == "direct"


# --- Missing Gemini predictions ----------------------------------------------

def test_a_job_missing_from_the_analysis_is_not_analyzed_not_not_emitted():
    inventory = [req("R1", job="1"), req("R2", job="2")]
    result = cov.audit_coverage(inventory, analysis([item("Kubernetes", "Experience with Kubernetes in production")], job=1))
    rows = {r["requirement_id"]: r for r in result["requirements"]}
    assert rows["R1"]["status"] == "direct"
    assert rows["R2"]["status"] == "not_analyzed"
    assert rows["R2"]["decided_by"] == "job_not_analyzed"
    assert result["totals"]["not_analyzed"] == 1 and result["totals"]["not_emitted"] == 0


def test_an_analysed_job_with_no_predictions_is_not_emitted():
    result = cov.audit_coverage([req()], analysis([]))
    assert result["requirements"][0]["status"] == "not_emitted"


def test_an_empty_analysis_marks_every_requirement_not_analyzed(inventory):
    result = cov.audit_coverage(inventory, {"company": "c", "model": "m", "analyses": []})
    assert result["totals"]["not_analyzed"] == 47
    assert result["totals"]["not_emitted"] == 0


def test_invalid_inputs_are_rejected(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"job_id": "1"}\n', encoding="utf-8")
    with pytest.raises(cov.CoverageError):
        cov.load_inventory(bad)
    dup = tmp_path / "dup.jsonl"
    dup.write_text("\n".join(json.dumps(req("R1")) for _ in range(2)), encoding="utf-8")
    with pytest.raises(cov.CoverageError, match="Duplicate"):
        cov.load_inventory(dup)
    notes = tmp_path / "a.json"
    notes.write_text('{"nope": 1}', encoding="utf-8")
    with pytest.raises(cov.CoverageError):
        cov.load_analysis(notes)
    badmap = tmp_path / "m.json"
    badmap.write_text('{"mappings": [{"requirement_id": "R1", "gemini_skills": ["x"], "status": "great"}]}', encoding="utf-8")
    with pytest.raises(cov.CoverageError):
        cov.load_mappings(badmap)


def test_dataset_export_format_is_accepted(tmp_path):
    export = tmp_path / "export.json"
    export.write_text(json.dumps([
        {"job_id": 1, "title": "t", "board_token": "c", "gemini_analysis": None},
        {"job_id": 2, "title": "t2", "board_token": "c", "gemini_analysis": {"mandatory_skills": [], "preferred_skills": []}},
    ]), encoding="utf-8")
    loaded = cov.load_analysis(export)
    assert [a["job_id"] for a in loaded["analyses"]] == [2]


# --- Honesty and safety guarantees -------------------------------------------

def _keys(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from _keys(v)


def test_report_contains_no_accuracy_precision_recall_or_f1_values(report):
    assert report["scores"] is None
    forbidden = {"accuracy", "precision", "recall", "f1", "macro_f1", "agreement_rate"}
    assert not forbidden & set(_keys(report))
    assert "NOT a semantic accuracy score" in report["disclaimer"]
    assert "never modified" in report["disclaimer"]


def test_the_audit_does_not_modify_the_gemini_analysis(inventory, baseline, mappings):
    before = copy.deepcopy(baseline)
    cov.audit_coverage(inventory, baseline, mappings)
    assert baseline == before


def test_summary_is_readable_and_repeats_the_limits(report):
    text = cov.format_summary(report)
    assert "SOURCE COVERAGE AUDIT" in text
    assert "AAI-01" in text and "BEP-05" in text
    assert "No accuracy, precision, recall or F1 is reported." in text


def test_cli_writes_json_and_summary_and_reports_bad_input(tmp_path, capsys):
    out, summary = tmp_path / "r.json", tmp_path / "s.txt"
    code = cov.main(["--inventory", str(DATA / "requirement_inventory.jsonl"),
                     "--analysis", str(DATA / "baseline_gemini_analysis.json"),
                     "--mapping", str(DATA / "coverage_mappings_gitlab_baseline.json"),
                     "--output", str(out), "--summary-output", str(summary)])
    assert code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["report_type"] == "source_coverage_audit"
    assert "SOURCE COVERAGE AUDIT" in summary.read_text(encoding="utf-8")
    assert cov.main(["--inventory", str(tmp_path / "missing.jsonl"), "--analysis", str(out)]) == 2


# --- Offline guarantee -------------------------------------------------------

def test_offline_tools_make_no_external_calls(monkeypatch, inventory, baseline, mappings, tmp_path):
    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)

    assert cov.audit_coverage(inventory, baseline, mappings)["totals"]["direct"] == 31
    from benchmark import benchmark as bm
    bm.run_benchmark(bm.load_reference(DATA / "requirement_inventory.jsonl"), [])   # scoring is offline too


@pytest.mark.parametrize("module", ["coverage", "benchmark", "convert_workbook"])
def test_benchmark_modules_have_no_network_imports(module):
    source = (ROOT / "benchmark" / f"{module}.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+(httpx2?|requests|socket|urllib|aiohttp|http\.client)\b",
                         source, re.MULTILINE)
