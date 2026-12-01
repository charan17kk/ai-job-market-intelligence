"""Regression tests for the offline coverage-comparison fixes.

Fixtures are synthetic but use the real wording of the GitLab requirements that
exposed each problem. Nothing here computes accuracy, and nothing is human-certified.
"""

import copy
import json
from pathlib import Path

import pytest

from benchmark import compare as cmp
from benchmark import coverage as cov

DATA = Path(__file__).resolve().parent.parent / "benchmark" / "data"

SAI02 = ("You can build working solutions end-to-end, write clean and maintainable code, and debug effectively. "
         "Whether your skills were honed in a traditional engineering role, through building automations, or "
         "shipping side projects, what matters is that you can deliver production-quality work independently.")
AAI10_SRC = ('Comfortable engaging with workflow maps, end-to-end process diagrams, and constraint analysis. '
             'You instinctively ask "what\'s actually blocking flow here?" before asking "what model should I use?"')
AAI10_GEMINI = AAI10_SRC.replace('"', "'") + " You don't need to be the one leading the diagnosis yet."
TECH = ("Genuinely invested in technology, the foundational and the cutting-edge in equal measure. "
        "You reach for the simplest solution that solves the problem well.")


def req(rid, job, quote, label="mandatory"):
    return {"job_id": job, "requirement_id": rid, "requirement": rid, "reference_label": label,
            "evidence_quote": quote, "certification_status": "pending_human_certification"}


def analysis(job, *items):
    return {"company": "x", "model": "m", "analyses": [{"job_id": job, "analysis": {
        "mandatory_skills": [{"skill": s, "evidence": e} for s, e in items], "preferred_skills": []}}]}


def mapping(tmp_path, entries):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"mappings": entries}), encoding="utf-8")
    return cov.load_mappings(path)


def row(report, rid):
    return next(r for r in report["requirements"] if r["requirement_id"] == rid)


# --- Evidence normalization ----------------------------------------------------------

@pytest.mark.parametrize("a, b", [
    ('ask "what\'s blocking flow?"', "ask 'what's blocking flow?'"),
    ("ask “what’s blocking flow?”", 'ask "what\'s blocking flow?"'),
    ("end-to-end process", "end to end process"),
    ("Python, JavaScript/TypeScript; or similar.", "python javascript typescript or similar"),
    ("A  B\n\tC", "a b c"),
])
def test_quote_style_and_punctuation_differences_are_not_evidence_failures(a, b):
    assert cov.normalize_evidence(a) == cov.normalize_evidence(b)
    assert cov.evidence_relation(a, b) == ("exact", 1.0)


@pytest.mark.parametrize("a, b", [
    ("must have Python", "must not have Python"),          # negation
    ("5 years of Python", "3 years of Python"),             # number
    ("C++ experience", "C experience"),                     # + is meaningful
    ("Python and Go", "Go and Python"),                     # order
    ("Java", "JavaScript"),                                 # partial words
])
def test_meaningful_text_differences_are_preserved(a, b):
    assert cov.normalize_evidence(a) != cov.normalize_evidence(b)
    assert cov.evidence_relation(a, b) is None


def test_containment_is_on_whole_words():
    assert not cov.contains_evidence("we use javascript daily", "java")
    assert cov.contains_evidence("we use Java daily", "java")


# --- AAI-10: quote mismatch verified against the original wording ---------------------

def test_aai_10_single_quoted_gemini_evidence_matches_the_double_quoted_source():
    result = cov.audit_coverage(
        [req("AAI-10", "1", AAI10_SRC)],
        analysis(1, ("Eagerness to learn workflow maps", AAI10_GEMINI)))
    r = row(result, "AAI-10")
    assert r["status"] == "direct" and r["decided_by"] == "evidence_match"


def test_evidence_found_in_source_ignores_quote_style_but_not_invented_text(monkeypatch):
    inv = [req("AAI-10", "1", AAI10_SRC)]
    jobs = {"1": {"job_id": "1", "role_description": AAI10_SRC + " More."}}
    base = analysis(1, ("Other", "Other text"))
    good = analysis(1, ("Eager", AAI10_GEMINI.split(" You don't")[0]))
    bad = analysis(1, ("Eager", "Comfortable engaging with workflow maps and invented words"))
    assert cmp.compare_coverage(inv, base, good, {}, jobs)["new_gemini_items"]["evidence_not_found_in_source"] == []
    assert len(cmp.compare_coverage(inv, base, bad, {}, jobs)["new_gemini_items"]["evidence_not_found_in_source"]) == 1


def test_quote_style_alone_does_not_create_a_new_or_dropped_item():
    a = analysis(1, ("S", 'say "hi" now'))
    b = analysis(1, ("S", "say 'hi' now"))
    report = cmp.compare_coverage([req("R", "1", "say hi now")], a, b, {})
    assert report["new_gemini_items"]["count"] == 0 and report["dropped_gemini_items"] == []


# --- Several Gemini entries for one requirement (SAI-02) ------------------------------

def split_analysis():
    first, second = SAI02.split(". ", 1)
    return analysis(1, ("End-to-end coding and debugging", first + "."), ("Independent production delivery", second))


def test_two_entries_that_together_cover_a_requirement_make_it_direct():
    r = row(cov.audit_coverage([req("SAI-02", "1", SAI02)], split_analysis()), "SAI-02")
    assert r["status"] == "direct" and r["decided_by"] == "evidence_match_multiple_items"
    assert {m["skill"] for m in r["matched_items"]} == {"End-to-end coding and debugging", "Independent production delivery"}
    assert r["combined_evidence_coverage"] == 1.0 and "2 Gemini entries" in r["note"]


def test_a_single_half_quote_stays_partial_and_two_overlapping_halves_do_not_overcount():
    first = SAI02.split(". ", 1)[0] + "."
    one = row(cov.audit_coverage([req("SAI-02", "1", SAI02)], analysis(1, ("A", first))), "SAI-02")
    assert one["status"] == "partial"
    twice = row(cov.audit_coverage([req("SAI-02", "1", SAI02)], analysis(1, ("A", first), ("B", first))), "SAI-02")
    assert twice["status"] == "partial" and twice["combined_evidence_coverage"] < 0.8


def test_entries_quoting_text_not_in_the_source_earn_no_combined_credit():
    assert cov.combined_source_coverage("alpha beta gamma delta", ["alpha beta", "invented words here"]) == 0.5


def test_a_split_entry_is_related_to_its_requirement_not_reported_as_new_and_unsupported():
    report = cmp.compare_coverage([req("SAI-02", "1", SAI02)], analysis(1, ("Other", "x")), split_analysis(), {})
    items = report["new_gemini_items"]["items"]
    assert len(items) == 2 and all(i["inventory_requirement_ids"] == ["SAI-02"] for i in items)
    assert report["new_gemini_items"]["unsupported_by_inventory"] == []


# --- Explicit mappings naming baseline skill labels (the explicit_mapping_unresolved bug) ---

def test_a_mapping_naming_a_renamed_skill_defers_to_the_evidence_text(tmp_path):
    maps = mapping(tmp_path, [{"requirement_id": "R1", "gemini_skills": ["Old label"], "status": "partial", "note": "n"}])
    r = row(cov.audit_coverage([req("R1", "1", "Familiarity with Rails and/or Vue")], analysis(
        1, ("New label", "Familiarity with Rails and/or Vue")), maps), "R1")
    assert r["status"] == "direct" and r["decided_by"] == "evidence_match"
    assert r["explicit_mapping"] == {"applied": False, "missing_skills": ["old label"]}
    assert "not applied" in r["note"]


def test_a_mapping_whose_skill_is_present_is_still_applied(tmp_path):
    maps = mapping(tmp_path, [{"requirement_id": "R1", "gemini_skills": ["Rails"], "status": "partial", "note": "narrow"}])
    r = row(cov.audit_coverage([req("R1", "1", "Familiarity with Rails and/or Vue")], analysis(
        1, ("Rails", "Familiarity with Rails and/or Vue")), maps), "R1")
    assert r["status"] == "partial" and r["decided_by"] == "explicit_mapping"


def test_an_unresolved_mapping_with_no_evidence_match_stays_visible_as_uncertain(tmp_path):
    maps = mapping(tmp_path, [{"requirement_id": "R1", "gemini_skills": ["Old label"], "status": "partial"}])
    result = cov.audit_coverage([req("R1", "1", "Familiarity with Rails")], analysis(1, ("Z", "unrelated")), maps)
    assert row(result, "R1")["status"] == "uncertain"
    assert row(result, "R1")["decided_by"] == "explicit_mapping_unresolved"
    assert result["needs_human_decision"] == ["R1"]


# --- AAI-01 / SAI-01: partial capture, not "not emitted" --------------------------------

def test_solid_engineering_fundamentals_makes_the_compound_requirements_partial_not_not_emitted(tmp_path):
    maps = cov.load_mappings(DATA / "coverage_mappings_gitlab_baseline.json")
    inv = [req("AAI-01", "8940982002", TECH), req("SAI-01", "8556658002", TECH)]
    solid = ("Solid engineering fundamentals", "AI sits on top of solid engineering fundamentals, not in place of them.")
    new = copy.deepcopy(analysis("8940982002", solid))
    new["analyses"].append(analysis("8556658002", solid)["analyses"][0])
    result = cov.audit_coverage(inv, new, maps)
    for rid in ("AAI-01", "SAI-01"):
        r = row(result, rid)
        assert r["status"] == "partial" and r["decided_by"] == "explicit_mapping"
        assert "half" in r["note"]


def test_aai_01_and_sai_01_stay_not_emitted_where_the_skill_is_absent():
    maps = cov.load_mappings(DATA / "coverage_mappings_gitlab_baseline.json")
    base = cov.load_analysis(DATA / "baseline_gemini_analysis.json")
    result = cov.audit_coverage(cov.load_inventory(DATA / "requirement_inventory.jsonl"), base, maps)
    for rid in ("AAI-01", "SAI-01"):
        assert row(result, rid)["status"] == "not_emitted"
    assert result["totals"]["uncertain"] == 0


def test_the_mapped_skill_counts_as_supported_by_the_inventory_in_the_comparison():
    maps = cov.load_mappings(DATA / "coverage_mappings_gitlab_baseline.json")
    inv = [req("AAI-01", "8940982002", TECH)]
    new = analysis("8940982002", ("Solid engineering fundamentals", "AI sits on solid engineering fundamentals."))
    report = cmp.compare_coverage(inv, analysis("8940982002", ("Other", "x")), new, maps)
    assert report["new_gemini_items"]["unsupported_by_inventory"] == []


# --- BEP-04 stays not emitted without real support --------------------------------------

def test_bep_04_stays_not_emitted_when_only_a_related_technology_item_exists():
    maps = cov.load_mappings(DATA / "coverage_mappings_gitlab_baseline.json")
    inv = [req("BEP-04", "8704363002", "Comfort working across the stack in a mature codebase.")]
    new = analysis("8704363002", ("Ruby on Rails and Vue", "Familiarity with Ruby on Rails and/or JavaScript and Vue is a plus."))
    assert row(cov.audit_coverage(inv, new, maps), "BEP-04")["status"] == "not_emitted"


def test_bep_04_in_the_real_baseline_is_still_not_emitted():
    maps = cov.load_mappings(DATA / "coverage_mappings_gitlab_baseline.json")
    base = cov.load_analysis(DATA / "baseline_gemini_analysis.json")
    result = cov.audit_coverage(cov.load_inventory(DATA / "requirement_inventory.jsonl"), base, maps)
    assert row(result, "BEP-04")["status"] == "not_emitted"


# --- Invariants ----------------------------------------------------------------------------

def test_baseline_totals_are_unchanged_and_the_tools_never_modify_gemini_output_or_score():
    maps = cov.load_mappings(DATA / "coverage_mappings_gitlab_baseline.json")
    inv = cov.load_inventory(DATA / "requirement_inventory.jsonl")
    base = cov.load_analysis(DATA / "baseline_gemini_analysis.json")
    before = copy.deepcopy(base)
    report = cmp.compare_coverage(inv, base, base, maps)
    assert base == before
    assert report["totals"]["baseline"] == {"direct": 31, "partial": 6, "not_emitted": 10, "uncertain": 0, "not_analyzed": 0}
    assert report["scores"] is None
    assert not any(k in json.dumps(report).lower() for k in ('"precision"', '"recall"', '"f1"', '"accuracy"'))
    rows = [json.loads(l) for l in (DATA / "requirement_inventory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert all(r["certification_status"] == "pending_human_certification"
               or (r["certification_status"] == "human_certified" and r.get("reviewer")) for r in rows)
