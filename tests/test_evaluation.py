import pytest

from src.evaluation import build_evaluation_report, evaluate_gemini_analysis

from .conftest import SOURCE_TEXT, legacy_analysis, skill_item, valid_analysis


def test_valid_analysis_passes_but_still_needs_human_review():
    result = evaluate_gemini_analysis(valid_analysis(), SOURCE_TEXT)
    assert result["status"] == "passed_automated_checks"
    assert result["human_review_required"] is True
    assert result["checks"]["semantic_correctness"]["status"] == "not_evaluated"
    evidence = result["checks"]["evidence_verification"]
    assert evidence["evidence_checked"] == 2
    assert evidence["evidence_found_in_source"] == 2


def test_no_accuracy_scores_are_reported():
    result = evaluate_gemini_analysis(valid_analysis(), SOURCE_TEXT)
    flat = str(result).lower()
    for word in ("precision", "recall", "f1", "accuracy_score"):
        assert word not in flat


def test_missing_field_fails_structure():
    analysis = valid_analysis()
    del analysis["summary"]
    result = evaluate_gemini_analysis(analysis, SOURCE_TEXT)
    assert result["status"] == "failed_automated_checks"
    assert "Missing field: summary" in result["checks"]["structural_validation"]["errors"]


def test_wrong_types_fail_structure():
    result = evaluate_gemini_analysis(
        valid_analysis(mandatory_skills="Python", responsibilities=[1]), SOURCE_TEXT
    )
    errors = result["checks"]["structural_validation"]["errors"]
    assert result["status"] == "failed_automated_checks"
    assert any("mandatory_skills" in e for e in errors)
    assert any("responsibilities" in e for e in errors)


def test_skill_item_missing_evidence_key_fails_structure():
    result = evaluate_gemini_analysis(
        valid_analysis(mandatory_skills=[{"skill": "Python"}]), SOURCE_TEXT
    )
    assert result["status"] == "failed_automated_checks"


def test_non_dict_analysis_fails():
    for value in (None, [], "text"):
        result = evaluate_gemini_analysis(value, SOURCE_TEXT)
        assert result["status"] == "failed_automated_checks"


def test_fabricated_evidence_is_flagged():
    analysis = valid_analysis(
        mandatory_skills=[{"skill": "Rust", "evidence": "Deep Rust expertise required"}]
    )
    result = evaluate_gemini_analysis(analysis, SOURCE_TEXT)
    evidence = result["checks"]["evidence_verification"]
    assert result["status"] == "passed_with_warnings"
    assert evidence["evidence_not_found_in_source"][0]["skill"] == "Rust"


def test_empty_evidence_is_flagged():
    analysis = valid_analysis(mandatory_skills=[{"skill": "Python", "evidence": "  "}])
    result = evaluate_gemini_analysis(analysis, SOURCE_TEXT)
    assert result["status"] == "passed_with_warnings"
    assert result["checks"]["evidence_verification"]["skills_with_missing_evidence"]


def test_evidence_matching_ignores_case_whitespace_and_smart_quotes():
    source = "We need  5+ years of PYTHON\nexperience — it’s key."
    analysis = valid_analysis(
        mandatory_skills=[skill_item("Python", "5+ years of python experience")],
        preferred_skills=[skill_item("X", "it's key")],
    )
    result = evaluate_gemini_analysis(analysis, source)
    assert result["status"] == "passed_automated_checks"


def test_evidence_with_ellipsis_checks_each_segment():
    source = "Strong Python skills and, ideally, ten years of backend work."
    ok = valid_analysis(
        mandatory_skills=[skill_item("Python", "Strong Python ... ten years")],
        preferred_skills=[],
    )
    bad = valid_analysis(
        mandatory_skills=[skill_item("Python", "Strong Python … invented words")],
        preferred_skills=[],
    )
    assert evaluate_gemini_analysis(ok, source)["status"] == "passed_automated_checks"
    assert evaluate_gemini_analysis(bad, source)["status"] == "passed_with_warnings"


def test_duplicate_mandatory_and_preferred_detected():
    analysis = valid_analysis(
        preferred_skills=[{"skill": "python", "evidence": "5+ years of Python experience"}]
    )
    result = evaluate_gemini_analysis(analysis, SOURCE_TEXT)
    dupes = result["checks"]["classification_consistency"]["duplicate_or_conflicting_skills"]
    assert result["status"] == "passed_with_warnings"
    assert "both mandatory and preferred" in dupes[0]["issue"]


def test_duplicate_within_same_list_detected():
    analysis = valid_analysis(
        mandatory_skills=[
            {"skill": "Python", "evidence": "5+ years of Python"},
            {"skill": "PYTHON", "evidence": "Python experience"},
        ]
    )
    result = evaluate_gemini_analysis(analysis, SOURCE_TEXT)
    dupes = result["checks"]["classification_consistency"]["duplicate_or_conflicting_skills"]
    assert any("twice" in d["issue"] for d in dupes)


def test_not_specified_and_unclear_reported_in_completeness():
    analysis = valid_analysis(
        experience_expectations="Not specified",
        unclear_requirements=["Visa rules unclear"],
    )
    result = evaluate_gemini_analysis(analysis, SOURCE_TEXT)
    completeness = result["checks"]["completeness"]
    assert completeness["fields_marked_not_specified"] == ["experience_expectations"]
    assert completeness["unclear_requirements_reported"] == 1


def test_report_has_no_metrics_and_clear_limitations():
    item = {
        "job_id": 1,
        "job_title": "T",
        "job_url": None,
        "evaluation": evaluate_gemini_analysis(valid_analysis(), SOURCE_TEXT),
    }
    report = build_evaluation_report("acme", "m", [item], "completed")
    assert report["results_by_status"] == {"passed_automated_checks": 1}
    assert report["golden_dataset"]["metrics"] is None
    assert report["human_review_required"] is True
    assert report["limitations"]


# --- unclear_requirements regression tests ----------------------------------

def _completeness(result):
    return result["checks"]["completeness"]


def test_empty_unclear_requirements_is_clean():
    result = evaluate_gemini_analysis(valid_analysis(unclear_requirements=[]), SOURCE_TEXT)
    completeness = _completeness(result)
    assert result["status"] == "passed_automated_checks"
    assert completeness["unclear_requirements_reported"] == 0
    assert completeness["unclear_requirements_placeholders"] == []


def test_genuinely_ambiguous_requirement_is_accepted_and_counted():
    analysis = valid_analysis(
        unclear_requirements=["Experience is given as both '3-5 years' and '7+ years'."]
    )
    result = evaluate_gemini_analysis(analysis, SOURCE_TEXT)
    completeness = _completeness(result)
    assert result["status"] == "passed_automated_checks"
    assert completeness["unclear_requirements_reported"] == 1
    assert completeness["unclear_requirements_placeholders"] == []


def test_missing_experience_as_not_specified_in_own_field_is_fine():
    analysis = valid_analysis(
        experience_expectations="Not specified", unclear_requirements=[]
    )
    result = evaluate_gemini_analysis(analysis, SOURCE_TEXT)
    completeness = _completeness(result)
    assert result["status"] == "passed_automated_checks"
    assert completeness["fields_marked_not_specified"] == ["experience_expectations"]
    assert completeness["unclear_requirements_placeholders"] == []


def test_not_specified_inside_unclear_requirements_is_flagged():
    analysis = valid_analysis(unclear_requirements=["Not specified"])
    result = evaluate_gemini_analysis(analysis, SOURCE_TEXT)
    completeness = _completeness(result)
    assert result["status"] == "passed_with_warnings"
    assert completeness["unclear_requirements_placeholders"] == ["Not specified"]
    assert completeness["unclear_requirements_reported"] == 0
    # Honesty boundaries are unchanged.
    assert result["human_review_required"] is True
    assert result["checks"]["semantic_correctness"]["status"] == "not_evaluated"


@pytest.mark.parametrize(
    "placeholder",
    ["Not specified", "not specified.", "N/A", "n/a", "None", "NONE.", "Nil",
     "Not applicable", "  ", "-", "None identified", "No unclear requirements"],
)
def test_placeholder_variants_are_flagged(placeholder):
    result = evaluate_gemini_analysis(
        valid_analysis(unclear_requirements=[placeholder]), SOURCE_TEXT
    )
    assert result["status"] == "passed_with_warnings"
    assert _completeness(result)["unclear_requirements_placeholders"] == [placeholder]


def test_mixed_genuine_and_placeholder_entries_are_separated():
    analysis = valid_analysis(
        unclear_requirements=["Seniority level is vague.", "N/A"]
    )
    result = evaluate_gemini_analysis(analysis, SOURCE_TEXT)
    completeness = _completeness(result)
    assert result["status"] == "passed_with_warnings"
    assert completeness["unclear_requirements_reported"] == 1
    assert completeness["unclear_requirements_placeholders"] == ["N/A"]


def test_real_sentence_containing_none_is_not_a_placeholder():
    analysis = valid_analysis(
        unclear_requirements=["None of the listed degrees is marked as required or optional."]
    )
    result = evaluate_gemini_analysis(analysis, SOURCE_TEXT)
    assert result["status"] == "passed_automated_checks"
    assert _completeness(result)["unclear_requirements_reported"] == 1
