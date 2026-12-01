"""Tests for the offline benchmark. The fixture is SYNTHETIC: the scores below
verify the metric arithmetic only and say nothing about project quality."""

import json
import re
from pathlib import Path

import pytest

from benchmark import benchmark as bm

FIXTURES = Path(__file__).resolve().parent.parent / "benchmark" / "fixtures"


def ref(job="J1", rid="R1", requirement="Python", label="mandatory",
        status="human_certified", reviewer="Reviewer A", quote="q"):
    row = {"job_id": job, "requirement_id": rid, "requirement": requirement,
           "reference_label": label, "evidence_quote": quote, "review_status": status}
    if reviewer is not None:
        row["reviewer"] = reviewer
    return row


def pred(job="J1", requirement="Python", label="mandatory"):
    return {"job_id": job, "requirement": requirement, "predicted_label": label}


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


# --- Synthetic fixture: hand-computed expectations ---------------------------

@pytest.fixture
def synthetic():
    return bm.run_benchmark(
        bm.load_reference(FIXTURES / "synthetic_reference.jsonl"),
        bm.load_predictions(FIXTURES / "synthetic_predictions.jsonl"),
        bm.load_mapping(FIXTURES / "synthetic_mapping.json"),
        allow_synthetic=True,
    )


def test_synthetic_report_is_stamped_as_not_project_performance(synthetic):
    assert synthetic["synthetic_fixture"] is True
    assert "NOT project performance" in synthetic["notice"]


def test_synthetic_per_class_metrics_match_hand_calculation(synthetic):
    m = synthetic["metrics"]["per_class"]

    assert m["mandatory"]["support"] == 4
    assert (m["mandatory"]["true_positives"], m["mandatory"]["false_positives"],
            m["mandatory"]["false_negatives"]) == (2, 1, 2)
    assert m["mandatory"]["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["mandatory"]["recall"] == pytest.approx(0.5)
    assert m["mandatory"]["f1"] == pytest.approx(4 / 7, abs=1e-4)

    assert (m["preferred"]["true_positives"], m["preferred"]["false_positives"],
            m["preferred"]["false_negatives"]) == (1, 1, 1)
    assert m["preferred"]["f1"] == pytest.approx(0.5)

    assert (m["not_mentioned"]["true_positives"], m["not_mentioned"]["false_positives"],
            m["not_mentioned"]["false_negatives"]) == (1, 2, 1)
    assert m["not_mentioned"]["precision"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["not_mentioned"]["f1"] == pytest.approx(0.4)


def test_synthetic_empty_prediction_class_has_null_precision_and_zero_recall(synthetic):
    ambiguous = synthetic["metrics"]["per_class"]["ambiguous"]
    assert ambiguous["support"] == 1
    assert ambiguous["precision"] is None  # never predicted: undefined, not 0
    assert ambiguous["recall"] == 0.0
    assert ambiguous["f1"] == 0.0


def test_synthetic_aggregate_metrics(synthetic):
    metrics = synthetic["metrics"]
    assert metrics["accuracy"] == pytest.approx(4 / 9, abs=1e-4)
    assert metrics["macro_f1"] == pytest.approx((4 / 7 + 0.5 + 0.4 + 0.0) / 4, abs=1e-3)
    assert metrics["macro_f1_classes_included"] == list(bm.LABELS)


def test_synthetic_matching_details_are_explicit(synthetic):
    matching = synthetic["matching"]
    assert matching["matched"] == 5          # S1 S2 S3 S4 S6
    assert matching["no_prediction"] == 3    # S5 S7 S8
    assert matching["conflicting_predictions"] == 1  # S9
    assert matching["explicit_mappings_used"] == 1   # S2
    assert matching["unmatched_predictions"] == 1    # "Synthetic skill extra"
    assert synthetic["unmatched_predictions"][0]["requirement"] == "Synthetic skill extra"


def test_synthetic_rows_are_never_scored_in_normal_mode():
    report = bm.run_benchmark(
        bm.load_reference(FIXTURES / "synthetic_reference.jsonl"),
        bm.load_predictions(FIXTURES / "synthetic_predictions.jsonl"),
    )
    assert report["eligible"] is False
    assert report["metrics"] is None
    assert report["reference_rows_scored"] == 0


# --- Certification rules -----------------------------------------------------

def test_pending_rows_are_counted_but_never_scored():
    report = bm.run_benchmark(
        [ref(status="pending_human_certification", reviewer=None)], [pred()]
    )
    assert report["eligible"] is False
    assert report["metrics"] is None
    assert report["reference_rows_by_status"] == {"pending_human_certification": 1}
    assert "human_certified" in report["reason"]


def test_mixed_rows_score_only_certified_ones():
    rows = [
        ref(rid="R1", requirement="Python"),
        ref(rid="R2", requirement="Java", label="preferred",
            status="pending_human_certification", reviewer=None),
    ]
    report = bm.run_benchmark(rows, [pred("J1", "Python"), pred("J1", "Java", "preferred")])
    assert report["reference_rows_scored"] == 1
    assert report["reference_rows_not_scored"] == 1
    assert report["metrics"]["per_class"]["preferred"]["support"] == 0
    assert report["metrics"]["accuracy"] == 1.0
    assert report["notice"] == "Scores use only human_certified reference rows."


def test_human_certified_row_must_name_a_reviewer():
    with pytest.raises(bm.BenchmarkError, match="reviewer"):
        bm.validate_reference_rows([ref(reviewer=None)])
    with pytest.raises(bm.BenchmarkError, match="reviewer"):
        bm.validate_reference_rows([ref(reviewer="   ")])


def test_synthetic_rows_cannot_be_mixed_with_real_rows():
    with pytest.raises(bm.BenchmarkError, match="Synthetic"):
        bm.validate_reference_rows([ref(status="synthetic_fixture"), ref(rid="R2")])


@pytest.mark.parametrize(
    "row, message",
    [
        (ref(label="required"), "reference_label"),
        (ref(status="verified"), "certification_status"),
    ],
)
def test_invalid_label_or_status_rejected(row, message):
    with pytest.raises(bm.BenchmarkError, match=message):
        bm.validate_reference_rows([row])


def test_missing_field_and_duplicate_rows_rejected():
    broken = ref()
    del broken["requirement"]
    with pytest.raises(bm.BenchmarkError, match="requirement"):
        bm.validate_reference_rows([broken])
    with pytest.raises(bm.BenchmarkError, match="duplicate"):
        bm.validate_reference_rows([ref(), ref()])


def test_invalid_prediction_label_rejected():
    with pytest.raises(bm.BenchmarkError, match="predicted_label"):
        bm.validate_prediction_rows([pred(label="required")])


# --- Matching rules ----------------------------------------------------------

def test_similar_but_different_names_are_not_matched_without_a_mapping():
    rows = [ref(requirement="Python programming")]
    report = bm.run_benchmark(rows, [pred(requirement="Python")])
    assert report["matching"]["no_prediction"] == 1
    assert report["matching"]["unmatched_predictions"] == 1


def test_explicit_mapping_links_differently_worded_names(tmp_path):
    mapping_file = tmp_path / "map.json"
    mapping_file.write_text(json.dumps({"mappings": [
        {"requirement_id": "R1", "predicted_names": ["Python"]}]}), encoding="utf-8")
    report = bm.run_benchmark(
        [ref(requirement="Python programming")], [pred(requirement="Python")],
        bm.load_mapping(mapping_file),
    )
    assert report["matching"]["matched"] == 1
    assert report["matching"]["explicit_mappings_used"] == 1
    assert report["metrics"]["accuracy"] == 1.0


def test_mapping_scoped_to_a_job_does_not_apply_to_other_jobs(tmp_path):
    mapping_file = tmp_path / "map.json"
    mapping_file.write_text(json.dumps({"mappings": [
        {"job_id": "J1", "requirement_id": "R1", "predicted_names": ["Python"]}]}), encoding="utf-8")
    mapping = bm.load_mapping(mapping_file)
    reference = [ref(job="J2", requirement="Python programming")]
    report = bm.run_benchmark(reference, [pred(job="J2", requirement="Python")], mapping)
    assert report["matching"]["no_prediction"] == 1


def test_normalization_is_exact_not_fuzzy():
    assert bm.normalize_name("  PYTHON ") == bm.normalize_name("python")
    assert bm.normalize_name("C++") != bm.normalize_name("C")
    assert bm.normalize_name("REST APIs") != bm.normalize_name("REST")


def test_invalid_mapping_file_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"mappings": [{"requirement_id": "R1"}]}), encoding="utf-8")
    with pytest.raises(bm.BenchmarkError):
        bm.load_mapping(bad)


# --- Edge cases in metrics ---------------------------------------------------

def test_missing_predictions_count_as_not_mentioned_and_are_visible():
    report = bm.run_benchmark([ref()], [])
    m = report["metrics"]
    assert report["matching"]["no_prediction"] == 1
    assert m["per_class"]["mandatory"]["recall"] == 0.0
    assert m["per_class"]["mandatory"]["precision"] is None
    assert m["confusion_matrix"]["mandatory"] == {"not_mentioned": 1}
    assert report["scoring_rules"]["no_prediction_counts_as"] == "not_mentioned"


def test_empty_reference_classes_are_null_and_excluded_from_macro_f1():
    report = bm.run_benchmark([ref()], [pred()])
    m = report["metrics"]
    assert m["per_class"]["preferred"]["support"] == 0
    assert m["per_class"]["preferred"]["recall"] is None
    assert m["per_class"]["preferred"]["f1"] is None
    assert m["macro_f1_classes_included"] == ["mandatory"]
    assert m["macro_f1"] == 1.0


def test_unmatched_predictions_are_reported_not_scored():
    report = bm.run_benchmark([ref()], [pred(), pred(requirement="Extra skill")])
    assert report["matching"]["unmatched_predictions"] == 1
    assert report["metrics"]["per_class"]["mandatory"]["false_positives"] == 0


def test_conflicting_predictions_count_as_wrong():
    report = bm.run_benchmark([ref()], [pred(), pred(label="preferred")])
    assert report["matching"]["conflicting_predictions"] == 1
    assert report["metrics"]["accuracy"] == 0.0
    assert report["metrics"]["per_class"]["mandatory"]["false_negatives"] == 1
    assert report["metrics"]["per_class"]["preferred"]["false_positives"] == 0


# --- Conversion and command line ---------------------------------------------

def test_predictions_extracted_from_gemini_analysis_record():
    record = {"analyses": [{"job_id": 7, "analysis": {
        "mandatory_skills": [{"skill": "Python", "evidence": "e1"}],
        "preferred_skills": [{"skill": "AWS", "evidence": "e2"}],
    }}]}
    rows = bm.predictions_from_gemini_analysis(record)
    assert [(r["job_id"], r["requirement"], r["predicted_label"]) for r in rows] == [
        (7, "Python", "mandatory"), (7, "AWS", "preferred")]
    with pytest.raises(bm.BenchmarkError):
        bm.predictions_from_gemini_analysis({"nope": 1})


def test_cli_score_writes_report_and_pending_only_gives_no_scores(tmp_path, capsys):
    reference = write_jsonl(tmp_path / "ref.jsonl",
                            [ref(status="pending_human_certification", reviewer=None)])
    predictions = write_jsonl(tmp_path / "pred.jsonl", [pred()])
    out = tmp_path / "report.json"

    code = bm.main(["score", "--reference", str(reference),
                    "--predictions", str(predictions), "--output", str(out)])

    report = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    assert report["eligible"] is False and report["metrics"] is None


def test_cli_reports_invalid_input_with_exit_code_2(tmp_path, capsys):
    reference = write_jsonl(tmp_path / "ref.jsonl", [ref(label="nonsense")])
    predictions = write_jsonl(tmp_path / "pred.jsonl", [pred()])
    code = bm.main(["score", "--reference", str(reference), "--predictions", str(predictions)])
    assert code == 2
    assert "reference_label" in capsys.readouterr().err


def test_cli_extract_roundtrip(tmp_path):
    source = tmp_path / "gemini.json"
    source.write_text(json.dumps({"analyses": [{"job_id": 1, "analysis": {
        "mandatory_skills": [{"skill": "Python", "evidence": "e"}], "preferred_skills": []}}]}),
        encoding="utf-8")
    out = tmp_path / "pred.jsonl"
    assert bm.main(["extract", "--gemini-analysis", str(source), "--output", str(out)]) == 0
    assert bm.load_predictions(out)[0]["requirement"] == "Python"


def test_benchmark_module_has_no_network_imports():
    source = Path(bm.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+(httpx2?|requests|socket|urllib|aiohttp)\b",
                         source, re.MULTILINE)
