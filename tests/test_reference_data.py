"""Source-based regression tests for the committed reference data and the workbook
conversion. Everything here is about the AI-assisted, UNCERTIFIED reference
material; no test claims human certification or measured accuracy."""

import copy
import json
from collections import Counter
from pathlib import Path

import pytest

from benchmark import benchmark as bm
from benchmark import convert_workbook as cw

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "benchmark" / "data"
WORKBOOK = ROOT / "research" / "gitlab_source_requirement_inventory_review.xlsx"

EXPECTED_IDS = (
    [f"AAI-{i:02d}" for i in range(1, 20)]
    + [f"SAI-{i:02d}" for i in range(1, 21)]
    + [f"BEP-{i:02d}" for i in range(1, 9)]
)
NOT_EMITTED = {
    "AAI-01", "AAI-10", "AAI-11", "AAI-12", "AAI-13", "AAI-14",
    "SAI-01", "SAI-12", "BEP-04", "BEP-08",
}
PARTIAL = {"AAI-02", "AAI-16", "SAI-02", "SAI-11", "BEP-02", "BEP-05"}
NON_DIRECT_AUDITED = NOT_EMITTED | PARTIAL  # 16
BASELINE_BY_JOB = {  # direct, partial, not_emitted
    "8940982002": (11, 2, 6),   # Applied AI Engineer
    "8556658002": (16, 2, 2),   # Senior Applied AI Engineer
    "8704363002": (4, 2, 2),    # Backend Engineer (Python)
}
JOBS = {"8940982002": "AAI", "8556658002": "SAI", "8704363002": "BEP"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def inventory():
    return read_jsonl(DATA / "requirement_inventory.jsonl")


@pytest.fixture(scope="module")
def queue():
    return read_jsonl(DATA / "queue_reference_labels.jsonl")


# --- All 47 requirements are retained ----------------------------------------

def test_all_47_inventory_ids_are_retained(inventory):
    assert [r["requirement_id"] for r in inventory] == EXPECTED_IDS
    assert len({r["requirement_id"] for r in inventory}) == 47


def test_inventory_label_and_coverage_counts(inventory):
    assert Counter(r["reference_label"] for r in inventory) == {"mandatory": 35, "preferred": 12}
    assert Counter(r["audited_gemini_coverage"] for r in inventory) == {
        "direct": 31, "partial": 6, "not_emitted": 10}


def test_baseline_per_job_counts(inventory):
    for job, expected in BASELINE_BY_JOB.items():
        counts = Counter(r["audited_gemini_coverage"] for r in inventory if r["job_id"] == job)
        assert (counts["direct"], counts["partial"], counts["not_emitted"]) == expected, job


def test_aai_16_is_partial_with_evidence_url_and_pending_status_preserved(inventory):
    row = next(r for r in inventory if r["requirement_id"] == "AAI-16")
    assert row["audited_gemini_coverage"] == "partial"
    assert row["job_id"] == "8940982002"
    assert row["job_url"] == "https://job-boards.greenhouse.io/gitlab/jobs/8940982002"
    assert row["evidence_quote"].startswith("Background in solutions engineering, solutions architecture")
    assert row["evidence_quote"].endswith("root cause analysis.")  # full original evidence kept
    assert "role-background category" in row["audit_note"]
    assert row["certification_status"] in ("pending_human_certification", "human_certified")


def test_inventory_rows_keep_job_ids_and_evidence(inventory):
    for row in inventory:
        assert JOBS[row["job_id"]] == row["requirement_id"][:3]
        assert row["evidence_quote"].strip(), row["requirement_id"]
        assert row["job_url"].endswith(row["job_id"])
    per_job = Counter(r["job_id"] for r in inventory)
    assert per_job == {"8940982002": 19, "8556658002": 20, "8704363002": 8}


def test_the_16_non_direct_requirements_are_exactly_the_audited_ones(inventory):
    non_direct = {r["requirement_id"] for r in inventory if r["audited_gemini_coverage"] != "direct"}
    assert non_direct == NON_DIRECT_AUDITED
    assert len(non_direct) == 16
    partial = {r["requirement_id"] for r in inventory if r["audited_gemini_coverage"] == "partial"}
    assert partial == PARTIAL
    not_emitted = {r["requirement_id"] for r in inventory if r["audited_gemini_coverage"] == "not_emitted"}
    assert not_emitted == NOT_EMITTED


# --- The 20 reference labels -------------------------------------------------

def test_queue_has_20_labels_with_expected_distribution(queue):
    assert [r["requirement_id"] for r in queue] == [f"Q{i:02d}" for i in range(1, 21)]
    assert Counter(r["reference_label"] for r in queue) == {
        "mandatory": 12, "preferred": 4, "not_mentioned": 4}


def test_queue_links_to_inventory_are_consistent(queue, inventory):
    by_id = {r["requirement_id"]: r for r in inventory}
    linked = [r for r in queue if r["inventory_requirement_id"]]
    assert len(linked) == 16  # every non-negative item
    for row in linked:
        target = by_id[row["inventory_requirement_id"]]
        assert target["job_id"] == row["job_id"]
        assert target["reference_label"] == row["reference_label"]
        assert row["evidence_quote"].split()[0] in target["evidence_quote"]


def test_negative_controls_carry_no_fake_quote(queue):
    for row in (r for r in queue if r["reference_label"] == "not_mentioned"):
        assert row["evidence_quote"] == ""
        assert row["rationale"]
        assert row["inventory_requirement_id"] is None


# --- Certification is protected ----------------------------------------------

def test_every_committed_reference_row_is_certified_only_with_a_named_reviewer(inventory, queue):
    for row in inventory + queue:
        if row["certification_status"] == "human_certified":
            assert str(row.get("reviewer", "")).strip(), row["requirement_id"]
        else:
            assert row["certification_status"] == "pending_human_certification"
            assert "reviewer" not in row
    assert {r["reviewer"] for r in inventory + queue if r["certification_status"] == "human_certified"} <= {"charan"}


def test_committed_reference_data_loads_and_is_scorable_only_because_rows_are_certified_with_a_reviewer():
    for name in ("requirement_inventory.jsonl", "queue_reference_labels.jsonl"):
        reference = bm.load_reference(DATA / name)
        report = bm.run_benchmark(reference, [])
        assert report["reference_rows_by_status"] == {"human_certified": len(reference)}
        assert report["reference_rows_scored"] == len(reference)


def test_the_same_data_without_certification_or_reviewer_is_still_refused_and_unscored(inventory):
    stripped = copy.deepcopy(inventory)
    for row in stripped:
        row.pop("reviewer", None)
    with pytest.raises(bm.BenchmarkError, match="reviewer"):
        bm.validate_reference_rows(stripped)
    pending = copy.deepcopy(inventory)
    for row in pending:
        row.pop("reviewer", None)
        row["certification_status"] = "pending_human_certification"
    report = bm.run_benchmark(bm.validate_reference_rows(pending), [])
    assert report["eligible"] is False and report["metrics"] is None and report["reference_rows_scored"] == 0


def test_uncertified_labels_cannot_produce_metrics_even_with_perfect_predictions(inventory):
    pending = copy.deepcopy(inventory)
    for row in pending:
        row.pop("reviewer", None)
        row["certification_status"] = "pending_human_certification"
    reference = bm.validate_reference_rows(pending)
    predictions = [
        {"job_id": r["job_id"], "requirement": r["requirement"], "predicted_label": r["reference_label"]}
        for r in reference
    ]
    report = bm.run_benchmark(reference, predictions)
    assert report["metrics"] is None and report["eligible"] is False
    assert "human_certified" in report["reason"]


@pytest.mark.parametrize("status", ["Labeled", "labeled", "Completed", "Reviewed", "Certified",
                                    "AI-assisted source review; pending human certification"])
def test_completed_annotation_status_is_not_accepted_as_certification(status):
    row = {"job_id": "1", "requirement_id": "R1", "requirement": "x", "reference_label": "mandatory",
           "evidence_quote": "q", "certification_status": status}
    with pytest.raises(bm.BenchmarkError, match="not a certification|must be one of"):
        bm.validate_reference_rows([row])


def test_human_certified_requires_a_named_reviewer():
    row = {"job_id": "1", "requirement_id": "R1", "requirement": "x", "reference_label": "mandatory",
           "evidence_quote": "q", "certification_status": "human_certified"}
    with pytest.raises(bm.BenchmarkError, match="reviewer"):
        bm.validate_reference_rows([row])
    row["reviewer"] = "A. Reviewer"
    assert bm.validate_reference_rows([row])


def test_conflicting_status_fields_are_rejected():
    row = {"job_id": "1", "requirement_id": "R1", "requirement": "x", "reference_label": "mandatory",
           "evidence_quote": "q", "certification_status": "pending_human_certification",
           "review_status": "human_certified", "reviewer": "x"}
    with pytest.raises(bm.BenchmarkError, match="conflicting"):
        bm.validate_reference_rows([row])


# --- Converter: never infers certification -----------------------------------

def inv_row(rid="AAI-01", status="AI-assisted source review; pending human certification", **kw):
    row = {
        "Requirement ID": rid, "Job Title": "T", "Job ID": "1",
        "Source-Derived Requirement / Capability": "Req", "Requirement Group": "G",
        "Reference Label": "Mandatory", "Source Section": "S", "Exact Source Evidence": "evidence text",
        "Gemini Coverage": "Direct", "Gemini Output / Mapping": "m", "Audit Note": "n",
        "Source Job URL": "u", "Certification Status": status,
    }
    row.update(kw)
    return row


def queue_row(item=1, label="Mandatory", annotation="Labeled", certification="pending_human_certification", **kw):
    row = {
        "Item ID": item, "Job Title": "T", "Job ID": "1", "Candidate Skill / Requirement": "Req",
        "Source Section": "S", "Source Excerpt / Absence Check": "ex", "Source Job URL": "u",
        "Independent Reference Label": label, "Reviewer Evidence / Rationale": "evidence text",
        "Reviewer Notes": "n", "Annotation Status": annotation, "Certification Status": certification,
    }
    row.update(kw)
    return row


@pytest.mark.parametrize("annotation", ["Labeled", "Completed", "Reviewed", "Certified", "Done"])
def test_converter_ignores_annotation_status_and_always_writes_pending(annotation):
    inventory = cw.convert_inventory([inv_row()])
    rows = cw.convert_queue([queue_row(annotation=annotation)], inventory)
    assert rows[0]["certification_status"] == "pending_human_certification"
    assert rows[0]["annotation_status"] == annotation
    assert inventory[0]["certification_status"] == "pending_human_certification"


def test_converter_refuses_a_workbook_that_claims_certification():
    with pytest.raises(cw.ConversionError, match="never imports certification"):
        cw.convert_queue([queue_row(certification="human_certified")], [])
    with pytest.raises(cw.ConversionError, match="never imports certification"):
        cw.convert_inventory([inv_row(status="human_certified")])


def test_converter_rejects_duplicates_unknown_labels_and_unknown_coverage():
    with pytest.raises(cw.ConversionError, match="duplicate"):
        cw.convert_inventory([inv_row("A-1"), inv_row("A-1")])
    with pytest.raises(cw.ConversionError, match="label"):
        cw.convert_inventory([inv_row(**{"Reference Label": "Required"})])
    with pytest.raises(cw.ConversionError, match="coverage"):
        cw.convert_inventory([inv_row(**{"Gemini Coverage": "Maybe"})])


def test_converter_links_queue_to_inventory_only_when_unambiguous():
    inventory = cw.convert_inventory([
        inv_row("A-1", **{"Exact Source Evidence": "Strong Python skills and SQL knowledge"}),
        inv_row("A-2", **{"Exact Source Evidence": "Strong Python skills and SQL knowledge, plus more"}),
    ])
    ambiguous = cw.convert_queue([queue_row(**{"Reviewer Evidence / Rationale": "Strong Python skills"})], inventory)
    assert ambiguous[0]["inventory_requirement_id"] is None  # two rows contain it
    unique = cw.convert_queue([queue_row(**{"Reviewer Evidence / Rationale": "plus more"})], inventory)
    assert unique[0]["inventory_requirement_id"] == "A-2"


# --- Workbook checks (skipped, with a reason, when the local file is absent) --

try:
    import openpyxl
except ImportError:  # development-only dependency
    openpyxl = None

needs_workbook = pytest.mark.skipif(
    openpyxl is None or not WORKBOOK.exists(),
    reason="needs openpyxl and the local-only research/ workbook (absent in this checkout)",
)


def _open_workbook(tmp_dir, data_only=False):
    """Open a temporary COPY, so a workbook that is open in Excel can still be read."""
    import shutil

    copy = Path(tmp_dir) / "workbook_copy.xlsx"
    try:
        shutil.copyfile(WORKBOOK, copy)
    except PermissionError:
        pytest.skip("the workbook is exclusively locked by another program; close it to run these tests")
    return openpyxl.load_workbook(copy, data_only=data_only)


@pytest.fixture(scope="module")
def wb(tmp_path_factory):
    return _open_workbook(tmp_path_factory.mktemp("wb"))


@needs_workbook
def test_workbook_inventory_still_has_all_47_unique_ids(wb):
    rows = [r for r in wb["Requirement Inventory"].iter_rows(min_row=2, values_only=True) if r[0]]
    assert [r[0] for r in rows] == EXPECTED_IDS
    assert Counter(r[5] for r in rows) == {"Mandatory": 35, "Preferred / plus": 12}
    assert Counter(r[8] for r in rows) == {"Direct": 31, "Partial": 6, "Not emitted": 10}
    aai16 = next(r for r in rows if r[0] == "AAI-16")
    assert aai16[8] == "Partial" and "role-background category" in aai16[10]


@needs_workbook
def test_workbook_omissions_sheet_accounts_for_all_16_non_direct_requirements(wb):
    rows = [r for r in wb["Potential Omissions"].iter_rows(min_row=11, values_only=True) if r[0]]
    assert len(rows) == 16
    assert {r[9] for r in rows} == NON_DIRECT_AUDITED
    inv = {r[0]: r for r in wb["Requirement Inventory"].iter_rows(min_row=2, values_only=True) if r[0]}
    for r in rows:
        source = inv[r[9]]
        assert str(r[0]) == str(source[2])          # job id preserved
        assert r[5] == source[7]                    # full evidence preserved
        assert source[8] != "Direct"
    assert "16 review candidates" in wb["Potential Omissions"]["A1"].value
    assert wb["Potential Omissions"]["B5"].value == "16" and wb["Potential Omissions"]["B7"].value == "6"


@needs_workbook
def test_workbook_static_text_agrees_with_the_31_6_10_baseline_and_logs_the_change(wb):
    progress = wb["Progress"]
    assert (progress["B21"].value, progress["B22"].value, progress["B23"].value) == (31, 6, 10)
    assert wb["Model Output Audit"]["B7"].value.startswith("31 direct; 6 partial; 10 not emitted")
    assert "all 16 non-direct" in wb["Read Me"]["B28"].value
    log = {r[0]: r[1] for r in wb["Change Log"].iter_rows(values_only=True) if r[0]}
    assert "Direct -> Partial" in log["AAI-16 reclassified"]
    assert "31 Direct / 6 Partial / 10 Not emitted" in log["Coverage baseline"]
    assert "pending_human_certification" in log["Certification"]
    assert "ONLY classification change is AAI-16" in log["NOT changed"]


@needs_workbook
def test_workbook_certification_wording_and_columns(wb):
    queue = wb["Annotation Queue"]
    header = [c.value for c in queue[1]]
    assert header[-3:] == ["Annotation Status", "Certification Status", "Human Reviewer (required to certify)"]
    assert {queue[f"L{r}"].value for r in range(2, 22)} == {"pending_human_certification"}
    assert {queue[f"K{r}"].value for r in range(2, 22)} == {"Labeled"}
    progress = wb["Progress"]
    assert "NOT human-certified" in progress["A5"].value
    assert progress["A6"].value != "Pending review"
    assert progress["A9"].value == "Human-certified labels"
    assert "0 are human-certified" in wb["Read Me"]["B23"].value


@needs_workbook
def test_committed_jsonl_matches_a_fresh_conversion_of_the_workbook(inventory, queue, tmp_path):
    wb_data = _open_workbook(tmp_path, data_only=True)
    fresh_inventory = cw.convert_inventory(cw._table(wb_data, "Requirement Inventory", "Requirement ID"))
    fresh_queue = cw.convert_queue(cw._table(wb_data, "Annotation Queue", "Item ID"), fresh_inventory)
    # Certification is applied deliberately in the benchmark data (with a named reviewer), never
    # imported from the workbook, so the comparison covers the label content only.
    applied = {"certification_status", "reviewer", "audit_note", "rationale"}

    def content(rows):
        return [{k: v for k, v in row.items() if k not in applied} for row in rows]

    assert content(fresh_inventory) == content(inventory)
    assert content(fresh_queue) == content(queue)
