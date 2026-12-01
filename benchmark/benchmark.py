"""Offline benchmark: compare Gemini predictions with reviewed reference labels.

This module makes NO network calls and never touches the Actor. It reads local
files only.

Honesty rules enforced in code:
  * Only rows with certification_status == "human_certified" are scored. Rows
    that are "pending_human_certification" are counted but never scored.
  * A "human_certified" row must name a ``reviewer`` (guards against labels
    that were machine-generated and relabelled).
  * The ``synthetic_fixture`` status exists only for the unit-test fixture. It
    is scored only when ``allow_synthetic=True``, is never mixed with real
    rows, and the report is then stamped as NOT project performance.
  * No score is produced when there are no eligible rows.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

LABELS = ("mandatory", "preferred", "not_mentioned", "ambiguous")
PREDICTION_LABELS = LABELS
STATUS_PENDING = "pending_human_certification"
STATUS_CERTIFIED = "human_certified"
STATUS_SYNTHETIC = "synthetic_fixture"
STATUSES = (STATUS_PENDING, STATUS_CERTIFIED, STATUS_SYNTHETIC)

REFERENCE_REQUIRED = (
    "job_id",
    "requirement_id",
    "requirement",
    "reference_label",
    "evidence_quote",
)

# How a reference row with no matching prediction is scored. Documented in the
# README: Gemini not emitting a requirement means it treated it as "not a
# requirement", i.e. predicted "not_mentioned".
NO_PREDICTION_COUNTS_AS = "not_mentioned"


class BenchmarkError(ValueError):
    """Invalid benchmark input (bad label, status, duplicate row, ...)."""


def row_status(row: dict) -> str | None:
    """Certification status of a reference row.

    ``certification_status`` is the field name; ``review_status`` is accepted as
    an older alias. If both are present they must agree.
    """
    new, old = row.get("certification_status"), row.get("review_status")
    if new is not None and old is not None and new != old:
        raise BenchmarkError(
            "Row has conflicting 'certification_status' and 'review_status'."
        )
    return new if new is not None else old


def normalize_name(text: str) -> str:
    """Casefold, strip punctuation and collapse whitespace. Exact-match key.

    Deliberately NOT fuzzy: 'Python' and 'Python programming' stay different
    unless an explicit mapping says otherwise.
    """
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = re.sub(r"[^\w+#./]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# --- Loading ----------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise BenchmarkError(f"{path}:{number}: invalid JSON ({error.msg}).") from error
            if not isinstance(row, dict):
                raise BenchmarkError(f"{path}:{number}: each line must be a JSON object.")
            rows.append(row)
    return rows


def validate_reference_rows(rows: list[dict]) -> list[dict]:
    seen: set[tuple[str, str]] = set()
    statuses = set()

    for index, row in enumerate(rows, 1):
        where = f"reference row {index}"
        for field in REFERENCE_REQUIRED:
            if field not in row or row[field] is None or str(row[field]).strip() == "":
                if field == "evidence_quote" and row.get("reference_label") == "not_mentioned":
                    continue  # a requirement absent from the job has no quote
                raise BenchmarkError(f"{where}: missing '{field}'.")
        if row["reference_label"] not in LABELS:
            raise BenchmarkError(
                f"{where}: reference_label '{row['reference_label']}' must be one of {LABELS}."
            )
        status = row_status(row)
        if status is None:
            raise BenchmarkError(f"{where}: missing 'certification_status'.")
        if status not in STATUSES:
            raise BenchmarkError(
                f"{where}: certification_status '{status}' must be one of {STATUSES}. "
                "An annotation status such as 'Labeled' or 'Reviewed' is not a certification."
            )
        if status == STATUS_CERTIFIED and not str(row.get("reviewer", "")).strip():
            raise BenchmarkError(
                f"{where}: a human_certified row must name the human 'reviewer'."
            )
        key = (str(row["job_id"]), str(row["requirement_id"]))
        if key in seen:
            raise BenchmarkError(f"{where}: duplicate (job_id, requirement_id) {key}.")
        seen.add(key)
        statuses.add(status)

    if STATUS_SYNTHETIC in statuses and len(statuses) > 1:
        raise BenchmarkError("Synthetic fixture rows must not be mixed with real reference rows.")

    return rows


def load_reference(path: str | Path) -> list[dict]:
    return validate_reference_rows(_read_jsonl(Path(path)))


def validate_prediction_rows(rows: list[dict]) -> list[dict]:
    for index, row in enumerate(rows, 1):
        where = f"prediction row {index}"
        for field in ("job_id", "requirement", "predicted_label"):
            if field not in row or str(row[field]).strip() == "":
                raise BenchmarkError(f"{where}: missing '{field}'.")
        if row["predicted_label"] not in PREDICTION_LABELS:
            raise BenchmarkError(
                f"{where}: predicted_label '{row['predicted_label']}' must be one of {PREDICTION_LABELS}."
            )
    return rows


def load_predictions(path: str | Path) -> list[dict]:
    return validate_prediction_rows(_read_jsonl(Path(path)))


def load_mapping(path: str | Path | None) -> dict:
    """Explicit equivalences: {"mappings": [{"requirement_id", "predicted_names": [...], "job_id"?}]}."""
    if path is None:
        return {}
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    entries = data.get("mappings") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise BenchmarkError("Mapping file must be an object with a 'mappings' list.")

    mapping: dict[tuple[str | None, str], set[str]] = {}
    for index, entry in enumerate(entries, 1):
        names = entry.get("predicted_names") if isinstance(entry, dict) else None
        if (
            not isinstance(entry, dict)
            or not str(entry.get("requirement_id", "")).strip()
            or not isinstance(names, list)
            or not names
        ):
            raise BenchmarkError(
                f"mapping {index}: needs 'requirement_id' and a non-empty 'predicted_names' list."
            )
        job = str(entry["job_id"]) if entry.get("job_id") is not None else None
        mapping.setdefault((job, str(entry["requirement_id"])), set()).update(
            normalize_name(n) for n in names
        )
    return mapping


def predictions_from_gemini_analysis(report: dict) -> list[dict]:
    """Convert a saved GEMINI_ANALYSIS record into prediction rows."""
    analyses = report.get("analyses") if isinstance(report, dict) else None
    if not isinstance(analyses, list):
        raise BenchmarkError("Expected a GEMINI_ANALYSIS object with an 'analyses' list.")

    rows = []
    for entry in analyses:
        analysis = entry.get("analysis", {})
        for field, label in (("mandatory_skills", "mandatory"), ("preferred_skills", "preferred")):
            for item in analysis.get(field, []) or []:
                rows.append(
                    {
                        "job_id": entry.get("job_id"),
                        "requirement": item.get("skill", ""),
                        "predicted_label": label,
                        "evidence": item.get("evidence", ""),
                    }
                )
    return rows


# --- Matching and scoring ----------------------------------------------------

def match_predictions(reference: list[dict], predictions: list[dict], mapping: dict) -> dict:
    """Pair reference rows with predictions by exact normalized name or explicit mapping."""
    by_job: dict[str, list[dict]] = {}
    for prediction in predictions:
        by_job.setdefault(str(prediction["job_id"]), []).append(prediction)

    matched_prediction_ids: set[int] = set()
    results = []

    for row in reference:
        job = str(row["job_id"])
        rid = str(row["requirement_id"])
        accepted = {normalize_name(row["requirement"])}
        mapped = mapping.get((job, rid), set()) | mapping.get((None, rid), set())
        accepted |= mapped

        hits = [
            p for p in by_job.get(job, []) if normalize_name(p["requirement"]) in accepted
        ]
        for p in hits:
            matched_prediction_ids.add(id(p))

        labels = {p["predicted_label"] for p in hits}
        if not hits:
            outcome, effective = "no_prediction", NO_PREDICTION_COUNTS_AS
        elif len(labels) > 1:
            outcome, effective = "conflicting_predictions", None
        else:
            outcome, effective = "matched", labels.pop()

        results.append(
            {
                "job_id": row["job_id"],
                "requirement_id": row["requirement_id"],
                "reference_label": row["reference_label"],
                "certification_status": row_status(row),
                "outcome": outcome,
                "effective_prediction": effective,
                "used_explicit_mapping": bool(mapped) and bool(hits),
            }
        )

    unmatched = [p for p in predictions if id(p) not in matched_prediction_ids]
    return {"rows": results, "unmatched_predictions": unmatched}


def _ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def compute_metrics(scored_rows: list[dict]) -> dict:
    """Per-class precision/recall/F1 plus accuracy and macro-F1.

    Definitions (c = a class):
      TP = reference c, predicted c
      FP = predicted c, reference not c
      FN = reference c, not predicted c  (includes conflicting predictions)
      precision = TP/(TP+FP)  -> null when the class was never predicted
      recall    = TP/(TP+FN)  -> null when the class has no reference rows
      F1        = 2TP/(2TP+FP+FN) -> null when the denominator is 0
      accuracy  = correct rows / all scored rows (conflicts count as wrong)
      macro_f1  = mean F1 over classes with reference support > 0
    """
    confusion = {ref: Counter() for ref in LABELS}
    for row in scored_rows:
        predicted = row["effective_prediction"] or "conflicting"
        confusion[row["reference_label"]][predicted] += 1

    per_class = {}
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(count for pred, count in confusion[label].items() if pred != label)
        support = sum(confusion[label].values())
        per_class[label] = {
            "support": support,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        }

    included = [l for l in LABELS if per_class[l]["support"] > 0]
    f1_values = [per_class[l]["f1"] for l in included if per_class[l]["f1"] is not None]
    correct = sum(confusion[l][l] for l in LABELS)
    total = len(scored_rows)

    return {
        "per_class": per_class,
        "accuracy": _ratio(correct, total),
        "macro_f1": round(sum(f1_values) / len(f1_values), 4) if f1_values else None,
        "macro_f1_classes_included": included,
        "confusion_matrix": {ref: dict(counts) for ref, counts in confusion.items()},
    }


def run_benchmark(
    reference: list[dict],
    predictions: list[dict],
    mapping: dict | None = None,
    allow_synthetic: bool = False,
) -> dict:
    """Compare predictions with reference labels. Offline and deterministic."""
    mapping = mapping or {}
    status_counts = Counter(row_status(row) for row in reference)

    eligible_status = STATUS_SYNTHETIC if allow_synthetic else STATUS_CERTIFIED
    eligible = [r for r in reference if row_status(r) == eligible_status]

    report = {
        "synthetic_fixture": bool(allow_synthetic),
        "notice": (
            "SYNTHETIC TEST FIXTURE - these numbers verify the metric code only "
            "and are NOT project performance."
            if allow_synthetic
            else "Scores use only human_certified reference rows."
        ),
        "reference_rows_total": len(reference),
        "reference_rows_by_status": dict(status_counts),
        "reference_rows_scored": len(eligible),
        "reference_rows_not_scored": len(reference) - len(eligible),
        "scoring_rules": {
            "matching": "exact normalized name or explicit mapping; no fuzzy matching",
            "no_prediction_counts_as": NO_PREDICTION_COUNTS_AS,
            "unmatched_predictions": "reported, not scored (the reference is not exhaustive)",
        },
    }

    if not eligible:
        report.update(
            eligible=False,
            reason=(
                "No eligible reference rows: scores are only computed from "
                f"'{eligible_status}' rows."
            ),
            metrics=None,
        )
        return report

    matched = match_predictions(eligible, predictions, mapping)
    rows = matched["rows"]
    outcomes = Counter(r["outcome"] for r in rows)

    report.update(
        eligible=True,
        reason=None,
        metrics=compute_metrics(rows),
        matching={
            "matched": outcomes["matched"],
            "no_prediction": outcomes["no_prediction"],
            "conflicting_predictions": outcomes["conflicting_predictions"],
            "explicit_mappings_used": sum(1 for r in rows if r["used_explicit_mapping"]),
            "unmatched_predictions": len(matched["unmatched_predictions"]),
        },
        unmatched_predictions=[
            {"job_id": p["job_id"], "requirement": p["requirement"], "predicted_label": p["predicted_label"]}
            for p in matched["unmatched_predictions"]
        ],
        per_requirement=rows,
    )
    return report


# --- Command line -----------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline benchmark (no network, no API calls).")
    sub = parser.add_subparsers(dest="command", required=True)

    score = sub.add_parser("score", help="Score predictions against reference labels.")
    score.add_argument("--reference", required=True, help="Reference labels (JSONL).")
    score.add_argument("--predictions", required=True, help="Predictions (JSONL).")
    score.add_argument("--mapping", help="Optional explicit-equivalence mapping (JSON).")
    score.add_argument("--output", help="Write the report JSON here.")
    score.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Score the synthetic test fixture instead of human-certified rows.",
    )

    extract = sub.add_parser("extract", help="Convert a saved GEMINI_ANALYSIS JSON to prediction JSONL.")
    extract.add_argument("--gemini-analysis", required=True, help="Saved GEMINI_ANALYSIS record (JSON).")
    extract.add_argument("--output", required=True, help="Prediction JSONL to write.")

    args = parser.parse_args(argv)

    try:
        if args.command == "extract":
            with open(args.gemini_analysis, encoding="utf-8") as handle:
                rows = predictions_from_gemini_analysis(json.load(handle))
            with open(args.output, "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"Wrote {len(rows)} prediction rows to {args.output}")
            return 0

        report = run_benchmark(
            load_reference(args.reference),
            load_predictions(args.predictions),
            load_mapping(args.mapping),
            allow_synthetic=args.allow_synthetic,
        )
    except (BenchmarkError, OSError, json.JSONDecodeError) as error:
        print(f"Benchmark error: {error}", file=sys.stderr)
        return 2

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text if not args.output else f"Report written to {args.output}")
    if not report["eligible"]:
        print(report["reason"], file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
