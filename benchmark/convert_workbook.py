"""Convert the research workbook into benchmark JSONL (offline, local files only).

CERTIFICATION IS NEVER INFERRED. Every row written by this tool gets
``certification_status = "pending_human_certification"`` no matter what the
workbook's annotation columns say ("Labeled", "Completed", "Reviewed", ...).
A workbook that already claims ``human_certified`` is refused: certification
must be applied deliberately, with a named reviewer, in the benchmark data
file itself - not by a converter.

Requires ``openpyxl`` (development dependency only; not used by the Actor).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PENDING = "pending_human_certification"
CERTIFIED_VALUES = {"human_certified", "certified", "human certified"}

LABEL_MAP = {
    "mandatory": "mandatory",
    "preferred / plus": "preferred",
    "preferred": "preferred",
    "not mentioned": "not_mentioned",
    "ambiguous / unclear": "ambiguous",
    "ambiguous": "ambiguous",
}
COVERAGE_MAP = {"direct": "direct", "partial": "partial", "not emitted": "not_emitted"}

INVENTORY_SOURCE = "gitlab_source_requirement_inventory_review.xlsx (Requirement Inventory)"
QUEUE_SOURCE = "gitlab_source_requirement_inventory_review.xlsx (Annotation Queue)"


class ConversionError(ValueError):
    """The workbook content is inconsistent or claims certification."""


def _label(value: object, where: str) -> str:
    key = str(value or "").strip().casefold()
    if key not in LABEL_MAP:
        raise ConversionError(f"{where}: unknown reference label {value!r}.")
    return LABEL_MAP[key]


def _check_not_certified(value: object, where: str) -> None:
    if str(value or "").strip().casefold() in CERTIFIED_VALUES:
        raise ConversionError(
            f"{where}: workbook claims human certification. This converter never "
            "imports certification; certify rows in the JSONL with a named reviewer."
        )


def _norm(text: object) -> str:
    return " ".join(str(text or "").split()).casefold()


def convert_inventory(rows: list[dict]) -> list[dict]:
    """Requirement Inventory rows -> benchmark rows (all 47 kept, order preserved)."""
    out, seen = [], set()
    for row in rows:
        rid = str(row["Requirement ID"]).strip()
        where = f"inventory {rid}"
        if rid in seen:
            raise ConversionError(f"{where}: duplicate requirement ID.")
        seen.add(rid)
        _check_not_certified(row.get("Certification Status"), where)
        coverage = str(row["Gemini Coverage"]).strip().casefold()
        if coverage not in COVERAGE_MAP:
            raise ConversionError(f"{where}: unknown Gemini coverage {row['Gemini Coverage']!r}.")
        out.append(
            {
                "job_id": str(row["Job ID"]).strip(),
                "requirement_id": rid,
                "requirement": str(row["Source-Derived Requirement / Capability"]).strip(),
                "reference_label": _label(row["Reference Label"], where),
                "evidence_quote": str(row["Exact Source Evidence"] or ""),
                "certification_status": PENDING,
                "job_title": str(row["Job Title"]).strip(),
                "job_url": str(row["Source Job URL"] or ""),
                "source_section": str(row["Source Section"] or ""),
                "requirement_group": str(row["Requirement Group"] or ""),
                # Descriptive audit of ONE saved Gemini run, made by an AI-assisted
                # review. It is not a certified label and not an accuracy figure.
                "audited_gemini_coverage": COVERAGE_MAP[coverage],
                "audited_gemini_mapping": str(row.get("Gemini Output / Mapping") or ""),
                "audit_note": str(row.get("Audit Note") or ""),
                "source": INVENTORY_SOURCE,
            }
        )
    return out


def convert_queue(rows: list[dict], inventory: list[dict]) -> list[dict]:
    """Annotation Queue rows -> benchmark rows (all 20 kept)."""
    out = []
    for row in rows:
        item = int(str(row["Item ID"]).strip())
        rid = f"Q{item:02d}"
        where = f"queue {rid}"
        # Only the CERTIFICATION column is checked for claims; the annotation
        # status ("Labeled") is deliberately ignored for certification purposes.
        _check_not_certified(row.get("Certification Status"), where)
        label = _label(row["Independent Reference Label"], where)
        job_id = str(row["Job ID"]).strip()

        evidence = "" if label == "not_mentioned" else str(row["Reviewer Evidence / Rationale"] or "")

        # Link to an inventory row only when its evidence verbatim contains the
        # quote and exactly one row does so: a checkable link, not a guess.
        linked = None
        if evidence:
            hits = [
                inv["requirement_id"]
                for inv in inventory
                if inv["job_id"] == job_id and _norm(evidence) in _norm(inv["evidence_quote"])
            ]
            linked = hits[0] if len(hits) == 1 else None

        out.append(
            {
                "job_id": job_id,
                "requirement_id": rid,
                "requirement": str(row["Candidate Skill / Requirement"]).strip(),
                "reference_label": label,
                "evidence_quote": evidence,
                "certification_status": PENDING,
                "job_title": str(row["Job Title"]).strip(),
                "job_url": str(row["Source Job URL"] or ""),
                "source_section": str(row["Source Section"] or ""),
                "annotation_status": str(row.get("Annotation Status") or row.get("Review Status") or ""),
                "rationale": str(row["Reviewer Evidence / Rationale"] or "") if label == "not_mentioned" else "",
                "reviewer_notes": str(row.get("Reviewer Notes") or ""),
                "inventory_requirement_id": linked,
                "source": QUEUE_SOURCE,
            }
        )
    return out


def extract_baseline_analysis(records: list[dict], company: str = "gitlab") -> dict:
    """Saved Gemini output from a dataset export, in GEMINI_ANALYSIS shape."""
    analyses = [
        {
            "job_id": r["job_id"],
            "job_title": r["title"],
            "job_url": r.get("job_url"),
            "analysis": r["gemini_analysis"],
        }
        for r in records
        if r.get("gemini_analysis")
    ]
    return {
        "_provenance": (
            "Saved Gemini output extracted unchanged from the Actor's dataset export "
            "(build 0.1.3, before category/coverage_review existed). Baseline for the "
            "offline coverage audit; not a quality result."
        ),
        "company": company,
        "model": "gemini-3.5-flash-lite",
        "status": "completed",
        "jobs_analyzed": len(analyses),
        "analyses": analyses,
    }


def _table(workbook, sheet: str, first_header: str) -> list[dict]:
    rows = list(workbook[sheet].iter_rows(values_only=True))
    for index, row in enumerate(rows):
        if row and row[0] == first_header:
            header = [str(c) if c is not None else "" for c in row]
            return [dict(zip(header, r)) for r in rows[index + 1:] if r and r[0] not in (None, "")]
    raise ConversionError(f"Sheet {sheet!r} has no header starting with {first_header!r}.")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Workbook -> benchmark JSONL (offline).")
    parser.add_argument("--workbook", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--export", help="Dataset export JSON to extract the baseline Gemini analysis from.")
    args = parser.parse_args(argv)

    try:
        import openpyxl
    except ImportError:
        print("openpyxl is required: pip install -r requirements-dev.txt", file=sys.stderr)
        return 2

    try:
        wb = openpyxl.load_workbook(args.workbook, data_only=True)
        inventory = convert_inventory(_table(wb, "Requirement Inventory", "Requirement ID"))
        queue = convert_queue(_table(wb, "Annotation Queue", "Item ID"), inventory)
    except ConversionError as error:
        print(f"Conversion error: {error}", file=sys.stderr)
        return 2

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "requirement_inventory.jsonl", inventory)
    _write_jsonl(out / "queue_reference_labels.jsonl", queue)
    print(f"Wrote {len(inventory)} inventory rows and {len(queue)} queue rows to {out} "
          f"(all {PENDING}).")

    if args.export:
        records = json.loads(Path(args.export).read_text(encoding="utf-8"))
        baseline = extract_baseline_analysis(records)
        (out / "baseline_gemini_analysis.json").write_text(
            json.dumps(baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote baseline analysis for {baseline['jobs_analyzed']} jobs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
