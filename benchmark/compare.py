"""Offline before-versus-after comparison of two Gemini analyses.

Compares a NEW saved analysis with the saved baseline against the 47-item
requirement inventory, using the same matching rules as ``benchmark.coverage``.

What it is and is not:
  * a descriptive coverage comparison - it lists which requirements moved
    between statuses, which new Gemini items appeared, and which warnings the
    new coverage review raised;
  * NOT an accuracy score: no precision, recall, F1 or accuracy is computed, and
    the inventory labels are AI-assisted and pending human certification;
  * it never edits a Gemini result, never accepts Gemini's self-review as
    correct, and never forces the new report to look better or worse;
  * offline: it only reads local files.

    python -m benchmark.compare --new-analysis GEMINI_ANALYSIS.json \\
        --export research/source/dataset_ai-job-market-intelligence_*.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .coverage import (
    certification_notice,
    CoverageError,
    STATUSES,
    _gemini_items,
    audit_coverage,
    contains_evidence,
    evidence_relation,
    load_analysis,
    load_inventory,
    load_mappings,
    normalize_evidence,
    normalize_text,
)

DEFAULT_INVENTORY = "benchmark/data/requirement_inventory.jsonl"
DEFAULT_BASELINE = "benchmark/data/baseline_gemini_analysis.json"
DEFAULT_MAPPING = "benchmark/data/coverage_mappings_gitlab_baseline.json"

# Higher is better coverage. 'uncertain' is deliberately not ranked: a move to or
# from it is reported for a person to decide, never as an improvement/regression.
RANK = {"not_analyzed": 0, "not_emitted": 1, "partial": 2, "direct": 3}

DISCLAIMER = (
    "Descriptive before-versus-after coverage comparison. It is NOT an accuracy "
    "score: this tool computes no precision, recall, F1 or accuracy (use "
    "benchmark.benchmark for scoring). Gemini results are never modified, and "
    "Gemini's own coverage review is never accepted as correct."
)


def load_descriptions(path: str | Path | None) -> dict[str, dict]:
    """Job records from a dataset export, keyed by job id (for evidence checks)."""
    if path is None:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise CoverageError("--export must be a dataset export (a list of job records).")
    return {str(r["job_id"]): r for r in data if isinstance(r, dict) and "job_id" in r}


def _item_key(job: str, item: dict) -> tuple:
    return (job, item["norm_skill"], item["gemini_label"], normalize_evidence(item["evidence"]))


def _items_by_job(analysis: dict) -> dict[str, list[dict]]:
    out = {}
    for entry in analysis["analyses"]:
        if isinstance(entry, dict) and isinstance(entry.get("analysis"), dict):
            out[str(entry["job_id"])] = _gemini_items(entry["analysis"])
    return out


def _change(baseline: str, new: str) -> str:
    if baseline == new:
        return "unchanged"
    if baseline in RANK and new in RANK:
        return "improved" if RANK[new] > RANK[baseline] else "regressed"
    return "needs_review"


def compare_coverage(
    inventory: list[dict],
    baseline: dict,
    new: dict,
    mappings: dict | None = None,
    descriptions: dict[str, dict] | None = None,
) -> dict:
    mappings = mappings or {}
    descriptions = descriptions or {}

    base_audit = audit_coverage(inventory, baseline, mappings)
    new_audit = audit_coverage(inventory, new, mappings)
    base_rows = {r["requirement_id"]: r for r in base_audit["requirements"]}
    new_rows = {r["requirement_id"]: r for r in new_audit["requirements"]}

    # --- Per-requirement movement -------------------------------------------
    improved, regressed, needs_review, not_comparable = [], [], [], []
    rows = []
    unchanged = 0
    for row in inventory:
        rid = row["requirement_id"]
        b, n = base_rows[rid], new_rows[rid]
        kind = _change(b["status"], n["status"])
        entry = {
            "requirement_id": rid,
            "job_id": str(row["job_id"]),
            "requirement": row["requirement"],
            "baseline_status": b["status"],
            "new_status": n["status"],
            "change": kind,
            "new_matched_items": [m["skill"] for m in n["matched_items"]],
            "new_decided_by": n["decided_by"],
            "new_note": n["note"],
        }
        rows.append(entry)
        if "not_analyzed" in (b["status"], n["status"]) and b["status"] != n["status"]:
            not_comparable.append(entry)
        elif kind == "improved":
            improved.append(entry)
        elif kind == "regressed":
            regressed.append(entry)
        elif kind == "needs_review":
            needs_review.append(entry)
        else:
            unchanged += 1

    # --- New / dropped Gemini items -----------------------------------------
    base_items, new_items = _items_by_job(baseline), _items_by_job(new)
    base_keys = {_item_key(j, i) for j, items in base_items.items() for i in items}
    new_keys = {_item_key(j, i) for j, items in new_items.items() for i in items}

    by_job_reqs: dict[str, list[dict]] = {}
    for row in inventory:
        by_job_reqs.setdefault(str(row["job_id"]), []).append(row)

    added_items = []
    for job, items in sorted(new_items.items()):
        for item in items:
            if _item_key(job, item) in base_keys:
                continue
            # Related by evidence text, or because the audit matched this entry to the
            # requirement (explicit mapping, or one of several entries that together cover it).
            matched_here = {
                r["requirement_id"] for r in new_rows.values()
                if r["job_id"] == job
                and any(m["skill"] == item["skill"] and m["gemini_label"] == item["gemini_label"]
                        for m in r["matched_items"])
            }
            related = [
                r for r in by_job_reqs.get(job, [])
                if r["requirement_id"] in matched_here or evidence_relation(r["evidence_quote"], item["evidence"])
            ]
            record = descriptions.get(job)
            in_source = None
            if record is not None:
                in_source = contains_evidence(
                    record.get("role_description") or record.get("description") or "", item["evidence"]
                )
            added_items.append(
                {
                    "job_id": job,
                    "skill": item["skill"],
                    "gemini_label": item["gemini_label"],
                    "inventory_requirement_ids": [r["requirement_id"] for r in related],
                    "supported_by_inventory": bool(related),
                    "inventory_label_agrees": (
                        all(r["reference_label"] == item["gemini_label"] for r in related) if related else None
                    ),
                    "evidence_found_in_source": in_source,
                }
            )

    dropped_items = [
        {"job_id": j, "skill": i["skill"], "gemini_label": i["gemini_label"]}
        for j, items in sorted(base_items.items())
        for i in items
        if _item_key(j, i) not in new_keys and j in new_items
    ]

    # --- Coverage-review warnings (needs the original job text) -------------
    review_by_job = {}
    evaluation_available = bool(descriptions)
    if evaluation_available:
        from src.evaluation import evaluate_gemini_analysis
        from src.gemini import get_source_text
    for entry in new["analyses"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("analysis"), dict):
            continue
        job = str(entry["job_id"])
        analysis = entry["analysis"]
        review = analysis.get("coverage_review")
        info = {
            "coverage_review_present": isinstance(review, dict),
            "added_after_review": len(review.get("requirements_added_after_review") or [])
            if isinstance(review, dict) and isinstance(review.get("requirements_added_after_review"), list) else 0,
            "unclassified_statements": len(review.get("unclassified_statements") or [])
            if isinstance(review, dict) and isinstance(review.get("unclassified_statements"), list) else 0,
        }
        if evaluation_available and job in descriptions:
            evaluation = evaluate_gemini_analysis(analysis, get_source_text(descriptions[job]))
            info["evaluation_status"] = evaluation["status"]
            info["warnings"] = evaluation["warnings"]
            info["coverage_review_status"] = evaluation["checks"]["coverage_review"].get("status")
        else:
            info["evaluation_status"] = "not_run"
            info["warnings"] = None
            info["coverage_review_status"] = None
            info["evaluation_note"] = "Pass --export (the original job descriptions) to run the evaluator offline."
        review_by_job[job] = info

    inventory_jobs = {str(r["job_id"]) for r in inventory}
    base_jobs, new_jobs = set(base_items), set(new_items)

    def counts(audit):
        return dict(audit["totals"])

    return {
        "report_type": "coverage_before_after",
        "disclaimer": DISCLAIMER,
        "reference_certification_notice": certification_notice(inventory),
        "scores": None,
        "scores_note": "This tool calculates no precision, recall, F1 or accuracy; scoring is done only by benchmark.benchmark, from human_certified rows.",
        "inputs": {
            "baseline": {"company": baseline.get("company"), "model": baseline.get("model"), "jobs": sorted(base_jobs)},
            "new": {"company": new.get("company"), "model": new.get("model"), "jobs": sorted(new_jobs)},
            "inventory_requirements": len(inventory),
        },
        "totals": {
            "baseline": counts(base_audit),
            "new": counts(new_audit),
            "change": {s: new_audit["totals"][s] - base_audit["totals"][s] for s in STATUSES},
        },
        "by_job": {
            job: {"baseline": base_audit["by_job"].get(job), "new": new_audit["by_job"].get(job)}
            for job in sorted(inventory_jobs)
        },
        "changes": {
            "note": "Counts of status changes are descriptive, not accuracy figures.",
            "improved": improved,
            "regressed": regressed,
            "needs_review": needs_review,
            "not_comparable_job_missing": not_comparable,
            "unchanged": unchanged,
        },
        "requirements": rows,
        "new_gemini_items": {
            "count": len(added_items),
            "items": added_items,
            "unsupported_by_inventory": [i for i in added_items if not i["supported_by_inventory"]],
            "label_differs_from_inventory": [i for i in added_items if i["inventory_label_agrees"] is False],
            "evidence_not_found_in_source": [i for i in added_items if i["evidence_found_in_source"] is False],
            "evidence_checked_against_source": evaluation_available,
        },
        "dropped_gemini_items": dropped_items,
        "coverage_review": {
            "by_job": review_by_job,
            "jobs_without_coverage_review": sorted(j for j, v in review_by_job.items() if not v["coverage_review_present"]),
            "warnings_by_job": {j: v["warnings"] for j, v in review_by_job.items() if v["warnings"]},
        },
        "gemini_self_review": new_audit["gemini_self_review"],
        "jobs": {
            "missing_from_baseline": sorted(inventory_jobs - base_jobs),
            "missing_from_new": sorted(inventory_jobs - new_jobs),
            "analysed_but_not_in_inventory": sorted((base_jobs | new_jobs) - inventory_jobs),
        },
    }


def format_summary(report: dict) -> str:
    lines = ["COVERAGE: BEFORE VERSUS AFTER", report["disclaimer"], report["reference_certification_notice"], ""]
    inp = report["inputs"]
    lines.append(f"Baseline: {inp['baseline']['model']} jobs {inp['baseline']['jobs']}")
    lines.append(f"New:      {inp['new']['model']} jobs {inp['new']['jobs']}")
    lines.append(f"Inventory: {inp['inventory_requirements']} requirements")
    lines.append("")
    t = report["totals"]
    lines.append(f"{'':12}" + "".join(f"{s:>14}" for s in STATUSES))
    for name in ("baseline", "new", "change"):
        lines.append(f"{name:12}" + "".join(f"{t[name][s]:>14}" for s in STATUSES))
    lines.append("")
    for job, both in report["by_job"].items():
        def fmt(c):
            return "n/a" if c is None else f"{c['direct']}/{c['partial']}/{c['not_emitted']}"
        lines.append(f"  job {job}: direct/partial/not-emitted baseline {fmt(both['baseline'])} -> new {fmt(both['new'])}")

    ch = report["changes"]
    lines += ["", f"Improved ({len(ch['improved'])}), regressed ({len(ch['regressed'])}), "
                  f"needs review ({len(ch['needs_review'])}), job missing ({len(ch['not_comparable_job_missing'])}), "
                  f"unchanged {ch['unchanged']}"]
    for label in ("improved", "regressed", "needs_review", "not_comparable_job_missing"):
        for e in ch[label]:
            lines.append(f"  {label:26} {e['requirement_id']:7} {e['baseline_status']} -> {e['new_status']}  {e['requirement'][:60]}")

    ni = report["new_gemini_items"]
    lines += ["", f"New Gemini items: {ni['count']} | not in inventory: {len(ni['unsupported_by_inventory'])} | "
                  f"label differs from inventory: {len(ni['label_differs_from_inventory'])} | "
                  f"evidence not in source: {len(ni['evidence_not_found_in_source'])}"
                  + ("" if ni["evidence_checked_against_source"] else " (evidence not checked: no --export)")]
    for key in ("unsupported_by_inventory", "label_differs_from_inventory", "evidence_not_found_in_source"):
        for i in ni[key]:
            lines.append(f"  {key}: job {i['job_id']} [{i['gemini_label']}] {i['skill'][:70]}")
    if report["dropped_gemini_items"]:
        lines.append(f"Items in the baseline but not in the new output: {len(report['dropped_gemini_items'])}")

    cr = report["coverage_review"]
    lines += ["", "Coverage-review warnings (new analysis):"]
    for job, info in cr["by_job"].items():
        lines.append(f"  job {job}: review present={info['coverage_review_present']} | added={info['added_after_review']} | "
                     f"unclassified={info['unclassified_statements']} | evaluation={info['evaluation_status']} | "
                     f"warnings={info['warnings']}")

    j = report["jobs"]
    lines += ["", f"Jobs missing from baseline: {j['missing_from_baseline'] or 'none'}",
              f"Jobs missing from new analysis: {j['missing_from_new'] or 'none'}",
              f"Analysed but not in inventory: {j['analysed_but_not_in_inventory'] or 'none'}",
              "", "No accuracy, precision, recall or F1 is reported."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline before-versus-after coverage comparison (no API calls).")
    parser.add_argument("--new-analysis", required=True, help="The new GEMINI_ANALYSIS JSON.")
    parser.add_argument("--baseline-analysis", default=DEFAULT_BASELINE)
    parser.add_argument("--inventory", default=DEFAULT_INVENTORY)
    parser.add_argument("--mapping", default=DEFAULT_MAPPING)
    parser.add_argument("--export", help="Dataset export with the original job descriptions (enables evidence checks and the offline evaluator).")
    parser.add_argument("--output", help="Write the JSON report here.")
    parser.add_argument("--summary-output", help="Write the readable summary here.")
    args = parser.parse_args(argv)

    try:
        report = compare_coverage(
            load_inventory(args.inventory),
            load_analysis(args.baseline_analysis),
            load_analysis(args.new_analysis),
            load_mappings(args.mapping),
            load_descriptions(args.export),
        )
    except (CoverageError, OSError, json.JSONDecodeError) as error:
        print(f"Comparison error: {error}", file=sys.stderr)
        return 2

    summary = format_summary(report)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.summary_output:
        Path(args.summary_output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_output).write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
