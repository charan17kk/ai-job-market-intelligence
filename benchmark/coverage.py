"""Offline source-coverage audit of a Gemini analysis against a requirement inventory.

For every inventory requirement (a unit of qualification text taken from a job
description) it reports whether the Gemini output represents it. It is a
SOURCE-COVERAGE AUDIT, not a semantic accuracy score:

  * no precision, recall, F1 or accuracy is computed (the inventory labels are
    not human-certified);
  * it never modifies, re-scores or "fixes" a Gemini result;
  * it makes no network or API calls.

How a requirement is matched (in order):
  1. Explicit mapping (a deliberate, recorded equivalence or scope judgement).
  2. Evidence text: the inventory's source quote and Gemini's quote, compared
     after careful normalization (case, whitespace, quote/dash styles,
     trailing punctuation) - equality or containment only.
  3. Anything looser (shared words) is NEVER accepted: it is listed as
     ``uncertain`` for a human to decide.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

NEAR_EXACT_RATIO = 0.8      # shorter/longer length for "same quote, trimmed"
CANDIDATE_TOKEN_OVERLAP = 0.5  # only to LIST uncertain candidates, never to accept

STATUS_DIRECT = "direct"
STATUS_PARTIAL = "partial"
STATUS_NOT_EMITTED = "not_emitted"
STATUS_NOT_ANALYZED = "not_analyzed"
STATUS_UNCERTAIN = "uncertain"
STATUSES = (STATUS_DIRECT, STATUS_PARTIAL, STATUS_NOT_EMITTED, STATUS_UNCERTAIN, STATUS_NOT_ANALYZED)
MAPPING_STATUSES = (STATUS_DIRECT, STATUS_PARTIAL)

CERTIFICATION_NOTICE = (
    "The inventory labels and coverage judgements are AI-assisted and "
    "pending_human_certification. They are NOT human-certified ground truth."
)

def certification_notice(inventory: list[dict]) -> str:
    """Describe the inventory's real certification state (never claims more than the rows say)."""
    statuses = {r.get("certification_status") for r in inventory}
    if inventory and statuses == {"human_certified"}:
        reviewers = sorted({str(r.get("reviewer", "")).strip() for r in inventory} - {""})
        if reviewers:
            return (
                f"The inventory labels are human-certified (reviewer: {', '.join(reviewers)}). The explicit "
                "coverage mappings, the coverage judgements and all Gemini output remain AI-assisted or "
                "AI-generated and are not certified."
            )
    return CERTIFICATION_NOTICE


DISCLAIMER = (
    "Source-coverage audit only. It shows which source requirements a Gemini "
    "analysis represents; it is NOT a semantic accuracy score. This tool "
    "computes no precision, recall, F1 or accuracy (benchmark.benchmark does the scoring). "
    "Gemini results are never modified by this tool."
)

_QUOTES = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"}


class CoverageError(ValueError):
    """Invalid inventory, analysis or mapping input."""


def normalize_text(text: object) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    for old, new in _QUOTES.items():
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip(" .;:,")


_QUOTE_CHARS = "'\"`‘’‚‛“”„‟«»‹›´"


def normalize_evidence(text: object) -> str:
    """Normalize an evidence quotation for comparison.

    Single, double and curly quotation marks, apostrophes, dashes and ordinary
    punctuation are not meaningful differences, so they are removed or treated as
    word breaks; case and whitespace are ignored. Words, numbers, ``+``/``#`` and
    their order are preserved, so a genuine wording change still differs.
    """
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    text = "".join(ch for ch in text if ch not in _QUOTE_CHARS)
    return re.sub(r"[^\w+#]+", " ", text.replace("_", " ")).strip()


def contains_evidence(container: str, part: str) -> bool:
    """True when ``part`` occurs in ``container`` on whole-word boundaries (both normalized)."""
    a, b = normalize_evidence(part), normalize_evidence(container)
    return bool(a) and f" {a} " in f" {b} "


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9+#]{3,}", text))


# --- Loading ----------------------------------------------------------------

def load_inventory(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise CoverageError(f"{path}:{number}: invalid JSON ({error.msg}).") from error
            for field in ("job_id", "requirement_id", "requirement", "reference_label", "evidence_quote"):
                if not str(row.get(field, "")).strip():
                    raise CoverageError(f"{path}:{number}: missing '{field}'.")
            rows.append(row)

    ids = [r["requirement_id"] for r in rows]
    duplicates = [i for i, n in Counter(ids).items() if n > 1]
    if duplicates:
        raise CoverageError(f"Duplicate requirement IDs: {duplicates}")
    return rows


def load_analysis(path: str | Path) -> dict:
    """A GEMINI_ANALYSIS record, or a dataset export (list of job records)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):  # dataset export: keep only jobs that have an analysis
        data = {
            "company": data[0].get("board_token") if data else None,
            "model": None,
            "analyses": [
                {"job_id": r["job_id"], "job_title": r.get("title"), "analysis": r["gemini_analysis"]}
                for r in data
                if isinstance(r, dict) and r.get("gemini_analysis")
            ],
        }
    if not isinstance(data, dict) or not isinstance(data.get("analyses"), list):
        raise CoverageError("Expected a GEMINI_ANALYSIS object with an 'analyses' list.")
    return data


def load_mappings(path: str | Path | None) -> dict:
    """{"mappings": [{"requirement_id", "gemini_skills": [...], "status", "note", "job_id"?,
    "only_if_skill_present"?}]}

    A mapping names Gemini skills by label. Where none of them is in the analysis, the
    requirement is decided by its evidence text instead; if that finds nothing either it
    stays ``uncertain`` (a possible typo or renamed skill) unless the entry sets
    ``only_if_skill_present`` (then it is simply not applicable).
    """
    if path is None:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = data.get("mappings") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise CoverageError("Mapping file must be an object with a 'mappings' list.")

    mapping: dict[tuple[str | None, str], dict] = {}
    for index, entry in enumerate(entries, 1):
        skills = entry.get("gemini_skills") if isinstance(entry, dict) else None
        if (
            not isinstance(entry, dict)
            or not str(entry.get("requirement_id", "")).strip()
            or not isinstance(skills, list)
            or not skills
            or entry.get("status") not in MAPPING_STATUSES
        ):
            raise CoverageError(
                f"mapping {index}: needs 'requirement_id', a non-empty 'gemini_skills' list "
                f"and a 'status' of {MAPPING_STATUSES}."
            )
        job = str(entry["job_id"]) if entry.get("job_id") is not None else None
        mapping[(job, str(entry["requirement_id"]))] = {
            "skills": [normalize_text(s) for s in skills],
            "status": entry["status"],
            "note": str(entry.get("note") or ""),
            "only_if_skill_present": bool(entry.get("only_if_skill_present", False)),
        }
    return mapping


# --- Matching ---------------------------------------------------------------

def _gemini_items(analysis: dict) -> list[dict]:
    items = []
    for field, label in (("mandatory_skills", "mandatory"), ("preferred_skills", "preferred")):
        for item in analysis.get(field) or []:
            if isinstance(item, dict):
                items.append(
                    {
                        "skill": str(item.get("skill", "")),
                        "gemini_label": label,
                        "evidence": str(item.get("evidence", "")),
                        "norm_skill": normalize_text(item.get("skill", "")),
                        "norm_evidence": normalize_text(item.get("evidence", "")),
                    }
                )
    return items


def evidence_relation(source_quote: str, gemini_quote: str) -> tuple[str, float] | None:
    """How a Gemini quote relates to the inventory's source quote, or None.

    Only equality/containment of normalized text counts (whole words, quote and
    punctuation style ignored); no fuzzy matching.
    """
    a, b = normalize_evidence(source_quote), normalize_evidence(gemini_quote)
    if not a or not b:
        return None
    if a == b:
        return "exact", 1.0
    if f" {a} " in f" {b} ":  # the whole source unit sits inside a longer Gemini quote
        return "source_unit_within_gemini_quote", round(len(a) / len(b), 2)
    if f" {b} " in f" {a} ":  # Gemini quoted only part of the source unit
        return "gemini_quote_within_source_unit", round(len(b) / len(a), 2)
    return None


def combined_source_coverage(source_quote: str, gemini_quotes: list[str]) -> float:
    """Share of the source unit's words covered by the union of several Gemini quotes.

    Each quote counts only where it appears verbatim (normalized) inside the source
    unit, so several entries that together reproduce one compound requirement are
    credited, while paraphrases and invented text are not.
    """
    source = normalize_evidence(source_quote).split()
    if not source:
        return 0.0
    covered = [False] * len(source)
    for quote in gemini_quotes:
        words = normalize_evidence(quote).split()
        n = len(words)
        if n == 0 or n > len(source):
            continue
        for start in range(len(source) - n + 1):
            if source[start:start + n] == words:
                covered[start:start + n] = [True] * n
                break
    return sum(covered) / len(source)


def _status_for_relation(kind: str, ratio: float) -> str:
    if kind == "exact" or kind == "source_unit_within_gemini_quote":
        return STATUS_DIRECT
    return STATUS_DIRECT if ratio >= NEAR_EXACT_RATIO else STATUS_PARTIAL


def _view(item: dict, kind: str | None = None, ratio: float | None = None) -> dict:
    view = {"skill": item["skill"], "gemini_label": item["gemini_label"]}
    if kind:
        view["evidence_match"] = kind
        view["evidence_overlap_ratio"] = ratio
    return view


def match_requirement(requirement: dict, items: list[dict], mapping: dict) -> dict:
    job, rid = str(requirement["job_id"]), requirement["requirement_id"]
    result = {
        "status": STATUS_NOT_EMITTED,
        "decided_by": "no_match",
        "evidence_match": False,
        "matched_items": [],
        "candidate_items": [],
        "note": "",
    }

    explicit = mapping.get((job, rid)) or mapping.get((None, rid))
    mapping_note = ""
    if explicit:
        found = [i for i in items if i["norm_skill"] in explicit["skills"]]
        if found:
            relations = [evidence_relation(requirement["evidence_quote"], i["evidence"]) for i in found]
            result.update(
                status=explicit["status"],
                decided_by="explicit_mapping",
                evidence_match=any(relations),
                matched_items=[_view(i, *(rel or (None, None))) for i, rel in zip(found, relations)],
                note=explicit["note"],
            )
            return result
        # The mapping names skills (by label) that this analysis does not contain, e.g.
        # the baseline's wording. It is not applied; the evidence text decides instead.
        mapping_note = (
            "Explicit mapping not applied: its named Gemini skill(s) are not in this analysis ("
            + "; ".join(explicit["skills"]) + "). "
        )
        result["explicit_mapping"] = {"applied": False, "missing_skills": list(explicit["skills"])}

    related = []
    for item in items:
        relation = evidence_relation(requirement["evidence_quote"], item["evidence"])
        if relation:
            related.append((item, *relation))

    if related:
        ranked = sorted(related, key=lambda t: (_status_for_relation(t[1], t[2]) != STATUS_DIRECT, -t[2]))
        best_status = _status_for_relation(ranked[0][1], ranked[0][2])
        keep = [t for t in ranked if _status_for_relation(t[1], t[2]) == best_status]
        decided_by, note = "evidence_match", ""
        if best_status == STATUS_PARTIAL:
            # Several Gemini entries can together reproduce one compound requirement.
            coverage = combined_source_coverage(requirement["evidence_quote"], [i["evidence"] for i, _, _ in related])
            keep = related
            result["combined_evidence_coverage"] = round(coverage, 2)
            if len(related) > 1 and coverage >= NEAR_EXACT_RATIO:
                best_status, decided_by = STATUS_DIRECT, "evidence_match_multiple_items"
                note = (f"Represented across {len(related)} Gemini entries whose quotes together cover "
                        f"{round(coverage * 100)}% of the source requirement text.")
            elif len(related) > 1:
                note = (f"Gemini's {len(related)} entries together cover only {round(coverage * 100)}% "
                        "of the source requirement text.")
            else:
                note = "Gemini's quote covers only part of the source requirement text."
        result.update(
            status=best_status,
            decided_by=decided_by,
            evidence_match=True,
            matched_items=[_view(i, kind, ratio) for i, kind, ratio in keep],
            note=(mapping_note + note).strip(),
        )
        return result

    if explicit and not explicit["only_if_skill_present"]:
        result.update(
            status=STATUS_UNCERTAIN,
            decided_by="explicit_mapping_unresolved",
            note="Explicit mapping names a Gemini skill that is not in this analysis, and no "
            "evidence text matches either: " + "; ".join(explicit["skills"]),
        )
        return result
    result["note"] = mapping_note.strip()

    source_tokens = _tokens(normalize_text(requirement["evidence_quote"]))
    candidates = []
    for item in items:
        overlap = len(source_tokens & _tokens(item["norm_evidence"])) / max(1, len(source_tokens))
        if overlap >= CANDIDATE_TOKEN_OVERLAP:
            candidates.append((overlap, item))
    if candidates:
        candidates.sort(key=lambda t: -t[0])
        result.update(
            status=STATUS_UNCERTAIN,
            decided_by="shared_words_only",
            candidate_items=[dict(_view(i), shared_word_ratio=round(o, 2)) for o, i in candidates[:3]],
            note="Only shared words, no quoted-text match: not accepted. A human must decide.",
        )
    return result


# --- Audit ------------------------------------------------------------------

SELF_REVIEW_NOTE = (
    "Gemini's own coverage review, shown separately. It is an AI self-review: it is "
    "NEVER accepted as correct and NEVER changes a requirement's status above. "
    "Requirements Gemini says it added after review are already counted once, through "
    "the main mandatory/preferred lists; unclassified statements are not counted as "
    "represented."
)


def _related_ids(quote: str, job_requirements: list[dict]) -> list[str]:
    return [
        r["requirement_id"]
        for r in job_requirements
        if evidence_relation(r["evidence_quote"], quote)
    ]


def _self_review(job: str, entry: dict, job_requirements: list[dict], statuses: dict) -> dict:
    """Gemini's coverage_review for one job, cross-referenced but never trusted."""
    analysis = entry["analysis"]
    review = analysis.get("coverage_review")
    out = {
        "job_id": job,
        "coverage_review_present": isinstance(review, dict),
        "review_status": review.get("review_status") if isinstance(review, dict) else None,
        "sections_reviewed": [],
        "added_after_review": [],
        "unclassified_statements": [],
        "notes": [],
    }
    if not isinstance(review, dict):
        out["notes"].append("No coverage_review in this analysis (older output or malformed).")
        return out

    sections = review.get("sections_reviewed")
    out["sections_reviewed"] = [x for x in sections if isinstance(x, str)] if isinstance(sections, list) else []

    items = _gemini_items(analysis)

    added = review.get("requirements_added_after_review")
    for raw in added if isinstance(added, list) else []:
        if not isinstance(raw, dict) or not str(raw.get("requirement", "")).strip():
            out["notes"].append("Malformed requirements_added_after_review entry ignored.")
            continue
        name = normalize_text(raw["requirement"])
        target = raw.get("added_to")
        found = [i for i in items if i["norm_skill"] == name and i["gemini_label"] == target]
        item = found[0] if found else None
        related = _related_ids(item["evidence"], job_requirements) if item else []
        out["added_after_review"].append(
            {
                "requirement": str(raw["requirement"]).strip(),
                "added_to": target,
                "found_in_main_list": item is not None,
                "already_counted_in_main_lists": item is not None,
                "evidence": item["evidence"] if item else None,
                "inventory_requirement_ids": related,
                "supported_by_inventory": bool(related),
                "inventory_label_agrees": (
                    all(r["reference_label"] == target for r in job_requirements if r["requirement_id"] in related)
                    if related else None
                ),
                "inventory_statuses": {rid: statuses.get(rid) for rid in related},
            }
        )

    unclassified = review.get("unclassified_statements")
    for raw in unclassified if isinstance(unclassified, list) else []:
        if not isinstance(raw, dict):
            out["notes"].append("Malformed unclassified_statements entry ignored.")
            continue
        requirement = raw.get("requirement", raw.get("statement"))
        quote = raw.get("source_evidence", raw.get("evidence"))
        if not str(requirement or "").strip() or not str(quote or "").strip():
            out["notes"].append("Unclassified entry without requirement/evidence ignored.")
            continue
        related = _related_ids(str(quote), job_requirements)
        out["unclassified_statements"].append(
            {
                "requirement": str(requirement).strip(),
                "source_evidence": str(quote).strip(),
                "source_section": raw.get("source_section"),
                "reason": raw.get("reason"),
                "suggested_classification": raw.get("suggested_classification"),
                "inventory_requirement_ids": related,
                "relates_to_inventory_statuses": {rid: statuses.get(rid) for rid in related},
                "counted_as_represented": False,
                "accepted_as_correct": False,
            }
        )
    return out


def audit_coverage(inventory: list[dict], analysis: dict, mapping: dict | None = None) -> dict:
    mapping = mapping or {}
    by_job: dict[str, dict] = {}
    for entry in analysis["analyses"]:
        if isinstance(entry, dict) and isinstance(entry.get("analysis"), dict):
            by_job[str(entry["job_id"])] = entry

    requirements = []
    for row in inventory:
        job = str(row["job_id"])
        entry = by_job.get(job)
        if entry is None:
            matched = {
                "status": STATUS_NOT_ANALYZED,
                "decided_by": "job_not_analyzed",
                "evidence_match": False,
                "matched_items": [],
                "candidate_items": [],
                "note": "This job has no analysis in the supplied Gemini output; "
                "its requirements cannot be called 'not emitted'.",
            }
            items = []
        else:
            items = _gemini_items(entry["analysis"])
            matched = match_requirement(row, items, mapping)

        label_note = None
        if matched["matched_items"] and row["reference_label"] in ("mandatory", "preferred"):
            labels = {m["gemini_label"] for m in matched["matched_items"]}
            label_note = {
                "inventory_label": row["reference_label"],
                "gemini_label": sorted(labels),
                "same": labels == {row["reference_label"]},
                "informational_only": True,
            }

        audited = row.get("audited_gemini_coverage")
        requirements.append(
            {
                "requirement_id": row["requirement_id"],
                "job_id": job,
                "requirement": row["requirement"],
                "reference_label": row["reference_label"],
                "certification_status": row.get("certification_status", "pending_human_certification"),
                **matched,
                "label_check": label_note,
                "audited_gemini_coverage": audited,
                "differs_from_audited_coverage": bool(audited) and audited != matched["status"],
            }
        )

    # Gemini items related to no inventory requirement (informational).
    unmatched_items = []
    for job, entry in by_job.items():
        job_reqs = [r for r in inventory if str(r["job_id"]) == job]
        for item in _gemini_items(entry["analysis"]):
            related = any(
                evidence_relation(r["evidence_quote"], item["evidence"]) for r in job_reqs
            ) or any(
                item["norm_skill"] in m["skills"]
                for (j, _), m in mapping.items()
                if j in (None, job)
            )
            if not related:
                unmatched_items.append({"job_id": job, **_view(item)})

    statuses = {r["requirement_id"]: r["status"] for r in requirements}
    self_review_jobs = {}
    for job, entry in sorted(by_job.items()):
        job_reqs = [r for r in inventory if str(r["job_id"]) == job]
        self_review_jobs[job] = _self_review(job, entry, job_reqs, statuses)

    totals = Counter(r["status"] for r in requirements)
    jobs = {}
    for r in requirements:
        jobs.setdefault(r["job_id"], Counter())[r["status"]] += 1

    non_direct = [r for r in requirements if r["status"] != STATUS_DIRECT]
    audited_non_direct = {r["requirement_id"] for r in requirements if r["audited_gemini_coverage"] not in (None, "direct")}
    flagged = {r["requirement_id"] for r in non_direct}

    return {
        "report_type": "source_coverage_audit",
        "disclaimer": DISCLAIMER,
        "reference_certification_notice": certification_notice(inventory),
        "scores": None,
        "scores_note": "This tool calculates no precision, recall, F1 or accuracy; scoring is done only by benchmark.benchmark, from human_certified rows.",
        "inventory": {
            "requirements": len(inventory),
            "unique_requirement_ids": len({r["requirement_id"] for r in inventory}),
            "jobs": sorted({str(r["job_id"]) for r in inventory}),
            "certification_status": dict(Counter(r.get("certification_status", "unknown") for r in inventory)),
        },
        "analysis": {
            "company": analysis.get("company"),
            "model": analysis.get("model"),
            "jobs_in_analysis": sorted(by_job),
        },
        "totals": {status: totals.get(status, 0) for status in STATUSES},
        "by_job": {
            job: {status: counts.get(status, 0) for status in STATUSES} | {"requirements": sum(counts.values())}
            for job, counts in sorted(jobs.items())
        },
        "requirements": requirements,
        "omissions_audit": {
            "description": "Every requirement that is not directly represented, with why.",
            "count": len(non_direct),
            "requirement_ids": [r["requirement_id"] for r in non_direct],
            "by_status": dict(Counter(r["status"] for r in non_direct)),
        },
        "needs_human_decision": [
            r["requirement_id"] for r in requirements if r["status"] == STATUS_UNCERTAIN
        ],
        "differences_from_audited_coverage": {
            "note": "Where this tool and the workbook's AI-assisted audit disagree. "
            "A person should adjudicate; neither side is certified.",
            "audited_non_direct_not_flagged_here": sorted(audited_non_direct - flagged),
            "flagged_here_but_audited_direct": sorted(
                r["requirement_id"] for r in non_direct if r["audited_gemini_coverage"] == "direct"
            ),
            "status_differs": [
                {"requirement_id": r["requirement_id"], "tool": r["status"], "audited": r["audited_gemini_coverage"]}
                for r in requirements
                if r["differs_from_audited_coverage"]
            ],
        },
        "unmatched_gemini_items": unmatched_items,
        "gemini_self_review": {
            "note": SELF_REVIEW_NOTE,
            "by_job": self_review_jobs,
            "totals": {
                "requirements_added_after_review": sum(len(v["added_after_review"]) for v in self_review_jobs.values()),
                "unclassified_statements": sum(len(v["unclassified_statements"]) for v in self_review_jobs.values()),
                "jobs_without_coverage_review": sorted(
                    j for j, v in self_review_jobs.items() if not v["coverage_review_present"]
                ),
            },
        },
    }


def format_summary(report: dict) -> str:
    lines = ["SOURCE COVERAGE AUDIT", report["disclaimer"], report["reference_certification_notice"], ""]
    inv, analysis = report["inventory"], report["analysis"]
    lines.append(
        f"Inventory: {inv['requirements']} requirements across {len(inv['jobs'])} jobs "
        f"(certification: {inv['certification_status']})"
    )
    lines.append(f"Analysis: {analysis['company']} / {analysis['model']}, jobs analysed: {analysis['jobs_in_analysis']}")
    t = report["totals"]
    lines.append(
        "Totals: " + ", ".join(f"{s}={t[s]}" for s in STATUSES)
    )
    lines.append("")
    for job, counts in report["by_job"].items():
        lines.append(
            f"  job {job}: {counts['requirements']} requirements | "
            + ", ".join(f"{s}={counts[s]}" for s in STATUSES if counts[s])
        )
    lines += ["", f"Not directly represented ({report['omissions_audit']['count']}):"]
    for r in report["requirements"]:
        if r["status"] != STATUS_DIRECT:
            via = f" [{r['decided_by']}]"
            lines.append(f"  {r['requirement_id']:7} {r['status']:12}{via} {r['requirement'][:70]}")
            if r["note"]:
                lines.append(f"            note: {r['note'][:150]}")
            for c in r["candidate_items"]:
                lines.append(f"            candidate (not accepted): {c['skill'][:60]} ({c['shared_word_ratio']})")
    if report["needs_human_decision"]:
        lines += ["", "Could not be matched confidently (human decision needed): " + ", ".join(report["needs_human_decision"])]
    diff = report["differences_from_audited_coverage"]
    lines += [
        "",
        "Differences from the workbook's AI-assisted audit (to adjudicate):",
        f"  audited non-direct but not flagged here: {diff['audited_non_direct_not_flagged_here'] or 'none'}",
        f"  flagged here but audited direct: {diff['flagged_here_but_audited_direct'] or 'none'}",
    ]
    if report["unmatched_gemini_items"]:
        lines += ["", "Gemini items related to no inventory requirement:"]
        lines += [f"  job {i['job_id']} [{i['gemini_label']}] {i['skill'][:80]}" for i in report["unmatched_gemini_items"]]
    review = report["gemini_self_review"]
    lines += ["", "GEMINI SELF-REVIEW (AI-generated; never accepted as correct, never counted above)"]
    rt = review["totals"]
    lines.append(
        f"  added after review: {rt['requirements_added_after_review']} | "
        f"unclassified statements: {rt['unclassified_statements']} | "
        f"jobs without a coverage_review: {rt['jobs_without_coverage_review'] or 'none'}"
    )
    for job, jr in review["by_job"].items():
        for a in jr["added_after_review"]:
            flag = "" if a["supported_by_inventory"] else "  [NOT in inventory]"
            if a["inventory_label_agrees"] is False:
                flag += "  [label differs from inventory]"
            lines.append(f"  job {job} added [{a['added_to']}] {a['requirement'][:70]}{flag}")
        for u in jr["unclassified_statements"]:
            lines.append(
                f"  job {job} unclassified ({u['suggested_classification']}) {u['requirement'][:60]} "
                f"-> inventory {u['inventory_requirement_ids'] or 'no match'}"
            )
    lines += ["", "No accuracy, precision, recall or F1 is reported."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline source-coverage audit (no network, no API calls).")
    parser.add_argument("--inventory", default="benchmark/data/requirement_inventory.jsonl")
    parser.add_argument("--analysis", required=True, help="GEMINI_ANALYSIS JSON (or a dataset export).")
    parser.add_argument("--mapping", help="Optional explicit mappings (JSON).")
    parser.add_argument("--output", help="Write the JSON report here.")
    parser.add_argument("--summary-output", help="Write the readable summary here.")
    args = parser.parse_args(argv)

    try:
        report = audit_coverage(
            load_inventory(args.inventory), load_analysis(args.analysis), load_mappings(args.mapping)
        )
    except (CoverageError, OSError, json.JSONDecodeError) as error:
        print(f"Coverage error: {error}", file=sys.stderr)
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
