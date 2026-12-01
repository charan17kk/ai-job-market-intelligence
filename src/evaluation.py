"""Automated checks on Gemini job analyses.

IMPORTANT - what this does and does not prove:
  * structural validation  - the JSON has the expected fields and types.
  * evidence verification  - each quoted evidence string occurs in the job
                             text that was sent to Gemini (string matching).
  * consistency heuristics - wording/heading cues that may reveal a wrong
                             mandatory/preferred label or a responsibility
                             listed as a qualification. These are FLAGS for a
                             human, not verdicts.
  * coverage review        - Gemini's own list of qualification statements it
                             did not classify, plus the requirements it added in
                             Pass 2 (checked against the main lists). It is an AI self-review: it
                             helps a person find omissions but can NOT prove
                             that nothing was missed.
  * semantic correctness   - NOT evaluated. A quote existing in the source does
                             not prove the skill was classified correctly.

``human_review_required`` is therefore always True. No accuracy, precision,
recall or F1 is computed here: that needs a human-certified reference dataset
(see the offline ``benchmark`` package).

Backward compatibility: ``category`` on skill items and ``coverage_review`` are
optional for structural validation, so analyses stored before they existed are
still evaluable. Their absence is reported as a warning, never as a failure.
"""

from __future__ import annotations

import re
import unicodedata

EVALUATION_VERSION = 2

REQUIRED_STRING_FIELDS = (
    "role_title",
    "experience_expectations",
    "ai_ml_focus",
    "summary",
)
REQUIRED_SKILL_LIST_FIELDS = ("mandatory_skills", "preferred_skills")
REQUIRED_STRING_LIST_FIELDS = ("responsibilities", "unclear_requirements")

# Requirement categories Gemini is asked to use (keep in sync with the prompt).
REQUIREMENT_CATEGORIES = (
    "technical_skills",
    "ai_ml",
    "engineering_practices",
    "platforms_infrastructure",
    "business_domain",
    "problem_solving",
    "communication_collaboration",
    "ownership_leadership",
    "other",
)

NOT_SPECIFIED = "not specified"
NO_HEADING = "(no heading)"

# Placeholder strings that must not appear where a real statement is expected:
# missing information belongs in its own field as "Not specified", while
# unclear_requirements is only for genuinely ambiguous source statements.
PLACEHOLDER_VALUES = frozenset(
    {
        "",
        "not specified",
        "unspecified",
        "n/a",
        "na",
        "none",
        "nil",
        "null",
        "not applicable",
        "not available",
        "none identified",
        "none found",
        "no unclear requirements",
        "no ambiguities",
        "no ambiguity",
        "-",
        "--",
    }
)
MIN_SEGMENT_LENGTH = 3

_TRANSLATION = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        " ": " ",
    }
)
_ELLIPSIS = re.compile(r"\.{3}|…")

# Wording cues inside a quoted evidence string (heuristic flags only).
_PREFERENCE_CUE = re.compile(
    r"\b(a plus|is a plus|are a plus|preferred|nice to have|nice-to-have|"
    r"bonus|ideally|desirable|an advantage|beneficial|would be great)\b"
)
_ALTERNATIVE_CUE = re.compile(r"\b(or|and/or)\b")
_MANDATORY_CUE = re.compile(
    r"\b(required|must|mandatory|essential|minimum|need to have|needs to have)\b"
)

# Heading cues used to see which section a quotation sits under.
_HEADING_PATTERNS = (
    (
        "preferred",
        re.compile(
            r"^(preferred( qualifications| skills)?|nice[- ]to[- ]haves?|"
            r"bonus( points)?|a plus|it's a plus)\b"
        ),
    ),
    (
        "responsibility",
        re.compile(
            r"^(what you('ll| will) (do|be doing)|responsibilities|"
            r"key responsibilities|your responsibilities|your role|"
            r"in this role,? you('ll| will)|day[- ]to[- ]day|"
            r"how you('ll| will) contribute)\b"
        ),
    ),
    (
        "required",
        re.compile(
            r"^(requirements?|qualifications?|minimum qualifications|"
            r"what you('ll| will) bring|what we('re| are) looking for|"
            r"about you|who you are|you have|must[- ]haves?)\b"
        ),
    ),
)
_MAX_HEADING_CHARS = 60


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATION)
    return re.sub(r"\s+", " ", text).strip().casefold()


def _is_placeholder(entry: str) -> bool:
    """True for 'Not specified', 'N/A', 'None' and similar non-answers."""
    return _normalize(entry).strip(" .,:;!\"'()[]") in PLACEHOLDER_VALUES


def _segments(evidence: str) -> list[str]:
    """Normalized evidence pieces; an ellipsis ('...' or '…') splits quotes."""
    pieces = [_normalize(piece).strip(" \"'") for piece in _ELLIPSIS.split(evidence)]
    return [p for p in pieces if len(p) >= MIN_SEGMENT_LENGTH]


def _evidence_found(evidence: str, normalized_source: str) -> bool:
    """True if every non-trivial segment of the evidence occurs in the source."""
    segments = _segments(evidence)
    return bool(segments) and all(s in normalized_source for s in segments)


class _Source:
    """Job text normalized once, keeping line structure for heading lookups."""

    def __init__(self, text: str) -> None:
        self.lines: list[str] = []
        self.offsets: list[int] = []
        position = 0

        for raw in (text or "").splitlines():
            line = _normalize(raw)
            if not line:
                continue
            self.lines.append(line)
            self.offsets.append(position)
            position += len(line) + 1

        # Identical to _normalize(text): lines joined by a single space.
        self.flat = " ".join(self.lines)

    def heading_kind_before(self, evidence: str) -> str | None:
        """Kind of the nearest heading above the evidence, or None."""
        segments = _segments(evidence)
        position = self.flat.find(segments[0]) if segments else -1

        if position < 0:
            return None

        index = max(
            (i for i, off in enumerate(self.offsets) if off <= position),
            default=-1,
        )

        for i in range(index, -1, -1):
            line = self.lines[i]
            if len(line) > _MAX_HEADING_CHARS or line.endswith("."):
                continue
            for kind, pattern in _HEADING_PATTERNS:
                if pattern.match(line):
                    return kind

        return None


# --- Structural validation (unchanged contract) -----------------------------

def _check_structure(analysis: object) -> list[str]:
    if not isinstance(analysis, dict):
        return ["Analysis is not a JSON object."]

    errors: list[str] = []

    for name in REQUIRED_STRING_FIELDS:
        value = analysis.get(name)
        if name not in analysis:
            errors.append(f"Missing field: {name}")
        elif not isinstance(value, str) or not value.strip():
            errors.append(f"Field '{name}' must be a non-empty string.")

    for name in REQUIRED_SKILL_LIST_FIELDS:
        value = analysis.get(name)
        if name not in analysis:
            errors.append(f"Missing field: {name}")
        elif not isinstance(value, list):
            errors.append(f"Field '{name}' must be a list.")
        else:
            for index, item in enumerate(value):
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("skill"), str)
                    or not item["skill"].strip()
                    or not isinstance(item.get("evidence"), str)
                ):
                    errors.append(
                        f"{name}[{index}] must be an object with string "
                        f"'skill' (non-empty) and 'evidence'."
                    )

    for name in REQUIRED_STRING_LIST_FIELDS:
        value = analysis.get(name)
        if name not in analysis:
            errors.append(f"Missing field: {name}")
        elif not isinstance(value, list) or not all(
            isinstance(item, str) for item in value
        ):
            errors.append(f"Field '{name}' must be a list of strings.")

    return errors


# --- Coverage review --------------------------------------------------------
#
# Structure (added by Gemini's Pass 2; the two status fields are stamped by the
# system, see gemini.stamp_coverage_review):
#   coverage_review = {
#     "review_status": "ai_self_review",          # system-stamped
#     "human_review_required": true,              # system-stamped
#     "sections_reviewed": [heading, ...],
#     "requirements_added_after_review": [{"requirement": <skill name in a main
#                                           list>, "added_to": "mandatory"|"preferred"}],
#     "unclassified_statements": [{"requirement", "source_evidence",
#                                  "source_section", "reason",
#                                  "suggested_classification"}],
#   }

COVERAGE_REVIEW_STATUS = "ai_self_review"
SUGGESTED_CLASSIFICATIONS = ("mandatory", "preferred", "ambiguous", "undetermined")
ADDED_TO_VALUES = ("mandatory", "preferred")

COVERAGE_NOTE = (
    "AI-generated self-review. It helps a person find qualification "
    "statements Gemini may have left out, but it cannot prove that nothing "
    "was missed, and an empty list is not evidence of completeness."
)


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _first(item: dict, *keys: str):
    """First present key (canonical name first, then the older field name)."""
    for key in keys:
        if key in item:
            return item[key]
    return None


def _check_coverage_review(
    analysis: dict, source: _Source, classified_evidence: set[str]
) -> dict:
    result = {
        "provided": "coverage_review" in analysis,
        "well_formed": False,
        "status": "not_provided",
        "errors": [],
        "review_status": None,
        "review_status_valid": False,
        "human_review_required_valid": False,
        "sections_reviewed": [],
        "sections_not_found_in_source": [],
        "added_after_review_reported": 0,
        "requirements_added_after_review": [],
        "added_missing_from_main_lists": [],
        "added_in_other_list": [],
        "unclassified_statements_reported": 0,
        "unclassified_statements": [],
        "invalid_suggested_classifications": [],
        "source_sections_not_found_in_source": [],
        "evidence_checked": 0,
        "evidence_found_in_source": 0,
        "evidence_not_found_in_source": [],
        "placeholder_entries": [],
        "overlaps_with_classified_requirements": [],
        "duplicate_entries": [],
        "note": COVERAGE_NOTE,
    }

    if not result["provided"]:
        result["errors"].append("coverage_review was not provided.")
        return result

    review = analysis["coverage_review"]

    if not isinstance(review, dict):
        result["status"] = "malformed"
        result["errors"].append("coverage_review must be an object.")
        return result

    errors = result["errors"]

    # Review status labels (stamped by the system; validated here).
    result["review_status"] = review.get("review_status")
    result["review_status_valid"] = review.get("review_status") == COVERAGE_REVIEW_STATUS
    result["human_review_required_valid"] = review.get("human_review_required") is True
    if not result["review_status_valid"]:
        errors.append(
            f"review_status must be '{COVERAGE_REVIEW_STATUS}' (an AI self-review); "
            f"got {review.get('review_status')!r}."
        )
    if not result["human_review_required_valid"]:
        errors.append("human_review_required must be true.")

    # Sections reviewed: required so the claim is backed by something checkable.
    sections = review.get("sections_reviewed")
    if not isinstance(sections, list) or not sections or not all(_nonempty_str(x) for x in sections):
        errors.append(
            "sections_reviewed must be a non-empty list of section headings; "
            "a coverage claim without reviewed sections is unsupported."
        )
    else:
        result["sections_reviewed"] = [x.strip() for x in sections]
        for section in result["sections_reviewed"]:
            if section.casefold() != NO_HEADING and _normalize(section) not in source.flat:
                result["sections_not_found_in_source"].append(section)

    # Requirements added during Pass 2 must really be in the main lists.
    added = review.get("requirements_added_after_review")
    if not isinstance(added, list):
        errors.append("requirements_added_after_review must be a list (use [] if none).")
        added = []

    lists = {
        "mandatory": [i for i in analysis.get("mandatory_skills", []) if isinstance(i, dict)],
        "preferred": [i for i in analysis.get("preferred_skills", []) if isinstance(i, dict)],
    }
    seen_added: set[str] = set()
    added_names: set[str] = set()

    for index, entry in enumerate(added):
        if (
            not isinstance(entry, dict)
            or not _nonempty_str(entry.get("requirement"))
            or entry.get("added_to") not in ADDED_TO_VALUES
        ):
            errors.append(
                f"requirements_added_after_review[{index}] must be an object with a "
                f"non-empty 'requirement' and 'added_to' of {ADDED_TO_VALUES}."
            )
            continue

        name = entry["requirement"].strip()
        key = _normalize(name)
        target = entry["added_to"]
        other = "preferred" if target == "mandatory" else "mandatory"

        if _is_placeholder(name):
            result["placeholder_entries"].append(name)
            continue
        if key in seen_added:
            result["duplicate_entries"].append(
                {"where": "requirements_added_after_review", "requirement": name}
            )
            continue
        seen_added.add(key)
        added_names.add(key)

        in_target = any(_normalize(i.get("skill", "")) == key for i in lists[target])
        in_other = any(_normalize(i.get("skill", "")) == key for i in lists[other])
        if not in_target:
            if in_other:
                result["added_in_other_list"].append({"requirement": name, "added_to": target})
            else:
                result["added_missing_from_main_lists"].append(
                    {"requirement": name, "added_to": target}
                )
        result["requirements_added_after_review"].append(
            {"requirement": name, "added_to": target, "found_in_main_list": in_target}
        )

    result["added_after_review_reported"] = len(result["requirements_added_after_review"])

    # Potentially unclassified statements.
    statements = review.get("unclassified_statements")
    if not isinstance(statements, list):
        errors.append("unclassified_statements must be a list (use [] if none).")
        statements = []

    seen_unclassified: set[str] = set()

    for index, item in enumerate(statements):
        if not isinstance(item, dict):
            errors.append(f"unclassified_statements[{index}] must be an object.")
            continue

        # 'statement' / 'evidence' are the earlier field names; still understood.
        requirement = _first(item, "requirement", "statement")
        evidence = _first(item, "source_evidence", "evidence")
        section = item.get("source_section")
        reason = item.get("reason")
        suggested = item.get("suggested_classification")

        missing = [
            name
            for name, value in (
                ("requirement", requirement),
                ("source_evidence", evidence),
                ("source_section", section),
                ("reason", reason),
            )
            if not _nonempty_str(value)
        ]
        if missing:
            errors.append(
                f"unclassified_statements[{index}] is missing non-empty string "
                f"field(s): {', '.join(missing)}."
            )
            continue

        requirement, evidence = requirement.strip(), evidence.strip()
        result["unclassified_statements"].append(
            {
                "requirement": requirement,
                "source_evidence": evidence[:300],
                "source_section": section.strip(),
                "reason": reason.strip(),
                "suggested_classification": suggested,
            }
        )

        if suggested not in SUGGESTED_CLASSIFICATIONS:
            result["invalid_suggested_classifications"].append(
                {"requirement": requirement, "suggested_classification": str(suggested)[:40]}
            )

        if section.strip().casefold() != NO_HEADING and _normalize(section) not in source.flat:
            result["source_sections_not_found_in_source"].append(section.strip())

        if _is_placeholder(requirement) or _is_placeholder(evidence):
            result["placeholder_entries"].append(requirement)
            continue

        dedupe_key = _normalize(evidence)
        if dedupe_key in seen_unclassified:
            result["duplicate_entries"].append(
                {"where": "unclassified_statements", "requirement": requirement}
            )
        seen_unclassified.add(dedupe_key)

        result["evidence_checked"] += 1
        if _evidence_found(evidence, source.flat):
            result["evidence_found_in_source"] += 1
        else:
            result["evidence_not_found_in_source"].append(
                {"requirement": requirement, "source_evidence": evidence[:300]}
            )

        if _normalize(evidence) in classified_evidence or _normalize(requirement) in added_names:
            result["overlaps_with_classified_requirements"].append(requirement)

    result["unclassified_statements_reported"] = len(result["unclassified_statements"])
    result["well_formed"] = not errors

    flagged = (
        errors
        or result["sections_not_found_in_source"]
        or result["source_sections_not_found_in_source"]
        or result["added_missing_from_main_lists"]
        or result["added_in_other_list"]
        or result["invalid_suggested_classifications"]
        or result["evidence_not_found_in_source"]
        or result["placeholder_entries"]
        or result["duplicate_entries"]
        or result["overlaps_with_classified_requirements"]
    )
    result["status"] = "malformed" if errors else ("provided_with_issues" if flagged else "provided")

    return result


# --- Main evaluation --------------------------------------------------------

def evaluate_gemini_analysis(analysis: object, source_text: str) -> dict:
    """Run the automated checks and return an honest evaluation record."""
    structure_errors = _check_structure(analysis)
    structure_ok = not structure_errors

    evidence_checked = 0
    evidence_found = 0
    missing_evidence: list[dict] = []
    unverified_evidence: list[dict] = []
    duplicates: list[dict] = []
    not_specified_fields: list[str] = []
    skill_placeholders: list[dict] = []
    items_missing_category: list[dict] = []
    invalid_categories: list[dict] = []
    preference_wording_in_mandatory: list[dict] = []
    mandatory_wording_in_preferred: list[dict] = []
    wrong_section: list[dict] = []
    possibly_split: list[dict] = []
    evidence_to_skills: dict[tuple[str, str], set[str]] = {}
    coverage = None
    classified_evidence: set[str] = set()

    if structure_ok:
        source = _Source(source_text)
        seen: dict[str, str] = {}

        for field in REQUIRED_SKILL_LIST_FIELDS:
            in_list: set[str] = set()

            for item in analysis[field]:
                skill = item["skill"].strip()
                key = _normalize(skill)

                if _is_placeholder(skill):
                    skill_placeholders.append({"field": field, "skill": skill})

                if key in in_list:
                    duplicates.append(
                        {"skill": skill, "issue": f"listed twice in {field}"}
                    )
                elif key in seen and seen[key] != field:
                    duplicates.append(
                        {
                            "skill": skill,
                            "issue": "listed as both mandatory and preferred",
                        }
                    )
                in_list.add(key)
                seen.setdefault(key, field)

                category = item.get("category")
                if category is None:
                    items_missing_category.append({"field": field, "skill": skill})
                elif category not in REQUIREMENT_CATEGORIES:
                    invalid_categories.append(
                        {"field": field, "skill": skill, "category": str(category)[:60]}
                    )

                evidence = item["evidence"].strip()

                if not evidence or _is_placeholder(evidence):
                    missing_evidence.append({"field": field, "skill": skill})
                    continue

                classified_evidence.add(_normalize(evidence))
                evidence_checked += 1
                if _evidence_found(evidence, source.flat):
                    evidence_found += 1
                else:
                    unverified_evidence.append(
                        {"field": field, "skill": skill, "evidence": evidence[:300]}
                    )
                    continue

                # Heuristic consistency flags (only for evidence that exists).
                normalized_evidence = _normalize(evidence)
                evidence_to_skills.setdefault(
                    (field, normalized_evidence), set()
                ).add(skill)

                if field == "mandatory_skills":
                    cue = _PREFERENCE_CUE.search(normalized_evidence)
                    if cue:
                        preference_wording_in_mandatory.append(
                            {"skill": skill, "cue": cue.group(0)}
                        )
                else:
                    cue = _MANDATORY_CUE.search(normalized_evidence)
                    if cue:
                        mandatory_wording_in_preferred.append(
                            {"skill": skill, "cue": cue.group(0)}
                        )

                section = source.heading_kind_before(evidence)
                if section == "responsibility":
                    wrong_section.append(
                        {
                            "field": field,
                            "skill": skill,
                            "issue": "evidence sits under a responsibilities-style "
                            "heading; it may be a duty, not a candidate qualification",
                        }
                    )
                elif section == "preferred" and field == "mandatory_skills":
                    wrong_section.append(
                        {
                            "field": field,
                            "skill": skill,
                            "issue": "evidence sits under a preferred/nice-to-have "
                            "heading but is listed as mandatory",
                        }
                    )

        # One quotation offering alternatives ("X, Y, or similar") that was
        # split into several separate requirements may overstate the ask.
        for (field, quote), skills in evidence_to_skills.items():
            if len(skills) >= 2 and _ALTERNATIVE_CUE.search(quote):
                possibly_split.append(
                    {"field": field, "skills": sorted(skills), "evidence": quote[:300]}
                )

        for field in REQUIRED_STRING_FIELDS:
            if _normalize(analysis[field]) == NOT_SPECIFIED:
                not_specified_fields.append(field)

        coverage = _check_coverage_review(analysis, source, classified_evidence)

    unclear_entries = (
        analysis.get("unclear_requirements", []) if structure_ok else []
    )
    unclear = [e for e in unclear_entries if not _is_placeholder(e)]
    placeholder_unclear = [e for e in unclear_entries if _is_placeholder(e)]

    warning_codes: list[str] = []

    if structure_ok:
        if missing_evidence:
            warning_codes.append("missing_evidence")
        if unverified_evidence:
            warning_codes.append("evidence_not_found_in_source")
        if duplicates:
            warning_codes.append("duplicate_or_conflicting_requirements")
        if placeholder_unclear:
            warning_codes.append("placeholder_in_unclear_requirements")
        if skill_placeholders:
            warning_codes.append("placeholder_skill_name")
        if items_missing_category or invalid_categories:
            warning_codes.append("category_missing_or_invalid")
        if preference_wording_in_mandatory or mandatory_wording_in_preferred:
            warning_codes.append("classification_wording_mismatch")
        if wrong_section:
            warning_codes.append("evidence_under_unexpected_section")
        if possibly_split:
            warning_codes.append("possible_split_alternatives")
        if not coverage["provided"]:
            warning_codes.append("coverage_review_not_provided")
        elif not coverage["well_formed"]:
            warning_codes.append("coverage_review_malformed")
        if coverage["provided"] and not (
            coverage["review_status_valid"] and coverage["human_review_required_valid"]
        ):
            warning_codes.append("coverage_review_invalid_status")
        if coverage["sections_not_found_in_source"] or coverage["source_sections_not_found_in_source"]:
            warning_codes.append("coverage_sections_not_found_in_source")
        if coverage["invalid_suggested_classifications"]:
            warning_codes.append("coverage_invalid_suggested_classification")
        if coverage["added_missing_from_main_lists"] or coverage["added_in_other_list"]:
            warning_codes.append("coverage_added_requirement_missing_from_lists")
        if coverage["duplicate_entries"]:
            warning_codes.append("coverage_duplicate_entries")
        if coverage["evidence_not_found_in_source"]:
            warning_codes.append("coverage_evidence_not_found_in_source")
        if coverage["placeholder_entries"]:
            warning_codes.append("coverage_placeholder_entries")
        if coverage["overlaps_with_classified_requirements"]:
            warning_codes.append("coverage_overlaps_classified_requirements")
        if coverage["unclassified_statements_reported"]:
            warning_codes.append("potential_omissions_reported")

    if not structure_ok:
        status = "failed_automated_checks"
    elif warning_codes:
        status = "passed_with_warnings"
    else:
        status = "passed_automated_checks"

    return {
        "evaluation_version": EVALUATION_VERSION,
        "status": status,
        "warnings": warning_codes,
        "human_review_required": True,
        "human_review_reason": (
            "Automated checks cannot confirm that skills are classified "
            "correctly as mandatory or preferred, or that every qualification "
            "was captured; a person must review semantic correctness and "
            "completeness."
        ),
        "checks": {
            "structural_validation": {
                "passed": structure_ok,
                "errors": structure_errors,
            },
            "evidence_verification": {
                "method": "normalized substring match against the job text sent to Gemini",
                "evidence_checked": evidence_checked,
                "evidence_found_in_source": evidence_found,
                "evidence_not_found_in_source": unverified_evidence,
                "skills_with_missing_evidence": missing_evidence,
            },
            "classification_consistency": {
                "duplicate_or_conflicting_skills": duplicates,
                "mandatory_with_preference_wording": preference_wording_in_mandatory,
                "preferred_with_mandatory_wording": mandatory_wording_in_preferred,
                "evidence_under_unexpected_section": wrong_section,
                "possibly_split_alternatives": possibly_split,
                "note": (
                    "Wording and heading cues are heuristics that flag items "
                    "for review. They do not establish that a classification "
                    "is right or wrong."
                ),
            },
            "category_validation": {
                "valid_categories": list(REQUIREMENT_CATEGORIES),
                "items_missing_category": items_missing_category,
                "invalid_categories": invalid_categories,
            },
            "completeness": {
                "fields_marked_not_specified": not_specified_fields,
                "unclear_requirements_reported": len(unclear),
                "unclear_requirements_placeholders": placeholder_unclear,
                "unclear_requirements_note": (
                    "Placeholders such as 'Not specified' are not genuine "
                    "ambiguities; missing information belongs in its own "
                    "field. Flagged entries need human review."
                ),
                "placeholder_skill_names": skill_placeholders,
            },
            "coverage_review": coverage
            if coverage is not None
            else {"provided": False, "note": COVERAGE_NOTE},
            "semantic_correctness": {
                "status": "not_evaluated",
                "note": "Requires human review or a golden dataset.",
            },
        },
    }


def build_evaluation_report(
    company: str, model: str, items: list[dict], status: str, reason: str | None = None
) -> dict:
    """Assemble EVALUATION_REPORT.

    ``items`` entries: {"job_id", "job_title", "job_url", "evaluation"}.
    """
    counts: dict[str, int] = {}
    for item in items:
        key = item["evaluation"]["status"]
        counts[key] = counts.get(key, 0) + 1

    return {
        "company": company,
        "model": model,
        "status": status,
        "reason": reason,
        "jobs_evaluated": len(items),
        "results_by_status": counts,
        "human_review_required": True,
        "evaluations": items,
        "golden_dataset": {
            "available": False,
            "metrics": None,
            "note": (
                "No precision/recall/F1 is reported because no "
                "human-certified reference dataset is used by the Actor. "
                "Use the offline benchmark tool with human-certified labels."
            ),
        },
        "limitations": [
            "Evidence checks only prove a quotation exists in the job text.",
            "Mandatory vs preferred classification is not verified; wording "
            "and heading checks are heuristic flags only.",
            "The coverage review is an AI-generated self-review and cannot "
            "prove that no requirement was missed.",
            "Results describe automated checks, not accuracy.",
        ],
    }
