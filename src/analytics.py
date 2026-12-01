"""Market analytics over the collected job records."""

from __future__ import annotations

from collections import Counter

TOP_SKILLS_PER_DEPARTMENT = 5
UNCATEGORISED = "Uncategorised"


def _pct(count: int, total: int) -> float:
    return round(count / total * 100, 1) if total else 0.0


def build_skill_summary(records: list[dict], company: str) -> dict:
    """Build the SKILL_SUMMARY report.

    Every job counts a skill at most once. ``percentage`` is the share of ALL
    collected jobs that mention the skill (``percentage_basis`` says so).
    """
    total_jobs = len(records)
    jobs_with_skills = sum(1 for record in records if record["skills"])

    skill_counts = Counter(
        skill for record in records for skill in set(record["skills"])
    )

    by_department: dict[str, dict] = {}

    for record in records:
        for department in record["departments"] or [UNCATEGORISED]:
            entry = by_department.setdefault(
                department, {"jobs": 0, "counts": Counter()}
            )
            entry["jobs"] += 1
            entry["counts"].update(set(record["skills"]))

    skills_by_department = [
        {
            "department": department,
            "jobs": entry["jobs"],
            "top_skills": [
                {
                    "skill": skill,
                    "job_count": count,
                    "percentage_of_department_jobs": _pct(count, entry["jobs"]),
                }
                for skill, count in entry["counts"].most_common(
                    TOP_SKILLS_PER_DEPARTMENT
                )
            ],
        }
        for department, entry in sorted(
            by_department.items(), key=lambda item: (-item[1]["jobs"], item[0])
        )
    ]

    return {
        "company": company,
        "jobs_analyzed": total_jobs,
        "jobs_with_detected_skills": jobs_with_skills,
        "percentage_basis": "percentage = job_count / jobs_analyzed (all collected jobs)",
        "note": (
            "Skills are keyword mentions in the job text, not proof that a "
            "skill is mandatory."
        ),
        "skills": [
            {
                "skill": skill,
                "job_count": count,
                "percentage": _pct(count, total_jobs),
            }
            for skill, count in skill_counts.most_common()
        ],
        "skills_by_department": skills_by_department,
    }
