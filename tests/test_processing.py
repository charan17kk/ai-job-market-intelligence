import pytest

from src.analytics import build_skill_summary
from src.jobs import (
    build_job_record,
    clean_description,
    extract_role_description,
    validate_board_token,
)
from src.skills import extract_skills


# --- HTML cleaning and description extraction -------------------------------

def test_clean_description_strips_html_and_unescapes():
    raw = "&lt;p&gt;Build &amp;amp; ship&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Python&lt;/li&gt;&lt;/ul&gt;"
    text = clean_description(raw)
    assert "<" not in text
    assert "Build & ship" in text
    assert "Python" in text


@pytest.mark.parametrize("value", [None, 5, {}])
def test_clean_description_handles_non_strings(value):
    assert clean_description(value) == ""


def test_extract_role_description_uses_marker_case_insensitively():
    text = "Intro\nAN OVERVIEW OF THIS ROLE\nDo things"
    assert extract_role_description(text).startswith("AN OVERVIEW")


def test_extract_role_description_without_marker_returns_all():
    assert extract_role_description("Just text") == "Just text"


# --- Skill detection --------------------------------------------------------

def test_skills_detected_once_each():
    skills = extract_skills("", "Python, python and PYTHON with SQL")
    assert skills.count("Python") == 1
    assert "SQL" in skills


def test_java_is_not_javascript_and_nosql_is_not_sql():
    assert extract_skills("", "We use JavaScript and NoSQL") == ["JavaScript"]


@pytest.mark.parametrize(
    "text, skill",
    [
        ("shred rag and rust on the floor, react quickly", None),
        ("Experience building RAG pipelines", "RAG"),
        ("retrieval-augmented generation", "RAG"),
        ("Knowledge of Rust", "Rust"),
        ("Strong C++ and C# skills", "C++"),
        ("Use Golang daily", "Go"),
    ],
)
def test_false_positive_guards(text, skill):
    skills = extract_skills("", text)
    if skill is None:
        assert not {"RAG", "Rust", "React"} & set(skills)
    else:
        assert skill in skills


def test_lowercase_rag_and_aws_not_matched():
    assert extract_skills("", "a rag doll, aws") == []


# --- Record building --------------------------------------------------------

def test_build_job_record_fields():
    raw = {
        "id": 7,
        "title": "ML Engineer",
        "location": {"name": "Remote"},
        "updated_at": "2026-01-01",
        "absolute_url": "https://example.com/7",
        "content": "&lt;p&gt;Python and machine learning&lt;/p&gt;",
        "departments": [{"name": "Eng"}, {"nope": 1}],
        "offices": None,
    }
    record = build_job_record(raw, "acme")
    assert record["job_id"] == 7
    assert record["location"] == "Remote"
    assert record["departments"] == ["Eng"]
    assert record["offices"] == []
    assert record["skills"] == ["Python", "Machine Learning"]
    assert record["skill_count"] == 2
    assert record["gemini_analysis"] is None
    assert record["gemini_evaluation"] is None


def test_build_job_record_tolerates_missing_everything():
    record = build_job_record({}, "acme")
    assert record["title"] == ""
    assert record["location"] is None
    assert record["skills"] == []


# --- Board token validation -------------------------------------------------

@pytest.mark.parametrize("value", [None, "", "   ", "a/b", "git lab", "x" * 101, 5])
def test_invalid_board_tokens_rejected(value):
    with pytest.raises(ValueError):
        validate_board_token(value)


def test_valid_board_token_is_trimmed():
    assert validate_board_token("  gitlab ") == "gitlab"


# --- Skill statistics -------------------------------------------------------

def _rec(skills, departments):
    return {"skills": skills, "departments": departments}


def test_skill_summary_counts_and_percentages():
    records = [
        _rec(["Python", "SQL"], ["Eng"]),
        _rec(["Python"], ["Eng"]),
        _rec([], ["Sales"]),
        _rec(["SQL"], []),
    ]
    summary = build_skill_summary(records, "acme")

    assert summary["jobs_analyzed"] == 4
    assert summary["jobs_with_detected_skills"] == 3
    by_skill = {s["skill"]: s for s in summary["skills"]}
    assert by_skill["Python"] == {"skill": "Python", "job_count": 2, "percentage": 50.0}
    assert by_skill["SQL"]["percentage"] == 50.0
    assert "all collected jobs" in summary["percentage_basis"]


def test_skill_summary_counts_skill_once_per_job():
    summary = build_skill_summary([_rec(["Python", "Python"], ["Eng"])], "acme")
    assert summary["skills"][0]["job_count"] == 1


def test_skill_summary_by_department():
    records = [
        _rec(["Python"], ["Eng"]),
        _rec(["Python"], ["Eng", "Data"]),
        _rec([], []),
    ]
    summary = build_skill_summary(records, "acme")
    depts = {d["department"]: d for d in summary["skills_by_department"]}
    assert depts["Eng"]["jobs"] == 2
    assert depts["Eng"]["top_skills"][0]["percentage_of_department_jobs"] == 100.0
    assert depts["Uncategorised"]["jobs"] == 1


def test_skill_summary_empty_records():
    summary = build_skill_summary([], "acme")
    assert summary["skills"] == []
    assert summary["jobs_analyzed"] == 0
