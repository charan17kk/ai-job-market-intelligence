import json

import httpx2
import pytest

from src import gemini, jobs


class FakeLog:
    def __init__(self):
        self.messages = []

    def _add(self, level, message):
        self.messages.append((level, str(message)))

    def info(self, message):
        self._add("info", message)

    def warning(self, message):
        self._add("warning", message)

    def error(self, message):
        self._add("error", message)

    def text(self):
        return "\n".join(m for _, m in self.messages)


@pytest.fixture
def log():
    return FakeLog()


@pytest.fixture
def no_sleep(monkeypatch):
    """Skip real backoff delays and record what would have been slept."""
    delays = []

    async def fake_sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr(gemini, "_sleep", fake_sleep)
    monkeypatch.setattr(jobs, "_sleep", fake_sleep)
    return delays


@pytest.fixture
def mock_http(monkeypatch):
    """Route a module's AsyncClient through an httpx2 MockTransport handler."""

    def install(module, handler):
        real_client = httpx2.AsyncClient

        def factory(**kwargs):
            return real_client(transport=httpx2.MockTransport(handler), **kwargs)

        monkeypatch.setattr(module, "AsyncClient", factory)

    return install


def gemini_ok(analysis):
    """A successful Gemini response body wrapping ``analysis``."""
    return {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {"parts": [{"text": json.dumps(analysis)}]},
            }
        ]
    }


def skill_item(skill, evidence, category="technical_skills"):
    """A requirement entry in the current (categorised) output format."""
    return {"skill": skill, "category": category, "evidence": evidence}


def valid_analysis(**overrides):
    """A complete analysis in the current format (with categories and coverage_review)."""
    analysis = {
        "role_title": "Applied AI Engineer",
        "mandatory_skills": [
            skill_item("Python", "5+ years of Python experience")
        ],
        "preferred_skills": [
            skill_item("AWS", "Experience with AWS is a plus", "platforms_infrastructure")
        ],
        "experience_expectations": "5+ years",
        "responsibilities": ["Build LLM features"],
        "ai_ml_focus": "LLM applications",
        "summary": "Builds LLM features.",
        "unclear_requirements": [],
        "coverage_review": coverage_review(),
    }
    analysis.update(overrides)
    return analysis


def coverage_review(sections=("(no heading)",), added=(), unclassified=(), stamped=True):
    """A coverage_review in the current structure (system-stamped by default)."""
    review = {
        "sections_reviewed": list(sections),
        "requirements_added_after_review": list(added),
        "unclassified_statements": list(unclassified),
    }
    if stamped:
        review["review_status"] = "ai_self_review"
        review["human_review_required"] = True
    return review


def unclassified_item(requirement, source_evidence, reason="unsure", source_section="(no heading)",
                      suggested="undetermined"):
    return {"requirement": requirement, "source_evidence": source_evidence,
            "source_section": source_section, "reason": reason,
            "suggested_classification": suggested}


def legacy_analysis(**overrides):
    """An analysis stored before 'category' and 'coverage_review' existed."""
    analysis = valid_analysis()
    for item in analysis["mandatory_skills"] + analysis["preferred_skills"]:
        del item["category"]
    del analysis["coverage_review"]
    analysis.update(overrides)
    return analysis


SOURCE_TEXT = (
    "An overview of this role. We need 5+ years of Python experience. "
    "Experience with AWS is a plus."
)
