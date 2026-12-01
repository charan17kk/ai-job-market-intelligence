"""Greenhouse job collection and job-record construction."""

from __future__ import annotations

import asyncio
import random
import re
from html import unescape

from bs4 import BeautifulSoup
from httpx2 import AsyncClient, TimeoutException, TransportError

from .skills import extract_skills

BOARD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,100}")
GREENHOUSE_URL = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs"
GREENHOUSE_TIMEOUT_SECONDS = 30
GREENHOUSE_MAX_ATTEMPTS = 3
GREENHOUSE_BASE_DELAY_SECONDS = 2.0
GREENHOUSE_MAX_DELAY_SECONDS = 30.0
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
USER_AGENT = "AI-Job-Market-Intelligence-Actor/0.1"


class GreenhouseError(Exception):
    """A user-presentable problem while collecting Greenhouse jobs."""


def validate_board_token(value: object) -> str:
    """Return a clean board token or raise ValueError with a clear message."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "Please enter a Greenhouse board token, for example 'gitlab'."
        )

    token = value.strip()

    if not BOARD_TOKEN_PATTERN.fullmatch(token):
        raise ValueError(
            "Invalid board token. Use only the part after "
            "boards.greenhouse.io/ (letters, numbers, '-' and '_')."
        )

    return token


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _delay(attempt: int, retry_after: str | None) -> float:
    delay = min(
        GREENHOUSE_BASE_DELAY_SECONDS * (2 ** (attempt - 1)),
        GREENHOUSE_MAX_DELAY_SECONDS,
    ) + random.uniform(0, 1)

    if retry_after:
        try:
            delay = max(
                delay, min(float(retry_after), GREENHOUSE_MAX_DELAY_SECONDS)
            )
        except ValueError:
            pass

    return delay


async def fetch_greenhouse_jobs(board_token: str, log=None) -> list[dict]:
    """Fetch all public jobs (with content) for a Greenhouse board.

    Retries temporary failures a bounded number of times; raises
    GreenhouseError with a user-friendly message otherwise.
    """
    url = GREENHOUSE_URL.format(token=board_token)
    response = None

    async with AsyncClient(
        timeout=GREENHOUSE_TIMEOUT_SECONDS,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        for attempt in range(1, GREENHOUSE_MAX_ATTEMPTS + 1):
            try:
                response = await client.get(url, params={"content": "true"})
            except (TimeoutException, TransportError) as error:
                if attempt >= GREENHOUSE_MAX_ATTEMPTS:
                    raise GreenhouseError(
                        "Could not reach Greenhouse after "
                        f"{attempt} attempts ({type(error).__name__}). "
                        "Please try again later."
                    ) from error
                if log:
                    log.warning(
                        f"Greenhouse request error "
                        f"({type(error).__name__}); retrying "
                        f"(attempt {attempt}/{GREENHOUSE_MAX_ATTEMPTS})."
                    )
                await _sleep(_delay(attempt, None))
                continue

            status = response.status_code

            if status == 200:
                break

            if status == 404:
                raise GreenhouseError(
                    f"No public Greenhouse job board was found for "
                    f"'{board_token}'. Check the token in the company's "
                    f"boards.greenhouse.io URL."
                )

            if status in RETRYABLE_STATUS_CODES:
                if attempt >= GREENHOUSE_MAX_ATTEMPTS:
                    raise GreenhouseError(
                        f"Greenhouse kept returning HTTP {status} after "
                        f"{attempt} attempts. Please try again later."
                    )
                if log:
                    log.warning(
                        f"Greenhouse returned HTTP {status}; retrying "
                        f"(attempt {attempt}/{GREENHOUSE_MAX_ATTEMPTS})."
                    )
                await _sleep(_delay(attempt, response.headers.get("retry-after")))
                continue

            raise GreenhouseError(
                f"Greenhouse returned unexpected HTTP {status} for "
                f"'{board_token}'."
            )

    if response is None or response.status_code != 200:
        raise GreenhouseError("Greenhouse did not return a successful response.")

    try:
        data = response.json()
    except ValueError as error:
        raise GreenhouseError(
            "Greenhouse returned a response that is not valid JSON."
        ) from error

    jobs = data.get("jobs") if isinstance(data, dict) else None

    if not isinstance(jobs, list):
        raise GreenhouseError("Unexpected response format from Greenhouse.")

    return jobs


def clean_description(raw_content: str | None) -> str:
    """Convert Greenhouse HTML (often entity-escaped) to plain text."""
    if not isinstance(raw_content, str):
        return ""

    soup = BeautifulSoup(unescape(raw_content), "html.parser")
    return soup.get_text(separator="\n", strip=True)


def extract_role_description(description: str) -> str:
    marker = "An overview of this role"
    position = description.lower().find(marker.lower())

    if position == -1:
        return description

    return description[position:].strip()


def _names(items: object) -> list[str]:
    if not isinstance(items, list):
        return []
    return [
        item["name"]
        for item in items
        if isinstance(item, dict) and item.get("name")
    ]


def build_job_record(job: dict, board_token: str) -> dict:
    """Turn one raw Greenhouse job into the Actor's dataset record."""
    title = job.get("title") or ""
    location = job.get("location")
    location_name = location.get("name") if isinstance(location, dict) else None

    full_description = clean_description(job.get("content"))
    role_description = extract_role_description(full_description)
    skills = extract_skills(title, role_description)

    return {
        "source": "Greenhouse",
        "board_token": board_token,
        "job_id": job.get("id"),
        "title": title,
        "location": location_name,
        "updated_at": job.get("updated_at"),
        "job_url": job.get("absolute_url"),
        "description": full_description,
        "role_description": role_description,
        "skills": skills,
        "skill_count": len(skills),
        "departments": _names(job.get("departments")),
        "offices": _names(job.get("offices")),
        "gemini_analysis": None,
        "gemini_evaluation": None,
    }


def build_job_records(jobs: list, board_token: str) -> list[dict]:
    return [
        build_job_record(job, board_token)
        for job in jobs
        if isinstance(job, dict)
    ]
