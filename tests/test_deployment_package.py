"""Checks which files an Apify upload would contain.

The Apify CLI applies .gitignore and .actorignore together (and its exact combination
rule is not documented), so .actorignore is a self-contained superset of .gitignore.
Everything below is verified under the combined rule AND under ".actorignore replaces
.gitignore", so the result holds either way. Development resources (tests, benchmark,
tools, research, dev requirements) stay in the local/GitHub project but are not uploaded.
"""

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("pathspec")

from tools.list_deployment_files import ROOT, manifest, upload_set  # noqa: E402

# Rule combinations under which the dev-resource exclusion must hold.
COMBINED = {
    "both files": dict(use_gitignore=True, use_actorignore=True),
    ".actorignore replaces .gitignore": dict(use_gitignore=False, use_actorignore=True),
}
# Protections that must hold even if .actorignore were not honoured at all.
ALL_RULES = {**COMBINED, ".gitignore only": dict(use_gitignore=True, use_actorignore=False)}

EXPECTED_UPLOAD = {
    ".actor/Dockerfile", ".actor/actor.json", ".actor/dataset_schema.json",
    ".actor/input_schema.json", ".actor/output_schema.json",
    "README.md", "requirements.txt",
    "src/__init__.py", "src/__main__.py", "src/analytics.py", "src/evaluation.py",
    "src/gemini.py", "src/jobs.py", "src/main.py", "src/skills.py",
    ".actorignore", ".gitignore",
}

DEV_RESOURCES = ["tests/", "benchmark/", "tools/", "research/", "requirements-dev.txt", "pytest.ini",
                 ".github/", "docs/", "/LICENSE", "/prompt.md"]


@pytest.fixture(params=sorted(COMBINED))
def uploaded(request):
    return set(upload_set(ROOT, **COMBINED[request.param]))


@pytest.fixture(params=sorted(ALL_RULES))
def uploaded_any_rule(request):
    return set(upload_set(ROOT, **ALL_RULES[request.param]))


# --- Exactly what is uploaded ---------------------------------------------------

def test_upload_is_exactly_the_actor_configuration_runtime_code_and_readme(uploaded):
    assert uploaded == EXPECTED_UPLOAD


def test_all_runtime_source_files_are_uploaded(uploaded):
    on_disk = {p.relative_to(ROOT).as_posix() for p in (ROOT / "src").glob("*.py")}
    assert on_disk and on_disk <= uploaded


def test_development_resources_are_not_uploaded(uploaded):
    leaked = [f for f in uploaded
              if f.startswith(("tests/", "benchmark/", "tools/", "research/", ".github/", "docs/", "current_ou"))
              or f in ("requirements-dev.txt", "pytest.ini", "LICENSE", "prompt.md")]
    assert leaked == []


def test_development_resources_still_exist_locally_and_are_not_hidden_from_git():
    for needed in ("tests/test_benchmark.py", "benchmark/benchmark.py", "benchmark/compare.py",
                   "benchmark/data/requirement_inventory.jsonl", "tools/list_deployment_files.py",
                   "requirements-dev.txt", "pytest.ini"):
        assert (ROOT / needed).exists(), needed
    # .gitignore alone must not hide them, so they stay in the GitHub project.
    git_only = set(upload_set(ROOT, use_gitignore=True, use_actorignore=False))
    for needed in ("tests/test_benchmark.py", "benchmark/data/requirement_inventory.jsonl",
                   "tools/list_deployment_files.py", "requirements-dev.txt", "pytest.ini"):
        assert needed in git_only, needed


# --- Everything the Actor needs to build and run is included -----------------------

def test_every_file_the_actor_configuration_points_to_is_uploaded(uploaded):
    actor = json.loads((ROOT / ".actor" / "actor.json").read_text(encoding="utf-8"))
    targets = [actor["dockerfile"], actor["input"], actor["output"], actor["readme"],
               actor["storages"]["dataset"]]
    for target in targets:
        assert (Path(".actor") / target).resolve().relative_to(ROOT.resolve()).as_posix() in uploaded, target


def test_the_docker_build_inputs_are_uploaded_and_nothing_it_needs_is_excluded(uploaded):
    dockerfile = (ROOT / ".actor" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY --chown=myuser:myuser requirements.txt ./" in dockerfile and "requirements.txt" in uploaded
    assert "python -m compileall -q src/" in dockerfile
    assert 'CMD ["python3", "-m", "src"]' in dockerfile
    for path in re.findall(r"COPY\s+(?:--\S+\s+)*(\S+)\s+\./", dockerfile):
        assert path == "." or path in uploaded or any(f.startswith(path.rstrip("/") + "/") for f in uploaded), path
    assert "src/__main__.py" in uploaded
    for dev in ("pytest", "tests/", "benchmark", "requirements-dev"):
        assert dev not in dockerfile, dev


def test_runtime_requirements_are_complete_and_do_not_depend_on_dev_files(uploaded):
    lines = [l.strip() for l in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    requirements = " ".join(lines)
    assert not [l for l in lines if l.startswith("-")]          # no "-r other-file" includes
    assert "requirements-dev" not in requirements
    for dep in ("apify", "beautifulsoup4", "httpx2"):
        assert dep in requirements
    for dev in ("pytest", "openpyxl", "pathspec"):
        assert dev not in requirements


def test_actor_code_only_imports_runtime_dependencies_and_its_own_modules():
    imports = set()
    for path in (ROOT / "src").glob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"\s*(?:from|import)\s+([A-Za-z_][\w]*)", line)
            if match and not line.lstrip().startswith("from ."):
                imports.add(match.group(1))
    stdlib = {"__future__", "asyncio", "hashlib", "json", "os", "random", "re", "unicodedata",
              "collections", "html", "typing"}
    third_party = imports - stdlib
    assert third_party == {"apify", "bs4", "httpx2"}, third_party


def test_actor_code_never_reads_excluded_development_folders():
    for path in (ROOT / "src").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(?m)^\s*(from|import)\s+(benchmark|tests|tools)\b", text), path.name
        for forbidden in ("benchmark/", "research/", "tests/", "tools/", "baseline_gemini_analysis"):
            assert forbidden not in text, (path.name, forbidden)


# --- Protections that must hold under every rule combination ------------------------

def test_research_workbooks_raw_exports_secrets_and_local_artifacts_are_never_uploaded(uploaded_any_rule):
    bad = [f for f in uploaded_any_rule
           if f.startswith(("research/", "storage/", "apify_storage/", ".apify/", ".pytest_cache/", ".venv/", ".git/"))
           or f.endswith((".xlsx", ".xls", ".pyc", ".key"))
           or (f.startswith("dataset_") and f.endswith(".json"))
           or "__pycache__" in f
           or Path(f).name.startswith(".env")]
    assert bad == []


def test_actor_configuration_and_runtime_files_are_always_uploaded(uploaded_any_rule):
    for needed in EXPECTED_UPLOAD - {".actorignore", ".gitignore"}:
        assert needed in uploaded_any_rule, needed


# --- The ignore files themselves ----------------------------------------------------

def _patterns(name):
    return [l.strip() for l in (ROOT / name).read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.lstrip().startswith("#")]


def test_actorignore_is_a_self_contained_superset_of_gitignore():
    actorignore = set(_patterns(".actorignore"))
    assert set(_patterns(".gitignore")) <= actorignore
    for dev in DEV_RESOURCES:
        assert dev in actorignore, dev


def test_actorignore_has_no_negation_lines_and_never_excludes_runtime_paths():
    patterns = _patterns(".actorignore")
    assert not [p for p in patterns if p.startswith("!")]
    for runtime in ("src/", "src", ".actor/", ".actor", "README.md", "requirements.txt"):
        assert runtime not in patterns


def test_both_ignore_files_carry_the_same_research_rules():
    def block(name):
        text = (ROOT / name).read_text(encoding="utf-8")
        start = text.index("# --- Research artifacts")
        end = text.index("benchmark/reports/") + len("benchmark/reports/")
        return [l for l in text[start:end].splitlines() if l and not l.startswith("#")]

    assert block(".gitignore") == block(".actorignore")


# --- The manifest tool is accurate ---------------------------------------------------

def test_manifest_lists_exactly_the_upload_and_reports_what_would_leak_if_actorignore_were_ignored():
    m = manifest(ROOT)
    assert {e["path"] for e in m["files"]} == EXPECTED_UPLOAD
    assert m["count"] == len(EXPECTED_UPLOAD) == 17
    assert m["same_if_actorignore_replaces_gitignore"] is True
    leaked = set(m["extra_files_if_actorignore_were_not_honoured"])
    assert "tests/test_benchmark.py" in leaked and "benchmark/benchmark.py" in leaked
    assert "requirements-dev.txt" in leaked and "pytest.ini" in leaked
    assert not leaked & EXPECTED_UPLOAD


def test_the_canonical_research_files_still_exist_locally_if_present():
    research = ROOT / "research"
    if not research.exists():
        pytest.skip("research/ is local-only and not present in this checkout")
    assert (research / "gitlab_source_requirement_inventory_review.xlsx").exists()
    assert list((research / "source").glob("dataset_ai-job-market-intelligence_*.json"))
