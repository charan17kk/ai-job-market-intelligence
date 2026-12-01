"""List the files an `apify push` would upload from this project.

The Apify CLI applies .gitignore and .actorignore together. This tool applies both
(gitignore semantics via ``pathspec``) and also reports what changes if .actorignore
were not honoured. Development tool
only: nothing here is used by the Actor.

    python tools/list_deployment_files.py          # readable list
    python tools/list_deployment_files.py --json   # manifest with sizes and SHA-256
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _spec(path: Path):
    import pathspec

    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    return pathspec.GitIgnoreSpec.from_lines(lines)


def _all_files(root: Path) -> list[str]:
    files = []
    for path in root.rglob("*"):
        rel = path.relative_to(root).as_posix()
        if path.is_file() and not rel.startswith(".git/"):
            files.append(rel)
    return sorted(files)


def upload_set(root: Path = ROOT, use_gitignore: bool = True, use_actorignore: bool = False) -> list[str]:
    specs = []
    if use_gitignore:
        specs.append(_spec(root / ".gitignore"))
    if use_actorignore:
        specs.append(_spec(root / ".actorignore"))
    specs = [s for s in specs if s is not None]
    return [f for f in _all_files(root) if not any(spec.match_file(f) for spec in specs)]


def manifest(root: Path = ROOT) -> dict:
    """Accurate upload manifest: every file that would be uploaded, with size and hash.

    The Apify CLI applies .gitignore and .actorignore together. .actorignore here is a
    superset of .gitignore, so the result is the same if it instead replaces it.
    """
    files = upload_set(root, use_gitignore=True, use_actorignore=True)
    only_actorignore = upload_set(root, use_gitignore=False, use_actorignore=True)
    only_gitignore = upload_set(root, use_gitignore=True, use_actorignore=False)
    uploaded = set(files)
    return {
        "rule": ".gitignore + .actorignore applied together",
        "count": len(files),
        "same_if_actorignore_replaces_gitignore": files == only_actorignore,
        "extra_files_if_actorignore_were_not_honoured": sorted(set(only_gitignore) - uploaded),
        "files": [
            {
                "path": f,
                "bytes": (root / f).stat().st_size,
                "sha256": hashlib.sha256((root / f).read_bytes()).hexdigest(),
            }
            for f in files
        ],
        "present_locally_but_excluded": sorted(f for f in _all_files(root) if f not in uploaded),
    }


def main() -> int:
    try:
        import pathspec  # noqa: F401
    except ImportError:
        print("pathspec is required: pip install -r requirements-dev.txt", file=sys.stderr)
        return 2

    if "--json" in sys.argv[1:]:
        print(json.dumps(manifest(), indent=2))
        return 0

    m = manifest()
    print(f"Upload set ({m['rule']}): {m['count']} files")
    for entry in m["files"]:
        print("  ", entry["path"])
    print()
    print("Same if .actorignore replaces .gitignore:", m["same_if_actorignore_replaces_gitignore"])
    print("Would ALSO be uploaded if .actorignore were not honoured:",
          m["extra_files_if_actorignore_were_not_honoured"] or "nothing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
