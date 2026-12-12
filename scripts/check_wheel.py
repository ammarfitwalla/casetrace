"""Verify a built wheel contains the intended package files only."""

from __future__ import annotations

import zipfile
from pathlib import Path

FORBIDDEN_PARTS = {
    ".git",
    ".github",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "docs",
    "examples",
    "results",
    "scripts",
    "tests",
}
REQUIRED_SUFFIXES = {
    "casetrace/__init__.py",
    "casetrace/data/controlled_mixed.jsonl",
    "casetrace/data/sample_clean_trace.jsonl",
    "casetrace/data/sample_fault_trace.jsonl",
}
ALLOWED_DATA_FILES = {
    "casetrace/data/controlled_mixed.jsonl",
    "casetrace/data/sample_clean_trace.jsonl",
    "casetrace/data/sample_fault_trace.jsonl",
}


def main() -> int:
    wheels = sorted(Path("dist").glob("*.whl"))
    if len(wheels) != 1:
        print(f"wheel check: expected exactly one wheel in dist/, found {len(wheels)}")
        return 1

    wheel = wheels[0]
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()

    problems: list[str] = []
    for name in names:
        parts = set(name.split("/"))
        bad_parts = parts & FORBIDDEN_PARTS
        if bad_parts:
            problems.append(f"forbidden path component {sorted(bad_parts)}: {name}")
        if name.startswith("data/"):
            problems.append(f"top-level data directory: {name}")
        if name.startswith("casetrace/data/") and name not in ALLOWED_DATA_FILES:
            problems.append(f"unexpected bundled data file: {name}")

    missing = sorted(
        suffix for suffix in REQUIRED_SUFFIXES if not any(n.endswith(suffix) for n in names)
    )
    if missing:
        problems.append(f"missing required files: {missing}")

    if problems:
        for problem in problems:
            print(f"wheel check: {problem}")
        return 1

    print(f"wheel check: {wheel.name} contains {len(names)} intended files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
