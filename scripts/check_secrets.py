"""Fail if a tracked file contains a high-confidence secret shape.

This is a lightweight, dependency-free gate for the common credentials that
could leak into a repository. It is intentionally conservative: it only flags
long, provider-specific shapes, so test fixtures such as ``test-key`` and
``sk-secret123456789`` do not trip it. Use a dedicated scanner such as gitleaks
as an additional layer if one is available.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

RULES: dict[str, re.Pattern[str]] = {
    "NVIDIA API key": re.compile(r"nvapi-[A-Za-z0-9_-]{40,}"),
    "OpenAI API key": re.compile(r"sk-[A-Za-z0-9_-]{32,}"),
    "Google API key": re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    "GitHub token": re.compile(
        r"(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"
    ),
    "AWS access key": re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    "Slack token": re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    "private key block": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    ),
}

SKIP_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "dist",
    "results",
    "__pycache__",
}
MAX_BYTES = 2_000_000


def tracked_files() -> list[Path]:
    """Return tracked files, falling back to a local source-tree walk."""

    try:
        output = subprocess.run(
            ["git", "ls-files", "-z"],
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return [
            path
            for path in Path(".").rglob("*")
            if path.is_file()
            and not any(part in SKIP_DIRS for part in path.parts)
        ]
    return [Path(item) for item in output.decode("utf-8", "ignore").split("\0") if item]


def scan_file(path: Path) -> list[tuple[int, str]]:
    """Return ``(line_number, rule_name)`` findings for one file."""

    try:
        if path.stat().st_size > MAX_BYTES:
            return []
        data = path.read_bytes()
    except OSError:
        return []
    if b"\0" in data:
        return []
    text = data.decode("utf-8", "ignore")
    findings: list[tuple[int, str]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for rule_name, pattern in RULES.items():
            if pattern.search(line):
                findings.append((line_number, rule_name))
    return findings


def main() -> int:
    findings: list[tuple[Path, int, str]] = []
    for path in tracked_files():
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        for line_number, rule_name in scan_file(path):
            findings.append((path, line_number, rule_name))

    if not findings:
        print("secret scan: clean")
        return 0

    for path, line_number, rule_name in findings:
        print(f"{path}:{line_number}: potential {rule_name}")
    print(
        f"secret scan: {len(findings)} finding(s). "
        "Remove the secret, rotate it, and rewrite history if needed.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
