# Release checklist

Use this checklist before tagging a release. The publish workflow reruns the
offline gate, but the human checks below are still required.

## Before tagging

- [ ] Working tree is clean and CI is green on the release commit.
- [ ] No exposed development keys remain valid (rotate NVIDIA/Gemini keys used
      during development before release).
- [ ] `uv run ruff check .` passes.
- [ ] `uv run mypy src` passes.
- [ ] `uv run pytest` passes.
- [ ] `uv run python scripts/check_secrets.py` passes.
- [ ] `uv run python examples/python_api.py` and
      `uv run python examples/openai_chat.py` pass.
- [ ] `uv run casetrace demo --json` works.
- [ ] `uv build` and `uv run python scripts/check_wheel.py` pass.
- [ ] Fresh wheel install smoke test passes (import API, run `eval` and
      `report` on the controlled suite).
- [ ] `CHANGELOG.md` and docs match the released behavior.
- [ ] Version in `src/casetrace/__init__.py` matches the tag.
- [ ] Benchmark claims are backed by complete paired logs and aggregate stats;
      no raw Who&When rows or trace-derived evidence are published.

## Real-provider gate (when provider code changed)

- [ ] Run one manual live smoke with a real key (not in CI):

```bash
CASETRACE_MAX_RETRIES=10 CASETRACE_RETRY_MAX_DELAY=120 \
  uv run casetrace eval --dataset controlled_mixed \
  --provider nvidia --model nvidia/nemotron-3.5-super-vl-120b-a12b \
  --limit 3 --out results/smoke_nvidia.jsonl --overwrite --continue-on-error
uv run casetrace report --input results/smoke_nvidia.jsonl
```

- [ ] Confirm token counts are present, `cost_basis` is truthful, and parse
      failures are visible.

## Publish

- [ ] Tag `vX.Y.Z` and push the tag.
- [ ] Confirm the GitHub publish workflow passed and the PyPI release exists.
- [ ] Install from PyPI in a fresh venv and run:

```bash
python -m pip install "casetrace[nvidia]"
casetrace demo --json
```

- [ ] Record any deferred items as backlog issues.
