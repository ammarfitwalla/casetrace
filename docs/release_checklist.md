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

## 1.0 hard-stop gate

Do not tag `v1.0.0` until every item is true. These mirror the exit criteria in
[`ROADMAP.md`](../ROADMAP.md).

- [ ] Clean `pip install casetrace[nvidia]` works in a fresh venv and the
      minimal `attribute(...)` example succeeds with the offline stub.
- [ ] Gated real-provider smoke run succeeds with the free NVIDIA NIM judge.
- [ ] Every 1.0 Must item is complete.
- [ ] `ruff`, `mypy`, `pytest`, examples, wheel install, and offline
      eval/report smoke tests pass in CI on Ubuntu and Windows.
- [ ] P0 has six complete paired logs, aggregate statistics, prompt hashes,
      checksums, and a reviewed limitations section.
- [ ] No exposed API key remains valid; the NVIDIA and Gemini keys used during
      development are rotated.
- [ ] `README.md`, `docs/python_api.md`, and `docs/benchmarks.md` match the
      released behavior and do not claim unmeasured results.
- [ ] `v1.0.0` is tagged, published, and the wheel on PyPI passes the install
      smoke test.
- [ ] Every deferred `Should`/`Won't` item has a post-release backlog entry.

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
