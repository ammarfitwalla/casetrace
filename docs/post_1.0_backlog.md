# Post-1.0 backlog

Every deferred `Should` and `Won't` item from the 1.0 plan needs a durable
backlog entry before `v1.0.0`. This page is the source list; open individual
issues at release and link them here. The umbrella tracking issue is
[#3](https://github.com/ammarfitwalla/casetrace/issues/3). Items already tracked
on GitHub are marked.

## Should ship if it did not delay 1.0

| Item | Source | Backlog |
| --- | --- | --- |
| OpenTelemetry GenAI span adapter | `ROADMAP.md` M2 / Must-adjacent | Issue #2 (created) |
| Optional live-provider smoke workflow gated by repository secrets | `ROADMAP.md` M3 / Should | Ticket needed; manual release gate exists today |
| Batch and concurrency improvements for large trace sets | `ROADMAP.md` Should | Ticket needed |
| `examples/drop_in.py` application embedding example | `ROADMAP.md` Should | Ticket needed; README quickstart covers the basics |

## Explicitly out of 1.0

| Item | Backlog |
| --- | --- |
| Hosted service, web UI, dashboard, database, or team collaboration | Umbrella #3 (created) |
| `binary_search` as a default/primary path and benchmark expansion | Ticket needed |
| Hugging Face result upload or raw Who&When redistribution | Ticket needed; requires a license review |
| Paid-provider benchmark comparisons | Ticket needed; P0 remains free NVIDIA NIM |
| LangGraph adapter | Ticket needed |
| CrewAI adapter | Ticket needed |
| AutoGen adapter | Ticket needed |
| OpenAI Agents SDK adapter | Ticket needed |
| OpenTelemetry collector integration beyond a file adapter | Ticket needed; separate from issue #2 |
| Multi-judge ensembles | Ticket needed |
| Automatic prompt tuning | Ticket needed; must not tune on an evaluation split after seeing results |
| New benchmark datasets or a paper-reproduction claim | Not planned; require a licensed dataset and a pre-registered protocol |
| Async client and concurrency controls | Ticket needed |
| Calibrated `ABSTAIN` confidence threshold | Ticket needed |
| Automatic secret scrubbing of trace content | Ticket needed; current redaction covers provider errors and retry logs only |

## Release rule

A backlog entry is not permission to expand 1.0 scope. After `v1.0.0`, only bug
fixes, security fixes, and documentation corrections belong in `1.0.x`. New
features wait for `1.1`.
