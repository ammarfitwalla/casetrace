# CaseTrace — Plain-Language Overview

This is the non-technical, stakeholder-facing explanation of what CaseTrace is and why it exists. For the frozen evaluation contract see `casetrace_attribution_protocol.md`; for the build checklist see `casetrace_execution_plan.md`.

## The problem

Modern AI systems are often built as a **team of agents** — one plans, one uses tools, one checks the work. When the whole thing fails, it is genuinely hard to answer: *who* caused it, *at which step*, and *what kind of mistake* was it? You are staring at a long transcript and guessing. Today that debugging is slow, manual, and expensive.

## What CaseTrace does

Think of it as a **flight recorder for AI agent teams**. You feed it the transcript of a failed (or healthy) run, and it tells you the likely root cause:

- **Which agent** messed up,
- **Which step** it happened at,
- **What kind of error** it was (bad plan, bad tool call, bad verification…),
- and — just as importantly — it can say **"no fault found"** or **"I'm not confident enough to say."**

It does this by first drawing a **map of who handed work to whom and what tools were used**, removing the noise, then asking an AI judge to point at the culprit using only the relevant parts. That map is what makes it faster and cheaper than dumping the whole transcript on a model.

## Why it matters

- **Engineers** get a fast, trustworthy way to find the root cause instead of reading every step.
- **Teams** get a repeatable tool instead of ad-hoc guesswork.
- **Honesty is a feature:** most tools only look at failures and always name a culprit. CaseTrace is designed to actually measure *false alarms* on healthy runs and to admit uncertainty.

## What we are making available

A free, **open-source tool** you install with one command (`pip install casetrace` or `uv tool install casetrace`) and run on your own logs in under a minute — plus **honest, published benchmark results**, including where it does *worse* than simple approaches. That transparency is the point; it is an engineering tool, not a magic product.

## Who it is for

Primarily **developers building multi-agent AI systems**. Secondarily, it is a strong portfolio piece: it demonstrates careful evaluation, real benchmarking, and production-grade open-source packaging.

## In one sentence

CaseTrace is a free, open-source "flight recorder" that tells you which AI agent, at which step, and how a multi-agent system failed — and honestly says when it cannot tell.
