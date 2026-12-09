# Learning and handoff log

Keep entries concise and free of credentials, personal data, raw provider output, and chat transcripts. Use one entry per meaningful milestone. Record actual outcomes, including skipped or blocked checks.

## 2026-10-11 — Repository guidance established
- Goal: learn agent engineering through an academic assistance service using OpenRouter, with portable handoffs across two laptops.
- Added: root agent instructions, shared Codex defaults, development/logging practices, and an incremental project plan.
- Existing code: LangGraph notebook and Python 3.13 cryptocurrency MCP example. No new application features implemented.
- Environment work: initial cloud dependency preparation started before the scope changed; no active setup installer was found after the pause. Local environment files are outside the checkout. Application startup and live integrations have not been validated.
- Verification: Python `tomllib` parsed the Codex configuration and checked its expected defaults; `git diff --check` passed; `git check-ignore` confirmed local secrets/logs/artifacts are ignored and shared configuration is not. Codex CLI 0.159.2 rejected `--strict-config features list` because that subcommand does not support strict configuration validation; project configuration activation on each laptop remains unverified. No application tests or provider calls ran for this milestone.
- Decision: keep notebook and MCP dependencies separate; use Git for durable handoffs and local credentials on each laptop.
- Next: start milestone 1 with a provider interface and offline tests, then an explicitly authorized bounded OpenRouter request.

## 2026-10-11 — Architecture records and operational flows
- Goal: maintain architecture decisions, a shared entrypoint, and operational pipelines; synchronize guidance through Git.
- Added: root `decisions.md` with ADR template and accepted/proposed choices, `entrypoint.md` with reading order and laptop handoff, and `flow.md` with tables and Mermaid request/registration/CI-CD diagrams.
- Updated: `AGENTS.md` requires maintaining these documents with relevant changes. Includes earlier guidance and shared Codex defaults in the same documentation delivery.
- Verification: Python checked local Markdown links, paired code fences, and TOML syntax; `git diff --check` passed. Mermaid rendering and application behavior were not tested; no runtime features were added.
- Decision: PostgreSQL and managed OIDC are proposals awaiting milestone-specific validation; documented delivery flows do not authorize deployment.
- Next: resume milestone 1 from `entrypoint.md`. Git delivery result is reported separately; laptop environment activation remains pending.

## 2026-12-09 — mistral-esg-llamacpp: fine-tune → GGUF → benchmark → serve → RAG (smoke pipeline)
- Goal: learn an end-to-end local-LLM workflow (LoRA SFT, llama.cpp quantization, benchmarking, serving, RAG). Concepts: completion-only loss, GGUF quant trade-offs, fixed-token latency, paired significance tests, RRF.
- Added `mistral-esg-llamacpp/` (own uv lock, `entrypoint.md`, `decisions.md` D-01…D-15), root ADR-005, a `flow.md` section, and the `.github/workflows/mistral-esg-llamacpp.yml` workflow.
- Data: ESGenius (Apache-2.0) at a pinned revision with a sha256 check; split by source passage into 869/101/165 with zero overlap.
- Ran on a 4-core CPU without a GPU, using Qwen2.5-0.5B-Instruct (smoke). 60-step LoRA took 726 s. llama.cpp `b13119` produced F16/Q8_0/Q4_K_M. Benchmarks are in `mistral-esg-llamacpp/results/`: test exact match base 24.2% → fine-tuned 59.4% (McNemar p=4.1e-11); Q8_0 cut p50 latency by 58.6% vs F16 with +0.023 val PPL and a non-significant −1.8 pp exact-match change. Hybrid retrieval roughly tied dense (MRR@10 0.628 vs 0.619). RAG reached 64.2% vs 57.6% closed-book (p=0.035), with 0% citations.
- Verification commands and outcomes:
  - `uv run --frozen --extra cpu pytest -q`: 55 passed. This includes a real llama.cpp tiny-model conversion.
  - `ruff check` and `ruff format --check`: clean.
  - `scripts/smoke_pipeline.sh --ci`, run in an isolated copy: exit 0.
  - `docker compose up -d llama-server`: healthy, and `/v1/chat/completions` answered.
- Not verified:
  - GitHub Actions: the branch was not pushed from the session.
  - The agent Docker image: the build failed on the sandbox's TLS interception (`UnknownIssuer`).
  - Langfuse ingestion into a live instance: only span creation was tested, plus the export failing without breaking answers.
  - Mistral-7B and GPU numbers: the GPU run needs approval and a ≥24 GB GPU.
- No paid provider calls. The LLM judge and the RAGAS judge are local Phi-4-mini Q4_K_M.
- Next small step: get approval for the Mistral-7B QLoRA GPU run (`configs/mistral7b.yaml`, `configs/bench_mistral7b.yaml`). Otherwise try D-14 (option shuffling) on the smoke model.

## Entry template
- Date and milestone:
- Goal and concept learned:
- Changes and design decisions:
- Verification commands and actual outcomes:
- Known issues or blockers:
- Next small step:
