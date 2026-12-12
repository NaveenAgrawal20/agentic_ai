# Entrypoint: mistral-esg-llamacpp

Start here when you come back to this subproject on any machine. It says what I built, what I measured,
what is still open, and how to pick it up again. The detailed results are in [README.md](README.md),
and the reasons behind each choice are in [decisions.md](decisions.md).

## Where I am

I built the whole pipeline and ran it end to end on CPU with the smoke model
(Qwen2.5-0.5B-Instruct):

| Stage | State | Evidence |
| --- | --- | --- |
| 1. Data | Done | ESGenius at a pinned revision: 869 train, 101 val and 165 test questions, 1,079 corpus passages (`results/data_manifest.json`) |
| 2. Fine-tune | Smoke run done; Mistral run **not started** | 60-step LoRA on CPU in 726 s, MLflow run `164d0a76…` (`results/train_summary_smoke.json`) |
| 3. Merge, GGUF and quantize | Done for the smoke model | `results/gguf/ft-manifest.json`, `base-manifest.json` (llama.cpp `b13119`) |
| 4. Benchmarks | Done for the smoke model, CPU only | `results/benchmarks.csv`, `results/benchmarks.md`, `results/charts/` |
| 5. Serve | Done: image built (206 MB), container healthy ~9 s after start, real completion returned | `docker compose up -d llama-server` |
| 6. RAG agent | Done: graph, API, retrieval eval, end-to-end eval with RAGAS (local judge) | `results/rag_retrieval.csv`, `results/rag_e2e.json` |
| 7. Quality | pytest suites, ruff, GitHub Actions workflow | `tests/`, `../.github/workflows/mistral-esg-llamacpp.yml` |
| 8. README | Benchmark table, claims and RAG tables generated from `results/` | `esg_llm.bench.report --readme`, `esg_llm.rag.evaluate --readme` |

What the numbers say, briefly. The full table is in the README.

- The fine-tune moved test exact match from 24.2% (base, mostly answering "B") to 59.4%.
- On this CPU, Q8_0 is the variant to serve. Its p50 latency is 1,155 ms against 2,790 ms for F16, and
  its exact match (57.6%) is within noise of F16's (59.4%). Q4_K_M is smallest in RAM but slower than
  Q8_0 here.
- Val perplexity goes *up* after fine-tuning (6.780 → 7.100) even though accuracy rises, so I only use
  perplexity to compare quantizations.
- Hybrid retrieval roughly ties dense retrieval on this question set. I keep it, but I don't claim it wins.
- RAG over the Q8_0 model reached 64.2% exact match vs 57.6% closed-book (McNemar p = 0.035). The model
  never cites passages, though (0%), so citations have to be trained in (D-15).

## What is not done yet

1. **The real Mistral-7B QLoRA run.** It needs a CUDA GPU with at least 24 GB and a ~14.5 GB download,
   so I ask before starting a GPU job or a download over 5 GB. Steps are in the README under "The real
   Mistral-7B run". The outputs go to `results/mistral7b/`; nothing there exists yet.
2. GPU llama-bench numbers (same reason).
3. A live Langfuse trace. Span creation and a non-fatal export failure are tested; ingestion into a real Langfuse instance is unverified.
4. Shuffled-option training to fix the letter position bias (D-14, proposed).
5. Citation-bearing training targets (D-15, proposed).
6. A green GitHub Actions run. The workflow is committed and its smoke path passed locally, but I
   haven't pushed the branch yet, so it hasn't run on GitHub.
7. Building the `agent` Docker image. I tried it: `uv sync` inside the build failed with `invalid peer
   certificate: UnknownIssuer`, because the sandbox I worked in intercepts HTTPS. Only the
   `llama-server` image has been built and run. Try the agent image on a normal network.

## Resume on a new machine

```bash
git fetch origin && git checkout <this branch> && git pull --ff-only
```

```bash
cd mistral-esg-llamacpp && uv sync --frozen --extra cpu
```

```bash
scripts/build_llamacpp.sh
```

```bash
uv run --frozen --extra cpu pytest -q
```

Models, data, `mlflow.db` and `results/raw/` are gitignored and not synced, so regenerate them.
`scripts/smoke_pipeline.sh` rebuilds everything from scratch with the same pins. Re-running it gives
new measurements; commit them only if you mean to replace the current ones.

## Map

| I want to… | Go to |
| --- | --- |
| Change training hyperparameters | `configs/smoke.yaml`, `configs/mistral7b.yaml` (validated by `esg_llm.config`) |
| Add a benchmark variant | `configs/bench_*.yaml` → `esg_llm.bench.run` |
| Change how claims are worded | `esg_llm.bench.report.claims` (never edit the README between the markers by hand) |
| Change retrieval | `esg_llm.rag.retrieval` and its eval in `esg_llm.rag.evaluate` |
| Switch the LLM behind the agent | `LLM_BACKEND` in `esg_llm.rag.llm` |
| Understand a past choice | `decisions.md` |
| Follow the whole build step by step, in plain language | `docs/walkthrough.html` (open in a browser) |

Repo-level guidance (`../AGENTS.md`, `../docs/learning-log.md`) still applies: no paid provider calls,
no credentials in Git, and handoffs go in the learning log.
