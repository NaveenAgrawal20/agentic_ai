# mistral-esg-llamacpp

Fine-tune an instruction model on ESG / sustainability-reporting Q&A with LoRA, convert it to GGUF with
llama.cpp, quantize F16 → Q8_0 / Q4_K_M, measure quality against latency, and serve it through an
OpenAI-compatible `llama-server` that a small LangGraph RAG agent calls.

> **What has actually been run.** Every number on this page comes from files in [`results/`](results/),
> which the code generated from real runs; the benchmark table and the resume claims are injected into
> this README by `esg_llm.bench.report`, not typed in. All measured runs so far are the **smoke
> pipeline**: Qwen2.5-0.5B-Instruct on a 4-core CPU with no GPU. The **Mistral-7B QLoRA run is configured
> but has not been run** (it needs a CUDA GPU and a ~14.5 GB download). There are no Mistral numbers here
> yet.

New here? Open [`docs/walkthrough.html`](docs/walkthrough.html) for a plain-language, step-by-step
walkthrough with the files used at each step.

## Architecture

```mermaid
flowchart LR
    subgraph Data
        HF[(ESGenius on HF<br/>pinned revision + sha256)] --> PREP[esg_llm.data<br/>clean, dedupe,<br/>split by source passage]
        PREP --> SPLITS[train 869 / val 101 / test 165]
        PREP --> CORPUS[(1,079 ESG passages)]
    end
    subgraph Train
        SPLITS --> SFT["esg_llm.train<br/>TRL SFTTrainer + PEFT LoRA<br/>(QLoRA 4-bit on GPU)"]
        SFT --> MLF[(MLflow<br/>sqlite)]
        SFT --> ADP[LoRA adapter]
        ADP --> MERGE[esg_llm.merge<br/>merge into bf16 base]
    end
    subgraph llama.cpp b13119
        MERGE --> CONV[convert_hf_to_gguf.py<br/>F16 GGUF]
        CONV --> QUANT[llama-quantize<br/>Q8_0, Q4_K_M]
        QUANT --> BENCH[esg_llm.bench.run<br/>llama-bench, llama-perplexity,<br/>llama-server latency + quality, judge]
        BENCH --> RES[(results/benchmarks.csv<br/>+ table + charts)]
    end
    subgraph Serve
        QUANT --> SRV[llama-server in Docker<br/>/v1/chat/completions]
        CORPUS --> RET[Hybrid retrieval<br/>BM25 + MiniLM, RRF]
        RET --> AGENT[LangGraph agent<br/>retrieve → generate → validate]
        AGENT -->|LLM_BACKEND=llamacpp| SRV
        AGENT -.->|LLM_BACKEND=openrouter, opt-in| OR[OpenRouter]
        API[FastAPI /ask] --> AGENT
        AGENT -.->|opt-in| LF[Langfuse traces]
    end
```

## Results: smoke pipeline (Qwen2.5-0.5B-Instruct, CPU)

Variants: the base model without fine-tuning (F16) and the LoRA fine-tune at F16, Q8_0 and Q4_K_M.

<!-- BENCH:START -->
| Variant | Size (MiB) | pp512 tok/s | tg128 tok/s | p50 ms | p95 ms | Val PPL | Test EM | ROUGE-L | Judge (1-5) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base-F16 | 948 | 297.4 | 26.6 | 2799 | 2994 | 6.780 | 24.2% | 0.043 | 1.77 | 2206 |
| ft-F16 | 948 | 303.6 | 29.9 | 2790 | 3024 | 7.100 | 59.4% | 0.693 | 3.95 | 2254 |
| ft-Q8_0 | 506 | 1397.8 | 70.0 | 1155 | 1288 | 7.123 | 57.6% | 0.678 | 3.90 | 1426 |
| ft-Q4_K_M | 379 | 464.6 | 50.5 | 1727 | 1911 | 7.276 | 56.4% | 0.666 | 3.65 | 966 |

- Hardware: Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs), GPU: none; backend CPU, 4 threads.
- llama.cpp `d264076740`; generated 2026-12-09T12:54:51+00:00 from repo commit `45a34e6`.
- Latency: 30 test prompts, 64 forced output tokens each, one request at a time via llama-server `/v1/chat/completions`.
- Quality: 165 held-out test questions, temperature 0. Judge: 60 answers per variant scored by `Phi-4-mini-instruct Q4_K_M (bartowski GGUF @7ff82c2)`.
- Perplexity: llama-perplexity on the val split text, ctx 512.
<!-- BENCH:END -->

![Benchmark metrics per variant](results/charts/metrics.png)

![Quality vs latency](results/charts/quality_vs_latency.png)

How to read these numbers:

- **Exact match** is the share of the 165 held-out test questions where the predicted option letter
  equals the gold letter. Four real options means chance is about 25%.
- **ROUGE-L is mostly a format metric here.** The reference is `"<letter>. <option text>"`. The base model
  replies with just a letter (about 4 tokens on average), so its ROUGE-L is near zero even when the letter
  is right. Use exact match to judge correctness.
- **Perplexity compares quantizations, not base vs fine-tune.** The perplexity text is raw
  `Question / Options / Answer` prose. The fine-tune was trained on the chat template, with loss only
  on the answer tokens, so it got better at answering and slightly worse at modelling raw question
  text. Use the perplexity change between F16, Q8_0 and Q4_K_M of the same fine-tuned model as the
  measure of quantization loss.
- **Latency** is end-to-end through `llama-server`: HTTP, prompt processing and exactly 64 forced output
  tokens (`ignore_eos`), sent one request at a time. Every variant does the same work, so a model that
  writes longer answers doesn't look slower.
- **Peak RSS** is the `llama-server` process's peak resident memory while it served the latency and
  quality passes. It includes the KV cache for a 2,048-token context and compute buffers, so it is
  larger than the file.
- **Judge** is Phi-4-mini-instruct (Q4_K_M), a different model family from the Qwen model under test,
  scoring the first 60 answers of each variant from 1 to 5 against the reference. A 3.8B judge is noisy;
  treat its score as secondary to exact match. The judge also sees the base model's bare-letter
  answers as less complete, so the base-vs-fine-tune judge gap mixes correctness with format.
- The base model's predictions are strongly position-biased: it answers "B" for most questions. The
  fine-tune over-predicts "A". Shuffling option order during training is the next fix. See
  [`decisions.md`](decisions.md).

## Resume claims

These are generated from the CSV and the per-question predictions. Each claim states its scope (model
size, hardware) because none of them transfers automatically to Mistral-7B on a GPU.

<!-- CLAIMS:START -->
- **Q8_0 vs F16** (fine-tuned Qwen/Qwen2.5-0.5B-Instruct, CPU): p50 latency cut by 58.6% (2790 -> 1155 ms), generation +134.3% tok/s, file size -46.6%, val perplexity +0.023 (+0.33%; F16 PPL 7.100 +/- 0.200); exact match 57.6% vs 59.4% (-1.8 pp), paired McNemar p=0.25 on 165 questions (not significant at 0.05).
- **Q4_K_M vs F16** (fine-tuned Qwen/Qwen2.5-0.5B-Instruct, CPU): p50 latency cut by 38.1% (2790 -> 1727 ms), generation +69.0% tok/s, file size -60.0%, val perplexity +0.176 (+2.48%; F16 PPL 7.100 +/- 0.200); exact match 56.4% vs 59.4% (-3.0 pp), paired McNemar p=0.267 on 165 questions (not significant at 0.05).
- **LoRA fine-tune vs base** (both F16): exact match 59.4% vs 24.2% (+35.1 pp), paired McNemar p=4.11e-11 on 165 questions (significant at 0.05); 95% Wilson CI fine-tuned [51.8%, 66.6%] vs base [18.3%, 31.3%]. Val perplexity 6.780 -> 7.100.
- **LLM-as-judge** (1-5, 60 answers each): fine-tuned F16 3.95 vs base 1.77.
<!-- CLAIMS:END -->

<!-- RAG:START -->
## RAG results

Retrieval of the gold source passage for the 165 test questions (question stem as the query; no LLM involved):

| Retriever | hit@1 | hit@3 | hit@5 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| bm25 | 43.6% | 68.5% | 75.8% | 0.574 |
| dense | 52.1% | 69.1% | 76.4% | 0.619 |
| hybrid | 52.1% | 69.1% | 75.8% | 0.628 |

End-to-end agent on the first 165 test questions, backend `llamacpp:esg`, top_k=3:

| Metric | Value |
| --- | ---: |
| Option exact match with retrieval | 64.2% |
| Gold passage in retrieved context | 89.1% |
| Answers with a valid citation | 0.0% |
| p50 agent latency | 1.44 s |
| RAGAS faithfulness (scored 18 of first 20) | 0.583 |
| RAGAS context recall (scored 20 of first 20) | 0.800 |
| RAGAS context precision (scored 20 of first 20) | 0.742 |
| Closed-book exact match, same questions (ft-Q8_0) | 57.6% |
| Paired McNemar p (RAG vs closed-book) | 0.0347 |

RAGAS judge: Phi-4-mini-instruct Q4_K_M (bartowski GGUF @7ff82c2), local llama-server.

<!-- RAG:END -->

How to read the RAG numbers:

- The agent called the Docker `llama-server` serving `ft-Q8_0.gguf` through `LLM_BACKEND=llamacpp`. The
  closed-book row is the same GGUF from the benchmark run, on the same questions.
- The RAG run also uses a different system prompt, which asks the model to cite passages. The
  exact-match gain therefore mixes the effect of retrieval with the effect of the prompt change.
- **Citations are 0%.** The 0.5B fine-tune was trained to reply with just `"<letter>. <text>"`, and that
  habit overrides the instruction to cite. To fix it, train on targets that include citations (or use
  a larger model), not on the prompt.
- RAGAS covers only 20 samples, scored by a small local judge. Rows the judge could not parse are
  dropped, and the table shows how many were scored. Read these numbers as a working evaluation
  pipeline, not as a precise quality estimate.

## Reproduce

All commands run from this directory. Python dependencies are locked in `uv.lock`. Choose the `cpu`
extra, which uses the CPU-only torch wheel, or the `gpu` extra, which uses CUDA 12.8 torch and
bitsandbytes.

```bash
uv sync --frozen --extra cpu
```

```bash
export HF_HOME=$PWD/models/hf
```

**One command for the whole smoke pipeline.** In my run on 4 cores, training took 726 s and the benchmarks took 1,152 s without the judge. The judge pass added about 17 minutes of wall time while other jobs were also running.

```bash
scripts/smoke_pipeline.sh
```

Or step by step:

| Step | Command | Output |
| --- | --- | --- |
| 0. Build llama.cpp (pinned `b13119` / `d2640767`) | `scripts/build_llamacpp.sh` (add `--cuda` on a GPU box) | `third_party/llama.cpp/build/bin/` |
| 1. Data | `uv run python -m esg_llm.data` | `data/processed/*.jsonl`, `results/data_manifest.json` |
| 2. Fine-tune (smoke, CPU) | `uv run python -m esg_llm.train --smoke` | `outputs/qwen05b-esg-lora-smoke/adapter`, MLflow run in `mlflow.db` |
| 2. Fine-tune (real, GPU) | `uv run python -m esg_llm.train --config configs/mistral7b.yaml` | `outputs/mistral7b-esg-qlora/adapter` |
| 3a. Merge | `uv run python -m esg_llm.merge --smoke` (or `--config configs/mistral7b.yaml`) | `outputs/<run>/merged` |
| 3b. GGUF + quantize | `uv run python -m esg_llm.convert --hf-dir outputs/<run>/merged --name ft` | `models/gguf/ft-{F16,Q8_0,Q4_K_M}.gguf` + manifest |
| 3c. Base model GGUF | `uv run python -m esg_llm.convert --hf-repo Qwen/Qwen2.5-0.5B-Instruct --revision 7ae5576... --name base --quants` | `models/gguf/base-F16.gguf` |
| 4a. Benchmarks | `uv run python -m esg_llm.bench.run --config configs/bench_smoke.yaml` | `results/benchmarks.csv`, `results/raw/` |
| 4b. Report | `uv run python -m esg_llm.bench.report --readme README.md` | table, claims, `results/charts/*.png` |
| 6a. Retrieval eval | `uv run python -m esg_llm.rag.evaluate retrieval` | `results/rag_retrieval.csv` |
| 6b. RAG + RAGAS eval | see [RAG agent](#rag-agent) | `results/rag_e2e.json` |

`uv run` here means `uv run --frozen --extra cpu` (or `--extra gpu`).

Browse training runs with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`. That command needs the
full `mlflow` package; the locked environment has `mlflow-skinny`, which logs runs but has no UI.

### The real Mistral-7B run (not yet executed)

1. GPU with at least 24 GB (A10G, L4 or A100; a Colab T4 is too small and has no bf16). Accept the model
   terms for `mistralai/Mistral-7B-Instruct-v0.3` on Hugging Face if prompted, and set `HF_TOKEN`.
2. `uv sync --frozen --extra gpu`, then `scripts/build_llamacpp.sh --cuda`.
3. Run `esg_llm.train --config configs/mistral7b.yaml`, then merge, then convert with `--name ft`, as in the table.
4. Download the base model and convert it with `--hf-repo mistralai/Mistral-7B-Instruct-v0.3 --revision c170c70... --name base --quants`.
5. Run `esg_llm.bench.run --config configs/bench_mistral7b.yaml` (all layers on the GPU, results in
   `results/mistral7b/`). Then run `esg_llm.bench.report --results results/mistral7b`.

Disk needed: about 14.5 GB for the HF weights, 14.5 GB for the merged checkpoint, and about 14.5, 7.7 and
4.4 GB for the F16, Q8_0 and Q4_K_M GGUFs. These are the usual sizes for a 7B model, not measured here.

## Serve

`llama-server` runs in Docker, built from the same pinned commit. The GGUF is mounted read-only from
`models/gguf/`, so you can switch quantizations without rebuilding:

```bash
docker compose up -d --build llama-server
```

```bash
GGUF=ft-Q4_K_M.gguf docker compose up -d llama-server
```

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"esg","messages":[{"role":"user","content":"What does Scope 3 cover?"}],"max_tokens":64}'
```

The compose health check polls `/health`. `llama-server` returns 503 while the model is loading and 200
once it is ready. The `agent` service waits for `service_healthy`.

## RAG agent

`esg_llm.rag` contains a LangGraph graph: `retrieve → (any evidence?) → generate → validate citations`.
If retrieval returns nothing, the graph answers "insufficient evidence" without calling the LLM.
Retrieval fuses BM25 and `all-MiniLM-L6-v2` embedding rankings with reciprocal rank fusion (k = 60) over
800-character chunks of the 1,079 ESGenius source passages. Each question gets at most one chunk per
passage. Retrieved text is fenced as untrusted data in the prompt.

The backend is chosen with `LLM_BACKEND`:

| `LLM_BACKEND` | Uses | Settings |
| --- | --- | --- |
| `llamacpp` (default) | local `llama-server` | `LLAMACPP_BASE_URL` (default `http://localhost:8080/v1`) |
| `openrouter` | OpenRouter, paid, opt-in | `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` |
| `fake` | deterministic offline model for tests | none |

To serve the API:

```bash
uv run --frozen --extra cpu uvicorn esg_llm.api:app --port 8000
```

To ask a question:

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' -d '{"question":"What does TCFD recommend disclosing?"}'
```

Or run both services with Docker: `docker compose --profile agent up -d`.

**Langfuse tracing** is on only when `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` are
set. Traces contain prompts and retrieved passages, so use a Langfuse instance you control. The API's own
logs are allowlisted JSON events: run id, outcome, duration, backend, route and citation count. They
never include questions, passages or answers.

**Evaluation:**

```bash
uv run python -m esg_llm.rag.evaluate retrieval
```

```bash
LLAMACPP_BASE_URL=http://localhost:8080/v1 RAGAS_JUDGE_URL=http://localhost:8081/v1 \
  uv run python -m esg_llm.rag.evaluate e2e --limit 40 --ragas --readme README.md
```

The `e2e` command needs `llama-server` running the chosen GGUF on :8080 and the judge model served on :8081.

## Tests and CI

```bash
uv run --frozen --extra cpu pytest -q
```

| Suite | Covers |
| --- | --- |
| `tests/test_data.py` | cleaning, dedupe, deterministic passage-grouped split, record format, corpus |
| `tests/test_train_config.py` | YAML validation (unknown keys rejected), prompt/completion formatting |
| `tests/test_convert.py` | command building, error handling, and a real tiny-model round-trip through the pinned llama.cpp (`-m llamacpp`) |
| `tests/test_bench.py`, `tests/test_report.py` | letter extraction, judge parsing, percentiles, llama-bench/perplexity parsers, Wilson/McNemar, README injection |
| `tests/test_rag_api.py` | RRF, chunking, BM25/dense/hybrid search, backend switch, graph routing, prompt fencing, FastAPI contract, sanitized errors |

GitHub Actions (`.github/workflows/mistral-esg-llamacpp.yml` at the repo root) runs ruff (lint and
format) and the offline tests. It then builds llama.cpp (cached) and runs the integration test and
`scripts/smoke_pipeline.sh --ci`: 3 training steps and a tiny benchmark, to prove every stage runs.
The CI numbers are uploaded as an artifact and never reported.

## Layout

```
configs/          smoke.yaml, mistral7b.yaml (training); bench_*.yaml (benchmark variants)
scripts/          build_llamacpp.sh (pinned), smoke_pipeline.sh
src/esg_llm/      data, config, train, merge, convert, api
  bench/          llamacpp wrappers, quality metrics, run orchestrator, report
  rag/            retrieval (BM25 + dense + RRF), llm backends, LangGraph agent, evaluate
docker/           llama-server and agent Dockerfiles; docker-compose.yml at this level
results/          committed measurements (CSV/JSON/MD/PNG); raw predictions are gitignored
docs/walkthrough.html  step-by-step explainer: what, why, how, files per step
entrypoint.md     where I left off and how to resume
decisions.md      why things are the way they are (ADRs)
```

## Known limitations

- Only the 0.5B smoke model has been measured, on CPU only. GPU llama-bench numbers and every Mistral-7B
  number are missing until the GPU run happens.
- The smoke fine-tune is 60 steps, about 0.55 of an epoch. A longer run might change the quality
  numbers in either direction.
- Exact-match differences come from 165 questions; check the McNemar p-values before claiming small gaps.
- The judge (3.8B, Q4) and the RAGAS judge are small local models chosen to avoid paid API calls. Their
  scores are noisy, and RAGAS rows that the judge fails to parse are dropped and counted.
- ESGenius is multiple-choice. Free-form ESG answering is not evaluated.

Data: [ESGenius](https://huggingface.co/datasets/cy0307/ESGenius), Apache-2.0, pinned at `5fefe34`.
