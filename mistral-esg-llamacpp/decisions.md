# Decisions: mistral-esg-llamacpp

These are my architecture decision records for this subproject. The format is the same as the repo-level
[`../decisions.md`](../decisions.md). I record a decision when it shaped the code or the benchmark
method. When the evidence for a decision comes from a measurement, I point to the file it came from.
All measurements so far come from the **smoke run**: Qwen2.5-0.5B-Instruct on a 4-core Xeon with no
GPU. I mark anything that has not been measured yet.

Statuses: Proposed, Accepted, Rejected, Deprecated or Superseded. Accepted means I'm building on the
decision. It does not mean every consequence has been validated.

## Index

| ID | Decision | Status | Evidence |
| --- | --- | --- | --- |
| D-01 | ESGenius as the dataset, split by source passage | Accepted | `results/data_manifest.json` |
| D-02 | One uv-locked env pinned to llama.cpp's converter versions | Accepted | conversion + tests ran in it |
| D-03 | Mistral-7B QLoRA for the real run, Qwen2.5-0.5B LoRA for `--smoke` | Accepted | smoke ran; GPU run pending |
| D-04 | Completion-only loss on `"<letter>. <option text>"` targets | Accepted | `results/train_summary_smoke.json` |
| D-05 | Pin llama.cpp to `b13119` and build it from a script | Accepted | `results/gguf/*-manifest.json` |
| D-06 | Merge LoRA into a bf16 base before GGUF conversion | Accepted | conversion round-trip test |
| D-07 | Benchmark method: fixed-token latency, separate quality pass, server peak RSS | Accepted | `results/bench_meta.json` |
| D-08 | Local judge from a different model family, no paid API | Accepted | `results/benchmarks.csv` (judge columns) |
| D-09 | Serve Q8_0 by default | Accepted for CPU; revisit on GPU | `results/benchmarks.csv` |
| D-10 | Hybrid BM25 + dense retrieval with RRF | Accepted, benefit not shown | `results/rag_retrieval.csv` |
| D-11 | LLM backend switched by `LLM_BACKEND` | Accepted | `tests/test_rag_api.py` |
| D-12 | Langfuse tracing opt-in; allowlisted API logs | Accepted | `tests/test_rag_api.py` |
| D-13 | MLflow with a SQLite backend | Accepted | MLflow run `164d0a76…` in local `mlflow.db` |
| D-14 | Fix position bias by shuffling options in training | Proposed | base/fine-tune letter distributions |
| D-15 | Teach citations through training targets, not only the prompt | Proposed | `results/rag_e2e.json` (0% cited) |

## D-01: ESGenius as the dataset, split by source passage
- **Date:** 2026-12-09
- **Status:** Accepted
- **Context:** I needed ESG/sustainability Q&A with reference answers, an open licence, at least 100 test
  questions, and documents I could also use for RAG.
- **Decision:** I use `cy0307/ESGenius` (Apache-2.0), pinned at HF revision `5fefe34` and checked by
  sha256. It has 1,136 multiple-choice questions over IPCC, GRI, CDP, IFRS/ISSB, TCFD and SASB material,
  and each question has its supporting source passage. I drop malformed rows and one duplicate question.
  I split by hashing `ref_doc::ref_page`, so no passage that supports a test question appears in
  training. The result is 869 train, 101 val and 165 test questions, with zero group overlap. The 1,079
  unique passages become the RAG corpus.
- **Alternatives:** `yasserrmd/esg-assistant` has 6.5k synthetic free-form answers, but no licence tag
  and generated references. `stepkurniawan/qa_sustainability_wiki` (MIT) is too small and off-topic.
  A random row split would leak passages, because 53 passages back more than one question (up to 3).
- **Consequences:** Exact match on the option letter is unambiguous. The task is multiple-choice, so I
  don't measure free-form answer quality. ROUGE-L against `"<letter>. <text>"` mostly measures format.
- **Validation:** `tests/test_data.py`; `results/data_manifest.json` records counts, the label
  distribution and zero overlap.
- **Revisit when:** I add a free-form ESG dataset with references.

## D-02: One uv-locked env pinned to llama.cpp's converter versions
- **Date:** 2026-12-09
- **Status:** Accepted
- **Context:** `convert_hf_to_gguf.py` at `b13119` requires `transformers==4.57.6`, `torch==2.11`
  and `numpy~=2.2.6`. Training, merging and conversion all need transformers.
- **Decision:** I keep one `pyproject.toml` + `uv.lock` with those pins, and peft/trl versions that
  resolve against them (peft 0.18.1, trl 0.26.2). The `cpu` extra pulls the CPU torch wheel and the `gpu`
  extra pulls cu128 torch plus bitsandbytes. uv `conflicts` keeps the two apart.
- **Alternatives:** Separate train and convert environments mean two lockfiles and a handoff. Leaving
  transformers unpinned risks a converter break.
- **Consequences:** Upgrading llama.cpp means re-checking these pins. llama.cpp also pins
  `protobuf<5`, but our lock has protobuf 7 (pulled in by other dependencies); the real conversion test
  passes with it. Running `uv add` without `--extra cpu` once swapped in CUDA torch; always sync with an extra.
- **Validation:** `tests/test_convert.py::test_tiny_model_roundtrip_through_real_llamacpp` and the smoke run.
- **Revisit when:** I bump the llama.cpp pin.

## D-03: Mistral-7B QLoRA for the real run, Qwen2.5-0.5B LoRA for `--smoke`
- **Date:** 2026-12-09
- **Status:** Accepted (smoke measured; Mistral run **not executed**)
- **Context:** bitsandbytes 4-bit needs CUDA, and this machine has no GPU. I still wanted every stage to
  run end to end on CPU in minutes.
- **Decision:** `configs/mistral7b.yaml` uses QLoRA: NF4, double quantization, bf16 compute, r=16,
  alpha=32, all linear layers, 2 epochs and gradient checkpointing. Mistral's template has no system
  role, so the system prompt is merged into the user turn. `--smoke` loads `configs/smoke.yaml`: plain
  LoRA, same r/alpha, on a bf16 base on CPU, 60 steps × 8 examples. The trainer refuses 4-bit on a
  machine without CUDA instead of silently falling back.
- **Consequences:** The smoke run checks the code path and gives real numbers, but only for a 0.5B
  model. Nothing about 7B quality or speed follows from it.
- **Validation:** The smoke run took 726 s on 4 cores. Eval loss on 48 val examples was 0.0657 after 3
  steps (plumbing run) and 0.0344 after 60 steps (`results/train_summary_smoke.json`).
- **Revisit when:** The GPU run produces `results/mistral7b/`.

## D-04: Completion-only loss on `"<letter>. <option text>"` targets
- **Date:** 2026-12-09
- **Status:** Accepted
- **Context:** Training on the whole conversation would teach the model to reproduce questions.
- **Decision:** I use TRL's conversational prompt/completion format with `completion_only_loss=True`.
- **Consequences:** Most target tokens copy option text from the prompt, so loss and token accuracy
  look excellent from the start: token accuracy was 0.98 after 3 steps. **Loss is not a quality signal
  here.** Test exact match is. The perplexity text is plain prose rather than chat format, and the
  fine-tune's val perplexity rose from 6.780 (base) to 7.100, while exact match rose from 24.2% to
  59.4%. I only use perplexity to compare quantizations of the same model.
- **Revisit when:** I add free-form explanations to targets.

## D-05: Pin llama.cpp to `b13119` and build it from a script
- **Date:** 2026-12-09
- **Status:** Accepted
- **Decision:** `scripts/build_llamacpp.sh` fetches commit `d2640767401f…` (tag `b13119`), checks that
  `HEAD` matches, and builds only the tools I use. `--cuda` adds the CUDA backend. The Dockerfile and CI
  use the same commit. Every GGUF manifest records the commit and a sha256.
- **Consequences:** Results stay comparable across machines and over time. Newer quant types or
  optimizations need a deliberate bump.
- **Validation:** The build took 3 min 18 s on 4 cores; the manifests list the commit.

## D-06: Merge LoRA into a bf16 base before GGUF conversion
- **Date:** 2026-12-09
- **Status:** Accepted
- **Decision:** `esg_llm.merge` loads the un-quantized base in bf16, even for QLoRA, then applies
  `merge_and_unload()` and saves safetensors with the tokenizer. llama.cpp then converts to F16 and
  quantizes.
- **Alternatives:** Merging into 4-bit weights would bake bitsandbytes rounding into the export before
  llama.cpp quantizes again. Keeping the adapter separate (llama.cpp `--lora`) is possible but makes
  benchmarks less comparable.
- **Validation:** The real-tokenizer round-trip test, plus the served answers checked during the smoke run.

## D-07: Benchmark method
- **Date:** 2026-12-09
- **Status:** Accepted
- **Decision:**
  - llama-bench measures pp512/tg128 with 3 repeats and 4 threads.
  - llama-perplexity runs on the val text at ctx 512.
  - Latency is end-to-end through `llama-server`. I send 30 test prompts one at a time, each forced to
    exactly 64 output tokens (`ignore_eos`), and report p50/p95.
  - Quality is a separate pass over all 165 test questions at temperature 0.
  - Peak RAM is the server process's peak RSS, sampled every 50 ms.
  - The bench runs with nothing else using the CPU. The judge pass and the RAG eval ran later, when
    timing no longer mattered.
- **Why fixed tokens:** The fine-tune writes about 28 tokens per answer and the base about 4. Timing the
  natural answers would make the base look faster for the wrong reason.
- **Consequences:** Latency reflects a single user at a time. I did not measure concurrent throughput.
  Stage results are cached per variant in `results/raw/`, so a crash doesn't redo finished work.

## D-08: Local judge from a different model family, no paid API
- **Date:** 2026-12-09
- **Status:** Accepted
- **Context:** The repo rules forbid paid provider calls unless I authorize them. A Qwen judge would
  share a family with the model it grades, which invites self-preference bias.
- **Decision:** The judge is Phi-4-mini-instruct Q4_K_M (MIT; bartowski GGUF at `7ff82c2`, 2.49 GB),
  served by the same pinned `llama-server`. It scores 1–5 against the reference on the first 60 test
  answers of each variant. The candidate text is fenced and marked untrusted in the judge prompt.
- **Consequences:** It is free and reproducible offline, but a 3.8B judge at Q4 is noisy. I treat it
  as secondary to exact match. In my run, 240 judgements took about 17 minutes of wall time (roughly 4 s each), with other jobs sharing the CPU.

## D-09: Serve Q8_0 by default
- **Date:** 2026-12-09
- **Status:** Accepted for CPU serving; revisit with GPU numbers
- **Evidence** (`results/benchmarks.csv`, smoke model, CPU):

  | | F16 | Q8_0 | Q4_K_M |
  | --- | ---: | ---: | ---: |
  | p50 latency | 2,790 ms | 1,155 ms | 1,727 ms |
  | Test exact match | 59.4% | 57.6% | 56.4% |
  | Peak RSS | 2,254 MiB | 1,426 MiB | 966 MiB |

- **Decision:** `docker-compose.yml` serves `ft-Q8_0.gguf` by default. Set `GGUF=ft-Q4_K_M.gguf` when
  memory matters more than latency.
- **Why not Q4_K_M:** On this AVX-512/AMX Xeon, Q8_0 prompt processing ran at 1,398 tok/s, against 465
  tok/s for Q4_K_M and 304 tok/s for F16. The int8 kernels beat both F16 matmuls and K-quant
  dequantization. This depends on the hardware; on a GPU or a memory-bound laptop, Q4_K_M may win.
- **Revisit when:** Mistral-7B GPU numbers exist.

## D-10: Hybrid BM25 + dense retrieval with RRF
- **Date:** 2026-12-09
- **Status:** Accepted; its benefit over dense alone is **not** demonstrated
- **Decision:** I chunk passages to about 800 characters with 120 overlap. BM25 (`rank-bm25`) and
  `all-MiniLM-L6-v2` (pinned `1110a24`) each produce a top-50 ranking, fused with RRF at k=60, keeping at
  most one chunk per passage.
- **Evidence:** For gold-passage retrieval on the 165 test questions (`results/rag_retrieval.csv`):

  | Retriever | hit@1 | hit@5 | MRR@10 |
  | --- | ---: | ---: | ---: |
  | BM25 | 43.6% | 75.8% | 0.574 |
  | Dense | 52.1% | 76.4% | 0.619 |
  | Hybrid | 52.1% | 75.8% | 0.628 |

  Hybrid ties dense at hit@1, is 0.6 pp lower at hit@5, and has a slightly higher MRR. I keep it
  because BM25 helps exact-term queries (standard names, codes) that this question set
  under-represents. I can't claim from this data that it beats dense.
- **End-to-end** (`results/rag_e2e.json`): the agent over `ft-Q8_0` reached 64.2% exact match on all
  165 test questions, against 57.6% closed-book. The paired McNemar test gives p = 0.035 (17 vs 6
  discordant). The agent also uses a different prompt, so the gain mixes retrieval with prompt
  effects. With the options included in the query, the gold passage was in the top-3 context 89.1% of
  the time.
- **Revisit when:** I have queries with standard codes, or a reranker.

## D-11: LLM backend switched by `LLM_BACKEND`
- **Date:** 2026-12-09
- **Status:** Accepted
- **Decision:** `llamacpp` (the default local `llama-server`), `openrouter` (opt-in and paid; needs
  `OPENROUTER_API_KEY` + `OPENROUTER_MODEL`) or `fake` (deterministic, used in tests and CI). All real
  backends go through `ChatOpenAI` with a timeout, `max_retries` and `max_tokens`. This follows the
  root ADR-001 provider boundary.

## D-12: Langfuse tracing opt-in; allowlisted API logs
- **Date:** 2026-12-09
- **Status:** Accepted; Langfuse export not verified live
- **Decision:** The Langfuse callback attaches only when `LANGFUSE_PUBLIC_KEY` and
  `LANGFUSE_SECRET_KEY` are set, because traces contain prompts and passages. The FastAPI logs are
  allowlisted JSON fields only. Upstream errors return a generic 502, and the exception text is never
  echoed.
- **Validation:** Tests cover the off-by-default behaviour, the log fields and the sanitized 502. I had
  no Langfuse instance here. With keys set and the host unreachable, the
  handler did emit spans and tried OTLP export to `/api/public/otel/v1/traces`; the failed export did
  not affect the answer (`test_langfuse_enabled_but_unreachable_does_not_break_answers`). Ingestion into
  a real Langfuse instance is **unverified**.

## D-13: MLflow with a SQLite backend
- **Date:** 2026-12-09
- **Status:** Accepted
- **Context:** MLflow 3.18 refuses the `./mlruns` file store by default.
- **Decision:** I use `sqlite:///mlflow.db`, which is gitignored. `mlflow-skinny` plus SQLAlchemy and
  Alembic keep the env small. The UI needs the full `mlflow` package.

## D-14: Fix position bias by shuffling options in training
- **Date:** 2026-12-09
- **Status:** Proposed
- **Context:** The base model answered "B" on 133 of 165 test questions. The fine-tune predicted "A" 83
  times, against 45 gold A answers.
- **Decision proposed:** Augment the training data by permuting the option order, remapping the gold
  letter for each permutation, then compare the predicted-letter distribution and exact match against
  the current run.
- **Validation before acceptance:** The predicted-letter distribution should get closer to the gold
  distribution without lowering exact match, using the McNemar comparison that `report.py` already
  computes.

## D-15: Teach citations through training targets, not only the prompt
- **Date:** 2026-12-09
- **Status:** Proposed
- **Context:** The RAG prompt asks for `[n]` citations, but the fine-tuned 0.5B model cited nothing in 165
  answers (`grounded_rate` 0.0). It answers in its trained `"<letter>. <text>"` format. RAGAS
  faithfulness on 18 scored samples was 0.583.
- **Decision proposed:** Add RAG-style training examples whose targets include the citation of the
  gold passage, using the retrieved context as the prompt. ESGenius gives the gold passage, so the
  targets can be built without an LLM.
- **Validation before acceptance:** Grounded rate and RAGAS faithfulness go up, and RAG exact match
  does not drop (McNemar against the current run).
