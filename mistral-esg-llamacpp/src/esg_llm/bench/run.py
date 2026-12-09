"""Benchmark GGUF variants: llama-bench, perplexity, server latency, task quality, judge, size, RAM.

Usage: python -m esg_llm.bench.run --config configs/bench_smoke.yaml [--only ft-Q8_0] [--force]
Per-variant stage results are cached in results/raw/<variant>.json; --force recomputes them.
Writes results/benchmarks.csv and results/bench_meta.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml
from pydantic import BaseModel, ConfigDict

from esg_llm.bench import llamacpp as lc
from esg_llm.bench import quality as qm
from esg_llm.convert import DEFAULT_LLAMACPP, LlamaCpp

CSV_COLUMNS = [
    "variant",
    "base_model",
    "finetuned",
    "quant",
    "file_mb",
    "backend",
    "threads",
    "n_gpu_layers",
    "pp512_tps",
    "tg128_tps",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_n",
    "ppl",
    "ppl_err",
    "exact_match",
    "rouge_l",
    "unparseable_rate",
    "judge_mean",
    "judge_n",
    "n_test",
    "peak_rss_mb",
]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Variant(_S):
    name: str
    gguf: Path
    base_model: str
    finetuned: bool
    quant: str


class BenchCfg(_S):
    variants: list[Variant]
    threads: int = 4
    n_gpu_layers: int = 0
    data_dir: Path = Path("data/processed")
    results_dir: Path = Path("results")
    server_ctx: int = 2048
    latency_prompts: int = 30
    latency_max_tokens: int = 64
    quality_max_tokens: int = 96
    quality_limit: int | None = None
    ppl_ctx: int = 512
    judge_gguf: Path | None = None
    judge_name: str | None = None
    judge_limit: int = 60
    judge_max_tokens: int = 16


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def prompt_messages(rec: dict) -> list[dict]:
    return [m for m in rec["messages"] if m["role"] != "assistant"]


class Cache:
    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def get(self, key: str, force: bool):
        return None if force else self.data.get(key)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2) + "\n")


def bench_variant(v: Variant, cfg: BenchCfg, llama: LlamaCpp, force: bool) -> dict:
    raw = cfg.results_dir / "raw"
    cache = Cache(raw / f"{v.name}.json")
    t = cfg.threads

    def stage(key, fn):
        val = cache.get(key, force)
        if val is None:
            print(f"[{v.name}] {key} ...", flush=True)
            t0 = time.perf_counter()
            val = fn()
            val["stage_seconds"] = round(time.perf_counter() - t0, 1)
            cache.put(key, val)
        return val

    bench = stage("llama_bench", lambda: lc.run_llama_bench(llama, v.gguf, t, ngl=cfg.n_gpu_layers))
    ppl = stage(
        "perplexity",
        lambda: lc.run_perplexity(
            llama, v.gguf, cfg.data_dir / "val_perplexity.txt", t, cfg.ppl_ctx, cfg.n_gpu_layers
        ),
    )

    test = load_jsonl(cfg.data_dir / "test.jsonl", cfg.quality_limit)

    def served() -> dict:
        preds_path = raw / f"{v.name}-predictions.jsonl"
        with (
            lc.llama_server(llama, v.gguf, t, cfg.server_ctx, cfg.n_gpu_layers) as srv,
            httpx.Client(timeout=300) as client,
        ):
            lc.chat(client, srv.base_url, prompt_messages(test[0]), 8)  # warm-up, not timed
            lat = []
            for rec in test[: cfg.latency_prompts]:
                _, usage, dt = lc.chat(
                    client, srv.base_url, prompt_messages(rec), cfg.latency_max_tokens, ignore_eos=True
                )
                lat.append(dt * 1000)
            rows = []
            for rec in test:
                text, usage, dt = lc.chat(client, srv.base_url, prompt_messages(rec), cfg.quality_max_tokens)
                rows.append(
                    {
                        "id": rec["id"],
                        "gold": rec["answer"],
                        "reference": rec["answer_text"],
                        "prediction": text,
                        "pred_letter": qm.extract_letter(text),
                        "rouge_l": qm.rouge_l(text, rec["answer_text"]),
                        "latency_ms": dt * 1000,
                        "completion_tokens": usage.get("completion_tokens"),
                    }
                )
            peak = srv.rss.peak_bytes
        preds_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return {
            "latency_p50_ms": qm.percentile(lat, 50),
            "latency_p95_ms": qm.percentile(lat, 95),
            "latency_n": len(lat),
            "latency_max_tokens": cfg.latency_max_tokens,
            "peak_rss_mb": peak / 2**20,
            **qm.summarize(rows),
        }

    serve = stage("served", served)
    return {
        "variant": v.name,
        "base_model": v.base_model,
        "finetuned": v.finetuned,
        "quant": v.quant,
        "file_mb": v.gguf.stat().st_size / 2**20,
        "pp512_tps": bench.get("pp_tps"),
        "tg128_tps": bench.get("tg_tps"),
        "backend": bench.get("backend"),
        "threads": bench.get("threads"),
        "n_gpu_layers": bench.get("n_gpu_layers"),
        "_cpu": bench.get("cpu"),
        "_gpu": bench.get("gpu"),
        **{k: ppl[k] for k in ("ppl", "ppl_err")},
        **serve,
    }


def judge_all(cfg: BenchCfg, llama: LlamaCpp, results: list[dict], force: bool) -> None:
    """LLM-as-judge over the first judge_limit predictions of every variant (one judge server)."""
    if not cfg.judge_gguf:
        return
    raw = cfg.results_dir / "raw"
    test = {r["id"]: r for r in load_jsonl(cfg.data_dir / "test.jsonl")}
    todo = []
    for res in results:
        cache = Cache(raw / f"{res['variant']}.json")
        if cache.get("judge", force) is None:
            todo.append((res, cache))
    if todo:
        with (
            lc.llama_server(llama, cfg.judge_gguf, cfg.threads, 4096, cfg.n_gpu_layers) as srv,
            httpx.Client(timeout=300) as client,
        ):
            for res, cache in todo:
                print(f"[{res['variant']}] judge ...", flush=True)
                preds = load_jsonl(raw / f"{res['variant']}-predictions.jsonl")[: cfg.judge_limit]
                scores = []
                for p in preds:
                    msgs = qm.judge_messages(test[p["id"]]["question"], p["reference"], p["prediction"])
                    text, _, _ = lc.chat(client, srv.base_url, msgs, cfg.judge_max_tokens)
                    scores.append(qm.parse_judge(text))
                ok = [s for s in scores if s is not None]
                cache.put(
                    "judge",
                    {
                        "judge_mean": sum(ok) / len(ok) if ok else None,
                        "judge_n": len(ok),
                        "judge_failures": len(scores) - len(ok),
                        "judge_model": cfg.judge_name,
                    },
                )
    for res in results:
        res.update({k: v for k, v in Cache(raw / f"{res['variant']}.json").data["judge"].items()})


def write_outputs(cfg: BenchCfg, results: list[dict]) -> Path:
    out = cfg.results_dir / "benchmarks.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout
    meta = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "repo_commit": commit.strip() or None,
        "llama_cpp_commit": LlamaCpp(DEFAULT_LLAMACPP).commit(),
        "cpu": results[0].get("_cpu"),
        "gpu": results[0].get("_gpu"),
        "machine": {"platform": platform.platform(), "logical_cpus": os.cpu_count()},
        "settings": cfg.model_dump(mode="json", exclude={"variants"}),
        "variants": [v.model_dump(mode="json") for v in cfg.variants],
    }
    (cfg.results_dir / "bench_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark GGUF variants")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--only", nargs="*", help="variant names to (re)run")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--llama-cpp", type=Path, default=DEFAULT_LLAMACPP)
    args = ap.parse_args(argv)
    cfg = BenchCfg.model_validate(yaml.safe_load(args.config.read_text()))
    llama = LlamaCpp(args.llama_cpp)
    llama.check("llama-bench", "llama-perplexity", "llama-server")
    results = []
    for v in cfg.variants:
        if not v.gguf.exists():
            raise SystemExit(f"missing {v.gguf}; run the convert step first")
        force = args.force and (not args.only or v.name in args.only)
        results.append(bench_variant(v, cfg, llama, force))
    judge_all(cfg, llama, results, args.force)
    print(f"wrote {write_outputs(cfg, results)}")


if __name__ == "__main__":
    main()
