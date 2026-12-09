"""Evaluate the RAG agent.

1. Retrieval (deterministic, no LLM): ESGenius names the gold source passage for every question, so
   we score hit@k and MRR@10 for BM25, dense and hybrid (RRF) retrieval on the test split.
2. End-to-end: run the LangGraph agent (LLM_BACKEND, default local llama-server) on test questions;
   option-letter exact match with retrieval, plus RAGAS metrics scored by a judge LLM served from an
   OpenAI-compatible endpoint (RAGAS_JUDGE_URL, default a second local llama-server).

Usage:
  python -m esg_llm.rag.evaluate retrieval
  python -m esg_llm.rag.evaluate e2e --limit 40 [--ragas]
  python -m esg_llm.rag.evaluate render --readme README.md   # re-render from saved results only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

from esg_llm.bench.quality import extract_letter
from esg_llm.rag.retrieval import HybridRetriever, build_retriever

MODES = ("bm25", "dense", "hybrid")


def gold_passage_id(rec: dict) -> str:
    return hashlib.sha1(f"{rec['ref_doc']}::{rec['ref_page']}".encode()).hexdigest()[:12]


def user_question(rec: dict) -> str:
    return next(m["content"] for m in rec["messages"] if m["role"] == "user")


def retrieval_metrics(retriever: HybridRetriever, records: list[dict], mode: str, ks=(1, 3, 5)) -> dict:
    hits = {k: 0 for k in ks}
    rr = []
    for rec in records:
        gold = gold_passage_id(rec)
        ranked = [h.chunk.passage_id for h in retriever.search(rec["question"], k=10, mode=mode)]
        rank = ranked.index(gold) + 1 if gold in ranked else None
        for k in ks:
            hits[k] += bool(rank and rank <= k)
        rr.append(1 / rank if rank else 0.0)
    n = len(records)
    return {"mode": mode, "n": n, **{f"hit@{k}": hits[k] / n for k in ks}, "mrr@10": sum(rr) / n}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def run_retrieval(args) -> None:
    retriever = build_retriever(args.data / "corpus.jsonl", args.index)
    test = load_jsonl(args.data / "test.jsonl")
    rows = [retrieval_metrics(retriever, test, m) for m in MODES]
    out = args.results / "rag_retrieval.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(out.read_text())


def ragas_scores(samples: list[dict], judge_url: str, judge_model: str) -> dict:
    """Score with RAGAS using an OpenAI-compatible judge and local MiniLM embeddings."""
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall

    from esg_llm.rag.retrieval import EMBED_MODEL, EMBED_REVISION

    judge = LangchainLLMWrapper(
        ChatOpenAI(
            model=judge_model,
            base_url=judge_url,
            api_key="not-needed",
            temperature=0,
            max_tokens=1024,
            timeout=600,
        )
    )
    emb = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name=EMBED_MODEL, model_kwargs={"device": "cpu", "revision": EMBED_REVISION}
        )
    )
    ds = EvaluationDataset.from_list(samples)
    metrics = [Faithfulness(), LLMContextRecall(), LLMContextPrecisionWithReference()]
    res = evaluate(
        ds,
        metrics=metrics,
        llm=judge,
        embeddings=emb,
        show_progress=False,
        run_config=RunConfig(timeout=900, max_workers=1, max_retries=1),
        raise_exceptions=False,
    )
    df = res.to_pandas()
    out = {}
    for col in ("faithfulness", "context_recall", "llm_context_precision_with_reference"):
        vals = [v for v in df[col].tolist() if v == v]  # drop NaN (judge parse failures)
        out[col] = statistics.fmean(vals) if vals else None
        out[f"{col}_n"] = len(vals)
    return out


def run_e2e(args) -> None:
    from esg_llm.rag.agent import ask, build_graph
    from esg_llm.rag.llm import make_chat_model

    retriever = build_retriever(args.data / "corpus.jsonl", args.index)
    llm, backend = make_chat_model()
    graph = build_graph(retriever, llm)
    test = load_jsonl(args.data / "test.jsonl")[: args.limit]
    rows, samples = [], []
    for rec in test:
        t0 = time.perf_counter()
        st = ask(graph, user_question(rec), top_k=args.top_k)
        rows.append(
            {
                "id": rec["id"],
                "gold": rec["answer"],
                "pred": extract_letter(st["answer"]),
                "grounded": st["grounded"],
                "latency_s": time.perf_counter() - t0,
                "gold_retrieved": gold_passage_id(rec) in {h.chunk.passage_id for h in st["hits"]},
            }
        )
        samples.append(
            {
                "user_input": rec["question"],
                "response": st["answer"],
                "retrieved_contexts": [h.chunk.text for h in st["hits"]],
                "reference": rec["answer_text"],
            }
        )
    lat = sorted(r["latency_s"] for r in rows)
    summary = {
        "backend": backend,
        "n": len(rows),
        "top_k": args.top_k,
        "rag_exact_match": sum(r["pred"] == r["gold"] for r in rows) / len(rows),
        "grounded_rate": sum(r["grounded"] for r in rows) / len(rows),
        "gold_passage_in_context": sum(r["gold_retrieved"] for r in rows) / len(rows),
        "latency_p50_s": statistics.median(lat),
    }
    raw = args.results / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "rag_e2e_samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    if args.ragas:
        t0 = time.perf_counter()
        summary.update(ragas_scores(samples[: args.ragas_limit], args.judge_url, args.judge_model))
        summary["ragas_n"] = min(args.ragas_limit, len(samples))
        summary["ragas_judge"] = args.judge_name or args.judge_model
        summary["ragas_seconds"] = round(time.perf_counter() - t0, 1)
    (args.results / "rag_e2e.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def closed_book_comparison(results: Path, variant: str = "ft-Q8_0") -> dict | None:
    """Pair RAG answers with the closed-book predictions of the served variant, question by question."""
    from esg_llm.bench.report import mcnemar_exact

    samples_p, preds_p = (
        results / "raw" / "rag_e2e_samples.jsonl",
        results / "raw" / f"{variant}-predictions.jsonl",
    )
    test_p = Path("data/processed/test.jsonl")
    if not (samples_p.exists() and preds_p.exists() and test_p.exists()):
        return None
    samples = load_jsonl(samples_p)
    test = load_jsonl(test_p)[: len(samples)]
    closed = {r["id"]: r["pred_letter"] == r["gold"] for r in load_jsonl(preds_p)}
    rag = {t["id"]: extract_letter(s["response"]) == t["answer"] for t, s in zip(test, samples, strict=True)}
    ids = [i for i in rag if i in closed]
    b = sum(rag[i] and not closed[i] for i in ids)
    c = sum(closed[i] and not rag[i] for i in ids)
    return {
        "variant": variant,
        "n": len(ids),
        "rag": sum(rag[i] for i in ids) / len(ids),
        "closed": sum(closed[i] for i in ids) / len(ids),
        "p": mcnemar_exact(b, c),
        "b": b,
        "c": c,
    }


def render_rag_md(results: Path) -> str:
    """Markdown for the README, built only from results/rag_retrieval.csv and results/rag_e2e.json."""
    parts = ["## RAG results\n"]
    rcsv = results / "rag_retrieval.csv"
    if rcsv.exists():
        with rcsv.open() as f:
            rows = list(csv.DictReader(f))
        parts.append(
            f"Retrieval of the gold source passage for the {rows[0]['n']} test questions "
            "(question stem as the query; no LLM involved):\n"
        )
        parts.append("| Retriever | hit@1 | hit@3 | hit@5 | MRR@10 |\n| --- | ---: | ---: | ---: | ---: |")
        for r in rows:
            parts.append(
                f"| {r['mode']} | {float(r['hit@1']):.1%} | {float(r['hit@3']):.1%} | "
                f"{float(r['hit@5']):.1%} | {float(r['mrr@10']):.3f} |"
            )
        parts.append("")
    e2e = results / "rag_e2e.json"
    if e2e.exists():
        j = json.loads(e2e.read_text())
        parts.append(
            f"End-to-end agent on the first {j['n']} test questions, backend `{j['backend']}`, "
            f"top_k={j['top_k']}:\n"
        )
        parts.append("| Metric | Value |\n| --- | ---: |")
        parts.append(f"| Option exact match with retrieval | {j['rag_exact_match']:.1%} |")
        parts.append(f"| Gold passage in retrieved context | {j['gold_passage_in_context']:.1%} |")
        parts.append(f"| Answers with a valid citation | {j['grounded_rate']:.1%} |")
        parts.append(f"| p50 agent latency | {j['latency_p50_s']:.2f} s |")
        for key, label in (
            ("faithfulness", "RAGAS faithfulness"),
            ("context_recall", "RAGAS context recall"),
            ("llm_context_precision_with_reference", "RAGAS context precision"),
        ):
            if j.get(key) is not None:
                parts.append(
                    f"| {label} (scored {j[key + '_n']} of first {j.get('ragas_n', j['n'])}) | {j[key]:.3f} |"
                )
        cmp = closed_book_comparison(results)
        if cmp:
            parts.append(
                f"| Closed-book exact match, same questions ({cmp['variant']}) | {cmp['closed']:.1%} |"
            )
            parts.append(f"| Paired McNemar p (RAG vs closed-book) | {cmp['p']:.3g} |")
        if j.get("ragas_judge"):
            parts.append(f"\nRAGAS judge: {j['ragas_judge']}.")
        parts.append("")
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="RAG evaluation")
    ap.add_argument("what", choices=["retrieval", "e2e", "render"])
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--index", type=Path, default=Path("data/index"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--ragas", action="store_true")
    ap.add_argument("--ragas-limit", type=int, default=20, help="RAGAS scores only the first N samples")
    ap.add_argument("--judge-url", default=os.environ.get("RAGAS_JUDGE_URL", "http://localhost:8081/v1"))
    ap.add_argument("--judge-model", default=os.environ.get("RAGAS_JUDGE_MODEL", "judge"))
    ap.add_argument("--judge-name", default=os.environ.get("RAGAS_JUDGE_NAME"))
    ap.add_argument("--readme", type=Path, help="inject RAG results between README markers")
    args = ap.parse_args(argv)
    args.results.mkdir(parents=True, exist_ok=True)
    if args.what == "retrieval":
        run_retrieval(args)
    elif args.what == "e2e":
        run_e2e(args)
    if args.readme:
        from esg_llm.bench.report import inject

        print(f"README updated: {inject(args.readme, 'RAG', render_rag_md(args.results))}")


if __name__ == "__main__":
    main()
