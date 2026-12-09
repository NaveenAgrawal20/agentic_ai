"""Render results/benchmarks.csv into a markdown table and PNG charts.

Usage: python -m esg_llm.bench.report [--results results]
Every number comes from the CSV written by esg_llm.bench.run; nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

SERIES = "#257de0"  # categorical slot 1 (dataviz reference palette)
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

PANELS = [  # (column, title, higher_is_better, fmt)
    ("exact_match", "Test exact match (higher = better)", True, "{:.1%}"),
    ("ppl", "Val perplexity (lower = better)", False, "{:.3f}"),
    ("latency_p50_ms", "p50 latency, ms (lower = better)", False, "{:.0f}"),
    ("tg128_tps", "Generation tok/s (higher = better)", True, "{:.1f}"),
    ("pp512_tps", "Prompt tok/s (higher = better)", True, "{:.0f}"),
    ("file_mb", "GGUF size, MiB (lower = better)", False, "{:.0f}"),
]

TABLE = [  # (column, header, fmt)
    ("variant", "Variant", "{}"),
    ("file_mb", "Size (MiB)", "{:.0f}"),
    ("pp512_tps", "pp512 tok/s", "{:.1f}"),
    ("tg128_tps", "tg128 tok/s", "{:.1f}"),
    ("latency_p50_ms", "p50 ms", "{:.0f}"),
    ("latency_p95_ms", "p95 ms", "{:.0f}"),
    ("ppl", "Val PPL", "{:.3f}"),
    ("exact_match", "Test EM", "{:.1%}"),
    ("rouge_l", "ROUGE-L", "{:.3f}"),
    ("judge_mean", "Judge (1-5)", "{:.2f}"),
    ("peak_rss_mb", "Peak RSS (MiB)", "{:.0f}"),
]


def read_rows(path: Path) -> list[dict]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = (
                    float(v)
                    if v not in ("", None)
                    and k not in ("variant", "base_model", "quant", "backend", "finetuned")
                    else v
                )
            except ValueError:
                pass
    return rows


def fmt(value, spec: str) -> str:
    if value in ("", None):
        return "n/a"
    return spec.format(value)


def markdown_table(rows: list[dict], meta: dict) -> str:
    head = "| " + " | ".join(h for _, h, _ in TABLE) + " |"
    sep = "| " + " | ".join("---" if c == "variant" else "---:" for c, _, _ in TABLE) + " |"
    body = ["| " + " | ".join(fmt(r.get(c), s) for c, _, s in TABLE) + " |" for r in rows]
    s = meta.get("settings", {})
    n_test = int(rows[0]["n_test"]) if rows and rows[0].get("n_test") not in ("", None) else "n/a"
    judge_n = int(rows[0]["judge_n"]) if rows and rows[0].get("judge_n") not in ("", None) else "n/a"
    notes = [
        f"Hardware: {meta.get('cpu')} ({meta.get('machine', {}).get('logical_cpus')} logical CPUs), "
        f"GPU: {meta.get('gpu') or 'none'}; backend {rows[0].get('backend') if rows else 'n/a'}, "
        f"{s.get('threads')} threads.",
        f"llama.cpp `{(meta.get('llama_cpp_commit') or '')[:10]}`; generated {meta.get('generated_utc')} "
        f"from repo commit `{meta.get('repo_commit')}`.",
        f"Latency: {s.get('latency_prompts')} test prompts, {s.get('latency_max_tokens')} forced output "
        "tokens each, one request at a time via llama-server `/v1/chat/completions`.",
        f"Quality: {n_test} held-out test questions, temperature 0. Judge: {judge_n} answers per variant "
        f"scored by `{meta.get('settings', {}).get('judge_name')}`.",
        f"Perplexity: llama-perplexity on the val split text, ctx {s.get('ppl_ctx')}.",
    ]
    return "\n".join([head, sep, *body, "", *[f"- {n}" for n in notes]]) + "\n"


def charts(rows: list[dict], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_2,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT,
            "axes.edgecolor": GRID,
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [r["variant"] for r in rows]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), dpi=150)
    for ax, (col, title, _, spec) in zip(axes.flat, PANELS, strict=True):
        vals = [r.get(col) if isinstance(r.get(col), float) else 0.0 for r in rows]
        y = range(len(names))
        ax.barh(y, vals, height=0.5, color=SERIES)
        ax.set_yticks(list(y), names)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        top = max(vals) if vals else 1
        ax.set_xlim(0, top * 1.25 or 1)
        for i, v in enumerate(vals):
            ax.text(v + top * 0.02, i, fmt(v, spec), va="center", fontsize=8.5, color=TEXT)
        if col == "exact_match":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    p1 = out_dir / "metrics.png"
    fig.savefig(p1)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    xs = [r["latency_p50_ms"] for r in rows]
    ys = [r["exact_match"] for r in rows]
    ax.scatter(xs, ys, s=70, color=SERIES, edgecolors="white", linewidths=2, zorder=3)
    for x, y, n in zip(xs, ys, names, strict=True):
        ax.annotate(n, (x, y), xytext=(7, 5), textcoords="offset points", fontsize=8.5, color=TEXT)
    ax.set_xlabel("p50 end-to-end latency, ms (64 output tokens)")
    ax.set_ylabel("Test exact match")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Quality vs latency (up and left is better)", loc="left", fontsize=10)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    xpad = (max(xs) - min(xs)) * 0.25 or max(xs) * 0.1
    ax.set_xlim(min(xs) - xpad, max(xs) + xpad * 1.6)
    fig.tight_layout()
    p2 = out_dir / "quality_vs_latency.png"
    fig.savefig(p2)
    plt.close(fig)
    return [p1, p2]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    ph = k / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b, c (binomial, p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def load_predictions(results: Path, variant: str) -> dict[str, bool] | None:
    p = results / "raw" / f"{variant}-predictions.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return {r["id"]: r["pred_letter"] == r["gold"] for r in rows}


def pct(new: float, old: float) -> float:
    return (new - old) / old * 100


def em_comparison(results: Path, a: dict, b: dict) -> str:
    """'A vs B' exact-match sentence with the paired McNemar test when predictions are available."""
    pa, pb = load_predictions(results, a["variant"]), load_predictions(results, b["variant"])
    diff = (a["exact_match"] - b["exact_match"]) * 100
    text = f"exact match {a['exact_match']:.1%} vs {b['exact_match']:.1%} ({diff:+.1f} pp)"
    if pa and pb:
        ids = pa.keys() & pb.keys()
        only_a = sum(pa[i] and not pb[i] for i in ids)
        only_b = sum(pb[i] and not pa[i] for i in ids)
        pval = mcnemar_exact(only_a, only_b)
        verdict = "significant at 0.05" if pval < 0.05 else "not significant at 0.05"
        text += f", paired McNemar p={pval:.3g} on {len(ids)} questions ({verdict})"
    return text


def claims(rows: list[dict], results: Path) -> str:
    """Resume-style claims computed from the CSV; every number below is derived, none typed."""
    by = {r["variant"]: r for r in rows}
    out = []
    model = rows[0]["base_model"] if rows else "?"
    f16 = by.get("ft-F16")
    for q in ("Q8_0", "Q4_K_M"):
        v = by.get(f"ft-{q}")
        if not (f16 and v):
            continue
        lat = pct(v["latency_p50_ms"], f16["latency_p50_ms"])
        tg = pct(v["tg128_tps"], f16["tg128_tps"])
        size = pct(v["file_mb"], f16["file_mb"])
        dppl = v["ppl"] - f16["ppl"]
        out.append(
            f"- **{q} vs F16** (fine-tuned {model}, CPU): p50 latency {'cut' if lat < 0 else 'raised'} by "
            f"{abs(lat):.1f}% ({f16['latency_p50_ms']:.0f} -> {v['latency_p50_ms']:.0f} ms), generation "
            f"{tg:+.1f}% tok/s, file size {size:+.1f}%, val perplexity {dppl:+.3f} "
            f"({pct(v['ppl'], f16['ppl']):+.2f}%; F16 PPL {f16['ppl']:.3f} +/- {f16['ppl_err']:.3f}); "
            f"{em_comparison(results, v, f16)}."
        )
    base = by.get("base-F16")
    if f16 and base:
        n = int(f16["n_test"])
        lo, hi = wilson(round(f16["exact_match"] * n), n)
        blo, bhi = wilson(round(base["exact_match"] * n), n)
        out.append(
            f"- **LoRA fine-tune vs base** (both F16): {em_comparison(results, f16, base)}; 95% Wilson CI "
            f"fine-tuned [{lo:.1%}, {hi:.1%}] vs base [{blo:.1%}, {bhi:.1%}]. Val perplexity "
            f"{base['ppl']:.3f} -> {f16['ppl']:.3f}."
        )
        if f16.get("judge_mean") not in ("", None) and base.get("judge_mean") not in ("", None):
            out.append(
                f"- **LLM-as-judge** (1-5, {int(f16['judge_n'])} answers each): fine-tuned F16 "
                f"{f16['judge_mean']:.2f} vs base {base['judge_mean']:.2f}."
            )
    return "\n".join(out) + "\n"


def inject(readme: Path, marker: str, content: str) -> bool:
    """Replace the text between <!-- {marker}:START --> and <!-- {marker}:END --> in the README."""
    if not readme.exists():
        return False
    text = readme.read_text()
    start, end = f"<!-- {marker}:START -->", f"<!-- {marker}:END -->"
    if start not in text or end not in text:
        return False
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    readme.write_text(f"{head}{start}\n{content}{end}{tail}")
    return True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark report")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--readme", type=Path, help="inject table + claims between README markers")
    args = ap.parse_args(argv)
    rows = read_rows(args.results / "benchmarks.csv")
    meta = json.loads((args.results / "bench_meta.json").read_text())
    table, claim_text = markdown_table(rows, meta), claims(rows, args.results)
    (args.results / "benchmarks.md").write_text(table)
    (args.results / "claims.md").write_text(claim_text)
    if args.readme:
        ok = inject(args.readme, "BENCH", table) and inject(args.readme, "CLAIMS", claim_text)
        print(f"README updated: {ok}")
    for p in charts(rows, args.results / "charts"):
        print(p)


if __name__ == "__main__":
    main()
