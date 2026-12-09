"""Build the ESG instruction dataset from ESGenius (Apache-2.0).

ESGenius is a multiple-choice benchmark over public ESG/sustainability frameworks and reports
(IPCC, GRI, CDP, IFRS/ISSB, TCFD, ...). Each row has a question, options A-D (+ Z = "Not sure"),
a gold letter, and the supporting source passage. We turn it into chat-format SFT examples whose
target is "<letter>. <option text>", split train/val/test by *source passage* so no passage that
backs a test question is seen in training, and emit a passage corpus for the RAG agent.

Usage: python -m esg_llm.data [--out data/processed] [--csv local.csv]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

DATASET_REPO = "cy0307/ESGenius"
DATASET_REVISION = "5fefe34feb69bf7fa5a9ad2cf1195c9cef7e0654"  # pinned HF commit
DATASET_FILE = "data/ESGenius_w_ref_1136q.csv"
DATASET_SHA256 = "f98a56c3ad2ceac78ed9317b88229bcdabf112e79771a8734d2e82bfe6add55b"

SYSTEM_PROMPT = (
    "You are an ESG and sustainability-reporting expert. Answer the multiple-choice question. "
    "Reply with the option letter, a period, and the option text, e.g. 'B. ...'. "
    "Choose Z only if none of the options can be supported."
)
LETTERS = ("A", "B", "C", "D", "Z")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    options: dict[str, str]
    answer: str
    ref_doc: str
    ref_page: str
    source_text: str

    @property
    def answer_text(self) -> str:
        return f"{self.answer}. {self.options[self.answer]}"

    @property
    def group_key(self) -> str:
        return f"{self.ref_doc}::{self.ref_page}"


def clean_text(text: str, max_len: int | None = None) -> str:
    """Normalize unicode, strip control chars and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text or "")
    text = "".join(ch if ch.isprintable() or ch in "\n\t" else " " for ch in text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_len] if max_len else text


def parse_rows(rows: Iterable[dict[str, str]]) -> list[Example]:
    """Validate raw CSV rows; drop malformed rows and duplicate questions (first wins)."""
    seen: set[str] = set()
    out: list[Example] = []
    for row in rows:
        answer = (row.get("answer") or "").strip().upper()
        question = clean_text(row.get("query", ""))
        options = {k: clean_text(row.get(k, "")) for k in LETTERS}
        if answer not in LETTERS[:4] or not question or not all(options[k] for k in LETTERS[:4]):
            continue
        options["Z"] = options["Z"] or "Not sure"
        key = question.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(
            Example(
                id=str(row["query_id"]).strip(),
                question=question,
                options=options,
                answer=answer,
                ref_doc=clean_text(row.get("ref_doc", "")),
                ref_page=clean_text(row.get("ref_page", "")),
                source_text=clean_text(row.get("source_text", "")),
            )
        )
    return out


def assign_split(group_key: str, val_frac: float, test_frac: float, seed: str) -> str:
    """Deterministic, order-independent split by hashing the source-passage group."""
    h = int(hashlib.sha256(f"{seed}:{group_key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"


def user_prompt(ex: Example) -> str:
    opts = "\n".join(f"{k}. {ex.options[k]}" for k in LETTERS)
    return f"Question: {ex.question}\n\nOptions:\n{opts}\n\nAnswer:"


def to_record(ex: Example) -> dict:
    return {
        "id": ex.id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(ex)},
            {"role": "assistant", "content": ex.answer_text},
        ],
        "answer": ex.answer,
        "answer_text": ex.answer_text,
        "question": ex.question,
        "ref_doc": ex.ref_doc,
        "ref_page": ex.ref_page,
    }


def perplexity_text(examples: Iterable[Example]) -> str:
    """Model-agnostic plain text for llama-perplexity (same bytes for every variant)."""
    return "\n\n".join(f"{user_prompt(ex)} {ex.answer_text}" for ex in examples) + "\n"


def build(
    examples: list[Example], val_frac: float = 0.10, test_frac: float = 0.15, seed: str = "esg-v1"
) -> dict[str, list[Example]]:
    splits: dict[str, list[Example]] = {s: [] for s in SPLITS}
    for ex in examples:
        splits[assign_split(ex.group_key, val_frac, test_frac, seed)].append(ex)
    for s in SPLITS:
        splits[s].sort(key=lambda e: e.id)
    return splits


def build_corpus(examples: Iterable[Example]) -> list[dict]:
    """Deduplicated source passages: the document collection the RAG agent searches."""
    corpus: dict[str, dict] = {}
    for ex in examples:
        if ex.source_text and ex.group_key not in corpus:
            pid = hashlib.sha1(ex.group_key.encode()).hexdigest()[:12]
            corpus[ex.group_key] = {
                "id": pid,
                "doc": ex.ref_doc,
                "page": ex.ref_page,
                "text": ex.source_text,
            }
    return sorted(corpus.values(), key=lambda d: d["id"])


def download_csv(cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(
            DATASET_REPO,
            DATASET_FILE,
            repo_type="dataset",
            revision=DATASET_REVISION,
            cache_dir=str(cache_dir),
        )
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DATASET_SHA256:
        raise ValueError(f"checksum mismatch for {DATASET_FILE}: {digest}")
    return path


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--csv", type=Path, help="use a local CSV instead of downloading")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--manifest", type=Path, default=Path("results/data_manifest.json"))
    args = ap.parse_args(argv)

    csv_path = args.csv or download_csv(Path("data/raw"))
    with csv_path.open(encoding="utf-8", newline="") as f:
        examples = parse_rows(csv.DictReader(f))
    splits = build(examples, args.val_frac, args.test_frac)

    args.out.mkdir(parents=True, exist_ok=True)
    counts = {s: write_jsonl(args.out / f"{s}.jsonl", map(to_record, splits[s])) for s in SPLITS}
    corpus = build_corpus(examples)
    counts["corpus_passages"] = write_jsonl(args.out / "corpus.jsonl", corpus)
    (args.out / "val_perplexity.txt").write_text(perplexity_text(splits["val"]), encoding="utf-8")

    manifest = {
        "source": {
            "repo": DATASET_REPO,
            "revision": DATASET_REVISION,
            "file": DATASET_FILE,
            "sha256": DATASET_SHA256,
            "license": "apache-2.0",
        },
        "split": {
            "method": "sha256(seed:ref_doc::ref_page)",
            "seed": "esg-v1",
            "val_frac": args.val_frac,
            "test_frac": args.test_frac,
        },
        "counts": counts,
        "answer_distribution": {
            s: {k: sum(e.answer == k for e in splits[s]) for k in LETTERS[:4]} for s in SPLITS
        },
        "group_overlap": {
            "train_test": len({e.group_key for e in splits["train"]} & {e.group_key for e in splits["test"]}),
            "train_val": len({e.group_key for e in splits["train"]} & {e.group_key for e in splits["val"]}),
        },
        "split_ids_sha256": {
            s: hashlib.sha256(",".join(e.id for e in splits[s]).encode()).hexdigest()[:16] for s in SPLITS
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"counts": counts, "group_overlap": manifest["group_overlap"]}))
    return manifest


if __name__ == "__main__":
    main()
