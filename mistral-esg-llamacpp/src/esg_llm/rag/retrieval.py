"""Hybrid retrieval over ESG passages: BM25 + dense embeddings fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
_STOP = frozenset(
    "a an and are as at be by for from has in is it its of on or that the this to was were which with "
    "what how does do according statement best most following".split()
)


@dataclass(frozen=True)
class Chunk:
    id: str
    passage_id: str
    doc: str
    page: str
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int]


class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model: str = EMBED_MODEL, revision: str | None = EMBED_REVISION):
        from sentence_transformers import SentenceTransformer

        self.name = f"{model}@{(revision or 'main')[:7]}"
        self._m = SentenceTransformer(model, revision=revision, device="cpu")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._m.encode(
            list(texts),
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)


class HashingEmbedder:
    """Deterministic offline embedder for tests (bag of hashed tokens, L2-normalised)."""

    name = "hashing-256"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest()[:8], 16) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


def chunk_passages(passages: Sequence[dict], size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Split on whitespace into ~size-char windows with overlap; keeps passage provenance."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    for p in passages:
        text = p["text"]
        start, n = 0, 0
        while start < len(text):
            end = min(len(text), start + size)
            if end < len(text):
                space = text.rfind(" ", start + size // 2, end)
                end = space if space > 0 else end
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(f"{p['id']}#{n}", p["id"], p["doc"], p["page"], piece))
                n += 1
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


def rrf(rankings: dict[str, Sequence[int]], k: int = 60) -> list[tuple[int, float, dict[str, int]]]:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (k + rank_r(d)), ranks starting at 1."""
    scores: dict[int, float] = {}
    ranks: dict[int, dict[str, int]] = {}
    for name, order in rankings.items():
        for rank, idx in enumerate(order, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(idx, {})[name] = rank
    return sorted(((i, s, ranks[i]) for i, s in scores.items()), key=lambda x: (-x[1], x[0]))


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        embeddings: np.ndarray | None = None,
        rrf_k: int = 60,
        candidates: int = 50,
    ):
        self.chunks, self.embedder, self.rrf_k, self.candidates = chunks, embedder, rrf_k, candidates
        self.bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks])
        self.emb = embeddings if embeddings is not None else embedder.encode([c.text for c in chunks])

    def rank_bm25(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores, kind="stable")[:n] if scores[i] > 0]

    def rank_dense(self, query: str, n: int) -> list[int]:
        sims = self.emb @ self.embedder.encode([query])[0]
        return [int(i) for i in np.argsort(-sims, kind="stable")[:n]]

    def search(self, query: str, k: int = 4, mode: str = "hybrid") -> list[Hit]:
        n = self.candidates
        if mode == "bm25":
            rankings = {"bm25": self.rank_bm25(query, n)}
        elif mode == "dense":
            rankings = {"dense": self.rank_dense(query, n)}
        elif mode == "hybrid":
            rankings = {"bm25": self.rank_bm25(query, n), "dense": self.rank_dense(query, n)}
        else:
            raise ValueError(f"unknown mode {mode!r}")
        fused = rrf(rankings, self.rrf_k)
        hits, seen = [], set()
        for idx, score, ranks in fused:  # one chunk per passage keeps the context diverse
            c = self.chunks[idx]
            if c.passage_id in seen:
                continue
            seen.add(c.passage_id)
            hits.append(Hit(c, score, ranks))
            if len(hits) == k:
                break
        return hits


def load_corpus(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_retriever(
    corpus_path: Path, index_dir: Path | None = None, embedder: Embedder | None = None
) -> HybridRetriever:
    """Build (or load cached) embeddings for the chunked corpus."""
    embedder = embedder or SentenceTransformerEmbedder()
    chunks = chunk_passages(load_corpus(corpus_path))
    emb = None
    if index_dir:
        key = hashlib.sha256((embedder.name + "".join(c.id + c.text for c in chunks)).encode()).hexdigest()[
            :16
        ]
        cache = index_dir / f"emb-{key}.npy"
        if cache.exists():
            emb = np.load(cache)
        else:
            emb = embedder.encode([c.text for c in chunks])
            index_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache, emb)
    return HybridRetriever(chunks, embedder, emb)
