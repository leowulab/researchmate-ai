"""Dense retrieval over chunks.jsonl, with an index that refuses to be used when stale.

At ~1,000 chunks, exact search with numpy is faster than any database round-trip and shows
exactly what is happening. Phase 3 adds keyword search and reranking behind the same interface:
    retriever.retrieve(query, k) -> list[dict]   (chunk fields + "score" + "rank")
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from researchmate.config import corpus_dir


class StaleIndexError(RuntimeError):
    pass


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_chunks(corpus: str = "public") -> list[dict]:
    path = corpus_dir(corpus, "processed") / "chunks.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _slug(model_name: str) -> str:
    return model_name.replace("/", "__")


def build_index(embedder, corpus: str = "public", batch_size: int = 32) -> dict:
    processed = corpus_dir(corpus, "processed")
    chunks_path = processed / "chunks.jsonl"
    chunks = load_chunks(corpus)
    vectors = embedder.embed_passages([c["embed_text"] for c in chunks], batch_size=batch_size)

    index_dir = corpus_dir(corpus, "index")
    slug = _slug(embedder.model_name)
    np.save(index_dir / f"dense_{slug}.npy", vectors)
    meta = {"model": embedder.model_name, "chunks_sha": file_sha(chunks_path),
            "n_chunks": len(chunks), "dim": int(vectors.shape[1])}
    (index_dir / f"dense_{slug}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


class DenseRetriever:
    name = "dense"

    def __init__(self, chunks: list[dict], vectors: np.ndarray, embedder, query_prefix: str = ""):
        assert len(chunks) == len(vectors)
        self.chunks, self.vectors, self.embedder, self.query_prefix = chunks, vectors, embedder, query_prefix

    @classmethod
    def load(cls, embedder, corpus: str = "public", query_prefix: str = "") -> "DenseRetriever":
        index_dir = corpus_dir(corpus, "index")
        slug = _slug(embedder.model_name)
        meta_path = index_dir / f"dense_{slug}.meta.json"
        if not meta_path.exists():
            raise StaleIndexError("No index yet: run  python scripts/build_index.py")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks_sha = file_sha(corpus_dir(corpus, "processed") / "chunks.jsonl")
        if meta["chunks_sha"] != chunks_sha:
            raise StaleIndexError("chunks.jsonl changed since the index was built: run  python scripts/build_index.py")
        return cls(load_chunks(corpus), np.load(index_dir / f"dense_{slug}.npy"), embedder, query_prefix)

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        q = self.embedder.embed_query(self.query_prefix + query)
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i]), "rank": r + 1} for r, i in enumerate(top)]
