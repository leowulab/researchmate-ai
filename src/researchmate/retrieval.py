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


def embed_text_for(chunk: dict, with_metadata: bool = False) -> str:
    """The text that gets embedded. The metadata variant adds venue, year and paper type to the header."""
    if with_metadata and chunk.get("year"):
        return (f"{chunk['title']} ({chunk.get('venue', '')}, {chunk['year']}, {chunk.get('role', '')})\n"
                f"{chunk['section']}\n\n{chunk['text']}")
    return chunk["embed_text"]


def _index_name(model_name: str, with_metadata: bool) -> str:
    return f"dense_{_slug(model_name)}{'_meta' if with_metadata else ''}"


def build_index(embedder, corpus: str = "public", batch_size: int = 32, embed_metadata: bool = False) -> dict:
    processed = corpus_dir(corpus, "processed")
    chunks_path = processed / "chunks.jsonl"
    chunks = load_chunks(corpus)
    vectors = embedder.embed_passages([embed_text_for(c, embed_metadata) for c in chunks], batch_size=batch_size)

    index_dir = corpus_dir(corpus, "index")
    name = _index_name(embedder.model_name, embed_metadata)
    np.save(index_dir / f"{name}.npy", vectors)
    meta = {"model": embedder.model_name, "chunks_sha": file_sha(chunks_path), "embed_metadata": embed_metadata,
            "n_chunks": len(chunks), "dim": int(vectors.shape[1])}
    (index_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


class DenseRetriever:
    name = "dense"

    def __init__(self, chunks: list[dict], vectors: np.ndarray, embedder, query_prefix: str = "",
                 max_per_doc: int | None = None):
        assert len(chunks) == len(vectors)
        self.chunks, self.vectors, self.embedder, self.query_prefix = chunks, vectors, embedder, query_prefix
        self.max_per_doc = max_per_doc          # cap on chunks per paper, so one paper cannot fill every slot

    @classmethod
    def load(cls, embedder, corpus: str = "public", query_prefix: str = "", embed_metadata: bool = False,
             max_per_doc: int | None = None) -> "DenseRetriever":
        index_dir = corpus_dir(corpus, "index")
        name = _index_name(embedder.model_name, embed_metadata)
        meta_path = index_dir / f"{name}.meta.json"
        if not meta_path.exists():
            flag = " --embed-metadata" if embed_metadata else ""
            raise StaleIndexError(f"No index for this setting yet: run  python scripts/build_index.py{flag}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks_sha = file_sha(corpus_dir(corpus, "processed") / "chunks.jsonl")
        if meta["chunks_sha"] != chunks_sha:
            raise StaleIndexError("chunks.jsonl changed since the index was built: run  python scripts/build_index.py")
        return cls(load_chunks(corpus), np.load(index_dir / f"{name}.npy"), embedder, query_prefix, max_per_doc)

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        q = self.embedder.embed_query(self.query_prefix + query)
        scores = self.vectors @ q
        top, per_doc = [], {}
        for i in np.argsort(-scores):
            doc = self.chunks[i]["doc_id"]
            if self.max_per_doc and per_doc.get(doc, 0) >= self.max_per_doc:
                continue
            per_doc[doc] = per_doc.get(doc, 0) + 1
            top.append(i)
            if len(top) == k:
                break
        return [{**self.chunks[i], "score": float(scores[i]), "rank": r + 1} for r, i in enumerate(top)]
