"""Phase 3 retrieval: keyword search (BM25), hybrid fusion (RRF) and cross-encoder reranking.

Every retriever answers  retrieve(query, k) -> list[dict]  (chunk fields + "score" + "rank"), so the evaluation
code never changes. Stages compose:   dense | bm25 | hybrid   ->   optional rerank   ->   top-k
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from researchmate.retrieval import DenseRetriever, embed_text_for, load_chunks

STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "is", "are", "was", "were", "be", "by",
        "as", "at", "that", "this", "it", "its", "from", "which", "what", "how", "do", "does", "did", "these", "those"}
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Words, plus the whole compound as an extra token: "ESD-YOLO" -> esd-yolo, esd, yolo; "88.7" -> 88.7, 88, 7.
    The compound is what lets an exact name (or number) outweigh the many generic words around it."""
    out = []
    for m in TOKEN_RE.findall(text.lower()):
        parts = re.split(r"[-_.]", m)
        if len(parts) > 1:
            out.append(m)
        out.extend(p for p in parts if p and p not in STOP)
    return out


class BM25Index:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.n = k1, b, len(docs)
        self.dl = np.array([len(d) for d in docs], dtype=np.float64)
        self.avgdl = float(self.dl.mean()) if self.n else 0.0
        post = defaultdict(list)
        for i, toks in enumerate(docs):
            for term, tf in Counter(toks).items():
                post[term].append((i, tf))
        self.idx = {t: np.array([i for i, _ in p]) for t, p in post.items()}
        self.tf = {t: np.array([f for _, f in p], dtype=np.float64) for t, p in post.items()}
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in post.items()}

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.n)
        for term in set(query_tokens):
            if term not in self.idx:
                continue
            i, tf = self.idx[term], self.tf[term]
            norm = self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl)
            s[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return s


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[dict], embed_metadata: bool = False):
        self.chunks = chunks
        # title and section are part of the searched text, so a paper's name in the question matches its chunks
        self.index = BM25Index([tokenize(embed_text_for(c, embed_metadata)) for c in chunks])

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        scores = self.index.scores(tokenize(query))
        top = [i for i in np.argsort(-scores)[:k] if scores[i] > 0]
        return [{**self.chunks[i], "score": float(scores[i]), "rank": r + 1} for r, i in enumerate(top)]


def select_top(hits: list[dict], k: int, max_per_doc: int | None = None) -> list[dict]:
    """First k hits in order, at most `max_per_doc` from the same paper; ranks renumbered 1..k."""
    out, per_doc = [], Counter()
    for h in hits:
        if max_per_doc and per_doc[h["doc_id"]] >= max_per_doc:
            continue
        per_doc[h["doc_id"]] += 1
        out.append(h)
        if len(out) == k:
            break
    return [{**h, "rank": r + 1} for r, h in enumerate(out)]


class HybridRetriever:
    """Reciprocal Rank Fusion: score = sum over retrievers of 1 / (rrf_k + rank). Needs no score calibration."""
    name = "hybrid"

    def __init__(self, dense, bm25, pool: int = 30, rrf_k: int = 60, max_per_doc: int | None = None):
        self.dense, self.bm25, self.pool, self.rrf_k, self.max_per_doc = dense, bm25, pool, rrf_k, max_per_doc

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        pool = max(self.pool, k)
        fused: dict[str, dict] = {}
        for label, hits in (("dense_rank", self.dense.retrieve(query, pool)), ("bm25_rank", self.bm25.retrieve(query, pool))):
            for h in hits:
                e = fused.setdefault(h["chunk_id"], {**h, "dense_rank": None, "bm25_rank": None, "score": 0.0})
                e[label] = h["rank"]
                e["score"] += 1.0 / (self.rrf_k + h["rank"])
        ranked = sorted(fused.values(), key=lambda h: -h["score"])
        return select_top(ranked, k, self.max_per_doc)


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly: slower than vector search, but far better at 'is this the passage
    that answers the question'. Local CPU model."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._model, self._backend = TextCrossEncoder(model_name=model_name), "fastembed"
        except ImportError:
            try:
                from sentence_transformers import CrossEncoder
                name = model_name.replace("Xenova/", "cross-encoder/") if model_name.startswith("Xenova/") else model_name
                self._model, self._backend = CrossEncoder(name), "sentence-transformers"
            except ImportError as e:
                raise ImportError("Reranking needs fastembed (pip install -U fastembed) or sentence-transformers") from e

    def score(self, query: str, passages: list[str]) -> list[float]:
        if self._backend == "fastembed":
            return [float(x) for x in self._model.rerank(query, passages)]
        return [float(x) for x in self._model.predict([(query, p) for p in passages])]


def passage_text(c: dict) -> str:
    return f"{c['title']} | {c['section']}\n{c['text']}"


class RerankedRetriever:
    name = "rerank"

    def __init__(self, base, reranker, pool: int = 30, max_per_doc: int | None = None):
        self.base, self.reranker, self.pool, self.max_per_doc = base, reranker, pool, max_per_doc

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        cands = self.base.retrieve(query, max(self.pool, k))
        if not cands:
            return []
        scores = self.reranker.score(query, [passage_text(c) for c in cands])
        order = sorted(range(len(cands)), key=lambda i: -scores[i])
        hits = [{**cands[i], "first_stage_rank": cands[i]["rank"], "first_stage_score": cands[i]["score"],
                 "score": float(scores[i])} for i in order]
        return select_top(hits, k, self.max_per_doc)


def build_retriever(s: dict, embedder=None, reranker=None):
    """The retriever described by settings["retrieval"]. Dependencies are loaded only when the mode needs them."""
    r = s["retrieval"]
    mode, mpd, pool, rerank = r["mode"], r["max_per_doc"], r["pool"], r["rerank"]
    if mode not in ("dense", "bm25", "hybrid"):
        raise ValueError("retrieval.mode must be dense, bm25 or hybrid")
    final_cap_here = None if rerank else mpd           # the cap is applied once, by the last stage

    dense = bm25 = None
    if mode in ("dense", "hybrid"):
        if embedder is None:
            from researchmate.embedding import Embedder
            embedder = Embedder(r["embedding_model"])
        dense = DenseRetriever.load(embedder, query_prefix=r["query_prefix"], embed_metadata=r["embed_metadata"],
                                    max_per_doc=final_cap_here if mode == "dense" else None)
    if mode in ("bm25", "hybrid"):
        bm25 = BM25Retriever(load_chunks(), r["embed_metadata"])

    if mode == "dense":
        base = dense
    elif mode == "bm25":
        base = bm25
    else:
        base = HybridRetriever(dense, bm25, pool, r["rrf_k"], final_cap_here)
    if rerank:
        base = RerankedRetriever(base, reranker or CrossEncoderReranker(r["rerank_model"]), pool, mpd)
    return base
