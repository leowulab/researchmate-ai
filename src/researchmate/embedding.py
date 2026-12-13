"""Text -> vector. Local CPU models only (no GPU, no API cost).

Default backend: fastembed (ONNX runtime, small install). Fallback: sentence-transformers.
All vectors are L2-normalised, so cosine similarity == dot product.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._backend = None
        try:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name=model_name)
            self._backend = "fastembed"
        except ImportError:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(model_name)
                self._backend = "sentence-transformers"
            except ImportError as e:
                raise ImportError("Install an embedding backend: pip install fastembed "
                                  "(or: pip install sentence-transformers)") from e

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if self._backend == "fastembed":
            vecs = list(self._model.embed(texts, batch_size=batch_size))
        else:
            vecs = self._model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
        return _normalise(np.array(vecs))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_passages([text])[0]


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder. TEST ONLY: no model download, no semantics."""
    model_name = "hash-test-embedder"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v

    def embed_passages(self, texts, batch_size: int = 32) -> np.ndarray:
        return _normalise(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_passages([text])[0]
