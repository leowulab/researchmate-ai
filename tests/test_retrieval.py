import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from researchmate import retrieval
from researchmate.embedding import HashEmbedder


def make_chunks():
    texts = ["fall detection using YOLOv8 keypoints and a classifier",
             "wearable sensors and accelerometers for elderly monitoring",
             "dataset split into training validation and test sets",
             "deformable convolution improves the backbone feature extraction"]
    return [{"chunk_id": f"d::{i}", "doc_id": "d", "title": "T", "section": "S", "page_start": 1, "page_end": 1,
             "n_words": 10, "text": t, "embed_text": "T\nS\n\n" + t} for i, t in enumerate(texts)]


def fake_dirs(tmp):
    def corpus_dir(corpus, sub=None):
        p = Path(tmp) / corpus / (sub or "")
        p.mkdir(parents=True, exist_ok=True)
        return p
    return corpus_dir


def test_build_load_retrieve_and_stale_detection():
    with tempfile.TemporaryDirectory() as tmp, patch.object(retrieval, "corpus_dir", fake_dirs(tmp)):
        chunks = make_chunks()
        path = retrieval.corpus_dir("public", "processed") / "chunks.jsonl"
        path.write_text("\n".join(json.dumps(c) for c in chunks), encoding="utf-8")
        emb = HashEmbedder()

        with pytest.raises(retrieval.StaleIndexError):                    # no index yet
            retrieval.DenseRetriever.load(emb)

        meta = retrieval.build_index(emb)
        assert meta["n_chunks"] == 4
        r = retrieval.DenseRetriever.load(emb)
        hits = r.retrieve("which sensors are worn by elderly people", k=2)
        assert hits[0]["chunk_id"] == "d::1" and hits[0]["rank"] == 1 and len(hits) == 2
        assert hits[0]["score"] >= hits[1]["score"]

        path.write_text(path.read_text(encoding="utf-8") + "\n" + json.dumps(chunks[0] | {"chunk_id": "d::9"}), encoding="utf-8")
        with pytest.raises(retrieval.StaleIndexError):                    # chunks changed -> index refuses to load
            retrieval.DenseRetriever.load(emb)
