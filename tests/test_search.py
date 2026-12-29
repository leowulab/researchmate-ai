"""Tests for BM25, hybrid fusion, reranking and the retriever factory."""
from researchmate.embedding import HashEmbedder
from researchmate.evaluation import parse_judge
from researchmate.search import (BM25Retriever, HybridRetriever, RerankedRetriever, build_retriever, select_top,
                                 tokenize)


def ch(i, doc, text, title="Some paper", section="Methods"):
    return {"chunk_id": f"{doc}::{i}", "doc_id": doc, "title": title, "section": section, "page_start": 1, "page_end": 1,
            "text": text, "embed_text": f"{title}\n{section}\n\n{text}", "n_words": len(text.split()), "role": "method",
            "year": 2024, "venue": "Sensors"}


CHUNKS = [
    ch(0, "yolo_review", "The C2f module of YOLOv8 merges C3 and ELAN features for better gradient flow.", "A review of YOLO architectures"),
    ch(1, "yolo_review", "YOLOv5 uses a C3 module in its backbone and a PANet neck.", "A review of YOLO architectures"),
    ch(2, "esd", "Only convolution layers in the bottleneck of C2f were replaced by deformable convolution.", "ESD-YOLO fall detection model"),
    ch(3, "esd", "The dataset combines three public sources and web images.", "ESD-YOLO fall detection model"),
    ch(4, "other", "Wearable sensors need frequent charging and may be forgotten by older people.", "Fall detection review"),
]


def test_tokenizer_keeps_compounds_and_parts():
    t = tokenize("How does ESD-YOLO reach 88.7% on YOLOv5-timm?")
    assert "esd-yolo" in t and "esd" in t and "yolo" in t and "88.7" in t and "yolov5-timm" in t
    assert "how" not in t and "does" not in t


def test_bm25_finds_the_paper_named_in_the_question():
    """The failure that dense retrieval had on q005: a generic topic word dominates, the rare name is ignored."""
    r = BM25Retriever(CHUNKS)
    hits = r.retrieve("How does ESD-YOLO modify the C2f module?", k=3)
    assert hits[0]["doc_id"] == "esd" and hits[0]["rank"] == 1
    assert r.retrieve("zzzunknownterm", k=3) == []                      # no match, no hits (not random filler)


def test_hybrid_fuses_both_rankings():
    class FakeDense:
        def retrieve(self, q, k):          # the dense model prefers the generic review chunks
            order = [CHUNKS[0], CHUNKS[1], CHUNKS[4], CHUNKS[2], CHUNKS[3]]
            return [{**c, "score": 1.0, "rank": i + 1} for i, c in enumerate(order[:k])]
    h = HybridRetriever(FakeDense(), BM25Retriever(CHUNKS), pool=5, rrf_k=60)
    hits = h.retrieve("How does ESD-YOLO modify the C2f module?", k=3)
    by_id = {x["chunk_id"]: x for x in hits}
    assert "esd::2" in by_id and by_id["esd::2"]["rank"] <= 2            # dense rank 4 -> fused rank 2 thanks to BM25 rank 1
    assert by_id["esd::2"]["dense_rank"] == 4 and by_id["esd::2"]["bm25_rank"] == 1
    assert [x["rank"] for x in hits] == [1, 2, 3] and hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]
    # a chunk only the dense model likes (no keyword evidence at all) sinks below chunks both retrievers support
    full = {x["chunk_id"]: x for x in h.retrieve("How does ESD-YOLO modify the C2f module?", k=5)}
    assert full["other::4"]["bm25_rank"] is None and full["other::4"]["rank"] == 5


class FakeReranker:
    """Scores a passage by how many query words it shares: enough to test the plumbing."""
    def score(self, query, passages):
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(p)))) for p in passages]


def test_reranker_reorders_a_pool_and_keeps_first_stage_info():
    class Base:
        def retrieve(self, q, k):
            return [{**c, "score": 0.5, "rank": i + 1} for i, c in enumerate(CHUNKS[:k])]
    rr = RerankedRetriever(Base(), FakeReranker(), pool=5)
    hits = rr.retrieve("deformable convolution in the bottleneck of C2f", k=2)
    assert hits[0]["chunk_id"] == "esd::2" and hits[0]["first_stage_rank"] == 3 and hits[0]["rank"] == 1
    assert len(hits) == 2


def test_max_per_doc_is_applied_after_reranking():
    hits = [{"doc_id": "a", "chunk_id": f"a{i}", "rank": i} for i in range(3)] + [{"doc_id": "b", "chunk_id": "b0", "rank": 4}]
    out = select_top(hits, 3, max_per_doc=2)
    assert [h["chunk_id"] for h in out] == ["a0", "a1", "b0"] and [h["rank"] for h in out] == [1, 2, 3]
    assert len(select_top(hits, 3)) == 3


def settings(**over):
    r = {"mode": "dense", "pool": 5, "rrf_k": 60, "rerank": False, "rerank_model": "x", "max_per_doc": None,
         "embedding_model": "BAAI/bge-small-en-v1.5", "query_prefix": "", "embed_metadata": False}
    r.update(over)
    return {"retrieval": r}


def test_factory_builds_the_requested_pipeline():
    from unittest.mock import patch
    import researchmate.search as search
    with patch.object(search, "load_chunks", lambda: CHUNKS):
        bm = build_retriever(settings(mode="bm25"))                      # needs no embedder at all
        assert isinstance(bm, BM25Retriever)
        rr = build_retriever(settings(mode="bm25", rerank=True, max_per_doc=1), reranker=FakeReranker())
        hits = rr.retrieve("ESD-YOLO C2f deformable convolution", k=3)
        assert isinstance(rr, RerankedRetriever) and len({h["doc_id"] for h in hits}) == len(hits)
        try:
            build_retriever(settings(mode="nope"))
            assert False, "should reject an unknown mode"
        except ValueError:
            pass


def test_judge_parser_survives_unescaped_quotes_in_the_reason():
    text = '{"correctness": 1, "faithfulness": 2, "abstained": false, "reason": "The answer says "partial" and omits CGNS-YOLO."}'
    out = parse_judge(text)
    assert out["correctness"] == 1 and out["faithfulness"] == 2 and out["abstained"] is False and "omits" in out["reason"]
    assert "error" in parse_judge("The answer looks fine.")
