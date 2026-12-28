"""Tests for the switches used in the Phase 3 experiments: metadata, prompt versions, any-of evidence."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from researchmate import retrieval
from researchmate.chunking import chunk_document
from researchmate.embedding import HashEmbedder
from researchmate.evaluation import chunk_matches, retrieval_metrics, validate_golden
from researchmate.llm import Completion
from researchmate.metadata import derive_year_venue
from researchmate.rag import ABSTAIN, PROMPTS, NaiveRAG, format_context


def test_year_and_venue_for_every_document_in_the_corpus():
    expected = {
        "fi16120472": (2024, "Future Internet"), "info17070684": (2026, "Information"),
        "electronics13061141": (2024, "Electronics"), "fi17080324": (2025, "Future Internet"),
        "electronics12051259": (2023, "Electronics"), "app14199028": (2024, "Applied Sciences"),
        "s25134128": (2025, "Sensors"), "s23146283": (2023, "Sensors"), "s24103036": (2024, "Sensors"),
        "s19051005": (2019, "Sensors"), "computers2020088": (2013, "Computers"), "a18080533": (2025, "Algorithms"),
        "s26041192": (2026, "Sensors"), "s23115212": (2023, "Sensors"), "app8101995": (2018, "Applied Sciences"),
        "healthcare10010172": (2022, "Healthcare"), "s21030947": (2021, "Sensors"), "s23229069": (2023, "Sensors"),
        "make5040083": (2023, "Machine Learning and Knowledge Extraction"), "s26082491": (2026, "Sensors"),
    }
    for doc_id, want in expected.items():
        assert derive_year_venue(doc_id) == want, doc_id
    with pytest.raises(ValueError):
        derive_year_venue("zzz12345678")


def test_chunks_carry_year_and_venue():
    meta = {"doc_id": "d", "doi": "x", "title": "T", "cluster": "A", "role": "survey", "license": "cc-by-4.0",
            "snippet_policy": "full", "year": 2026, "venue": "Sensors"}
    parsed = {"paragraphs": [{"section": "Intro", "page_start": 1, "page_end": 1, "kind": "body",
                              "text": "A sentence about fall detection that is long enough to matter."}]}
    c = chunk_document(parsed, meta)[0]
    assert c["year"] == 2026 and c["venue"] == "Sensors"
    assert chunk_document(parsed, {k: v for k, v in meta.items() if k not in ("year", "venue")})[0]["year"] == ""


def chunk(i, year=2026):
    return {"chunk_id": f"d::{i}", "doc_id": "d", "title": f"Paper {i}", "section": "Intro", "page_start": 1, "page_end": 1,
            "text": f"text {i}", "embed_text": f"Paper {i}\nIntro\n\ntext {i}", "role": "survey", "year": year,
            "venue": "Sensors", "n_words": 5}


def test_context_header_metadata_is_optional():
    assert format_context([chunk(0)]).startswith("[1] Paper 0 | Intro | p.1")
    assert format_context([chunk(0)], with_metadata=True).startswith("[1] Paper 0 (Sensors, 2026, survey) | Intro | p.1")
    assert format_context([chunk(0, year="")], with_metadata=True).startswith("[1] Paper 0 | Intro")   # no year: no clutter


class Retr:
    def retrieve(self, q, k):
        return [{**chunk(i), "score": 1.0, "rank": i + 1} for i in range(k)]


class LLMSpy:
    def __init__(self): self.system = None

    def complete(self, model, system, user, max_tokens=0, temperature=0.0):
        self.system, self.max_tokens = system, max_tokens
        return Completion("ok [1]", 10, 5, 0.1)


def test_prompt_versions_and_max_tokens_are_applied():
    assert "Missing:" in PROMPTS["v2"] and "Missing:" not in PROMPTS["v1"]
    assert ABSTAIN in PROMPTS["v1"] and ABSTAIN in PROMPTS["v2"]          # unanswerable questions can still be refused
    spy = LLMSpy()
    NaiveRAG(Retr(), spy, "m", k=2, max_tokens=1200, prompt_version="v2").run("q?")
    assert spy.system == PROMPTS["v2"] and spy.max_tokens == 1200
    with pytest.raises(ValueError):
        NaiveRAG(Retr(), spy, "m", prompt_version="v9")


def test_metadata_index_is_separate_and_checked():
    def corpus_dir(corpus, sub=None):
        p = Path(tmp) / corpus / (sub or "")
        p.mkdir(parents=True, exist_ok=True)
        return p

    with tempfile.TemporaryDirectory() as tmp, patch.object(retrieval, "corpus_dir", corpus_dir):
        chunks = [chunk(i) for i in range(3)]
        (retrieval.corpus_dir("public", "processed") / "chunks.jsonl").write_text(
            "\n".join(json.dumps(c) for c in chunks), encoding="utf-8")
        emb = HashEmbedder()
        retrieval.build_index(emb)                                          # plain index only
        retrieval.DenseRetriever.load(emb)
        with pytest.raises(retrieval.StaleIndexError):                      # metadata index not built yet
            retrieval.DenseRetriever.load(emb, embed_metadata=True)
        meta = retrieval.build_index(emb, embed_metadata=True)
        assert meta["embed_metadata"] is True
        retrieval.DenseRetriever.load(emb, embed_metadata=True)             # both indexes now coexist
        assert "Sensors, 2026, survey" in retrieval.embed_text_for(chunks[0], True)
        assert retrieval.embed_text_for(chunks[0], False) == chunks[0]["embed_text"]


def test_any_of_evidence_phrases():
    c = {"doc_id": "a", "chunk_id": "a::0", "text": "The scheme analyses WiFi CSI with an improved LSTM."}
    one = {"doc_id": "a", "must_contain": "channel state information"}
    alt = {"doc_id": "a", "must_contain": ["channel state information", "CSI"]}
    assert not chunk_matches(c, one) and chunk_matches(c, alt)
    item = {"evidence": [alt]}
    assert retrieval_metrics([c], item, 5)["hit"] == 1

    good = {"id": "q1", "type": "single_fact", "split": "dev", "answerable": True, "evidence": [alt],
            "question": "How does the scheme handle a person who is not visible to the camera?",
            "reference_answer": "It uses WiFi CSI."}
    assert validate_golden([good], [c]) == []
    bad = {**good, "evidence": [{"doc_id": "a", "must_contain": ["no such phrase", "nor this one"]}]}
    assert any("not found" in p for p in validate_golden([bad], [c]))


# ---------------------------------------------------------------- diversified retrieval and run comparison
def test_max_per_doc_stops_one_paper_from_filling_the_top_k():
    import numpy as np
    chunks = [{**chunk(i), "doc_id": "a" if i < 4 else "b", "chunk_id": f"x::{i}"} for i in range(6)]
    emb = HashEmbedder()
    vecs = emb.embed_passages(["fall detection yolo"] * 4 + ["other topic entirely", "unrelated words here"])
    plain = retrieval.DenseRetriever(chunks, vecs, emb)
    capped = retrieval.DenseRetriever(chunks, vecs, emb, max_per_doc=2)
    assert [c["doc_id"] for c in plain.retrieve("fall detection yolo", 4)] == ["a", "a", "a", "a"]
    docs = [c["doc_id"] for c in capped.retrieve("fall detection yolo", 4)]
    assert docs.count("a") == 2 and docs.count("b") == 2 and len(docs) == 4
    assert [c["rank"] for c in capped.retrieve("fall detection yolo", 4)] == [1, 2, 3, 4]


def test_sign_test_and_paired_stats():
    from researchmate.compare import metric_value, paired_stats, sign_test_p
    assert sign_test_p(0, 0) == 1.0
    assert abs(sign_test_p(8, 0) - 2 / 256) < 1e-12        # 8 better, 0 worse: p = 0.0078
    assert sign_test_p(5, 5) == 1.0
    st = paired_stats([0, 0, 0.5, 1, 1], [1, 0.5, 0.5, 1, 0.5])
    assert (st["better"], st["worse"], st["same"]) == (2, 1, 2) and abs(st["diff"] - 0.2) < 1e-9
    assert st["ci_low"] <= st["diff"] <= st["ci_high"]
    res = {"retrieval": {"recall": 0.5}, "judge": {"correctness": 1, "faithfulness": 2, "abstained": False}}
    assert metric_value(res, "recall") == 0.5 and metric_value(res, "correctness") == 0.5
    assert metric_value({"error": "x"}, "recall") is None and metric_value({"judge": {"error": "x"}}, "correctness") is None


# ---------------------------------------------------------------- fair comparisons
def test_item_fingerprint_changes_with_question_labels_and_reference():
    from researchmate.evaluation import item_fingerprint
    base = {"question": "q one two three four five", "reference_answer": "a", "answerable": True,
            "evidence": [{"doc_id": "d", "must_contain": "x"}]}
    f = item_fingerprint(base)
    assert f == item_fingerprint({**base, "id": "q9", "split": "test"})             # id / split do not matter
    assert f != item_fingerprint({**base, "question": "q one two three four six"})
    assert f != item_fingerprint({**base, "reference_answer": "b"})
    assert f != item_fingerprint({**base, "evidence": [{"doc_id": "d", "must_contain": ["x", "y"]}]})


def test_refusal_stats_and_run_lookup():
    from researchmate.compare import refusal_stats, resolve_run
    j = lambda ab: {"judge": {"correctness": 0, "faithfulness": 2, "abstained": ab}}
    rs = [{"answerable": False, **j(True)}, {"answerable": False, **j(False)},
          {"answerable": True, **j(True)}, {"answerable": True, **j(False)}, {"answerable": True, "judge": {"error": "x"}}]
    assert refusal_stats(rs) == {"unanswerable_n": 2, "correct_refusals": 1, "answerable_n": 2, "false_refusals": 1}

    with tempfile.TemporaryDirectory() as tmp:
        runs = Path(tmp) / "eval" / "runs"
        runs.mkdir(parents=True)
        for name in ("e1_20261201-100000.json", "e1_20261202-100000.json", "e10_20261203-100000.json", "e1_20261202-100000_rejudged.json"):
            (runs / name).write_text("{}")
        import os, time
        os.utime(runs / "e1_20261202-100000_rejudged.json", (time.time() + 10, time.time() + 10))
        assert resolve_run("e1", Path(tmp)).name == "e1_20261202-100000_rejudged.json"   # newest match, 'e10' is not 'e1'
        assert resolve_run("eval/runs/e10_20261203-100000.json", Path(tmp)).name == "e10_20261203-100000.json"
        with pytest.raises(FileNotFoundError):
            resolve_run("nope", Path(tmp))
