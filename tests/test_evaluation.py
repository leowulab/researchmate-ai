from researchmate.evaluation import (build_judge_prompt, contains_phrase, evaluate, norm_text, parse_judge,
                                     retrieval_metrics, summarize, validate_golden)
from researchmate.rag import RunResult


def chunk(doc, cid, text, rank=1):
    return {"doc_id": doc, "chunk_id": cid, "text": text, "score": 1.0 / rank, "rank": rank, "title": "T",
            "section": "S", "page_start": 1, "page_end": 1}


CHUNKS = [chunk("a", "a::0", "ESD-YOLO reaches a mAP0.5 of 88.7% on the self-built dataset."),
          chunk("a", "a::1", "Training used an NVIDIA GeForce RTX 3060 GPU and batch size 32."),
          chunk("b", "b::0", "The lightweight network was evaluated on the Le2i dataset."),
          chunk("c", "c::0", "A survey of wearable sensors for fall detection.")]


def item(**kw):
    base = {"id": "q1", "type": "single_fact", "split": "dev", "answerable": True,
            "question": "What mAP does the ESD-YOLO model reach on its dataset?",
            "reference_answer": "88.7%", "evidence": [{"doc_id": "a", "must_contain": "88.7"}]}
    base.update(kw)
    return base


def test_phrase_matching_ignores_case_and_punctuation():
    assert contains_phrase("We compare YOLOv5-timm and others", "yolov5 TIMM")
    assert contains_phrase("reaches 88.7% mAP", "88.7")
    assert not contains_phrase("reaches 188.7% mAP", "88.7")        # whole tokens only
    assert norm_text("Dv3_Bottleneck") == "dv3 bottleneck"


def test_retrieval_metrics_single_evidence():
    retrieved = [CHUNKS[3], CHUNKS[2], CHUNKS[0]]                   # relevant chunk at rank 3
    m = retrieval_metrics(retrieved, item(), k=5)
    assert m["hit"] == 1 and m["recall"] == 1 and m["mrr"] == 1 / 3
    assert abs(m["precision"] - 1 / 3) < 1e-9
    assert retrieval_metrics(retrieved, item(), k=2)["hit"] == 0     # cut off by k


def test_retrieval_metrics_multi_paper_recall_and_doc_recall():
    it = item(type="comparison", evidence=[{"doc_id": "a", "must_contain": "88.7"},
                                           {"doc_id": "b", "must_contain": "Le2i"}])
    m = retrieval_metrics([CHUNKS[0], CHUNKS[3]], it, k=5)
    assert m["recall"] == 0.5 and m["doc_recall"] == 0.5 and m["mrr"] == 1
    assert retrieval_metrics([CHUNKS[0], CHUNKS[2]], it, k=5)["recall"] == 1


def test_unanswerable_has_no_retrieval_metrics():
    assert retrieval_metrics(CHUNKS, item(evidence=[], answerable=False, type="unanswerable"), 5) is None


def test_validator_accepts_a_good_set_and_catches_mistakes():
    good = [item(), item(id="q2", type="comparison", evidence=[{"doc_id": "a", "must_contain": "RTX 3060"},
                                                               {"doc_id": "b", "must_contain": "Le2i"}],
                         question="Which hardware and which dataset do the two papers describe?"),
            item(id="q3", type="unanswerable", answerable=False, evidence=[], absent_terms=["Jetson Nano"],
                 question="What frame rate does the model reach on a Jetson Nano board?",
                 reference_answer="No paper reports Jetson results.")]
    assert validate_golden(good, CHUNKS) == []

    bad = validate_golden([
        item(id="d1"), item(id="d1"),                                                            # duplicate id
        item(id="m1", evidence=[{"doc_id": "a", "must_contain": "99.9"}]),                       # phrase not in corpus
        item(id="m2", evidence=[{"doc_id": "zzz", "must_contain": "x"}]),                        # unknown paper
        item(id="c1", type="comparison"),                                                        # comparison, one paper
        item(id="u1", type="unanswerable", answerable=False, evidence=[], absent_terms=["Le2i"],
             question="Which dataset is used to evaluate the lightweight network?"),             # term DOES occur
        item(id="u2", type="unanswerable", answerable=False, evidence=[]),                       # no absent_terms
        item(id="s1", question="Too short?"),
        {"id": "x"},
    ], CHUNKS)
    text = " | ".join(bad)
    for needle in ("duplicate id", "not found in any chunk", "not in corpus", "at least 2 different papers",
                   "DOES occur", "need absent_terms", "too short", "missing fields"):
        assert needle in text, needle


def test_parse_judge():
    ok = parse_judge('```json\n{"correctness": 2, "faithfulness": 1, "abstained": false, "reason": "fine"}\n```')
    assert ok == {"correctness": 2, "faithfulness": 1, "abstained": False, "reason": "fine"}
    assert "error" in parse_judge("I think it is good")
    assert "error" in parse_judge('{"correctness": 5, "faithfulness": 1, "abstained": false}')
    assert "error" in parse_judge('{"correctness": 1}')


def test_judge_prompt_differs_for_unanswerable():
    a = build_judge_prompt(item(), "ans", "ctx")
    u = build_judge_prompt(item(answerable=False, evidence=[], type="unanswerable"), "ans", "ctx")
    assert "Reference answer" in a and "CANNOT be answered" in u


class FakeSystem:
    name = "fake"

    def retrieve_only(self, q, k):
        return CHUNKS[:k]

    def run(self, q, k):
        if "boom" in q:
            raise RuntimeError("api down")
        return RunResult(q, "88.7% [1]", CHUNKS[:k], "ctx", 100, 20, 1, 0.5, {"abstained": False})


class FakeLLM:
    def complete(self, model, system, user, max_tokens=0, temperature=0.0):
        from researchmate.llm import Completion
        return Completion('{"correctness": 2, "faithfulness": 2, "abstained": false, "reason": "ok"}', 50, 10, 0.1)


def test_evaluate_isolates_errors_and_summarizes():
    golden = [item(id="q1"), item(id="q2", question="boom: what mAP does the model reach on its dataset?"),
              item(id="q3", type="unanswerable", answerable=False, evidence=[], absent_terms=["x"],
                   question="What frame rate does the model reach on a Jetson Nano board?")]
    res = evaluate(FakeSystem(), golden, k=3, llm=FakeLLM(), judge_model="j")
    assert "error" in res[1] and "error" not in res[0]
    s = summarize(res)
    assert s["ALL"]["n"] == 3 and s["ALL"]["errors"] == 1
    assert s["single_fact"]["hit"] == 1.0 and s["single_fact"]["correctness"] == 1.0
    assert s["unanswerable"]["hit"] is None                       # no retrieval metrics for unanswerable
    assert s["ANSWERABLE"]["n"] == 2


def test_retrieval_only_mode_needs_no_llm():
    res = evaluate(FakeSystem(), [item()], k=3, retrieval_only=True)
    assert res[0]["retrieval"]["hit"] == 1 and "judge" not in res[0]


# ------------------------------------------------ judge robustness and failure diagnosis
from researchmate.evaluation import diagnose, judge_answer  # noqa: E402
from researchmate.llm import Completion  # noqa: E402


def test_parse_judge_handles_string_booleans_and_numeric_strings():
    out = parse_judge('{"correctness": "2", "faithfulness": 1.0, "abstained": "false", "reason": "ok"}')
    assert out["correctness"] == 2 and out["faithfulness"] == 1 and out["abstained"] is False   # bool("false") is True!
    assert "error" in parse_judge('{"correctness": 1.5, "faithfulness": 1, "abstained": false}')


class FlakyJudge:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def complete(self, model, system, user, max_tokens=0, temperature=0.0):
        self.calls.append(user)
        return Completion(self.replies.pop(0), 40, 10, 0.1)


def test_judge_retries_once_then_keeps_the_raw_reply():
    good = '{"correctness": 2, "faithfulness": 2, "abstained": false, "reason": "ok"}'
    j = FlakyJudge(["The answer looks right to me.", good])
    out = judge_answer(j, "m", item(), "ans", "ctx")
    assert out["correctness"] == 2 and out["judge_tokens"] == 100 and len(j.calls) == 2
    assert "ONLY the JSON" in j.calls[1]

    bad = judge_answer(FlakyJudge(["no json here", "still none"]), "m", item(), "ans", "ctx")
    assert "error" in bad and bad["raw"] == "still none"


def _res(answerable=True, hit=1, recall=1.0, corr=2, abstained=False, **kw):
    r = {"id": "x", "type": "single_fact", "answerable": answerable,
         "retrieval": {"hit": hit, "recall": recall, "mrr": 1.0, "precision": 0.2, "doc_recall": 1.0},
         "judge": {"correctness": corr, "faithfulness": 2, "abstained": abstained, "reason": ""}}
    r.update(kw)
    return r


def test_diagnose_labels():
    assert diagnose(_res()) == "OK"
    assert diagnose(_res(hit=0, recall=0, corr=0, abstained=True)) == "RETRIEVAL-MISS (refused)"
    assert diagnose(_res(hit=0, recall=0, corr=0)) == "RETRIEVAL-MISS (answered wrong)"
    assert diagnose(_res(recall=0.5, corr=1)) == "PARTIAL-EVIDENCE"
    assert diagnose(_res(corr=1)) == "GENERATION-GAP"
    assert diagnose(_res(corr=0, abstained=True)) == "FOUND-BUT-REFUSED"
    assert diagnose(_res(answerable=False, retrieval=None, abstained=True)) == "OK-refused"
    assert diagnose(_res(answerable=False, retrieval=None, corr=0)) == "BAD-answered-unanswerable"
    assert diagnose(_res(judge={"error": "bad"})) == "JUDGE-ERROR"
    assert diagnose({"id": "x", "error": "boom"}) == "SYSTEM-ERROR"
