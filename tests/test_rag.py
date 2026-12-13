from researchmate.llm import Completion
from researchmate.rag import ABSTAIN, NaiveRAG, cited_indices, format_context, looks_like_abstention


def chunk(i, p0=3, p1=3):
    return {"chunk_id": f"d::{i}", "doc_id": "d", "title": f"Paper {i}", "section": "Methods > Data",
            "page_start": p0, "page_end": p1, "text": f"text of chunk {i}", "score": 0.9 - i / 10, "rank": i + 1}


class FakeRetriever:
    def retrieve(self, q, k):
        return [chunk(i) for i in range(k)]


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, model, system, user, max_tokens=0, temperature=0.0):
        self.calls.append((model, system, user))
        return Completion(self.reply, 321, 45, 0.2)


def test_context_is_numbered_with_source_and_pages():
    ctx = format_context([chunk(0), chunk(1, 4, 5)])
    assert ctx.startswith("[1] Paper 0 | Methods > Data | p.3\ntext of chunk 0")
    assert "[2] Paper 1 | Methods > Data | pp.4-5" in ctx


def test_citation_and_abstention_helpers():
    assert cited_indices("It does X [1][3] and Y [2], see [9] and [0].", 3) == [1, 2, 3]
    assert looks_like_abstention(ABSTAIN + " about Jetson.")
    assert not looks_like_abstention("The model reaches 88.7% [1].")


def test_naive_rag_run_builds_prompt_and_reports_usage():
    llm = FakeLLM("It reaches 88.7% [1][2].")
    rag = NaiveRAG(FakeRetriever(), llm, "model-x", k=3)
    r = rag.run("What mAP does it reach?")
    model, system, user = llm.calls[0]
    assert model == "model-x" and "ONLY the numbered context passages" in system
    assert "[3] Paper 2" in user and user.rstrip().endswith("Question: What mAP does it reach?")
    assert len(r.retrieved) == 3 and r.input_tokens == 321 and r.output_tokens == 45 and r.llm_calls == 1
    assert r.trace == {"cited": [1, 2], "abstained": False}
    assert r.context in user


def test_abstention_is_flagged():
    r = NaiveRAG(FakeRetriever(), FakeLLM(ABSTAIN + ": no Jetson results."), "m").run("fps on Jetson?")
    assert r.trace["abstained"] is True
