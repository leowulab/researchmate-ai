"""The naive RAG baseline: retrieve top-k chunks, answer from them with citations. No planning, no retries.

Every system we evaluate (this one now, the LangGraph agent later) exposes the same two methods:
    retrieve_only(question, k) -> list[chunk dict]
    run(question, k)           -> RunResult
so the evaluation code never needs to know which system it is measuring.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

ABSTAIN = "I could not find enough evidence in the provided papers"

SYSTEM_PROMPT = f"""You answer questions about academic papers using ONLY the numbered context passages provided.

Rules:
- Cite the passages that support each claim with their number in square brackets, e.g. [1] or [2][3].
- Use your own words. Never copy more than a short phrase from a passage.
- Do not use outside knowledge, even if you are sure of the answer.
- If the passages do not contain enough information, begin your answer with: "{ABSTAIN}" and then say briefly what is missing. Do not guess.
- Be concise: at most a short paragraph or a compact list."""


@dataclass
class RunResult:
    question: str
    answer: str
    retrieved: list[dict]                 # chunks the system used, best first (with "score", "rank")
    context: str                          # exactly what the generator saw
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    seconds: float = 0.0
    trace: dict = field(default_factory=dict)


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        pages = f"p.{c['page_start']}" if c["page_start"] == c["page_end"] else f"pp.{c['page_start']}-{c['page_end']}"
        blocks.append(f"[{i}] {c['title']} | {c['section']} | {pages}\n{c['text']}")
    return "\n\n".join(blocks)


def cited_indices(answer: str, n: int) -> list[int]:
    """Passage numbers the answer cites, ignoring numbers outside 1..n."""
    found = {int(x) for x in re.findall(r"\[(\d+)\]", answer)}
    return sorted(i for i in found if 1 <= i <= n)


def looks_like_abstention(answer: str) -> bool:
    return answer.strip().lower().startswith(ABSTAIN.lower())


class NaiveRAG:
    name = "naive_dense"

    def __init__(self, retriever, llm, model: str, k: int = 5, max_tokens: int = 700):
        self.retriever, self.llm, self.model, self.k, self.max_tokens = retriever, llm, model, k, max_tokens

    def retrieve_only(self, question: str, k: int | None = None) -> list[dict]:
        return self.retriever.retrieve(question, k or self.k)

    def run(self, question: str, k: int | None = None) -> RunResult:
        t0 = time.perf_counter()
        chunks = self.retrieve_only(question, k)
        context = format_context(chunks)
        user = f"Context passages:\n\n{context}\n\nQuestion: {question}"
        comp = self.llm.complete(self.model, SYSTEM_PROMPT, user, max_tokens=self.max_tokens)
        return RunResult(
            question=question, answer=comp.text.strip(), retrieved=chunks, context=context,
            input_tokens=comp.input_tokens, output_tokens=comp.output_tokens, llm_calls=1,
            seconds=time.perf_counter() - t0,
            trace={"cited": cited_indices(comp.text, len(chunks)), "abstained": looks_like_abstention(comp.text)},
        )
