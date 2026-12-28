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

SYSTEM_PROMPT_V1 = f"""You answer questions about academic papers using ONLY the numbered context passages provided.

Rules:
- Cite the passages that support each claim with their number in square brackets, e.g. [1] or [2][3].
- Use your own words. Never copy more than a short phrase from a passage.
- Do not use outside knowledge, even if you are sure of the answer.
- If the passages do not contain enough information, begin your answer with: "{ABSTAIN}" and then say briefly what is missing. Do not guess.
- Be concise: at most a short paragraph or a compact list."""

# v2 changes ONE policy: answer what the passages support instead of refusing whenever something is missing.
SYSTEM_PROMPT_V2 = f"""You answer questions about academic papers using ONLY the numbered context passages provided.
Each passage header shows the paper title and, when known, venue, year and type (survey/method/system): use them to identify papers that the question refers to as, for example, "the 2023 review".

Rules:
- Cite the passages that support each claim with their number in square brackets, e.g. [1] or [2][3].
- Use your own words. Never copy more than a short phrase from a passage.
- Do not use outside knowledge, even if you are sure of the answer.
- You may combine and compare facts stated in different passages, but never add a fact that no passage states.
- If the passages answer only PART of the question, answer that part, then finish with one line starting "Missing:" that says what the passages do not cover. Do not refuse in that case.
- Only if the passages contain nothing relevant to the question, begin your answer with: "{ABSTAIN}" and say briefly what is missing. Do not guess.
- Be concise (under about 200 words) and always finish your answer."""

PROMPTS = {"v1": SYSTEM_PROMPT_V1, "v2": SYSTEM_PROMPT_V2}
SYSTEM_PROMPT = SYSTEM_PROMPT_V1       # kept for backward compatibility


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


def format_context(chunks: list[dict], with_metadata: bool = False) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        pages = f"p.{c['page_start']}" if c["page_start"] == c["page_end"] else f"pp.{c['page_start']}-{c['page_end']}"
        meta = ""
        if with_metadata and c.get("year"):
            meta = f" ({c.get('venue', '')}, {c['year']}, {c.get('role', '')})"
        blocks.append(f"[{i}] {c['title']}{meta} | {c['section']} | {pages}\n{c['text']}")
    return "\n\n".join(blocks)


def cited_indices(answer: str, n: int) -> list[int]:
    """Passage numbers the answer cites, ignoring numbers outside 1..n."""
    found = {int(x) for x in re.findall(r"\[(\d+)\]", answer)}
    return sorted(i for i in found if 1 <= i <= n)


def looks_like_abstention(answer: str) -> bool:
    return answer.strip().lower().startswith(ABSTAIN.lower())


class NaiveRAG:
    name = "naive_dense"

    def __init__(self, retriever, llm, model: str, k: int = 5, max_tokens: int = 700,
                 prompt_version: str = "v1", context_metadata: bool = False):
        if prompt_version not in PROMPTS:
            raise ValueError(f"prompt_version must be one of {sorted(PROMPTS)}")
        self.retriever, self.llm, self.model, self.k, self.max_tokens = retriever, llm, model, k, max_tokens
        self.prompt_version, self.context_metadata = prompt_version, context_metadata

    def retrieve_only(self, question: str, k: int | None = None) -> list[dict]:
        return self.retriever.retrieve(question, k or self.k)

    def run(self, question: str, k: int | None = None) -> RunResult:
        t0 = time.perf_counter()
        chunks = self.retrieve_only(question, k)
        context = format_context(chunks, self.context_metadata)
        user = f"Context passages:\n\n{context}\n\nQuestion: {question}"
        comp = self.llm.complete(self.model, PROMPTS[self.prompt_version], user, max_tokens=self.max_tokens)
        return RunResult(
            question=question, answer=comp.text.strip(), retrieved=chunks, context=context,
            input_tokens=comp.input_tokens, output_tokens=comp.output_tokens, llm_calls=1,
            seconds=time.perf_counter() - t0,
            trace={"cited": cited_indices(comp.text, len(chunks)), "abstained": looks_like_abstention(comp.text)},
        )
