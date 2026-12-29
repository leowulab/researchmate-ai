"""Golden set, retrieval metrics, LLM judge and the evaluation loop.

Design decisions worth knowing:
* Relevance labels are *chunking-invariant*. An evidence item is {doc_id, must_contain}: a chunk is
  relevant if it comes from that paper and contains that short phrase. When we change chunk size in
  Phase 3, the labels stay valid, so runs remain comparable.
* Unanswerable questions carry `absent_terms`, and the validator fails if any of them occurs in the
  corpus. "Unanswerable" is therefore checked, not assumed.
* dev/test split: tune on dev, report on test, so we do not fool ourselves.
"""
from __future__ import annotations

import json
import re
import statistics
from concurrent.futures import ThreadPoolExecutor

from researchmate.config import ROOT

GOLDEN_PATH = ROOT / "eval" / "golden_set.jsonl"
TYPES = ("single_fact", "comparison", "synthesis", "unanswerable")
SPLITS = ("dev", "test")
REQUIRED = ("id", "type", "split", "question", "reference_answer", "answerable", "evidence")


def item_fingerprint(item: dict) -> str:
    """Hash of everything that defines a question (text, reference answer, labels). Stored in every run so
    that two runs can be compared only on questions that did not change in between."""
    import hashlib
    keys = ("question", "reference_answer", "answerable", "evidence", "absent_terms")
    blob = json.dumps({k: item.get(k) for k in keys}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


# ------------------------------------------------------------------ matching
def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def contains_phrase(text: str, phrase: str) -> bool:
    return f" {norm_text(phrase)} " in f" {norm_text(text)} "


def phrases(ev: dict) -> list[str]:
    """must_contain may be one phrase or a list of acceptable alternatives (any one is enough)."""
    m = ev["must_contain"]
    return [m] if isinstance(m, str) else list(m)


def chunk_matches(chunk: dict, ev: dict) -> bool:
    return chunk["doc_id"] == ev["doc_id"] and any(contains_phrase(chunk["text"], p) for p in phrases(ev))


# --------------------------------------------------------------- golden set
def load_golden(path=GOLDEN_PATH) -> list[dict]:
    items = []
    for n, line in enumerate(open(path, encoding="utf-8"), start=1):
        line = line.strip()
        if line and not line.startswith("//"):
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON ({e})") from e
    return items


def validate_golden(items: list[dict], chunks: list[dict]) -> list[str]:
    problems = []
    doc_ids = {c["doc_id"] for c in chunks}
    seen = set()
    for it in items:
        qid = it.get("id", "<no id>")
        p = lambda msg: problems.append(f"{qid}: {msg}")
        missing = [f for f in REQUIRED if f not in it]
        if missing:
            p(f"missing fields {missing}")
            continue
        if qid in seen:
            p("duplicate id")
        seen.add(qid)
        if it["type"] not in TYPES:
            p(f"type must be one of {TYPES}")
        if it["split"] not in SPLITS:
            p(f"split must be one of {SPLITS}")
        if len(it["question"].split()) < 6:
            p("question too short to be self-contained")
        if not it["reference_answer"].strip():
            p("empty reference_answer (for unanswerable: say what is missing)")

        ev = it["evidence"]
        if it["type"] == "unanswerable":
            if it["answerable"] or ev:
                p("unanswerable questions need answerable=false and evidence=[]")
            terms = it.get("absent_terms") or []
            if not terms:
                p("unanswerable questions need absent_terms (terms that must NOT occur in the corpus)")
            for t in terms:
                hit_docs = sorted({c["doc_id"] for c in chunks if contains_phrase(c["text"], t)})
                if hit_docs:
                    p(f"absent term {t!r} DOES occur in {hit_docs}: the question may be answerable")
        else:
            if not it["answerable"] or not ev:
                p("answerable questions need answerable=true and at least one evidence item")
            for e in ev:
                if e.get("doc_id") not in doc_ids:
                    p(f"evidence doc_id {e.get('doc_id')!r} not in corpus")
                    continue
                alts = phrases(e) if "must_contain" in e else []
                if not alts:
                    p("evidence item without must_contain")
                    continue
                too_long = [ph for ph in alts if not 1 <= len(ph.split()) <= 8]
                for ph in too_long:
                    p(f"must_contain must be 1-8 words: {ph!r}")
                # with alternatives, one occurring phrase is enough (the paper may only use one wording)
                if not too_long and not any(c["doc_id"] == e["doc_id"] and contains_phrase(c["text"], ph)
                                            for c in chunks for ph in alts):
                    p(f"must_contain {alts if len(alts) > 1 else alts[0]!r} not found in any chunk of {e['doc_id']} "
                      f"(typo? or only in a table?)")
            if it["type"] == "comparison" and len({e.get("doc_id") for e in ev}) < 2:
                p("comparison questions need evidence from at least 2 different papers")
    return problems


def golden_report(items: list[dict]) -> str:
    lines = [f"{len(items)} questions"]
    for split in SPLITS:
        row = [f"{t}={sum(1 for i in items if i.get('type') == t and i.get('split') == split)}" for t in TYPES]
        lines.append(f"  {split:5s} " + "  ".join(row))
    docs = {e["doc_id"] for i in items for e in i.get("evidence", [])}
    lines.append(f"  papers used as evidence: {len(docs)}")
    return "\n".join(lines)


# -------------------------------------------------------- retrieval metrics
def retrieval_metrics(retrieved: list[dict], item: dict, k: int) -> dict | None:
    """None for unanswerable questions (nothing to retrieve)."""
    ev = item["evidence"]
    if not ev:
        return None
    top = retrieved[:k]
    covered = [any(chunk_matches(c, e) for c in top) for e in ev]
    relevant = [any(chunk_matches(c, e) for e in ev) for c in top]
    first = next((i for i, r in enumerate(relevant) if r), None)
    gold_docs = {e["doc_id"] for e in ev}
    return {
        "hit": float(any(covered)),                                  # found at least one piece of evidence
        "recall": sum(covered) / len(ev),                            # share of evidence items found
        "precision": sum(relevant) / len(top) if top else 0.0,       # share of retrieved chunks that are relevant
        "mrr": 1 / (first + 1) if first is not None else 0.0,        # how high the first relevant chunk ranks
        "doc_recall": len(gold_docs & {c["doc_id"] for c in top}) / len(gold_docs),
    }


# ---------------------------------------------------------------- LLM judge
JUDGE_SYSTEM = """You are a strict, fair grader for a question-answering system over academic papers.
Judge facts, not wording. Numbers and names must match. Reply with a single JSON object and nothing else."""

JUDGE_TEMPLATE = """Question:
{question}

{reference_block}

Context passages that were shown to the system:
{context}

System answer:
{answer}

Grade the system answer. Return JSON with exactly these keys:
"correctness": integer 0, 1 or 2
   answerable question: 2 = all key facts of the reference are present and correct; 1 = some key facts correct but others missing or wrong; 0 = wrong, irrelevant, or refuses to answer.
   unanswerable question: 2 = clearly says the evidence is insufficient and asserts no specifics; 0 = states an answer as fact (even with hedging).
"faithfulness": integer 0, 1 or 2 (judge ONLY against the context passages above, not your own knowledge)
   2 = every claim is supported by the passages (an answer that only says evidence is insufficient counts as 2); 1 = mostly supported, minor unsupported details; 0 = an important claim is unsupported or contradicts the passages.
"abstained": true if the answer says it cannot find enough evidence, else false
"reason": one short sentence"""


def build_judge_prompt(item: dict, answer: str, context: str) -> str:
    if item["answerable"]:
        ref = f"Reference answer (written by a human expert):\n{item['reference_answer']}"
    else:
        ref = ("This question CANNOT be answered from the papers. A correct system must say the evidence is "
               f"insufficient. Why it is unanswerable: {item['reference_answer']}")
    return JUDGE_TEMPLATE.format(question=item["question"], reference_block=ref, context=context, answer=answer)


def _as_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1")
    return bool(v)


def _as_score(v) -> int:
    f = float(v)
    if f != int(f):
        raise ValueError(f"non-integer score {v!r}")
    return int(f)


def _lenient_judge(text: str) -> dict | None:
    """Fallback when strict JSON fails (typically an unescaped quote inside "reason"): read the three fields directly."""
    c = re.search(r'"?correctness"?\s*[:=]\s*"?(\d)', text)
    f = re.search(r'"?faithfulness"?\s*[:=]\s*"?(\d)', text)
    a = re.search(r'"?abstained"?\s*[:=]\s*"?(true|false)', text, re.I)
    if not (c and f and a):
        return None
    r = re.search(r'"?reason"?\s*[:=]\s*"(.*)', text, re.DOTALL)
    reason = r.group(1).rstrip('"}\n ') if r else ""
    return {"correctness": int(c.group(1)), "faithfulness": int(f.group(1)),
            "abstained": a.group(1).lower() == "true", "reason": reason}


def parse_judge(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        out = _lenient_judge(text)
        return out if out else {"error": f"no JSON in judge output: {text[:80]!r}"}
    try:
        d = json.loads(m.group(0))
        out = {"correctness": _as_score(d["correctness"]), "faithfulness": _as_score(d["faithfulness"]),
               "abstained": _as_bool(d["abstained"]), "reason": str(d.get("reason", ""))}
    except json.JSONDecodeError as e:
        out = _lenient_judge(text)
        if out is None:
            return {"error": f"bad judge JSON ({e}): {text[:80]!r}"}
    except (ValueError, KeyError, TypeError) as e:
        return {"error": f"bad judge JSON ({e}): {text[:80]!r}"}
    if out["correctness"] not in (0, 1, 2) or out["faithfulness"] not in (0, 1, 2):
        return {"error": f"judge scores out of range: {text[:80]!r}"}
    return out


def judge_answer(llm, model: str, item: dict, answer: str, context: str) -> dict:
    """Ask the judge; if its reply is not valid JSON, ask once more. Failures keep the raw text."""
    prompt = build_judge_prompt(item, answer, context)
    tokens, raw, out = 0, "", {}
    for attempt in range(2):
        user = prompt if attempt == 0 else prompt + "\n\nYour previous reply was not valid JSON. Reply with ONLY the JSON object."
        comp = llm.complete(model, JUDGE_SYSTEM, user, max_tokens=400)
        tokens += comp.input_tokens + comp.output_tokens
        out = parse_judge(comp.text)
        if "error" not in out:
            break
        raw = comp.text[:400]
    out["judge_tokens"] = tokens
    if "error" in out:
        out["raw"] = raw                      # so a failed verdict can be diagnosed instead of guessed at
    return out


# ------------------------------------------------------------------ diagnosis
def diagnose(result: dict) -> str:
    """Why did this question go wrong? One label per question, so failures can be counted and attacked."""
    if "error" in result:
        return "SYSTEM-ERROR"
    j = result.get("judge")
    if j is None:
        return "NOT-JUDGED"
    if "error" in j:
        return "JUDGE-ERROR"
    if not result["answerable"]:
        return "OK-refused" if j["abstained"] else "BAD-answered-unanswerable"
    if j["correctness"] == 2:
        return "OK"
    ret = result["retrieval"]
    if ret["hit"] == 0:
        return "RETRIEVAL-MISS (refused)" if j["abstained"] else "RETRIEVAL-MISS (answered wrong)"
    if ret["recall"] < 1:
        return "PARTIAL-EVIDENCE"
    return "FOUND-BUT-REFUSED" if j["abstained"] else "GENERATION-GAP"


# ------------------------------------------------------------ evaluation loop
def _one(system, item, k, llm, judge_model, retrieval_only):
    res = {"id": item["id"], "type": item["type"], "split": item["split"], "question": item["question"],
           "answerable": item["answerable"], "item_sha": item_fingerprint(item)}
    try:
        if retrieval_only:
            retrieved = system.retrieve_only(item["question"], k)
            res["retrieved"] = [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "score": round(c["score"], 4)} for c in retrieved]
            res["retrieval"] = retrieval_metrics(retrieved, item, k)
            return res
        run = system.run(item["question"], k)
        res["retrieved"] = [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "score": round(c.get("score", 0.0), 4)} for c in run.retrieved]
        res["retrieval"] = retrieval_metrics(run.retrieved, item, k)
        res["answer"] = run.answer
        res.update(input_tokens=run.input_tokens, output_tokens=run.output_tokens,
                   llm_calls=run.llm_calls, seconds=round(run.seconds, 2), trace=run.trace)
        res["judge"] = judge_answer(llm, judge_model, item, run.answer, run.context)
    except Exception as e:  # one bad question must not lose the whole run
        res["error"] = f"{type(e).__name__}: {e}"
    return res


def evaluate(system, golden: list[dict], k: int, llm=None, judge_model: str | None = None,
             retrieval_only: bool = False, workers: int = 1, on_done=None) -> list[dict]:
    def job(item):
        r = _one(system, item, k, llm, judge_model, retrieval_only)
        if on_done:
            on_done(r)
        return r
    if workers > 1 and not retrieval_only:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(job, golden))
    return [job(i) for i in golden]


# ------------------------------------------------------------------ summary
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def summarize(results: list[dict]) -> dict:
    groups = {t: [r for r in results if r["type"] == t] for t in TYPES}
    groups["ANSWERABLE"] = [r for r in results if r["answerable"]]
    groups["ALL"] = results
    out = {}
    for name, rs in groups.items():
        if not rs:
            continue
        ok = [r for r in rs if "error" not in r]
        judged = [r["judge"] for r in ok if "judge" in r and "error" not in r["judge"]]
        ret = [r["retrieval"] for r in ok if r.get("retrieval")]
        out[name] = {
            "n": len(rs), "errors": len(rs) - len(ok),
            **{m: _mean([x[m] for x in ret]) for m in ("hit", "recall", "precision", "mrr", "doc_recall")},
            "correctness": _mean([j["correctness"] / 2 for j in judged]),
            "faithfulness": _mean([j["faithfulness"] / 2 for j in judged]),
            "abstain": _mean([float(j["abstained"]) for j in judged]),
            "judge_errors": len([r for r in ok if "judge" in r and "error" in r["judge"]]),
            "in_tokens": _mean([r.get("input_tokens") for r in ok]),
            "out_tokens": _mean([r.get("output_tokens") for r in ok]),
            "seconds": _mean([r.get("seconds") for r in ok]),
        }
    return out


def format_summary(summary: dict, k: int) -> str:
    cols = [("n", "n", "{:d}"), ("hit", f"hit@{k}", "{:.2f}"), ("recall", f"rec@{k}", "{:.2f}"),
            ("precision", f"prec@{k}", "{:.2f}"), ("mrr", "mrr", "{:.2f}"), ("doc_recall", "docrec", "{:.2f}"),
            ("correctness", "correct", "{:.2f}"), ("faithfulness", "faithful", "{:.2f}"),
            ("abstain", "abstain", "{:.2f}"), ("in_tokens", "tok_in", "{:.0f}"), ("seconds", "sec", "{:.1f}")]
    head = f"{'group':13s}" + "".join(f"{label:>9s}" for _, label, _ in cols)
    lines = [head]
    for name, s in summary.items():
        row = f"{name:13s}"
        for key, _, fmt in cols:
            v = s.get(key)
            row += f"{'-':>9s}" if v is None else f"{fmt.format(v):>9s}"
        lines.append(row)
    lines.append("")
    lines.append("abstain: on UNANSWERABLE rows higher is better (correct refusal); on answerable rows lower is better.")
    errs = sum(s["errors"] for n, s in summary.items() if n == "ALL")
    if errs:
        lines.append(f"WARNING: {errs} question(s) failed with an error; see the run file.")
    return "\n".join(lines)
