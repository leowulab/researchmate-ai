"""Let Claude DRAFT single-fact questions from random chunks. A human must review every one.

    python scripts/draft_questions.py --n 30
    -> eval/draft_questions.md     (read this)
    -> eval/draft_questions.jsonl  (copy the good ones into golden_set.jsonl after editing)

Why not trust the drafts blindly:
  * a question written from a chunk shares its words with that chunk, so retrieval looks easier than it
    is: reword the questions before you keep them;
  * the LLM can write a wrong reference answer: check it against the paper;
  * comparison, synthesis and unanswerable questions must be written by a human.
"""
import argparse
import json
import random
import re
from collections import defaultdict

from researchmate.config import ROOT, get_settings
from researchmate.evaluation import contains_phrase
from researchmate.llm import LLM
from researchmate.retrieval import load_chunks

SYSTEM = "You write evaluation questions for a retrieval system over academic papers. Reply with one JSON object only."
PROMPT = """Passage from the paper "{title}" (section: {section}):
\"\"\"
{text}
\"\"\"

Write ONE question that this passage answers precisely.
- Self-contained: name the method, dataset or task, so a reader who has not seen the paper understands it. Never write "this paper", "the passage" or "the authors" without naming the work.
- Paraphrase: do NOT reuse distinctive phrases of the passage in the question (it must not be answerable by simple keyword matching).
- reference_answer: 1-2 sentences in your own words, factual, including the key numbers or names.
- must_contain: the shortest exact phrase (1-6 words) copied verbatim from the passage that carries the key fact (a number, a name or a distinctive term).
Return JSON: {{"question": "...", "reference_answer": "...", "must_contain": "..."}}"""
GOOD_SECTIONS = ("method", "result", "experiment", "dataset", "evaluation", "discussion", "approach", "model", "design")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    by_doc = defaultdict(list)
    for c in load_chunks():
        good = c["n_words"] >= 150 and c["section"].split(" > ")[0].lower() != "abstract"
        if good and any(w in c["section"].lower() for w in GOOD_SECTIONS):
            by_doc[c["doc_id"]].append(c)
    picks = []
    docs = list(by_doc)
    rng.shuffle(docs)
    while len(picks) < args.n and any(by_doc.values()):     # round-robin over papers: coverage first
        for d in docs:
            if by_doc[d] and len(picks) < args.n:
                picks.append(by_doc[d].pop(rng.randrange(len(by_doc[d]))))

    s, llm, drafts = get_settings(), LLM(), []
    for i, c in enumerate(picks, 1):
        comp = llm.complete(s["models"]["generator"], SYSTEM, PROMPT.format(title=c["title"], section=c["section"], text=c["text"]), max_tokens=400)
        m = re.search(r"\{.*\}", comp.text, re.S)
        try:
            d = json.loads(m.group(0))
        except Exception:
            print(f"[{i}/{len(picks)}] could not parse output for {c['chunk_id']}, skipped")
            continue
        d.update(status="draft", doc_id=c["doc_id"], chunk_id=c["chunk_id"], section=c["section"], page=c["page_start"],
                 must_contain_found=contains_phrase(c["text"], d.get("must_contain", "")))
        drafts.append(d)
        print(f"[{i}/{len(picks)}] {c['doc_id']}: {d['question']}")

    out = ROOT / "eval"
    (out / "draft_questions.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in drafts), encoding="utf-8")
    with open(out / "draft_questions.md", "w", encoding="utf-8") as f:
        f.write("# Draft questions: review EVERY one against the paper\n\n")
        for i, d in enumerate(drafts, 1):
            f.write(f"## {i}. {d['doc_id']} | {d['section']} | p.{d['page']}\n**Q:** {d['question']}\n\n"
                    f"**Reference:** {d['reference_answer']}\n\n**must_contain:** `{d['must_contain']}` "
                    f"{'(found in chunk)' if d['must_contain_found'] else '(NOT FOUND: fix it)'}\n\n"
                    f"- [ ] question is self-contained and reworded  - [ ] reference answer is correct  - [ ] keep\n\n")
    print(f"\nwrote {len(drafts)} drafts -> eval/draft_questions.md")


if __name__ == "__main__":
    main()
