"""Re-run the judge on a saved run (the answers are kept, nothing is regenerated).

    python scripts/rejudge_run.py eval/runs/xxx.json                 # only the questions whose verdict failed
    python scripts/rejudge_run.py eval/runs/xxx.json --all --judge-model claude-haiku-5-5

Uses: repair judge errors without paying for generation again; or compare two judges on the same answers
(--all with another model) to see how much the verdicts depend on the judge. Writes <run>_rejudged.json.
"""
import argparse
import json

from researchmate.compare import resolve_run
from researchmate.config import ROOT, get_settings
from researchmate.evaluation import judge_answer, load_golden, summarize
from researchmate.llm import LLM
from researchmate.rag import format_context
from researchmate.retrieval import load_chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--judge-model")
    args = ap.parse_args()

    path = resolve_run(args.run, ROOT)
    run = json.loads(path.read_text(encoding="utf-8"))
    gold = {g["id"]: g for g in load_golden()}
    by_id = {c["chunk_id"]: c for c in load_chunks()}
    model = args.judge_model or get_settings()["models"]["judge"]
    llm = LLM()

    n = 0
    for r in run["results"]:
        j = r.get("judge")
        if "answer" not in r or (not args.all and j is not None and "error" not in j):
            continue
        try:
            chunks = [by_id[d["chunk_id"]] for d in r["retrieved"]]
        except KeyError as e:
            print(f"{r['id']}: chunk {e} no longer exists (corpus changed?), skipped")
            continue
        old = (j or {}).get("correctness")
        r["judge"] = judge_answer(llm, model, gold[r["id"]], r["answer"], format_context(chunks))
        new = r["judge"].get("correctness", r["judge"].get("error", "error")[:40])
        print(f"{r['id']}: correctness {old} -> {new}")
        n += 1
    run["summary"] = summarize(run["results"])
    run["rejudged_with"] = model
    out = path.with_name(path.stem + "_rejudged.json")
    out.write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nre-judged {n} question(s) with {model} -> {out.name}")


if __name__ == "__main__":
    main()
