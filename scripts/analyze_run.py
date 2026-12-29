"""Turn a run into a to-do list: WHY did each question fail?

    python scripts/analyze_run.py                       # latest full run
    python scripts/analyze_run.py e1b                   # a run name (newest match) ...
    python scripts/analyze_run.py eval/runs/xxx.json    # ... or a file
    python scripts/analyze_run.py --all                 # also list the questions that passed

Labels: RETRIEVAL-MISS (evidence never retrieved) | PARTIAL-EVIDENCE (some evidence found, some not) |
FOUND-BUT-REFUSED / GENERATION-GAP (all evidence retrieved, answer still wrong or incomplete: prompt,
judge or reference-answer problem) | JUDGE-ERROR | BAD-answered-unanswerable | OK.
"""
import argparse
import json
from collections import Counter

from researchmate.compare import resolve_run
from researchmate.config import ROOT
from researchmate.evaluation import diagnose, load_golden


def latest_run():
    runs = [p for p in (ROOT / "eval" / "runs").glob("*.json") if "retrieval" not in p.name]
    if not runs:
        raise SystemExit("no full run found in eval/runs")
    return max(runs, key=lambda p: p.stat().st_mtime)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    path = resolve_run(args.run, ROOT) if args.run else latest_run()
    run = json.loads(path.read_text(encoding="utf-8"))
    gold = {g["id"]: g for g in load_golden()}
    print(f"{path.name} | k={run['k']} | {len(run['results'])} questions\n")

    labels = {r["id"]: diagnose(r) for r in run["results"]}
    for label, n in Counter(labels.values()).most_common():
        print(f"  {n:3d}  {label}")

    answerable = [r for r in run["results"] if r["answerable"] and "retrieval" in r and r["retrieval"]]
    hit = [r for r in answerable if r["retrieval"]["hit"] == 1 and "judge" in r and "error" not in r["judge"]]
    miss = [r for r in answerable if r["retrieval"]["hit"] == 0 and "judge" in r and "error" not in r["judge"]]
    if hit:
        print(f"\nwhen evidence WAS retrieved ({len(hit)} q): fully correct {sum(r['judge']['correctness'] == 2 for r in hit) / len(hit):.2f}, "
              f"refused {sum(r['judge']['abstained'] for r in hit) / len(hit):.2f}")
    if miss:
        print(f"when evidence was NOT retrieved ({len(miss)} q): fully correct {sum(r['judge']['correctness'] == 2 for r in miss) / len(miss):.2f}, "
              f"refused {sum(r['judge']['abstained'] for r in miss) / len(miss):.2f}")
    print("-> if the first line is high and the second low, retrieval is the bottleneck.\n")

    for r in run["results"]:
        label = labels[r["id"]]
        if label.startswith("OK") and not args.all:
            continue
        g = gold[r["id"]]
        got = [d["doc_id"] for d in r.get("retrieved", [])]
        want = sorted({e["doc_id"] for e in g["evidence"]})
        j = r.get("judge", {})
        print(f"[{r['id']}] {r['type']} | {label}")
        print(f"   Q: {r['question'][:140]}")
        if want:
            print(f"   gold papers : {want}\n   retrieved   : {got}")
        if r.get("retrieval"):
            m = r["retrieval"]
            print(f"   hit {m['hit']:.0f} | recall {m['recall']:.2f} | first relevant rank {round(1 / m['mrr']) if m['mrr'] else '-'}")
        if "error" in j:
            print(f"   judge error : {j['error']}\n   raw reply   : {j.get('raw', '(not stored in this run: re-judge it)')}")
        elif j:
            print(f"   judge       : correct={j['correctness']} faithful={j['faithfulness']} abstained={j['abstained']} | {j['reason']}")
        print(f"   answer      : {r.get('answer', '')[:160].replace(chr(10), ' ')}\n")


if __name__ == "__main__":
    main()
