"""Compare two runs question by question.

    python scripts/compare_runs.py e0 e1b                     # run names: the newest eval/runs/e0_*.json etc.
    python scripts/compare_runs.py eval/runs/BASELINE.json eval/runs/CANDIDATE.json
    python scripts/compare_runs.py A.json B.json --show correctness recall

Reading the table: `better/worse` count questions that changed. With about 25 questions you usually need
something like 7 better and 0 or 1 worse before p_sign drops below 0.05. The interval is a bootstrap 95%
interval for the mean difference: if it contains 0, treat the change as unproven.
"""
import argparse
import json

from researchmate.compare import metric_value, paired_stats, refusal_stats, resolve_run
from researchmate.config import ROOT

DEFAULT = ["hit", "recall", "mrr", "doc_recall", "correctness", "faithfulness"]


def load(arg):
    path = resolve_run(arg, ROOT)
    run = json.loads(path.read_text(encoding="utf-8"))
    run["_file"] = path.name
    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="reference run: a file or a run name such as 'e0' (newest match)")
    ap.add_argument("b", help="candidate run (file or name)")
    ap.add_argument("--show", nargs="*", default=["correctness", "recall"], help="list per-question changes for these metrics")
    args = ap.parse_args()
    try:
        A, B = load(args.a), load(args.b)
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    ra, rb = {r["id"]: r for r in A["results"]}, {r["id"]: r for r in B["results"]}
    ids = sorted(set(ra) & set(rb))
    print(f"A: {A['_file']}  |  B: {B['_file']}  |  {len(ids)} shared questions (k={A['k']} vs {B['k']})")

    # A comparison is only fair on questions that did not change between the two runs.
    if all("item_sha" in ra[i] and "item_sha" in rb[i] for i in ids):
        changed = [i for i in ids if ra[i]["item_sha"] != rb[i]["item_sha"]]
        if changed:
            print(f"EXCLUDED {len(changed)} question(s) whose text, reference answer or labels changed between the runs: {changed}")
            ids = [i for i in ids if i not in changed]
    elif A.get("golden_sha") != B.get("golden_sha"):
        print("WARNING: the golden set changed between these runs and one of them has no per-question hashes.\n"
              "         Differences may come from edited questions, labels or reference answers, NOT from the system.\n"
              "         Re-run the reference with the current golden set before drawing conclusions.")
    if A["corpus"]["chunks_sha"] != B["corpus"]["chunks_sha"]:
        print("note: the chunk files differ between the runs (fine for metadata/chunking experiments, labels are chunking-invariant)")
    print(f"\n{'metric':13s}{'n':>4s}{'A':>7s}{'B':>7s}{'diff':>8s}   {'95% CI':>17s}  better/worse/same   p_sign")
    per_q = {}
    for m in DEFAULT:
        pairs = [(metric_value(ra[i], m), metric_value(rb[i], m), i) for i in ids]
        pairs = [(x, y, i) for x, y, i in pairs if x is not None and y is not None]
        if not pairs:
            continue
        st = paired_stats([p[0] for p in pairs], [p[1] for p in pairs])
        per_q[m] = pairs
        print(f"{m:13s}{st['n']:4d}{st['mean_a']:7.2f}{st['mean_b']:7.2f}{st['diff']:+8.2f}   "
              f"[{st['ci_low']:+.2f}, {st['ci_high']:+.2f}]  {st['better']:6d}/{st['worse']}/{st['same']:<5d} {st['p_sign']:8.3f}")
    ta = [r.get("input_tokens") for r in A["results"] if r.get("input_tokens")]
    tb = [r.get("input_tokens") for r in B["results"] if r.get("input_tokens")]
    if ta and tb:
        print(f"\nmean input tokens per question: {sum(ta) / len(ta):.0f} -> {sum(tb) / len(tb):.0f}")
    sa, sb = refusal_stats([ra[i] for i in ids]), refusal_stats([rb[i] for i in ids])
    if sa["unanswerable_n"] or sa["answerable_n"]:
        print(f"\nrefusals   correct on unanswerable (more is better): {sa['correct_refusals']}/{sa['unanswerable_n']} -> "
              f"{sb['correct_refusals']}/{sb['unanswerable_n']}   |   wrongly refused answerable (fewer is better): "
              f"{sa['false_refusals']}/{sa['answerable_n']} -> {sb['false_refusals']}/{sb['answerable_n']}")
    for m in args.show:
        changed = [(i, x, y) for x, y, i in per_q.get(m, []) if abs(x - y) > 1e-9]
        print(f"\nquestions whose {m} changed ({len(changed)}):")
        for i, x, y in changed:
            print(f"  {i}: {x:.2f} -> {y:.2f}  {'better' if y > x else 'WORSE'}")


if __name__ == "__main__":
    main()
