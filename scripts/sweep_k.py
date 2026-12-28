"""How do the retrieval metrics change with k? Free and fast (no LLM calls).

    python scripts/sweep_k.py                 # dev split
    python scripts/sweep_k.py --split all

Reading it:
  * recall@20 much higher than recall@5  -> the evidence IS in the candidate pool but ranked too low:
    a reranker (and/or a larger k with a better ordering) can help.
  * recall@20 still low                  -> the candidate generator misses it: needs another retrieval
    signal (keyword search / hybrid) or better chunks, not a reranker.
"""
import argparse

from researchmate.config import get_settings
from researchmate.embedding import Embedder
from researchmate.evaluation import load_golden, retrieval_metrics
from researchmate.retrieval import DenseRetriever


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--ks", type=int, nargs="*", default=[1, 3, 5, 8, 10, 15, 20, 30])
    args = ap.parse_args()

    s = get_settings()
    r = DenseRetriever.load(Embedder(s["retrieval"]["embedding_model"]), query_prefix=s["retrieval"]["query_prefix"],
                            embed_metadata=s["retrieval"]["embed_metadata"],
                                    max_per_doc=s["retrieval"]["max_per_doc"])
    items = [g for g in load_golden() if g["answerable"] and (args.split == "all" or g["split"] == args.split)]
    pool = {g["id"]: r.retrieve(g["question"], max(args.ks)) for g in items}

    print(f"{len(items)} answerable questions ({args.split})\n")
    for label, sel in [("ALL answerable", items)] + [(t, [g for g in items if g["type"] == t]) for t in ("single_fact", "comparison", "synthesis")]:
        if not sel:
            continue
        print(f"{label} (n={len(sel)})")
        print(f"  {'k':>3s} {'hit':>6s} {'recall':>7s} {'mrr':>6s} {'docrec':>7s}")
        for k in args.ks:
            ms = [retrieval_metrics(pool[g['id']], g, k) for g in sel]
            print(f"  {k:3d} {mean([m['hit'] for m in ms]):6.2f} {mean([m['recall'] for m in ms]):7.2f} "
                  f"{mean([m['mrr'] for m in ms]):6.2f} {mean([m['doc_recall'] for m in ms]):7.2f}")
        print()


if __name__ == "__main__":
    main()
