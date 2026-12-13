"""Run the evaluation of a system on the golden set and save the run.

    python scripts/run_eval.py --retrieval-only          # free and fast: retrieval metrics only
    python scripts/run_eval.py                           # full: answers + LLM judge (dev split)
    python scripts/run_eval.py --split test              # ONLY for final reporting
    python scripts/run_eval.py --k 8 --name naive_k8 --workers 4
"""
import argparse
import json
import sys
from datetime import datetime, timezone

from researchmate.config import ROOT, get_settings
from researchmate.embedding import Embedder
from researchmate.evaluation import GOLDEN_PATH, evaluate, format_summary, load_golden, summarize, validate_golden
from researchmate.llm import LLM
from researchmate.rag import NaiveRAG
from researchmate.retrieval import DenseRetriever, file_sha, load_chunks

FREEZE_PATH = ROOT / "eval" / "corpus_freeze.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--k", type=int)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--types", nargs="*")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--name")
    args = ap.parse_args()

    s = get_settings()
    k = args.k or s["retrieval"]["top_k"]
    chunks = load_chunks()
    golden_all = load_golden()
    problems = validate_golden(golden_all, chunks)
    if problems:
        print("golden set is invalid, run scripts/validate_golden.py:\n  - " + "\n  - ".join(problems[:10]))
        sys.exit(1)
    golden = [g for g in golden_all if args.split == "all" or g["split"] == args.split]
    if args.types:
        golden = [g for g in golden if g["type"] in args.types]
    if args.limit:
        golden = golden[: args.limit]
    if args.split in ("test", "all"):
        print("NOTE: the test split is for final numbers. Do not tune against it.")

    chunks_sha = file_sha(ROOT / "data" / "public" / "processed" / "chunks.jsonl")
    freeze_ok = None
    if FREEZE_PATH.exists():
        freeze_ok = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))["chunks_sha"] == chunks_sha
        if not freeze_ok:
            print("WARNING: the corpus changed since the freeze: this run is NOT comparable with earlier runs.")

    retriever = DenseRetriever.load(Embedder(s["retrieval"]["embedding_model"]), query_prefix=s["retrieval"]["query_prefix"])
    llm = None if args.retrieval_only else LLM()
    system = NaiveRAG(retriever, llm, s["models"]["generator"], k=k, max_tokens=s["generation"]["max_tokens"])

    done = []

    def progress(r):
        done.append(r)
        j = r.get("judge", {})
        extra = f"correct={j.get('correctness')} faithful={j.get('faithfulness')}" if j else ""
        print(f"[{len(done)}/{len(golden)}] {r['id']:8s} {r['type']:12s} {extra} {r.get('error', '')}", flush=True)

    results = evaluate(system, golden, k, llm=llm, judge_model=s["models"]["judge"],
                       retrieval_only=args.retrieval_only, workers=args.workers, on_done=progress)
    summary = summarize(results)
    print("\n" + format_summary(summary, k))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    name = args.name or f"{system.name}_k{k}_{args.split}{'_retrieval' if args.retrieval_only else ''}"
    path = ROOT / "eval" / "runs" / f"{name}_{stamp}.json"
    path.write_text(json.dumps({
        "name": name, "created_utc": stamp, "system": system.name, "split": args.split, "k": k,
        "retrieval_only": args.retrieval_only,
        "settings": {x: s[x] for x in ("retrieval", "models", "generation", "chunking")},
        "corpus": {"chunks_sha": chunks_sha, "n_chunks": len(chunks), "matches_freeze": freeze_ok},
        "golden_sha": file_sha(GOLDEN_PATH), "summary": summary, "results": results,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
