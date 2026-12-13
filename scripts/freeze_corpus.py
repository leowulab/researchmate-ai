"""Freeze the corpus: record fingerprints of the manifest and the chunk file.

    python scripts/freeze_corpus.py            # write eval/corpus_freeze.json
    python scripts/freeze_corpus.py --check    # exit 1 if the corpus changed since the freeze

Every evaluation run is only comparable with earlier runs if the corpus is identical. run_eval.py
compares against this file and warns when it differs.
"""
import argparse
import json
import sys
from datetime import datetime, timezone

from researchmate.config import ROOT, corpus_dir
from researchmate.manifest import MANIFEST_PATH
from researchmate.retrieval import file_sha, load_chunks

FREEZE_PATH = ROOT / "eval" / "corpus_freeze.json"


def snapshot() -> dict:
    processed = corpus_dir("public", "processed")
    meta = json.loads((processed / "chunks.meta.json").read_text(encoding="utf-8"))
    chunks = load_chunks()
    parser_versions = sorted({json.loads(p.read_text(encoding="utf-8")).get("parser_version")
                              for p in processed.glob("*.parsed.json")})
    return {"manifest_sha": file_sha(MANIFEST_PATH), "chunks_sha": file_sha(processed / "chunks.jsonl"),
            "n_docs": len({c["doc_id"] for c in chunks}), "n_chunks": len(chunks),
            "chunking": meta["params"], "parser_versions": parser_versions,
            "doc_ids": sorted({c["doc_id"] for c in chunks})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    now = snapshot()
    if args.check:
        frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
        same = frozen["chunks_sha"] == now["chunks_sha"] and frozen["manifest_sha"] == now["manifest_sha"]
        print("corpus matches the freeze" if same else "CORPUS CHANGED since the freeze: old runs are no longer comparable")
        sys.exit(0 if same else 1)
    now["frozen_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    FREEZE_PATH.write_text(json.dumps(now, indent=1), encoding="utf-8")
    print(f"frozen: {now['n_docs']} papers, {now['n_chunks']} chunks, chunks_sha {now['chunks_sha']}\n-> {FREEZE_PATH}")


if __name__ == "__main__":
    main()
