"""PDFs in data/public/raw -> parsed JSON -> data/public/processed/chunks.jsonl

Two cached stages, so re-chunking (tuning) does not re-parse the PDFs:
    <doc_id>.parsed.json   (parse stage, slow)
    chunks.jsonl           (chunk stage, instant)

    python scripts/ingest.py             # parse only what changed, re-chunk everything
    python scripts/ingest.py --reparse   # force re-parsing
"""
import argparse
import json

from researchmate.chunking import DEFAULTS, chunk_document
from researchmate.config import corpus_dir, load_config
from researchmate.manifest import load_manifest
from researchmate.parse import PARSER_VERSION, parse_pdf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reparse", action="store_true")
    ap.add_argument("--include-unverified", action="store_true",
                    help="also ingest manifest rows whose licence is not verified (not recommended)")
    args = ap.parse_args()

    params = {**DEFAULTS, **load_config().get("chunking", {})}
    raw, processed = corpus_dir("public", "raw"), corpus_dir("public", "processed")
    manifest = load_manifest()

    all_chunks, skipped = [], []
    for row in manifest:
        doc_id = row["doc_id"]
        if row["verified"] != "yes" and not args.include_unverified:
            skipped.append((doc_id, "not verified: run scripts/verify_manifest.py --write"))
            continue
        pdf = raw / f"{doc_id}.pdf"
        if not pdf.exists():
            skipped.append((doc_id, "PDF missing in data/public/raw"))
            continue

        cache = processed / f"{doc_id}.parsed.json"
        parsed = None
        if cache.exists() and not args.reparse and cache.stat().st_mtime >= pdf.stat().st_mtime:
            parsed = json.loads(cache.read_text(encoding="utf-8"))
            if parsed.get("parser_version") != PARSER_VERSION:   # parsing logic changed -> cache is stale
                parsed = None
        if parsed is None:
            parsed = parse_pdf(pdf, doc_id)
            cache.write_text(json.dumps(parsed, ensure_ascii=False, indent=1), encoding="utf-8")

        chunks = chunk_document(parsed, row, params)
        all_chunks += chunks
        print(f"{doc_id:22s} {parsed['n_pages']:3d} pages -> {len(parsed['paragraphs']):4d} paragraphs -> {len(chunks):3d} chunks")

    with open(processed / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    # remember which settings produced this file: you will compare experiments later
    (processed / "chunks.meta.json").write_text(
        json.dumps({"params": params, "n_chunks": len(all_chunks), "n_docs": len({c['doc_id'] for c in all_chunks})}, indent=1))

    print(f"\n{len(all_chunks)} chunks written with params {params}")
    for doc_id, why in skipped:
        print(f"skipped {doc_id}: {why}")


if __name__ == "__main__":
    main()
