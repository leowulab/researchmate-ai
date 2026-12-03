"""Look at your data before you build anything on top of it.

    python scripts/inspect_chunks.py                 # stats + red flags + 5 random chunks
    python scripts/inspect_chunks.py --sample 10
    python scripts/inspect_chunks.py --doc s23146283 # writes a readable preview file for one paper
    python scripts/inspect_chunks.py --headings s23146283  # which headings did the parser find?
"""
import argparse
import json
import random
import statistics
from collections import Counter, defaultdict

from researchmate.config import corpus_dir
from researchmate.parse import PARSER_VERSION

LEAK_PATTERNS = ["Licensee MDPI", "creativecommons.org", "Basel, Switzerland", "open access article",
                 "Publisher’s Note", "Author Contributions", "Conflicts of Interest", "Institutional Review Board",
                 "Academic Editor", "Copyright:", "Citation:", "Data Availability Statement", "Supplementary Materials:"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=5)
    ap.add_argument("--doc", help="write a readable preview file of one paper's chunks")
    ap.add_argument("--headings", help="print the section headings detected in one paper")
    args = ap.parse_args()

    processed = corpus_dir("public", "processed")
    chunks = [json.loads(l) for l in (processed / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["doc_id"]].append(c)

    if args.headings:
        parsed = json.loads((processed / f"{args.headings}.parsed.json").read_text(encoding="utf-8"))
        ver = parsed.get("parser_version")
        print(f"{args.headings}: parsed with parser_version={ver} (current code = {PARSER_VERSION})"
              + ("  <-- STALE: run  python scripts/ingest.py --reparse" if ver != PARSER_VERSION else ""))
        print(f"{len(parsed['stats']['headings'])} headings detected (compare with the PDF's table of sections)")
        for h in parsed["stats"]["headings"]:
            print("  ", h)
        return

    if args.doc:
        out = processed / f"preview_{args.doc}.txt"
        with open(out, "w", encoding="utf-8") as f:
            for c in by_doc[args.doc]:
                f.write(f"=== {c['chunk_id']} | {c['section']} | p.{c['page_start']}-{c['page_end']} | {c['n_words']} words ===\n{c['text']}\n\n")
        print(f"wrote {out}  (open it and read it like a human)")
        return

    dup_examples = {}
    print(f"{'doc_id':22s} {'pages':>5s} {'chunks':>6s} {'sections':>8s} {'avg_w':>6s} {'draft':>5s} {'dup':>4s}  flags")
    for doc_id, cs in by_doc.items():
        parsed = json.loads((processed / f"{doc_id}.parsed.json").read_text(encoding="utf-8"))
        st = parsed["stats"]
        flags = []
        if parsed.get("parser_version") != PARSER_VERSION:
            flags.append("STALE-PARSE(run ingest --reparse)")
        if len({c["section"].split(" > ")[0] for c in cs}) < 4:
            flags.append("FEW-TOP-LEVEL-SECTIONS(<4: headings probably nested wrongly)")
        if not st.get("abstract_found"):
            flags.append("NO-ABSTRACT")
        if not st.get("references_found"):
            flags.append("NO-REFERENCES")
        if len({c['section'] for c in cs}) < 4:
            flags.append("FEW-SECTIONS")
        if len(cs) < 8:
            flags.append("FEW-CHUNKS")
        if st.get("dropped_numeric", 0) > 0.25 * max(st.get("n_blocks", 1), 1):
            flags.append("MANY-NUMERIC-BLOCKS-DROPPED(tables?)")
        if st.get("dropped_draft_layer", 0) or st.get("dropped_duplicate_sentences", 0) > 10:
            flags.append("HIDDEN-TEXT-LAYER?")
        if st.get("dropped_duplicate_sentences", 0) > 10:
            dup_examples[doc_id] = st.get("duplicate_examples", [])
        print(f"{doc_id:22s} {parsed['n_pages']:5d} {len(cs):6d} {len({c['section'] for c in cs}):8d} "
              f"{statistics.mean(c['n_words'] for c in cs):6.0f} {st.get('dropped_draft_layer', 0):5d} "
              f"{st.get('dropped_duplicate_sentences', 0):4d}  {' '.join(flags)}")

    for doc_id, ex in dup_examples.items():
        print(f"\nduplicate sentences removed in {doc_id} (examples):")
        for e in ex:
            print("   -", e)
    print("\ndraft = blocks dropped because of an 'x FOR PEER REVIEW' header; dup = duplicate sentences removed.")
    words = [c["n_words"] for c in chunks]
    print(f"\nchunk words: min {min(words)}  median {statistics.median(words):.0f}  max {max(words)}  "
          f"| under 40 words: {sum(w < 40 for w in words)}")

    print("\nshortest chunks (check these by eye):")
    for c in sorted(chunks, key=lambda c: c["n_words"])[:8]:
        print(f"  {c['chunk_id']:26s} {c['n_words']:3d} words | {c['section'][:45]:45s} | {c['text'][:60]!r}")

    print("\nBoilerplate leakage (should all be 0):")
    for pat in LEAK_PATTERNS:
        n = sum(pat.lower() in c["text"].lower() for c in chunks)
        print(f"  {pat:30s} {n}")

    print("\nSections seen (top 15):")
    for name, n in Counter(c["section"].split(" > ")[-1] for c in chunks).most_common(15):
        print(f"  {n:4d}  {name}")

    random.seed(0)
    print(f"\n--- {args.sample} random chunks ---")
    for c in random.sample(chunks, min(args.sample, len(chunks))):
        print(f"\n[{c['chunk_id']}] {c['section']} | p.{c['page_start']}-{c['page_end']} | {c['n_words']} words\n{c['text'][:700]}")


if __name__ == "__main__":
    main()
