"""Search the chunks for exact phrases. Use it to write evidence labels and to PROVE a question is unanswerable.

    python scripts/grep_corpus.py "Raspberry Pi" "Jetson"
    python scripts/grep_corpus.py "UR Fall" --doc electronics13061141 --show 5

Matching ignores case and punctuation ("YOLOv5-timm" == "yolov5 timm"). Try spelling variants!
"""
import argparse
import re
from collections import Counter

from researchmate.evaluation import contains_phrase
from researchmate.retrieval import load_chunks


def snippet(text: str, phrase: str, width: int = 70) -> str:
    m = re.search(re.escape(phrase), text, re.I)
    if not m:
        return text[: 2 * width].replace("\n", " ") + " ..."
    a, b = max(m.start() - width, 0), min(m.end() + width, len(text))
    return ("..." if a else "") + text[a:b].replace("\n", " ") + ("..." if b < len(text) else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phrases", nargs="+")
    ap.add_argument("--doc")
    ap.add_argument("--show", type=int, default=3, help="snippets per phrase")
    args = ap.parse_args()

    chunks = [c for c in load_chunks() if not args.doc or c["doc_id"] == args.doc]
    for phrase in args.phrases:
        hits = [c for c in chunks if contains_phrase(c["text"], phrase)]
        per_doc = Counter(c["doc_id"] for c in hits)
        print(f"\n=== {phrase!r}: {len(hits)} chunks in {len(per_doc)} papers ===")
        if not hits:
            print("   no match: if you plan an unanswerable question, also try spelling variants and synonyms")
        print("   " + ", ".join(f"{d} ({n})" for d, n in per_doc.most_common()))
        for c in hits[: args.show]:
            print(f"   - {c['chunk_id']} | {c['section'][:40]} | p.{c['page_start']}: {snippet(c['text'], phrase)}")


if __name__ == "__main__":
    main()
