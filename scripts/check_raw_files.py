"""Compare the manifest with the PDFs you downloaded by hand into data/public/raw.

Rename each PDF to <doc_id>.pdf (doc_id is the first column of the manifest).
"""
import csv

from researchmate.config import ROOT, corpus_dir


def main() -> None:
    with open(ROOT / "corpus" / "corpus_manifest.csv", encoding="utf-8", newline="") as f:
        ids = [r["doc_id"] for r in csv.DictReader(f)]
    have = {p.stem for p in corpus_dir("public", "raw").glob("*.pdf")}

    missing = [i for i in ids if i not in have]
    extra = sorted(have - set(ids))
    print(f"{len(ids) - len(missing)}/{len(ids)} PDFs present")
    for i in missing:
        print("  missing:", i)
    for i in extra:
        print("  not in manifest:", i)


if __name__ == "__main__":
    main()
