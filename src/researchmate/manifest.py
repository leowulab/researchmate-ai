"""Read corpus/corpus_manifest.csv."""
import csv
from collections import Counter

from researchmate.config import ROOT

MANIFEST_PATH = ROOT / "corpus" / "corpus_manifest.csv"


def load_manifest(path=MANIFEST_PATH) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    dupes = sorted(k for k, n in Counter(r["doc_id"] for r in rows).items() if n > 1)
    if dupes:
        # A duplicate would silently double that paper's chunks and skew every metric later.
        raise ValueError(f"Duplicate doc_id in manifest: {dupes}. Remove or fix the duplicate rows.")
    return rows
