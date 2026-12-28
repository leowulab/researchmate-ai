"""Add `year` and `venue` columns to corpus/corpus_manifest.csv (derived from the MDPI doc_id).

    python scripts/add_metadata.py            # prints what it derived and writes the manifest
    python scripts/add_metadata.py --dry-run

Then re-run  python scripts/ingest.py  so every chunk carries year and venue. CHECK THE PRINTED TABLE ONCE:
the year is computed from the journal volume, not read from the paper.
"""
import argparse
import csv

from researchmate.manifest import MANIFEST_PATH
from researchmate.metadata import derive_year_venue


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(MANIFEST_PATH, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        rows = list(reader)
    for col in ("year", "venue"):
        if col not in fields:
            fields.append(col)

    print(f"{'doc_id':22s} {'year':>5s}  venue  |  title")
    for r in rows:
        if not r.get("year") or not r.get("venue"):        # never overwrite values you set by hand
            r["year"], r["venue"] = derive_year_venue(r["doc_id"])
        print(f"{r['doc_id']:22s} {r['year']:>5}  {r['venue']}  |  {r['title'][:55]}")

    if not args.dry_run:
        with open(MANIFEST_PATH, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {MANIFEST_PATH.name}; now run  python scripts/ingest.py")


if __name__ == "__main__":
    main()
