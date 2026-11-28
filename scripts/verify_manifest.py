"""Check corpus_manifest.csv against Crossref.

For every DOI: does it exist, does the registered title match ours, and which
Creative Commons licence did the publisher register?  Nothing is trusted until
this passes: snippet_policy stays "short" and verified stays "no".

    python scripts/verify_manifest.py            # report only
    python scripts/verify_manifest.py --write    # also update verified / snippet_policy

Licence info in Crossref is what the publisher deposited. For anything flagged
below, open the article page and read the licence there yourself.
"""
import argparse
import csv
import re
import time

import requests

from researchmate.config import ROOT

MANIFEST = ROOT / "corpus" / "corpus_manifest.csv"
CROSSREF = "https://api.crossref.org/works/{doi}"
HEADERS = {"User-Agent": "researchmate-ai/0.1 (personal research project)"}
DELAY_SECONDS = 1


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def license_code_from_url(url: str) -> str | None:
    """'https://creativecommons.org/licenses/by/4.0/' -> 'cc-by-4.0'."""
    m = re.search(r"creativecommons\.org/(licenses|publicdomain)/([a-z\-]+)/([0-9.]+)", url.lower())
    if not m:
        return None
    kind, name, version = m.groups()
    if kind == "publicdomain":
        return "cc0" if name == "zero" else None
    return f"cc-{name}-{version}"


def is_plain_cc_by(code: str) -> bool:
    """CC BY only: no NC / ND / SA variants."""
    return re.fullmatch(r"cc-by-\d\.\d", code) is not None


def fetch(doi: str) -> dict | None:
    r = requests.get(CROSSREF.format(doi=doi), headers=HEADERS, timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()["message"]


def registered_licenses(msg: dict) -> list[str]:
    codes = {license_code_from_url(l.get("URL", "")) for l in msg.get("license", [])}
    return sorted(c for c in codes if c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="update verified / snippet_policy in the manifest")
    args = ap.parse_args()

    with open(MANIFEST, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    n_ok = 0
    for row in rows:
        doi, title, claimed = row["doi"].strip(), row["title"].strip(), row["license"].strip()
        msg = fetch(doi)
        time.sleep(DELAY_SECONDS)

        problems = []
        if msg is None:
            problems.append("DOI not found in Crossref")
        else:
            actual = (msg.get("title") or [""])[0]
            if norm(title) not in norm(actual) and norm(actual) not in norm(title):
                problems.append(f"title mismatch -> Crossref says: {actual!r}")
            codes = registered_licenses(msg)
            if not codes:
                problems.append("no CC licence registered in Crossref (check the article page)")
            elif claimed not in codes:
                problems.append(f"licence mismatch: manifest={claimed}, Crossref={codes}")

        ok = not problems and is_plain_cc_by(claimed)
        n_ok += ok
        print(f"{'OK  ' if ok else 'FIX '} {row['doc_id']}")
        for p in problems:
            print(f"       - {p}")

        if args.write:
            row["verified"] = "yes" if ok else "no"
            row["snippet_policy"] = "full" if ok else "short"

    print(f"\n{n_ok}/{len(rows)} verified")
    if args.write:
        with open(MANIFEST, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print("manifest updated")


if __name__ == "__main__":
    main()
