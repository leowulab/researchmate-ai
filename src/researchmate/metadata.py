"""Derive venue and year from an MDPI doc_id, e.g. s26041192 -> Sensors, 2026.

MDPI ids are <journal><volume><issue:2 digits><article:4 digits>, and each journal's volume number counts
years since its first volume. Always eyeball the output of scripts/add_metadata.py once.
"""
import re

# journal prefix -> (name, year of volume 0)   i.e. year = base + volume
JOURNALS = {
    "s": ("Sensors", 2000), "electronics": ("Electronics", 2011), "app": ("Applied Sciences", 2010),
    "healthcare": ("Healthcare", 2012), "fi": ("Future Internet", 2008), "computers": ("Computers", 2011),
    "a": ("Algorithms", 2007), "make": ("Machine Learning and Knowledge Extraction", 2018),
    "info": ("Information", 2009),
}


def derive_year_venue(doc_id: str) -> tuple[int, str]:
    m = re.fullmatch(r"([a-z]+)(\d{7,})", doc_id)
    if not m or m.group(1) not in JOURNALS:
        raise ValueError(f"cannot derive year/venue from doc_id {doc_id!r}: add it to the manifest by hand")
    name, base = JOURNALS[m.group(1)]
    volume = int(m.group(2)[:-6])
    return base + volume, name
