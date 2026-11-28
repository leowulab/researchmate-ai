import csv
import importlib.util
import re

from researchmate.config import ROOT

_spec = importlib.util.spec_from_file_location("verify_manifest", ROOT / "scripts" / "verify_manifest.py")
vm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vm)


def test_license_code_from_url():
    assert vm.license_code_from_url("https://creativecommons.org/licenses/by/4.0/") == "cc-by-4.0"
    assert vm.license_code_from_url("http://creativecommons.org/licenses/by/3.0") == "cc-by-3.0"
    assert vm.license_code_from_url("https://creativecommons.org/licenses/by-nc-nd/4.0/") == "cc-by-nc-nd-4.0"
    assert vm.license_code_from_url("https://creativecommons.org/publicdomain/zero/1.0/") == "cc0"
    assert vm.license_code_from_url("https://example.com/terms") is None


def test_plain_cc_by_only():
    assert vm.is_plain_cc_by("cc-by-4.0")
    assert not vm.is_plain_cc_by("cc-by-nc-4.0")
    assert not vm.is_plain_cc_by("cc-by-sa-4.0")
    assert not vm.is_plain_cc_by("cc0")


def test_manifest_is_clean():
    with open(ROOT / "corpus" / "corpus_manifest.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["doc_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate doc_id"
    for r in rows:
        assert re.fullmatch(r"10\.\d{4,}/\S+", r["doi"]), f"bad DOI: {r['doi']!r}"
        assert r["doc_id"] == r["doi"].split("/", 1)[1].lower()
        assert r["snippet_policy"] in ("short", "full")
