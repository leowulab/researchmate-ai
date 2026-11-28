"""Central place for paths and settings. Every other module imports from here."""
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

CORPORA = ("public", "private")
SUBDIRS = ("raw", "processed", "index", "notes")


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def corpus_dir(corpus: str, sub: str | None = None) -> Path:
    """Return data/<corpus>[/<sub>], creating it if needed."""
    if corpus not in CORPORA:
        raise ValueError(f"corpus must be one of {CORPORA}, got {corpus!r}")
    if sub is not None and sub not in SUBDIRS:
        raise ValueError(f"sub must be one of {SUBDIRS}, got {sub!r}")
    path = ROOT / "data" / corpus / (sub or "")
    path.mkdir(parents=True, exist_ok=True)
    return path
