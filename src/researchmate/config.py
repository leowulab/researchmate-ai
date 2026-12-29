"""Central place for paths and settings. Every other module imports from here."""
from copy import deepcopy
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

CORPORA = ("public", "private")
SUBDIRS = ("raw", "processed", "index", "notes")

# Anything not set in config.yaml falls back to these. Tuning = changing numbers here or in config.yaml.
DEFAULT_SETTINGS = {
    "models": {"fast": "claude-haiku-5-5", "strong": "claude-sonnet-5-5",
               "generator": None, "judge": None},          # None -> use "strong"
    "retrieval": {
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "top_k": 5,
        "embed_metadata": False,       # put venue/year/type into the text that is embedded
        "max_per_doc": None,           # e.g. 2: at most 2 chunks from the same paper in the top-k
        "mode": "hybrid",               # dense | bm25 | hybrid (dense + keyword, fused with RRF)
        "pool": 30,                    # candidates fetched before fusion / reranking
        "rrf_k": 60,                   # RRF constant: larger = flatter weighting of ranks
        "rerank": True,               # cross-encoder reranking of the pool
        "rerank_model": "Xenova/ms-marco-MiniLM-L-6-v2",
    },
    "generation": {"max_tokens": 1200, "prompt_version": "v2",
                   "context_metadata": False},   # show venue/year/type in each passage header
    "chunking": {},
}


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _merge(base: dict, over: dict) -> dict:
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def get_settings() -> dict:
    """config.yaml merged over DEFAULT_SETTINGS, with model roles resolved."""
    s = _merge(deepcopy(DEFAULT_SETTINGS), load_config())
    m = s["models"]
    m["generator"] = m.get("generator") or m["strong"]
    m["judge"] = m.get("judge") or m["strong"]
    return s


def corpus_dir(corpus: str, sub: str | None = None) -> Path:
    """Return data/<corpus>[/<sub>], creating it if needed."""
    if corpus not in CORPORA:
        raise ValueError(f"corpus must be one of {CORPORA}, got {corpus!r}")
    if sub is not None and sub not in SUBDIRS:
        raise ValueError(f"sub must be one of {SUBDIRS}, got {sub!r}")
    path = ROOT / "data" / corpus / (sub or "")
    path.mkdir(parents=True, exist_ok=True)
    return path
