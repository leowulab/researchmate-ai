"""Embed every chunk and save the dense index (a few minutes on CPU the first time: the model downloads once).

    python scripts/build_index.py
"""
import argparse
import time

from researchmate.config import get_settings
from researchmate.embedding import Embedder
from researchmate.retrieval import build_index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-metadata", action="store_true",
                    help="also embed venue/year/paper type (needs the year column: scripts/add_metadata.py)")
    args = ap.parse_args()
    model = get_settings()["retrieval"]["embedding_model"]
    print(f"loading {model} ...")
    emb = Embedder(model)
    t0 = time.perf_counter()
    meta = build_index(emb, embed_metadata=args.embed_metadata)
    print(f"indexed {meta['n_chunks']} chunks, dim {meta['dim']}, in {time.perf_counter() - t0:.0f}s "
          f"(backend: {emb._backend}, embed_metadata={meta['embed_metadata']}) | chunks_sha {meta['chunks_sha']}")


if __name__ == "__main__":
    main()
