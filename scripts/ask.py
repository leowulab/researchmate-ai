"""Ask the naive RAG baseline one question and look at everything it did.

    python scripts/ask.py "How does ESD-YOLO modify the C2f module?"
    python scripts/ask.py "..." --k 8 --context        # also print the passages the model saw
"""
import argparse

from researchmate.config import get_settings
from researchmate.embedding import Embedder
from researchmate.llm import LLM
from researchmate.rag import NaiveRAG
from researchmate.retrieval import DenseRetriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int)
    ap.add_argument("--context", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    k = args.k or s["retrieval"]["top_k"]
    retriever = DenseRetriever.load(Embedder(s["retrieval"]["embedding_model"]), query_prefix=s["retrieval"]["query_prefix"],
                                    embed_metadata=s["retrieval"]["embed_metadata"],
                                    max_per_doc=s["retrieval"]["max_per_doc"])
    g = s["generation"]
    rag = NaiveRAG(retriever, LLM(), s["models"]["generator"], k=k, max_tokens=g["max_tokens"],
                   prompt_version=g["prompt_version"], context_metadata=g["context_metadata"])
    r = rag.run(args.question, k)

    print("\nANSWER\n" + r.answer)
    print("\nRETRIEVED (rank, score, paper | section | pages)")
    for c in r.retrieved:
        cited = "*" if c["rank"] in r.trace["cited"] else " "
        print(f" {cited}[{c['rank']}] {c['score']:.3f}  {c['doc_id']} | {c['section'][:50]} | p.{c['page_start']}-{c['page_end']}")
    print("   (* = cited in the answer)")
    print(f"\n{r.input_tokens} tokens in, {r.output_tokens} out, {r.seconds:.1f}s, model {s['models']['generator']}")
    if args.context:
        print("\nCONTEXT SHOWN TO THE MODEL\n" + r.context)


if __name__ == "__main__":
    main()
