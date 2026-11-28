# ResearchMate AI

Agentic RAG for academic research: hybrid retrieval, reranking, LangGraph workflow,
persistent knowledge notes, and an evaluation against a naive RAG baseline.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                # then add your ANTHROPIC_API_KEY
python scripts/check_setup.py
python scripts/download_corpus.py
pytest
```

## Corpus policy
- `public`: open-access arXiv papers listed in `corpus/corpus_manifest.csv` (downloaded by script, never committed).
- `private`: personal papers, local only. Nothing under `data/` is committed.
- Run `python scripts/check_no_papers_tracked.py` before pushing.
