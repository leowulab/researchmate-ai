"""Check eval/golden_set.jsonl: schema, evidence phrases exist in the corpus, unanswerable questions really are.

    python scripts/validate_golden.py
"""
import sys

from researchmate.evaluation import golden_report, load_golden, validate_golden
from researchmate.retrieval import load_chunks


def main() -> None:
    items = load_golden()
    problems = validate_golden(items, load_chunks())
    print(golden_report(items))
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nOK: golden set is valid")


if __name__ == "__main__":
    main()
