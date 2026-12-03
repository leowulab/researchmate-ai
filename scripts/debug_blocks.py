"""Show exactly what PyMuPDF sees on one page, so parsing rules can be tuned on facts, not guesses.

    python scripts/debug_blocks.py s23146283 --page 1
    python scripts/debug_blocks.py s23146283 --page 5

Columns: x0/x1 as % of page width (sidebar detection), font size, B=bold, I=italic, font, then the text.
A page that shows two different font families for the SAME text carries a hidden second text layer.
"""
import argparse
from collections import Counter

from researchmate.config import corpus_dir
from researchmate.parse import extract_blocks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("doc_id")
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--width", type=int, default=70, help="characters of text to show per block")
    args = ap.parse_args()

    blocks, n_pages = extract_blocks(corpus_dir("public", "raw") / f"{args.doc_id}.pdf")
    print(f"{args.doc_id}: {n_pages} pages | page {args.page}")
    print(f"{'x0%':>4s} {'x1%':>4s} {'size':>5s}  B I  {'font':24s} text")
    fonts = Counter()
    for b in blocks:
        if b.page != args.page:
            continue
        fonts[b.font.split("+")[-1]] += len(b.text)
        flat = " ".join(b.text.split())[: args.width]
        print(f"{100 * b.x0 / b.page_width:4.0f} {100 * b.x1 / b.page_width:4.0f} {b.size:5.1f}  "
              f"{'B' if b.bold else '.'} {'I' if b.italic else '.'}  {b.font.split('+')[-1][:24]:24s} {flat}")
    print("\ncharacters per font on this page:")
    for f, n in fonts.most_common():
        print(f"  {n:6d}  {f}")


if __name__ == "__main__":
    main()
