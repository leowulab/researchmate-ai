"""PDF -> clean paragraphs, each tagged with section and page.

Two layers, on purpose:
  * extract_blocks()  : thin PyMuPDF adapter (the only code that touches the PDF)
  * build_document()  : pure Python on Block objects (boilerplate removal, heading
                        detection, back-matter skipping, paragraph assembly) so it
                        can be unit-tested without any PDF.
Tuned for MDPI-style articles. Other layouts will need the heuristics adjusted:
run scripts/inspect_chunks.py and scripts/debug_blocks.py to see what breaks.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from researchmate.chunking import split_sentences

# Bump this whenever parsing logic changes: cached *.parsed.json files with an older
# version are re-parsed automatically by scripts/ingest.py.
PARSER_VERSION = 4

LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}

# Back matter we never index.
SKIP_SECTIONS = {
    "author contributions", "funding", "institutional review board statement",
    "informed consent statement", "data availability statement", "acknowledgments",
    "acknowledgements", "conflicts of interest", "abbreviations", "supplementary materials",
    "patents", "disclaimer/publisher’s note", "publisher’s note",
}
KNOWN_HEADINGS = SKIP_SECTIONS | {
    "abstract", "introduction", "background", "related work", "materials and methods",
    "methods", "results", "discussion", "conclusion", "conclusions", "references",
}
# MDPI prints most back-matter labels as bold *run-in* text ("Funding: This research ..."),
# not as separate headings, so they need their own detector.
RUNIN_SKIP_RE = re.compile(
    r"^(" + "|".join(re.escape(s) for s in sorted(SKIP_SECTIONS - {"abbreviations"})) + r")\s*:", re.I)

BOILERPLATE_RE = [re.compile(p, re.I) for p in (
    r"licensee mdpi", r"creativecommons\.org/licenses", r"open access article distributed under",
    r"mdpi stays neutral", r"^\d{1,3}$",
)]
# Page-1 sidebar/front-matter fragments (applied to page 1 only).
FRONT_RE = [re.compile(p, re.I) for p in (
    r"^academic editor", r"^(received|revised|accepted|published)\s*:", r"^copyright\s*:", r"^citation\s*:",
    r"^check for updates", r"open access article", r"^conditions of the creative commons",
    r"^attribution \(cc by\)", r"^\(?https?://creativecommons",
)]
NUMBERED_RE = re.compile(r"^(?P<num>\d+(?:\.\d+){0,3})\.?\s+(?P<name>[A-Z].{1,100})$")
APPENDIX_RE = re.compile(r"^Appendix\s+[A-Z]\b")
CAPTION_RE = re.compile(r"^(Figure|Fig\.|Table)\s+\d+[.:]", re.I)
TERMINAL_RE = re.compile(r"[.!?:;)\]\"”]$")
ABSTRACT_RE = re.compile(r"^abstract\s*[:.\-–—]\s*(.*)$", re.I | re.S)
KEYWORDS_RE = re.compile(r"^(keywords?|index terms)\s*[:.]", re.I)

# Words that usually keep their hyphen when a line break falls right after them.
PREFIXES = {"pre", "non", "multi", "self", "semi", "cross", "anti", "inter", "intra", "post",
            "real", "low", "high", "end", "well", "long", "short", "large", "small", "open", "hand", "deep"}
HYPH_RE = re.compile(r"([A-Za-z]+)-\n([a-z]+)")

# Font-name hints. Real names are often abbreviated: "URWPalladioL-Ital", "...-Bd".
BOLD_FONT_RE = re.compile(r"(bold|black|heavy|-bd\b|-semibold)", re.I)
ITALIC_FONT_RE = re.compile(r"(italic|ital\b|oblique|slanted|-it\b)", re.I)

# Heading-looking line: "2.1. Title", "A. Title", "Appendix A"
HEAD_LINE_RE = re.compile(r"^(\d+(?:\.\d+){0,3}\.?\s+[A-Z]|[A-Z]\.\s+[A-Z]|Appendix\s+[A-Z]\b)")
LETTERED_RE = re.compile(r"^[A-Z]\.\s+(?P<name>[A-Z][^.]{2,90})$")
# Some MDPI PDFs embed the authors' draft as a clipped vector figure: the PDF then carries a
# second, invisible copy of whole pages, headed "... x FOR PEER REVIEW ...".
DRAFT_RE = re.compile(r"x\s+for\s+peer\s+review", re.I)
PEER_RE = re.compile(r"peer\s*review", re.I)
# Scripts that only appear when a maths font was mis-decoded (Ethiopic, Indic, math alphanumerics, private use)
GARBLED_RANGES = ((0x0900, 0x0DFF), (0x1200, 0x137F), (0x1D400, 0x1D7FF), (0xE000, 0xF8FF))
DASHES = {"\u2010": "-", "\u2011": "-", "\u2012": "-"}


@dataclass
class Block:
    page: int          # 1-based
    text: str          # lines joined with "\n"
    size: float        # dominant font size
    bold: bool         # (almost) all characters bold
    y0: float = 0.0
    y1: float = 0.0
    page_height: float = 0.0
    x0: float = 0.0
    x1: float = 0.0
    page_width: float = 0.0
    italic: bool = False
    font: str = ""


# ---------------------------------------------------------------- PDF adapter
@dataclass
class _Line:
    text: str
    sizes: Counter = field(default_factory=Counter)
    fonts: Counter = field(default_factory=Counter)
    bold: int = 0
    ital: int = 0
    total: int = 0
    bbox: tuple | None = None

    @property
    def style(self) -> str:
        if not self.total:
            return ""
        return ("B" if self.bold / self.total > 0.9 else "") + ("I" if self.ital / self.total > 0.9 else "")

    @property
    def headingish(self) -> bool:
        return bool(self.style) and len(self.text) <= 120 and bool(HEAD_LINE_RE.match(self.text))


def _line_record(line: dict) -> _Line | None:
    rec = _Line("")
    parts = []
    for s in line.get("spans", []):
        t = s.get("text", "")
        parts.append(t)
        if t.strip():
            n = len(t)
            font = s.get("font", "")
            flags = s.get("flags", 0)
            rec.sizes[round(s.get("size", 0), 1)] += n
            rec.fonts[font] += n
            rec.total += n
            if (flags & 16) or BOLD_FONT_RE.search(font):
                rec.bold += n
            if (flags & 2) or ITALIC_FONT_RE.search(font):
                rec.ital += n
    rec.text = "".join(parts).strip()
    rec.bbox = tuple(line["bbox"]) if line.get("bbox") else None
    return rec if rec.text else None


def _segment_lines(lines: list[_Line]) -> list[list[_Line]]:
    """Split one PyMuPDF block into heading segments and body segments.

    PyMuPDF groups lines by spacing, so "2. Materials and Methods" + "2.1. Overall Structure"
    (two headings with body-like line spacing) arrive as ONE block, and a heading can also be
    fused with the paragraph below it. Splitting on per-line style restores the structure."""
    if not any(l.headingish for l in lines):
        return [lines]
    segs: list[tuple[str, list[_Line]]] = []
    for l in lines:
        if l.headingish:
            segs.append(("head", [l]))
        elif (segs and segs[-1][0] == "head" and l.style and l.style == segs[-1][1][-1].style
              and len(l.text) <= 80):
            segs[-1][1].append(l)                       # second line of a wrapped heading
        elif segs and segs[-1][0] == "body":
            segs[-1][1].append(l)
        else:
            segs.append(("body", [l]))
    return [ls for _, ls in segs]


def _make_block(lines: list[_Line], page_no: int, page_height: float, page_width: float, fallback_bbox) -> Block:
    sizes, fonts = Counter(), Counter()
    bold = ital = total = 0
    boxes = []
    for l in lines:
        sizes.update(l.sizes)
        fonts.update(l.fonts)
        bold, ital, total = bold + l.bold, ital + l.ital, total + l.total
        boxes.append(l.bbox or fallback_bbox)
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    return Block(page_no, "\n".join(l.text for l in lines),
                 sizes.most_common(1)[0][0] if sizes else 0.0,
                 total > 0 and bold / total > 0.9, y0, y1, page_height, x0, x1, page_width,
                 total > 0 and ital / total > 0.9, fonts.most_common(1)[0][0] if fonts else "")


def blocks_from_page_dict(page_dict: dict, page_no: int, page_height: float, page_width: float = 0.0) -> list[Block]:
    """Convert PyMuPDF's page.get_text('dict') structure into Blocks."""
    out = []
    for b in page_dict.get("blocks", []):
        if b.get("type") != 0:          # 0 = text, 1 = image
            continue
        lines = [r for r in (_line_record(l) for l in b.get("lines", [])) if r]
        if not lines:
            continue
        for seg in _segment_lines(lines):
            out.append(_make_block(seg, page_no, page_height, page_width, tuple(b["bbox"])))
    return out


def extract_blocks(pdf_path) -> tuple[list[Block], int]:
    try:                       # imported lazily so the pure logic is testable without PyMuPDF
        import pymupdf as fitz
    except ImportError:        # older PyMuPDF releases only ship the 'fitz' name
        import fitz

    blocks = []
    with fitz.open(pdf_path) as doc:
        n_pages = doc.page_count
        for i, page in enumerate(doc, start=1):
            blocks += blocks_from_page_dict(page.get_text("dict", sort=True), i, page.rect.height, page.rect.width)
    return blocks, n_pages


# ------------------------------------------------------------------ cleaning
def build_vocab(blocks: list[Block]) -> set[str]:
    """Words (and hyphenated compounds) that occur intact in this paper; used to decide how to
    repair line-end hyphens ("net-\\nwork" -> network, but "low-\\nmagnitude" -> low-magnitude)."""
    text = "\n".join(b.text for b in blocks)
    for k, v in LIGATURES.items():
        text = text.replace(k, v)
    text = re.sub(r"\S*-\n\S*", " ", text).lower()      # drop the broken fragments themselves
    return set(re.findall(r"[a-z]+(?:-[a-z]+)+", text)) | set(re.findall(r"[a-z]+", text))


def dehyphenate(text: str, vocab: set[str] | None = None) -> str:
    def fix(m):
        a, b = m.group(1), m.group(2)
        if vocab is not None:
            la, lb = a.lower(), b.lower()
            if la + lb in vocab:                       # net-work -> network
                return a + b
            if f"{la}-{lb}" in vocab:                  # compound seen elsewhere in the paper
                return f"{a}-{b}"
            if (la in vocab or la in PREFIXES) and lb in vocab and len(lb) >= 3:
                return f"{a}-{b}"                      # low-magnitude, pre-impact, real-time
        return a + b                                   # detec-tion -> detection
    return HYPH_RE.sub(fix, text)


def clean_text(s: str, vocab: set[str] | None = None) -> str:
    for k, v in LIGATURES.items():
        s = s.replace(k, v)
    s = s.replace("\u00ad", "")                        # soft hyphen
    for k, v in DASHES.items():                        # U+2010/2011 hyphens -> "-" so "ESD‑YOLO" == "ESD-YOLO"
        s = s.replace(k, v)
    s = dehyphenate(s, vocab)
    s = re.sub(r"\s*\n\s*", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text.lower())).strip()


def strip_boilerplate(blocks: list[Block], n_pages: int, stats: Counter) -> list[Block]:
    """Drop running headers/footers (short text repeating on many pages) and known licence text."""
    pages_by_key = defaultdict(set)
    for b in blocks:
        if len(b.text) <= 150:
            pages_by_key[_key(b.text)].add(b.page)
    threshold = max(3, int(0.4 * n_pages))
    repeated = {k for k, pages in pages_by_key.items() if len(pages) >= threshold}
    kept = []
    for b in blocks:
        flat = " ".join(b.text.split())
        if DRAFT_RE.search(flat[:100]) or (len(flat) <= 150 and PEER_RE.search(flat)):
            stats["dropped_draft_layer"] += 1          # hidden manuscript layer (see DRAFT_RE)
        elif (len(b.text) <= 150 and _key(b.text) in repeated) or any(r.search(flat) for r in BOILERPLATE_RE):
            stats["dropped_boilerplate"] += 1
        else:
            kept.append(b)
    return kept


def strip_front_sidebar(blocks: list[Block], stats: Counter) -> list[Block]:
    """MDPI page 1 has a narrow left sidebar (editor, dates, copyright, licence, citation).
    Detect it geometrically: if the wide text blocks start well to the right of the page
    margin, everything entirely left of that line is sidebar. Also drop known front-matter
    phrases on page 1 as a second net."""
    p1 = [b for b in blocks if b.page == 1]
    wide = [b for b in p1 if b.page_width and (b.x1 - b.x0) >= 0.4 * b.page_width]
    boundary = None
    if wide:
        left = min(b.x0 for b in wide)
        if left > 0.2 * wide[0].page_width:           # a sidebar layout (normal margin is ~0.1)
            boundary = left
    kept = []
    for b in blocks:
        if b.page == 1:
            flat = " ".join(b.text.split())
            if (boundary is not None and b.x1 <= boundary + 5) or any(r.search(flat) for r in FRONT_RE):
                stats["dropped_sidebar"] += 1
                continue
        kept.append(b)
    return kept


def body_font_size(blocks: list[Block]) -> float:
    c = Counter()
    for b in blocks:
        if len(b.text) > 150:
            c[b.size] += len(b.text)
    return c.most_common(1)[0][0] if c else 10.0


def normalize_heading(text: str) -> str:
    """Section names go into metadata and embeddings, so fix ligatures ("Classiﬁcation") and odd dashes."""
    for k, v in {**LIGATURES, **DASHES}.items():
        text = text.replace(k, v)
    return " ".join(text.split())


TABLE_TAIL_RE = re.compile(r"\s\d+\.\d+%?$")                 # "... Descent Rate 0.2042"
NUM_TOKEN_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%?(?![\w])")


def numbering_ok(last: list[int], cur: list[int]) -> bool:
    """A numbered heading must continue the numbering: 2 -> 2.1 -> 2.2 -> 3, tolerating one missed
    heading. Rejects table cells such as '0.2042 ...' or a stray '1 Avg. Velocity' in section 3."""
    if any(p < 1 or p > 99 for p in cur):
        return False
    if not last:
        return cur[0] <= 2 and all(p <= 2 for p in cur[1:])
    for i, c in enumerate(cur):
        l = last[i] if i < len(last) else 0
        if c == l:
            continue
        return c in (l + 1, l + 2) and all(p <= 2 for p in cur[i + 1:])
    return cur == last          # an exact repeat is tolerated; a bare prefix ("2" after "2.1") is not


def drop_table_cells(blocks: list[Block], stats: Counter) -> list[Block]:
    """Short blocks that share a text row with two or more other short blocks are table cells or
    sub-figure labels. Cell-by-cell they are useless as text (proper table extraction comes later)."""
    by_page = defaultdict(list)
    for b in blocks:
        by_page[b.page].append(b)
    cells = set()
    for bs in by_page.values():
        short = [b for b in bs if b.y1 > b.y0 and len(" ".join(b.text.split())) <= 80]
        for b in short:
            h = b.y1 - b.y0
            mates = 0
            for o in short:
                if o is b:
                    continue
                overlap = min(b.y1, o.y1) - max(b.y0, o.y0)
                if overlap >= 0.5 * min(h, o.y1 - o.y0) and (o.x1 <= b.x0 or o.x0 >= b.x1):
                    mates += 1
            if mates >= 2:
                cells.add(id(b))
    stats["dropped_table_cells"] += len(cells)
    return [b for b in blocks if id(b) not in cells]


def parse_heading(b: Block, body_size: float):
    """Return (depth, name) if the block looks like a section heading, else None."""
    flat = normalize_heading(b.text)
    if len(flat) > 120 or b.text.count("\n") > 1:
        return None
    emphasised = b.bold or b.italic or b.size >= body_size * 1.1
    m = NUMBERED_RE.match(flat)
    if m and not m["name"].rstrip().endswith("."):
        name = m["name"].strip()
        if TABLE_TAIL_RE.search(flat) or len(NUM_TOKEN_RE.findall(name)) >= 2:
            return None                                 # a table row, not a heading
        depth = m["num"].count(".") + 1
        # MDPI sub-headings (2.1, 2.1.1) are often italic or plain, so a short "x.y Title" line
        # with no sentence punctuation is accepted even without emphasis.
        if emphasised or (depth >= 2 and len(flat) <= 100 and not flat.endswith((",", ";", ":"))):
            return depth, name, m["num"]
    ml = LETTERED_RE.match(flat)
    if emphasised and ml:
        return 9, ml["name"].strip(), None              # "A. Object Detection": child of the current section
    if emphasised and APPENDIX_RE.match(flat):
        return 1, flat, None
    if emphasised and flat.lower().rstrip(":.") in KNOWN_HEADINGS:
        return 1, flat.rstrip(":."), None
    return None


def _is_garbled(text: str) -> bool:
    n = sum(any(lo <= ord(c) <= hi for lo, hi in GARBLED_RANGES) for c in text)
    return n >= 2 and n / max(len(text), 1) >= 0.03


def _is_noise(text: str, stats: Counter) -> bool:
    if _is_garbled(text):
        stats["dropped_garbled"] += 1
        return True
    if len(text.split()) < 4:
        stats["dropped_short"] += 1
        return True
    letters = sum(c.isalpha() for c in text)
    if letters / max(len(text), 1) < 0.4:
        stats["dropped_numeric"] += 1      # table cells, axis ticks, equations
        return True
    return False


# -------------------------------------------------------------- main assembly
def _assemble(blocks: list[Block], n_pages: int, keep_front: bool):
    stats = Counter()
    blocks = strip_boilerplate(blocks, n_pages, stats)
    blocks = strip_front_sidebar(blocks, stats)
    blocks = drop_table_cells(blocks, stats)
    body = body_font_size(blocks)
    vocab = build_vocab(blocks)
    paras, stack = [], []
    section, skipping = "Front matter", False
    info = {"abstract_found": False, "references_found": False, "headings": [], "duplicate_examples": []}
    last_num: list[int] = []

    for b in blocks:
        h = parse_heading(b, body)
        if h and h[2] is not None:
            parts = [int(x) for x in h[2].split(".")]
            if numbering_ok(last_num, parts):
                last_num = parts
            else:
                stats["rejected_numbered_headings"] += 1
                h = None
        if h:
            depth, name, _ = h
            low = name.lower().rstrip(":.")
            if low == "references":
                info["references_found"] = True
                break
            while stack and stack[-1][0] >= depth:
                stack.pop()
            stack.append((depth, name))
            section = " > ".join(n for _, n in stack)
            skipping = low in SKIP_SECTIONS
            info["abstract_found"] |= low == "abstract"
            info["headings"].append(section)
            continue

        text = clean_text(b.text, vocab)
        if not text:
            continue
        if RUNIN_SKIP_RE.match(text):          # "Author Contributions: ..." -> rest of back matter
            skipping = True
            stats["runin_backmatter"] += 1
            continue
        if skipping:
            continue
        m = ABSTRACT_RE.match(text)
        if m and section == "Front matter":
            stack, section = [(1, "Abstract")], "Abstract"
            info["abstract_found"] = True
            info["headings"].append("Abstract")
            text = m.group(1)
        if KEYWORDS_RE.match(text):
            continue
        if section == "Front matter" and not keep_front:
            stats["dropped_front_matter"] += 1
            continue
        if not CAPTION_RE.match(text) and _is_noise(text, stats):
            continue

        kind = "caption" if CAPTION_RE.match(text) else "body"
        prev = paras[-1] if paras else None
        if (kind == "body" and prev and prev["kind"] == "body" and prev["section"] == section
                and not TERMINAL_RE.search(prev["text"]) and text[:1].islower()):
            prev["text"] += " " + text          # paragraph continued on the next page/column
            prev["page_end"] = b.page
            continue
        paras.append({"section": section, "page_start": b.page, "page_end": b.page,
                      "kind": kind, "text": text})
    paras = drop_duplicate_sentences(paras, stats, info["duplicate_examples"])
    return paras, stats, info, body


def drop_duplicate_sentences(paras: list[dict], stats: Counter, examples: list | None = None,
                             min_chars: int = 50) -> list[dict]:
    """Keep the first occurrence of every long sentence. A second copy of the text (hidden draft
    layer, repeated boilerplate) otherwise doubles chunks and silently inflates retrieval scores."""
    seen, kept = set(), []
    for p in paras:
        sents = []
        for sent in split_sentences(p["text"]):
            key = re.sub(r"[^a-z0-9]", "", sent.lower())
            if len(key) >= min_chars:
                if key in seen:
                    stats["dropped_duplicate_sentences"] += 1
                    if examples is not None and len(examples) < 6:
                        examples.append(sent[:100])
                    continue
                seen.add(key)
            sents.append(sent)
        if sents:
            kept.append({**p, "text": " ".join(sents)})
    return kept


def build_document(blocks: list[Block], doc_id: str, n_pages: int) -> dict:
    paras, stats, info, body = _assemble(blocks, n_pages, keep_front=False)
    front_kept = False
    if not info["abstract_found"]:
        # No Abstract found: better to keep the front matter than to lose the whole paper.
        paras, stats, info, body = _assemble(blocks, n_pages, keep_front=True)
        front_kept = True
    return {
        "parser_version": PARSER_VERSION,
        "doc_id": doc_id, "n_pages": n_pages, "body_font_size": body,
        "paragraphs": paras,
        "stats": {**stats, **info, "front_matter_kept": front_kept, "n_blocks": len(blocks)},
    }


def parse_pdf(pdf_path, doc_id: str) -> dict:
    blocks, n_pages = extract_blocks(pdf_path)
    return build_document(blocks, doc_id, n_pages)
