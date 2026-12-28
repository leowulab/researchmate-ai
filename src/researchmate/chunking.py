"""Section-aware chunking.

Rules:
  * a chunk never crosses a section boundary
  * the unit of packing is the sentence (so we never cut mid-sentence)
  * size is measured in words (cheap proxy for tokens; ~1.3 tokens per word)
  * consecutive chunks in a section share `overlap_words` words of context
Every chunk carries the metadata the UI will need later (page range, section, licence...).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import groupby

DEFAULTS = {"target_words": 220, "max_words": 320, "min_words": 60, "overlap_words": 40}

ABBREV = ["et al.", "e.g.", "i.e.", "Fig.", "Figs.", "Eq.", "Eqs.", "vs.", "No.", "approx.", "cf.", "Sec.", "Tab."]
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[“\"])")
DOT = "\u2024"  # placeholder so abbreviations do not end a sentence


@dataclass
class Unit:
    text: str
    words: int
    page_start: int
    page_end: int
    new_para: bool


def wc(text: str) -> int:
    return len(text.split())


def split_sentences(text: str) -> list[str]:
    for a in ABBREV:
        text = text.replace(a, a.replace(".", DOT))
    return [p.replace(DOT, ".").strip() for p in SENT_SPLIT.split(text) if p.strip()]


def to_units(paragraphs: list[dict], max_words: int) -> list[Unit]:
    units = []
    for p in paragraphs:
        for i, s in enumerate(split_sentences(p["text"])):
            words = s.split()
            # a "sentence" longer than max_words is almost always broken table/equation text
            pieces = [" ".join(words[j:j + max_words]) for j in range(0, len(words), max_words)] or [s]
            for k, piece in enumerate(pieces):
                units.append(Unit(piece, wc(piece), p["page_start"], p["page_end"], i == 0 and k == 0))
    return units


def _tail(units: list[Unit], overlap_words: int) -> list[Unit]:
    tail, w = [], 0
    for u in reversed(units):
        if w + u.words > overlap_words:
            break
        tail.insert(0, u)
        w += u.words
    return tail


def pack_section(units: list[Unit], p: dict) -> list[list[Unit]]:
    chunks: list[list[Unit]] = []
    cur: list[Unit] = []
    carried = 0                      # how many units at the front of `cur` are overlap
    cur_w = 0

    def flush():
        nonlocal cur, carried, cur_w
        chunks.append(cur)
        cur = _tail(cur, p["overlap_words"])
        carried = len(cur)
        cur_w = sum(u.words for u in cur)

    for u in units:
        if len(cur) > carried and cur_w + u.words > p["max_words"]:
            flush()
        cur.append(u)
        cur_w += u.words
        if cur_w >= p["target_words"]:
            flush()

    fresh = cur[carried:]
    if fresh:
        fresh_w = sum(u.words for u in fresh)
        if chunks and fresh_w < p["min_words"] and sum(u.words for u in chunks[-1]) + fresh_w <= p["max_words"] * 1.25:
            chunks[-1] = chunks[-1] + fresh          # absorb a tiny tail into the previous chunk
        else:
            chunks.append(cur)
    return chunks


def render(units: list[Unit]) -> str:
    out = []
    for i, u in enumerate(units):
        if i:
            out.append("\n\n" if u.new_para else " ")
        out.append(u.text)
    return "".join(out)


def chunk_document(parsed: dict, meta: dict, params: dict | None = None) -> list[dict]:
    p = {**DEFAULTS, **(params or {})}
    chunks, idx = [], 0
    for section, group in groupby(parsed["paragraphs"], key=lambda x: x["section"]):
        units = to_units(list(group), p["max_words"])
        for ch in pack_section(units, p):
            text = render(ch)
            chunks.append({
                "chunk_id": f"{meta['doc_id']}::{idx:04d}",
                "doc_id": meta["doc_id"], "doi": meta["doi"], "title": meta["title"],
                "cluster": meta["cluster"], "role": meta["role"],
                "year": meta.get("year", ""), "venue": meta.get("venue", ""),
                "license": meta["license"], "snippet_policy": meta["snippet_policy"],
                "section": section,
                "page_start": min(u.page_start for u in ch), "page_end": max(u.page_end for u in ch),
                "n_words": wc(text),
                "text": text,
                # what we will embed: the text plus where it comes from (contextual header)
                "embed_text": f"{meta['title']}\n{section}\n\n{text}",
            })
            idx += 1
    return chunks
