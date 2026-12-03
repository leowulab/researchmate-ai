from researchmate.chunking import DEFAULTS, chunk_document, split_sentences, wc

META = {"doc_id": "d1", "doi": "10.3390/x", "title": "Paper Title", "cluster": "A", "role": "method",
        "license": "cc-by-4.0", "snippet_policy": "full"}


def para(section, n_sentences, page=1, start=0):
    text = " ".join(f"Sentence number {start + i} describes the detection method in some detail here." for i in range(n_sentences))
    return {"section": section, "page_start": page, "page_end": page, "kind": "body", "text": text}


def doc(paras):
    return {"paragraphs": paras}


def test_abbreviations_do_not_split_sentences():
    s = split_sentences("Smith et al. We propose a method (see Fig. 3). It works. Results vs. baseline improve.")
    assert s == ["Smith et al. We propose a method (see Fig. 3).", "It works.", "Results vs. baseline improve."]


def test_sizes_and_section_boundaries():
    paras = [para("Introduction", 40), para("Methods", 40, page=2), para("Conclusions", 2, page=3)]
    chunks = chunk_document(doc(paras), META)
    for c in chunks:
        assert c["n_words"] <= DEFAULTS["max_words"] * 1.25
        assert c["section"] in {"Introduction", "Methods", "Conclusions"}
    # no chunk mixes sections
    assert not any("Sentence number 0" in c["text"] and c["section"] == "Conclusions" and c["n_words"] > 40 for c in chunks)
    assert [c["section"] for c in chunks][0] == "Introduction"
    assert chunks[-1]["section"] == "Conclusions"          # short section still gets a chunk


def test_overlap_between_consecutive_chunks():
    chunks = [c for c in chunk_document(doc([para("Methods", 60)]), META)]
    assert len(chunks) >= 3
    first_last_sentence = chunks[0]["text"].split(". ")[-1].strip()
    assert first_last_sentence.rstrip(".") in chunks[1]["text"]


def test_ids_metadata_and_embed_header():
    chunks = chunk_document(doc([para("Methods", 30, page=4)]), META)
    assert chunks[0]["chunk_id"] == "d1::0000" and chunks[1]["chunk_id"] == "d1::0001"
    assert chunks[0]["page_start"] == 4 and chunks[0]["license"] == "cc-by-4.0"
    assert chunks[0]["embed_text"].startswith("Paper Title\nMethods\n\n")


def test_params_override_changes_chunk_count():
    d = doc([para("Methods", 60)])
    small = chunk_document(d, META, {"target_words": 80, "max_words": 120, "overlap_words": 10})
    big = chunk_document(d, META, {"target_words": 400, "max_words": 500})
    assert len(small) > len(big)


def test_tiny_tail_is_absorbed():
    chunks = chunk_document(doc([para("Methods", 21)]), META)   # ~ 21*13 words -> a tiny remainder
    assert all(c["n_words"] >= 30 for c in chunks)
