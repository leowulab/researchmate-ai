from researchmate.parse import Block, blocks_from_page_dict, build_document, build_vocab, clean_text, dehyphenate

BODY = ("The proposed network is trained on a large dataset of fall and non-fall video clips "
        "collected in several indoor environments with different lighting conditions. ")


def body(tag: str, n: int = 2) -> str:
    """Distinct long sentences (identical ones would be removed by the duplicate filter)."""
    return " ".join(f"In experiment {tag}{i} the proposed network was trained on a large dataset of falls and non-falls "
                    f"collected in several indoor environments with different lighting conditions." for i in range(n))


_row = [0]


def B(page, text, size=10.0, bold=False):
    """Block on its own text row (like real body text); identical geometry would look like a table row."""
    _row[0] += 1
    y = 20.0 * _row[0] % 700
    return Block(page, text, size, bold, y, y + 10, 800, 60, 540, 600.0)


def make_blocks():
    blocks = []
    for p in range(1, 7):  # running header + page counter on every page
        blocks.append(B(p, f"Sensors 2023, 23, 6283"))
        blocks.append(B(p, f"{p} of 6"))
    blocks += [
        B(1, "Fall Detection With Skeleton Keypoints", 18, True),
        B(1, "Jane Doe 1 and John Roe 2"),
        B(1, "Abstract: Falls are a major cause of injury among older adults. We propose a method that "
             "detects falls from skeleton keypoints extracted from video frames."),
        B(1, "Keywords: fall detection; YOLO; pose"),
        B(1, "Licensee MDPI, Basel, Switzerland. This article is an open access article distributed under the terms "
             "and conditions of the Creative Commons Attribution (CC BY) license."),
        B(1, "1. Introduction", 10, True),
        B(1, body("intro")),
        B(2, "The network is trained on a large dataset of fall and non-fall"),   # no final period
        B(3, "videos collected in indoor environments. Detec-\ntion accuracy improves with more data."),
        B(3, "2. Materials and Methods", 10, True),
        B(3, "2.1. Dataset", 10, True),
        B(3, body("data")),
        B(4, "0.5 0.6 0.7 0.8 0.9"),         # axis ticks -> numeric noise
        B(4, "Precision"),                    # stray figure label -> too short
        B(4, "Figure 1. Overview of the proposed pipeline."),
        B(4, "3. Conclusions", 10, True),
        B(4, body("concl", 1)),
        B(5, "Author Contributions", 10, True),
        B(5, "Conceptualization, J.D.; methodology, J.R.; all authors have read and agreed to the published version."),
        B(5, "References", 10, True),
        B(5, "1. Smith, J. A survey of fall detection. Sensors 2019, 19, 1."),
    ]
    return blocks


def test_end_to_end_structure():
    doc = build_document(make_blocks(), "s0", 6)
    paras = doc["paragraphs"]
    texts = " ".join(p["text"] for p in paras)

    assert paras[0]["section"] == "Abstract" and paras[0]["text"].startswith("Falls are")
    sections = [p["section"] for p in paras]
    assert "Introduction" in sections
    assert "Materials and Methods > Dataset" in sections        # hierarchy kept
    assert "Conclusions" in sections

    # things that must be gone
    for bad in ["Licensee MDPI", "Sensors 2023", "of 6", "Keywords", "Jane Doe", "Conceptualization",
                "Smith, J.", "0.5 0.6", "Precision"]:
        assert bad not in texts, bad
    assert doc["stats"]["references_found"] and doc["stats"]["abstract_found"]
    assert not doc["stats"]["front_matter_kept"]


def test_paragraph_continues_across_pages_and_dehyphenates():
    doc = build_document(make_blocks(), "s0", 6)
    intro = [p for p in doc["paragraphs"] if p["section"] == "Introduction"]
    merged = [p for p in intro if "videos collected in indoor environments" in p["text"]]
    assert len(merged) == 1
    assert merged[0]["page_start"] == 1 or merged[0]["page_start"] == 2
    assert merged[0]["page_end"] == 3
    assert "Detection accuracy" in merged[0]["text"]


def test_captions_are_kept_as_captions():
    doc = build_document(make_blocks(), "s0", 6)
    caps = [p for p in doc["paragraphs"] if p["kind"] == "caption"]
    assert len(caps) == 1 and caps[0]["text"].startswith("Figure 1.")


def test_no_abstract_falls_back_to_keeping_front_matter():
    blocks = [b for b in make_blocks() if not b.text.startswith(("Abstract", "Keywords"))]
    doc = build_document(blocks, "s0", 6)
    assert doc["stats"]["front_matter_kept"] is True
    assert any(p["section"] == "Front matter" for p in doc["paragraphs"])


def test_clean_text():
    assert clean_text("detec-\ntion of \ufb01re") == "detection of fire"


def test_blocks_from_pymupdf_dict():
    page = {"blocks": [
        {"type": 1, "bbox": (0, 0, 1, 1)},
        {"type": 0, "bbox": (10, 20, 300, 40), "lines": [
            {"spans": [{"text": "1. Introduction", "size": 10.0, "flags": 16, "font": "Palatino-Bold"}]}]},
        {"type": 0, "bbox": (10, 50, 300, 90), "lines": [
            {"spans": [{"text": "Body text here ", "size": 9.0, "flags": 0, "font": "Palatino"}]},
            {"spans": [{"text": "continues.", "size": 9.0, "flags": 0, "font": "Palatino"}]}]},
    ]}
    blocks = blocks_from_page_dict(page, 3, 800)
    assert len(blocks) == 2
    assert blocks[0].bold and blocks[0].page == 3
    assert not blocks[1].bold and blocks[1].text == "Body text here\ncontinues."


# ---------------------------------------------------------------- v2 behaviours
def S(text, x0, x1, page=1, size=9.0, bold=False, italic=False):
    return Block(page, text, size, bold, 0, 0, 800, x0, x1, 600.0, italic)


def test_sidebar_is_removed_by_geometry_but_headings_survive():
    body = ("The proposed network is trained on a large dataset of fall and non-fall video clips "
            "collected in several indoor environments with different lighting conditions. ") * 2
    blocks = [
        S("Fall Detection With Keypoints", 170, 560, size=18, bold=True),
        S("Abstract: Falls are a major cause of injury among older adults. We propose a detection method.", 170, 560),
        # narrow left sidebar, no recognisable phrases at all -> only geometry can catch it
        S("Some Sidebar Words Without Any Known Phrase", 40, 140),
        S("1. Introduction", 170, 260, size=10, bold=True),
        S(body, 170, 560),
        S("2. Methods", 170, 250, page=2, size=10, bold=True),
        S(body, 170, 560, page=2),
    ]
    doc = build_document(blocks, "s", 2)
    texts = " ".join(p["text"] for p in doc["paragraphs"])
    assert "Sidebar" not in texts
    assert "Introduction" in [p["section"] for p in doc["paragraphs"]]
    assert doc["stats"]["dropped_sidebar"] == 1


def test_normal_layout_without_sidebar_is_untouched():
    body = ("The proposed network is trained on a large dataset of fall and non-fall video clips "
            "collected in several indoor environments with different lighting conditions. ") * 2
    blocks = [
        S("Abstract: Falls are a major cause of injury among older adults. We propose a detection method.", 60, 540),
        S("1. Introduction", 60, 150, size=10, bold=True),       # short heading, x1 well below 0.3 * width
        S(body, 60, 540),
    ]
    doc = build_document(blocks, "s", 1)
    assert "Introduction" in [p["section"] for p in doc["paragraphs"]]
    assert doc["stats"].get("dropped_sidebar", 0) == 0


def test_front_matter_phrases_on_page_one_are_removed():
    blocks = [S("Academic Editor: Petros Patias", 60, 300), S("Copyright: © 2024 by the authors.", 60, 300),
              S("Abstract: Falls are a major cause of injury among older adults. We propose a method.", 60, 540)]
    doc = build_document(blocks, "s", 1)
    assert all("Editor" not in p["text"] and "Copyright" not in p["text"] for p in doc["paragraphs"])


def test_runin_back_matter_is_skipped():
    body = ("The proposed network is trained on a large dataset of fall and non-fall video clips "
            "collected in several indoor environments with different lighting conditions. ")
    blocks = [
        B(1, "Abstract: Falls are a major cause of injury among older adults. We propose a detection method."),
        B(1, "3. Conclusions", 10, True),
        B(1, body),
        B(1, "Supplementary Materials: The following supporting information can be downloaded at: https://www.mdpi.com/x"),
        B(1, "Author Contributions: Conceptualization, J.D.; methodology, J.R.; software, J.D.; validation, J.R."),
        B(1, "Funding: This research was funded by a grant from the national science foundation of nowhere."),
        B(1, "Data Availability Statement: The data presented in this study are available on request."),
        B(2, "References", 10, True),
        B(2, "1. Smith, J. A survey of fall detection. Sensors 2019, 19, 1."),
    ]
    doc = build_document(blocks, "s", 2)
    texts = " ".join(p["text"] for p in doc["paragraphs"])
    assert "Conceptualization" not in texts and "funded by" not in texts and "supporting information" not in texts
    assert "large dataset" in texts                       # the conclusion itself is kept
    assert doc["stats"]["runin_backmatter"] >= 1


def test_italic_and_plain_subheadings_are_detected():
    body_a = ("The proposed network is trained on a large dataset of fall and non-fall video clips "
              "collected in several indoor environments with different lighting conditions. ")
    body_b = ("Training used stochastic gradient descent with momentum for two hundred epochs on a single "
              "graphics card with a batch size of thirty two images per step. ")
    blocks = [
        B(1, "Abstract: Falls are a major cause of injury among older adults. We propose a detection method."),
        B(1, "2. Materials and Methods", 10, True),
        Block(1, "2.1. Dataset", 10.0, False, 0, 0, 800, 60, 140, 600, True),      # italic, not bold
        B(1, body_a),
        B(1, "2.2. Training Procedure"),                                             # plain weight
        B(1, body_b),
    ]
    doc = build_document(blocks, "s", 1)
    sections = {p["section"] for p in doc["paragraphs"]}
    assert "Materials and Methods > Dataset" in sections
    assert "Materials and Methods > Training Procedure" in sections


def test_appendix_heading_resets_skipping():
    body = ("The proposed network is trained on a large dataset of fall and non-fall video clips "
            "collected in several indoor environments with different lighting conditions. ")
    blocks = [
        B(1, "Abstract: Falls are a major cause of injury among older adults. We propose a detection method."),
        B(1, "Conflicts of Interest: The authors declare no conflict of interest whatsoever in this study."),
        B(1, "Appendix A", 10, True),
        B(1, body),
    ]
    doc = build_document(blocks, "s", 1)
    assert any(p["section"] == "Appendix A" for p in doc["paragraphs"])


def test_smart_dehyphenation():
    prose = ("The network model works well. Real-time systems and low-magnitude signals matter. "
             "We study pre-impact detection and state-of-the-art methods in a network setting. "
             "Detection of falls and the art of testing.")
    vocab = build_vocab([B(1, prose)])
    assert dehyphenate("a net-\nwork of", vocab) == "a network of"             # joined word exists
    assert dehyphenate("low-\nmagnitude", vocab) == "low-magnitude"           # compound exists
    assert dehyphenate("pre-\nimpact", vocab) == "pre-impact"
    assert dehyphenate("real-\ntime", vocab) == "real-time"
    assert dehyphenate("detec-\ntion", vocab) == "detection"                  # fragment, not a word
    assert dehyphenate("state-of-the-\nart", vocab) == "state-of-the-art"
    assert dehyphenate("detec-\ntion", None) == "detection"                   # no vocab -> old behaviour


# ------------------------------------------------ v3: facts from electronics13061141.pdf
def _span(text, font, size=10.0, flags=0):
    return {"text": text, "font": font, "size": size, "flags": flags}


def _line(text, font, bbox=(170, 0, 560, 10), size=10.0):
    return {"spans": [_span(text, font, size)], "bbox": bbox}


BODYLINE = "This paper proposed ESD-YOLO, a high-precision fall detection model for complex scenarios."


def test_two_headings_fused_in_one_block_are_split():
    """PyMuPDF returned '2. Materials and Methods' + '2.1. Overall Structure ...' as ONE block."""
    page = {"blocks": [{"type": 0, "bbox": (170, 90, 560, 140), "lines": [
        _line("2. Materials and Methods", "URWPalladioL-Bold"),
        _line("2.1. Overall Structure of ESD-YOLO Network", "URWPalladioL-Ital"),
        _line(BODYLINE, "URWPalladioL-Roma")]}]}
    blocks = blocks_from_page_dict(page, 3, 842, 595)
    assert [b.text for b in blocks] == ["2. Materials and Methods",
                                        "2.1. Overall Structure of ESD-YOLO Network", BODYLINE]
    assert blocks[0].bold and blocks[1].italic and not blocks[2].bold
    assert blocks[0].font == "URWPalladioL-Bold"

    body = BODYLINE + " It effectively addressed the problem of low detection accuracy caused by occlusion. " * 2
    doc = build_document([B(1, "Abstract: Falls are a major cause of injury among older adults. We propose a method.")]
                         + blocks[:2] + [B(3, body)], "s", 3)
    assert "Materials and Methods > Overall Structure of ESD-YOLO Network" in [p["section"] for p in doc["paragraphs"]]


def test_wrapped_heading_stays_in_one_block():
    page = {"blocks": [{"type": 0, "bbox": (170, 90, 560, 140), "lines": [
        _line("2.1. A Very Long Heading That Needs", "URWPalladioL-Bold"),
        _line("Two Lines To Fit", "URWPalladioL-Bold"),
        _line(BODYLINE, "URWPalladioL-Roma")]}]}
    blocks = blocks_from_page_dict(page, 3, 842, 595)
    assert blocks[0].text == "2.1. A Very Long Heading That Needs\nTwo Lines To Fit"
    assert blocks[1].text == BODYLINE


def test_lettered_subheading_becomes_child_of_current_section():
    body = BODYLINE + " The proposed backbone is trained on public datasets and evaluated on three benchmarks. "
    blocks = [B(1, "Abstract: Falls are a major cause of injury among older adults. We propose a method."),
              B(1, "1. Network Structure Design", 10, True),
              B(1, "A. Object Detection Approach", 10, True),
              B(1, body * 2)]
    doc = build_document(blocks, "s", 1)
    assert "Network Structure Design > Object Detection Approach" in [p["section"] for p in doc["paragraphs"]]


def test_hidden_draft_layer_is_removed_and_duplicates_dropped():
    para = ("The C2f module in YOLOv8 integrates low-level feature maps with high-level feature maps and "
            "encounters difficulties in recognizing falls under these circumstances. ")
    draft_para = para.replace("YOLOv8", "YOLOv8").replace("high-level", "high\u2011level")   # U+2011 hyphen
    blocks = [
        B(1, "Abstract: Falls are a major cause of injury among older adults. We propose a method."),
        B(1, "1. Introduction", 10, True),
        B(1, para * 2),
        B(1, "Electronics 2024, 13, x FOR PEER REVIEW 3 of 13\n" + draft_para),         # draft header block: dropped
        B(1, draft_para * 2),                                                           # draft copy: deduplicated
    ]
    doc = build_document(blocks, "s", 1)
    texts = " ".join(p["text"] for p in doc["paragraphs"])
    assert "PEER REVIEW" not in texts
    assert texts.count("encounters difficulties") == 1
    assert doc["stats"]["dropped_draft_layer"] == 1
    assert doc["stats"]["dropped_duplicate_sentences"] >= 1


def test_garbled_math_from_hidden_layer_is_dropped():
    garbled = "𝑦ሺ𝑝଴ሻ ൌ෍෍𝑤௚𝑚௚௞𝑥௚൫𝑝଴ ൅ 𝑝௞ ൅ ∆𝑝௚௞൯ where G is the number of groups in the model"
    doc = build_document([B(1, "Abstract: Falls are a major cause of injury among older adults. We propose a method."),
                          B(1, "1. Introduction", 10, True), B(1, garbled)], "s", 1)
    assert not any("number of groups" in p["text"] for p in doc["paragraphs"])
    assert doc["stats"]["dropped_garbled"] == 1


def test_unicode_hyphens_are_normalised():
    assert clean_text("ESD\u2011YOLO and ESD\u2010YOLO") == "ESD-YOLO and ESD-YOLO"


# ------------------------------------------------ v4: facts from s26082491 / s21030947 output
from researchmate.parse import drop_table_cells, numbering_ok  # noqa: E402
from collections import Counter  # noqa: E402


def test_numbering_continuity():
    assert numbering_ok([], [1]) and numbering_ok([1], [1, 1]) and numbering_ok([1, 1], [1, 2])
    assert numbering_ok([2, 3], [3]) and numbering_ok([2, 3], [3, 1])
    assert numbering_ok([2], [4])                      # one missed heading is tolerated
    assert not numbering_ok([3], [1])                  # goes backwards: a table row index
    assert not numbering_ok([2, 1], [2])               # bare prefix of the previous number
    assert numbering_ok([2, 1], [2, 1])                # exact repeat tolerated
    assert not numbering_ok([3, 1], [0, 2042])         # "0.2042"
    assert not numbering_ok([2, 1], [2, 9])            # jumps far ahead
    assert not numbering_ok([], [7])


def test_table_rows_are_not_headings():
    """s26082491: bold table row labels were detected as top-level sections."""
    blocks = [
        B(1, "Abstract: Falls are a major cause of injury among older adults. We propose a detection method."),
        B(1, "1. Introduction", 10, True), B(1, body("i")),
        B(1, "2. Results and Discussion", 10, True), B(1, body("r")),
        B(1, "2.1. Clustering Analysis", 10, True), B(1, body("c")),
        B(1, "1 Avg. Descent Rate 0.2042", 10, True),          # decimal tail -> rejected
        B(1, "2 Position Variability Y", 10, True),             # numbering goes backwards -> rejected
        B(1, "2.2. Predictive Modelling", 10, True), B(1, body("p")),
    ]
    doc = build_document(blocks, "s", 1)
    heads = doc["stats"]["headings"]
    assert "Results and Discussion > Predictive Modelling" in heads
    assert not any("Descent" in h or "Variability" in h for h in heads)
    assert doc["stats"]["rejected_numbered_headings"] >= 1


def test_table_cells_on_one_row_are_dropped_but_normal_blocks_survive():
    def cell(text, x0, y0=300):
        return Block(1, text, 9.0, False, y0, y0 + 10, 800, x0, x0 + 80, 600.0)
    row = [cell("Avg. Velocity", 100), cell("0.31", 250), cell("0.45", 400)]
    heading = Block(1, "2. Methods", 10.0, True, 100, 112, 800, 60, 140, 600.0)
    para = Block(1, body("x", 1), 10.0, False, 300, 330, 800, 60, 540, 600.0)   # long block on a row of its own
    kept = drop_table_cells(row + [heading, para], Counter())
    assert [b.text for b in kept] == ["2. Methods", para.text]


def test_two_column_short_blocks_are_not_mistaken_for_table_cells():
    left = Block(1, "2. Methods", 10.0, True, 100, 112, 800, 60, 200, 600.0)
    right = Block(1, "Short caption text", 9.0, False, 100, 112, 800, 320, 450, 600.0)
    assert len(drop_table_cells([left, right], Counter())) == 2          # only ONE mate: kept


def test_heading_ligatures_are_normalised():
    blocks = [B(1, "Abstract: Falls are a major cause of injury among older adults. We propose a detection method."),
              B(1, "1. Introduction", 10, True), B(1, body("i")),
              B(1, "2. Classi\ufb01cation", 10, True), B(1, body("k"))]
    doc = build_document(blocks, "s", 1)
    assert "Classification" in doc["stats"]["headings"]


def test_duplicate_examples_are_recorded():
    para = body("dup", 1)
    blocks = [B(1, "Abstract: Falls are a major cause of injury among older adults. We propose a detection method."),
              B(1, "1. Introduction", 10, True), B(1, para), B(1, para)]
    doc = build_document(blocks, "s", 1)
    assert doc["stats"]["dropped_duplicate_sentences"] == 1
    assert doc["stats"]["duplicate_examples"][0].startswith("In experiment dup0")
