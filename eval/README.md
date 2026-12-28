# Golden set: how to write it

`golden_set.jsonl` has one JSON object per line. The six seed questions (all about one paper) show the format;
`python scripts/validate_golden.py` checks them against your chunks.

```json
{"id": "q007", "type": "comparison", "split": "dev",
 "question": "...", "reference_answer": "...", "answerable": true,
 "evidence": [{"doc_id": "s23146283", "must_contain": "..."}, {"doc_id": "app14199028", "must_contain": "..."}]}
```

Target: about 36 questions.

| type | n | what it tests | evidence |
|---|---|---|---|
| single_fact | 14 | basic retrieval + answering | 1 item |
| comparison | 10 | multi-paper questions: needs evidence from 2+ papers | 2+ items in 2+ different papers |
| synthesis | 6 | overview questions answered from surveys | 1-3 items |
| unanswerable | 6 | does the system refuse instead of inventing? | none, but `absent_terms` |

Roughly 70% `dev` (you tune against it) and 30% `test` (final numbers only; never tune on it). Spread each type over both.

## Rules

1. **Self-contained questions.** Name the method or dataset. "What GPU did they use?" is ambiguous in a 20-paper corpus.
2. **Your own words**: question and `reference_answer`. Never paste sentences from a paper.
3. **`must_contain`**: 1-8 words that appear in the paper's text and prove the fact (a number, a name, a distinctive term). A chunk counts as relevant if it comes from that paper and contains the phrase. Matching ignores case and punctuation. Look phrases up with `python scripts/grep_corpus.py "phrase"`.
4. **Text only**: parsing drops table cells, so a fact that exists only in a table cannot be found. Keep such questions out for now; a handful of them will later measure what table extraction buys us.
5. **Make `must_contain` carry the fact the answer needs.** For a numeric answer, use the number itself ("86.84"), not just a nearby term. The validator then fails when the number only exists in a table, which the parser drops. (A question whose evidence phrase is present but whose answer lives in a table looks like a retrieval failure and is not.)
6. **Alternatives:** `must_contain` may be a list, e.g. `["channel state information", "CSI"]`; any one phrase makes a chunk relevant. Use it when the paper says the same thing in more than one way.
7. **Comparison questions need one evidence item per paper compared**, so recall can tell you whether the system found all of them.
8. **Unanswerable questions must be checked, not assumed.** Pick something plausible that the corpus does not contain, run `grep_corpus.py` with every spelling variant, and list the terms in `absent_terms`. The validator fails if any occurs. Careful: a review paper in the corpus may mention things you believe are absent.
9. Do not look at the baseline's answers before writing a question; that biases you toward questions it already handles.

`draft_questions.py` can draft single_fact questions for you, but its output is only a starting point.
