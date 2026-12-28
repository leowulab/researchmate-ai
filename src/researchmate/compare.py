"""Paired comparison of two evaluation runs on the same questions.

Averages hide too much with ~25 questions. What matters is how many questions got better or worse, and
whether the difference could be luck: an exact sign test plus a bootstrap interval for the mean difference.
"""
from __future__ import annotations

import random
import re
from math import comb
from pathlib import Path


def sign_test_p(better: int, worse: int) -> float:
    """Two-sided exact binomial test on the questions that changed (ties are ignored)."""
    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(better, worse) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_stats(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0) -> dict:
    assert len(a) == len(b) and a, "need the same non-empty set of questions"
    diffs = [y - x for x, y in zip(a, b)]
    better = sum(d > 1e-9 for d in diffs)
    worse = sum(d < -1e-9 for d in diffs)
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return {"n": len(diffs), "mean_a": sum(a) / len(a), "mean_b": sum(b) / len(b),
            "diff": sum(diffs) / len(diffs), "ci_low": boots[int(0.025 * n_boot)], "ci_high": boots[int(0.975 * n_boot) - 1],
            "better": better, "worse": worse, "same": len(diffs) - better - worse,
            "p_sign": sign_test_p(better, worse)}


def metric_value(result: dict, metric: str):
    """One number per question, or None when the metric does not apply / the question errored."""
    if "error" in result:
        return None
    if metric in ("hit", "recall", "mrr", "doc_recall"):
        return (result.get("retrieval") or {}).get(metric)
    j = result.get("judge")
    if not j or "error" in j:
        return None
    return {"correctness": j["correctness"] / 2, "faithfulness": j["faithfulness"] / 2}[metric]


def refusal_stats(results: list[dict]) -> dict:
    """Refusal behaviour: refusing is right on unanswerable questions and wrong on answerable ones."""
    ok = [r for r in results if r.get("judge") and "error" not in r["judge"]]
    un = [r for r in ok if not r["answerable"]]
    an = [r for r in ok if r["answerable"]]
    return {"unanswerable_n": len(un), "correct_refusals": sum(r["judge"]["abstained"] for r in un),
            "answerable_n": len(an), "false_refusals": sum(r["judge"]["abstained"] for r in an)}


def resolve_run(arg: str, root: Path) -> Path:
    """A path, or a run name such as 'e1b' (the newest eval/runs/e1b_<timestamp>[_rejudged].json)."""
    p = root / arg
    if p.is_file():
        return p
    pattern = re.compile(rf"{re.escape(arg)}_\d{{8}}-\d{{6}}(_rejudged)?\.json")
    found = [f for f in (root / "eval" / "runs").glob("*.json") if pattern.fullmatch(f.name)]
    if not found:
        raise FileNotFoundError(f"no run file or run name {arg!r} in eval/runs")
    return max(found, key=lambda f: f.stat().st_mtime)
