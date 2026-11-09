"""
Metrics Computation
===================

Shared metrics helpers for all benchmarks:
- Overall accuracy and average score
- Per-group breakdown (category, question_type, etc.)
- Multi-cutoff evaluation
- Kendall tau-b for event ordering (BEAM)
"""

from __future__ import annotations

import re
import statistics
import string
from collections import Counter, defaultdict
from typing import Any

from .schema import CutoffMetrics, GroupMetrics, Metrics


# ===============================================================================
# TOKEN-LEVEL F1 (LoCoMo official methodology, stdlib-only reimplementation)
# ===============================================================================
# Mirrors datasets/locomo/repo/task_eval/evaluation.py (normalize_answer +
# Porter-stemmed token F1) without its heavy dependencies (nltk / regex /
# numpy), so the benchmark pipeline stays installable from requirements.txt.


def _normalize_answer(s: str) -> str:
    """Lowercase, drop commas/punctuation/articles and collapse whitespace.

    Same normalization as the official LoCoMo ``normalize_answer`` (which also
    strips "and" as an article-like token). Order matters for exact parity:
    punctuation is removed BEFORE articles, so an article glued to punctuation
    (e.g. "hide-and-seek") is not split into a standalone "and" and dropped.
    """
    s = s.replace(",", "").lower()
    exclude = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in exclude)
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return " ".join(s.split())


# --- Faithful stdlib port of nltk.stem.PorterStemmer (NLTK_EXTENSIONS mode) ---
# The official LoCoMo evaluation.py stems with ``PorterStemmer()``, whose default
# mode is NLTK_EXTENSIONS. This mirrors that exact algorithm (same irregular-form
# pool, same 'y' handling, same step rules) so token_f1/locomo_f1 match the
# official f1_score/f1 for EVERY token, not just the LoCoMo vocabulary, while
# keeping the pipeline free of the nltk/regex/numpy runtime dependencies.

_PORTER_IRREGULAR = {
    "sky": ["sky", "skies"],
    "die": ["dying"],
    "lie": ["lying"],
    "tie": ["tying"],
    "news": ["news"],
    "inning": ["innings", "inning"],
    "outing": ["outings", "outing"],
    "canning": ["cannings", "canning"],
    "howe": ["howe"],
    "proceed": ["proceed"],
    "exceed": ["exceed"],
    "succeed": ["succeed"],
}
_PORTER_POOL: dict[str, str] = {}
for _key, _vals in _PORTER_IRREGULAR.items():
    for _val in _vals:
        _PORTER_POOL[_val] = _key

_VOWELS = frozenset("aeiou")


def _is_consonant(word: str, i: int) -> bool:
    """Porter consonant test; 'y' is a consonant iff the preceding letter is not.

    A run of 'y's is resolved iteratively (not recursively) so a token like
    "yyyy..." cannot blow the recursion limit.
    """
    if word[i] in _VOWELS:
        return False
    if word[i] == "y":
        negate = False
        while i > 0 and word[i] == "y":
            negate = not negate
            i -= 1
        return (word[i] not in _VOWELS) != negate
    return True


def _consonant_flags(word: str) -> list[bool]:
    """Single O(n) pass marking each char True (consonant) / False (vowel)."""
    flags: list[bool] = []
    for i, ch in enumerate(word):
        if ch in _VOWELS:
            flags.append(False)
        elif ch == "y":
            flags.append(True if i == 0 else not flags[i - 1])
        else:
            flags.append(True)
    return flags


def _measure(stem: str) -> int:
    """Porter m(): number of 'vc' transitions in [C](VC)^m[V]."""
    cv = "".join("c" if is_cons else "v" for is_cons in _consonant_flags(stem))
    return cv.count("vc")


def _has_positive_measure(stem: str) -> bool:
    return _measure(stem) > 0


def _contains_vowel(stem: str) -> bool:
    return not all(_consonant_flags(stem))


def _ends_double_consonant(word: str) -> bool:
    """Condition *d: word ends with a doubled consonant."""
    return (
        len(word) >= 2
        and word[-1] == word[-2]
        and _is_consonant(word, len(word) - 1)
    )


def _ends_cvc(word: str) -> bool:
    """Condition *o, incl. the NLTK_EXTENSIONS 2-letter VC clause."""
    return (
        len(word) >= 3
        and _is_consonant(word, len(word) - 3)
        and not _is_consonant(word, len(word) - 2)
        and _is_consonant(word, len(word) - 1)
        and word[-1] not in ("w", "x", "y")
    ) or (
        len(word) == 2
        and not _is_consonant(word, 0)
        and _is_consonant(word, 1)
    )


def _replace_suffix(word: str, suffix: str, replacement: str) -> str:
    if suffix == "":
        return word + replacement
    return word[: -len(suffix)] + replacement


def _apply_rule_list(word: str, rules: list[tuple]) -> str:
    """Apply the first applicable (suffix, replacement, condition) rule."""
    for suffix, replacement, condition in rules:
        if suffix == "*d" and _ends_double_consonant(word):
            stem = word[:-2]
            if condition is None or condition(stem):
                return stem + replacement
            return word
        if word.endswith(suffix):
            stem = _replace_suffix(word, suffix, "")
            if condition is None or condition(stem):
                return stem + replacement
            return word
    return word


def _step1a(word: str) -> str:
    if word.endswith("ies") and len(word) == 4:  # NLTK-only: 'dies'->'die', 'flies'->'fli'
        return _replace_suffix(word, "ies", "ie")
    return _apply_rule_list(word, [
        ("sses", "ss", None),
        ("ies", "i", None),
        ("ss", "ss", None),
        ("s", "", None),
    ])


def _step1b(word: str) -> str:
    if word.endswith("ied"):  # NLTK-only: 'spied'->'spi' but 'died'->'die'
        if len(word) == 4:
            return _replace_suffix(word, "ied", "ie")
        return _replace_suffix(word, "ied", "i")
    if word.endswith("eed"):
        stem = _replace_suffix(word, "eed", "")
        return stem + "ee" if _measure(stem) > 0 else word

    rule_2_or_3_succeeded = False
    intermediate_stem = word
    for suffix in ("ed", "ing"):
        if word.endswith(suffix):
            intermediate_stem = _replace_suffix(word, suffix, "")
            if _contains_vowel(intermediate_stem):
                rule_2_or_3_succeeded = True
                break
    if not rule_2_or_3_succeeded:
        return word
    return _apply_rule_list(intermediate_stem, [
        ("at", "ate", None),
        ("bl", "ble", None),
        ("iz", "ize", None),
        ("*d", intermediate_stem[-1],
         lambda stem: intermediate_stem[-1] not in ("l", "s", "z")),
        ("", "e", lambda stem: _measure(stem) == 1 and _ends_cvc(stem)),
    ])


def _step1c(word: str) -> str:
    # NLTK: y->i only when y is preceded by a consonant (and not a lone
    # consonant), so 'happy'->'happi' but 'enjoy'->'enjoy', 'sky'->'sky'.
    def nltk_condition(stem: str) -> bool:
        return len(stem) > 1 and _is_consonant(stem, len(stem) - 1)

    return _apply_rule_list(word, [("y", "i", nltk_condition)])


def _step2(word: str) -> str:
    # NLTK: apply ALLI->AL first and recurse so short stems behave correctly.
    if word.endswith("alli") and _has_positive_measure(_replace_suffix(word, "alli", "")):
        return _step2(_replace_suffix(word, "alli", "al"))
    return _apply_rule_list(word, [
        ("ational", "ate", _has_positive_measure),
        ("tional", "tion", _has_positive_measure),
        ("enci", "ence", _has_positive_measure),
        ("anci", "ance", _has_positive_measure),
        ("izer", "ize", _has_positive_measure),
        ("bli", "ble", _has_positive_measure),
        ("alli", "al", _has_positive_measure),
        ("entli", "ent", _has_positive_measure),
        ("eli", "e", _has_positive_measure),
        ("ousli", "ous", _has_positive_measure),
        ("ization", "ize", _has_positive_measure),
        ("ation", "ate", _has_positive_measure),
        ("ator", "ate", _has_positive_measure),
        ("alism", "al", _has_positive_measure),
        ("iveness", "ive", _has_positive_measure),
        ("fulness", "ful", _has_positive_measure),
        ("ousness", "ous", _has_positive_measure),
        ("aliti", "al", _has_positive_measure),
        ("iviti", "ive", _has_positive_measure),
        ("biliti", "ble", _has_positive_measure),
        ("fulli", "ful", _has_positive_measure),
        ("logi", "log", lambda stem: _has_positive_measure(word[:-3])),
    ])


def _step3(word: str) -> str:
    return _apply_rule_list(word, [
        ("icate", "ic", _has_positive_measure),
        ("ative", "", _has_positive_measure),
        ("alize", "al", _has_positive_measure),
        ("iciti", "ic", _has_positive_measure),
        ("ical", "ic", _has_positive_measure),
        ("ful", "", _has_positive_measure),
        ("ness", "", _has_positive_measure),
    ])


def _step4(word: str) -> str:
    def measure_gt_1(stem: str) -> bool:
        return _measure(stem) > 1

    return _apply_rule_list(word, [
        ("al", "", measure_gt_1),
        ("ance", "", measure_gt_1),
        ("ence", "", measure_gt_1),
        ("er", "", measure_gt_1),
        ("ic", "", measure_gt_1),
        ("able", "", measure_gt_1),
        ("ible", "", measure_gt_1),
        ("ant", "", measure_gt_1),
        ("ement", "", measure_gt_1),
        ("ment", "", measure_gt_1),
        ("ent", "", measure_gt_1),
        ("ion", "", lambda stem: _measure(stem) > 1 and stem[-1] in ("s", "t")),
        ("ou", "", measure_gt_1),
        ("ism", "", measure_gt_1),
        ("ate", "", measure_gt_1),
        ("iti", "", measure_gt_1),
        ("ous", "", measure_gt_1),
        ("ive", "", measure_gt_1),
        ("ize", "", measure_gt_1),
    ])


def _step5a(word: str) -> str:
    if word.endswith("e"):
        stem = _replace_suffix(word, "e", "")
        if _measure(stem) > 1:
            return stem
        if _measure(stem) == 1 and not _ends_cvc(stem):
            return stem
    return word


def _step5b(word: str) -> str:
    return _apply_rule_list(word, [("ll", "l", lambda stem: _measure(word[:-1]) > 1)])


def porter_stem(word: str) -> str:
    """Porter stemmer == ``nltk.stem.PorterStemmer()`` (NLTK_EXTENSIONS default).

    Faithful stdlib port of nltk's algorithm (the one the official LoCoMo
    ``evaluation.py`` uses via ``ps.stem``), so ``token_f1``/``locomo_f1``
    reproduce the official ``f1_score``/``f1`` exactly without requiring
    nltk / regex / numpy at runtime.
    """
    stem = word.lower()
    if stem in _PORTER_POOL:
        return _PORTER_POOL[stem]
    if len(word) <= 2:
        return stem
    stem = _step1a(stem)
    stem = _step1b(stem)
    stem = _step1c(stem)
    stem = _step2(stem)
    stem = _step3(stem)
    stem = _step4(stem)
    stem = _step5a(stem)
    stem = _step5b(stem)
    return stem


def token_f1(prediction: str, ground_truth: str) -> float:
    """Porter-stemmed token-level F1 between one prediction and one answer.

    Same computation as official LoCoMo ``f1_score``: normalize both sides,
    stem tokens, precision/recall over the multiset intersection.
    """
    pred_tokens = [porter_stem(t) for t in _normalize_answer(prediction).split()]
    gt_tokens = [porter_stem(t) for t in _normalize_answer(ground_truth).split()]
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)


def locomo_f1(prediction: str, ground_truth: str, category: int) -> float:
    """Token F1 following the official LoCoMo per-category convention.

    - category 1 (multi-hop): comma-split both sides into sub-answers and take
      the mean over ground-truth parts of the best prediction match (official
      ``f1``), giving partial credit for multi-part answers.
    - categories 2/3/4: plain stemmed token F1 (official ``f1_score``).
    """
    if category == 1:
        # Official evaluation.py ``f1``: split on comma WITHOUT dropping empty
        # parts, then take the mean over each ground-truth part of the best
        # prediction match. Mirrored exactly (no empty-filtering / no fallback)
        # so multi-hop scores are bit-identical to the official metric.
        preds = [p.strip() for p in prediction.split(",")]
        gts = [g.strip() for g in ground_truth.split(",")]
        return statistics.mean(
            max(token_f1(p, gt) for p in preds) for gt in gts
        )
    return token_f1(prediction, ground_truth)


def compute_group_metrics(
    evaluations: list[dict[str, Any]],
    group_key: str,
    cutoff_label: str | None = None,
    pass_threshold: float = 0.5,
) -> dict[str, GroupMetrics]:
    """Compute metrics broken down by a group key.

    Args:
        evaluations: List of evaluation result dicts.
        group_key: Key to group by (e.g., "category_name", "question_type").
        cutoff_label: If set, read score from cutoff_results[label].
        pass_threshold: Score threshold for "correct" classification.

    Returns:
        Dict mapping group name to GroupMetrics.
    """
    groups: dict[str, list[float]] = defaultdict(list)

    for e in evaluations:
        group = e.get(group_key, "unknown")
        if cutoff_label:
            cr = e.get("cutoff_results", {}).get(cutoff_label, {})
            score = cr.get("score", 0.0)
        else:
            score = e.get("score", 0.0)
        groups[group].append(score)

    result = {}
    for name in sorted(groups):
        scores = groups[name]
        correct = sum(1 for s in scores if s >= pass_threshold)
        result[name] = GroupMetrics(
            group_name=name,
            total=len(scores),
            correct=correct,
            accuracy=correct / len(scores) * 100 if scores else 0.0,
            avg_score=statistics.mean(scores) * 100 if scores else 0.0,
        )
    return result


def compute_overall_metrics(
    evaluations: list[dict[str, Any]],
    group_key: str,
    cutoffs: list[str] | None = None,
    pass_threshold: float = 0.5,
) -> Metrics:
    """Compute full metrics suite including per-group and multi-cutoff breakdowns.

    Args:
        evaluations: List of evaluation result dicts.
        group_key: Key to group by.
        cutoffs: List of cutoff label strings (e.g., ["top_10", "top_50"]).
        pass_threshold: Score threshold for "correct".

    Returns:
        Metrics object.
    """
    if not evaluations:
        return Metrics()

    # Primary cutoff (the largest one, or first if no cutoffs)
    primary_cutoff = cutoffs[-1] if cutoffs else None

    # Overall scores from primary cutoff
    all_scores: list[float] = []
    error_count = 0
    for e in evaluations:
        if primary_cutoff:
            cr = e.get("cutoff_results", {}).get(primary_cutoff, {})
            all_scores.append(cr.get("score", 0.0))
            if cr.get("judgment") == "ERROR" or cr.get("error"):
                error_count += 1
        else:
            all_scores.append(e.get("score", 0.0))
            if e.get("judgment") == "ERROR":
                error_count += 1

    correct = sum(1 for s in all_scores if s >= pass_threshold)
    total = len(all_scores)

    metrics = Metrics(
        overall_accuracy=correct / total * 100 if total else 0.0,
        overall_avg_score=statistics.mean(all_scores) * 100 if all_scores else 0.0,
        total=total,
        correct=correct,
        errors=error_count,
    )

    # By-group at primary cutoff
    if primary_cutoff:
        metrics.by_group = compute_group_metrics(evaluations, group_key, primary_cutoff, pass_threshold)
    else:
        metrics.by_group = compute_group_metrics(evaluations, group_key, None, pass_threshold)

    # By-cutoff
    if cutoffs:
        for label in cutoffs:
            group_metrics = compute_group_metrics(evaluations, group_key, label, pass_threshold)

            cutoff_scores = []
            cutoff_errors = 0
            for e in evaluations:
                cr = e.get("cutoff_results", {}).get(label, {})
                cutoff_scores.append(cr.get("score", 0.0))
                if cr.get("judgment") == "ERROR" or cr.get("error"):
                    cutoff_errors += 1

            cutoff_correct = sum(1 for s in cutoff_scores if s >= pass_threshold)
            metrics.by_cutoff[label] = CutoffMetrics(
                cutoff=label,
                overall={
                    "total": len(cutoff_scores),
                    "correct": cutoff_correct,
                    "errors": cutoff_errors,
                    "accuracy": cutoff_correct / len(cutoff_scores) * 100 if cutoff_scores else 0.0,
                    "avg_score": statistics.mean(cutoff_scores) * 100 if cutoff_scores else 0.0,
                },
                by_group=group_metrics,
            )

    return metrics


def compute_latency_summary(latency_seconds: list[float]) -> dict[str, Any]:
    """Compute latency summary statistics (all values in seconds).

    Args:
        latency_seconds: List of latency measurements in seconds.

    Returns:
        Dict with count, avg_s, min_s, p50_s, p95_s, max_s.
    """
    if not latency_seconds:
        return {
            "count": 0,
            "avg_s": 0.0,
            "min_s": 0.0,
            "p50_s": 0.0,
            "p95_s": 0.0,
            "max_s": 0.0,
        }

    vals = sorted(latency_seconds)

    def pct(p: float) -> float:
        # Linear interpolation between closest ranks (numpy-style)
        k = (len(vals) - 1) * p
        lo = int(k)
        hi = min(lo + 1, len(vals) - 1)
        return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)

    return {
        "count": len(vals),
        "avg_s": round(statistics.mean(vals), 3),
        "min_s": round(vals[0], 3),
        "p50_s": round(pct(0.50), 3),
        "p95_s": round(pct(0.95), 3),
        "max_s": round(vals[-1], 3),
    }


def compute_latency_by_cutoff(
    evaluations: list[dict[str, Any]],
    cutoff_labels: list[str],
) -> dict[str, dict[str, Any]]:
    """Compute latency summaries separately for each top-k cutoff.

    For every cutoff label (e.g. "top_10", "top_20", "top_50", "top_200") this
    aggregates the per-question latencies recorded in ``cutoff_results[label]``:

    - ``search``: retrieval latency measured by an independent search executed
      at that cutoff's own top_k (the primary metric of interest). Entries
      recorded as ``None`` (e.g. evaluate-only runs, where no Mem0 search
      happens and the latency is explicitly not measured rather than reused
      from the primary top_k search) are skipped, so a cutoff may report
      ``count == 0``.
    - ``generation``: answer-generation latency at that cutoff.
    - ``total``: search + generation (judge excluded); skipped when the
      per-cutoff search latency was not measured.

    Args:
        evaluations: List of evaluation result dicts.
        cutoff_labels: Cutoff label strings to report, in display order.

    Returns:
        Dict mapping cutoff label -> {"search", "generation", "total"} summaries.
    """
    result: dict[str, dict[str, Any]] = {}
    for label in cutoff_labels:
        total_ms: list[float] = []
        gen_ms: list[float] = []
        search_ms: list[float] = []
        for e in evaluations:
            cr = e.get("cutoff_results", {}).get(label, {})
            if not isinstance(cr, dict):
                continue
            tl = cr.get("latency_ms", 0) or 0
            gl = cr.get("generation_latency_ms", 0) or 0
            sl = cr.get("search_latency_ms", 0) or 0
            if tl > 0:
                total_ms.append(tl)
            if gl > 0:
                gen_ms.append(gl)
            if sl > 0:
                search_ms.append(sl)
        result[label] = {
            "search": compute_latency_summary([v / 1000 for v in search_ms]),
            "generation": compute_latency_summary([v / 1000 for v in gen_ms]),
            "total": compute_latency_summary([v / 1000 for v in total_ms]),
        }
    return result


def print_latency_by_cutoff(
    latency_by_cutoff: dict[str, dict[str, Any]],
    cutoff_labels: list[str],
) -> None:
    """Print per-cutoff SEARCH latency summaries (seconds) to stdout."""
    print(
        "\nSearch latency by cutoff (seconds; each cutoff searched independently at its own top_k):"
    )
    for label in cutoff_labels:
        entry = latency_by_cutoff.get(label)
        if not entry:
            continue
        s = entry["search"]
        if s["count"] == 0:
            print(f"  {label}: no search latency samples recorded")
            continue
        print(
            f"  {label}: search p50={s['p50_s']:.3f}s p95={s['p95_s']:.3f}s "
            f"avg={s['avg_s']:.3f}s min={s['min_s']:.3f}s max={s['max_s']:.3f}s "
            f"({s['count']} queries)"
        )


def compute_token_usage_by_cutoff(
    evaluations: list[dict[str, Any]],
    cutoff_labels: list[str],
) -> dict[str, dict[str, Any]]:
    """Aggregate answerer + judge token usage separately for each top-k cutoff.

    For every cutoff label (e.g. "top_10", "top_20", "top_50", "top_200") this
    sums the per-question usage recorded in ``cutoff_results[label]`` under the
    ``answer_usage`` / ``judge_usage`` keys (populated by ``generate_ex`` /
    ``generate_structured_ex``). This exposes how token cost scales with cutoff
    depth: the fixed answer-generation prompt is re-sent at every cutoff while
    the memory block grows with top_k, so large cutoffs dominate the total.

    Entries whose usage dict is missing or whose token fields are all ``None``
    (e.g. providers that omit usage, or evaluate-only reruns) are skipped, so a
    cutoff may report ``calls == 0``.

    Args:
        evaluations: List of evaluation result dicts.
        cutoff_labels: Cutoff label strings to report, in display order.

    Returns:
        Dict mapping cutoff label -> {"answerer", "judge", "combined"} where
        each role holds calls / prompt_tokens / completion_tokens / total_tokens
        sums plus avg_prompt_tokens / avg_total_tokens per question, and
        ``combined`` holds the answerer+judge prompt/completion/total sums.
    """
    def _blank_role() -> dict[str, Any]:
        return {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    def _finalize(role: dict[str, Any]) -> dict[str, Any]:
        n = role["calls"]
        role["avg_prompt_tokens"] = round(role["prompt_tokens"] / n, 1) if n else 0.0
        role["avg_completion_tokens"] = round(role["completion_tokens"] / n, 1) if n else 0.0
        role["avg_total_tokens"] = round(role["total_tokens"] / n, 1) if n else 0.0
        return role

    result: dict[str, dict[str, Any]] = {}
    for label in cutoff_labels:
        answerer = _blank_role()
        judge = _blank_role()
        for e in evaluations:
            cr = e.get("cutoff_results", {}).get(label, {})
            if not isinstance(cr, dict):
                continue
            for role, key in ((answerer, "answer_usage"), (judge, "judge_usage")):
                u = cr.get(key)
                if not isinstance(u, dict):
                    continue
                pt = u.get("prompt_tokens")
                ct = u.get("completion_tokens")
                tt = u.get("total_tokens")
                if pt is None and ct is None and tt is None:
                    continue
                role["calls"] += 1
                role["prompt_tokens"] += pt or 0
                role["completion_tokens"] += ct or 0
                role["total_tokens"] += tt if tt is not None else ((pt or 0) + (ct or 0))
        combined = {
            "prompt_tokens": answerer["prompt_tokens"] + judge["prompt_tokens"],
            "completion_tokens": answerer["completion_tokens"] + judge["completion_tokens"],
            "total_tokens": answerer["total_tokens"] + judge["total_tokens"],
        }
        result[label] = {
            "answerer": _finalize(answerer),
            "judge": _finalize(judge),
            "combined": combined,
        }
    return result


def print_token_usage_by_cutoff(
    token_by_cutoff: dict[str, dict[str, Any]],
    cutoff_labels: list[str],
) -> None:
    """Print per-cutoff token usage with answerer and judge reported separately.

    For each cutoff (top_10/top_20/top_50/top_200) this mirrors the run-level
    ``Token usage (answerer)`` / ``Token usage (judge)`` summary lines, but
    scoped to that single cutoff, so you can see how the answerer prompt grows
    with top_k while the judge prompt (which carries no memories) stays flat.
    """
    print(
        "\nToken usage by cutoff (answerer / judge reported separately; "
        "fixed prompt re-sent per cutoff, memory block grows with top_k):"
    )
    for label in cutoff_labels:
        entry = token_by_cutoff.get(label)
        if not entry:
            continue
        a = entry["answerer"]
        j = entry["judge"]
        c = entry["combined"]
        print(f"  --- {label} ---")
        if a["calls"] == 0 and j["calls"] == 0:
            print("    no token usage recorded")
            continue
        a_summary = {
            "calls": a["calls"],
            "prompt_tokens": a["prompt_tokens"],
            "completion_tokens": a["completion_tokens"],
            "total_tokens": a["total_tokens"],
        }
        j_summary = {
            "calls": j["calls"],
            "prompt_tokens": j["prompt_tokens"],
            "completion_tokens": j["completion_tokens"],
            "total_tokens": j["total_tokens"],
        }
        c_summary = {
            "prompt_tokens": c["prompt_tokens"],
            "completion_tokens": c["completion_tokens"],
            "total_tokens": c["total_tokens"],
        }
        print(f"    Token usage (answerer): {a_summary}")
        print(f"    Token usage (judge):    {j_summary}")
        print(f"    Token usage (combined): {c_summary}")


def compute_kendall_tau_b(predicted_order: list[int], reference_order: list[int]) -> float:
    """Compute Kendall tau-b rank correlation coefficient.

    Used by BEAM for event_ordering questions to measure how well
    the predicted ordering matches the reference ordering.

    Args:
        predicted_order: List of indices in predicted order.
        reference_order: List of indices in reference order.

    Returns:
        Tau-b coefficient in [-1, 1]. 1 = perfect agreement.
    """
    if len(predicted_order) < 2 or len(reference_order) < 2:
        return 0.0

    # Build rank maps
    n = max(len(predicted_order), len(reference_order))
    pred_rank = {v: i for i, v in enumerate(predicted_order)}
    ref_rank = {v: i for i, v in enumerate(reference_order)}

    # Only consider items in both lists
    common = set(predicted_order) & set(reference_order)
    items = sorted(common)

    if len(items) < 2:
        return 0.0

    concordant = 0
    discordant = 0
    tied_pred = 0
    tied_ref = 0

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            pred_diff = pred_rank[a] - pred_rank[b]
            ref_diff = ref_rank[a] - ref_rank[b]

            if pred_diff == 0 and ref_diff == 0:
                tied_pred += 1
                tied_ref += 1
            elif pred_diff == 0:
                tied_pred += 1
            elif ref_diff == 0:
                tied_ref += 1
            elif (pred_diff > 0 and ref_diff > 0) or (pred_diff < 0 and ref_diff < 0):
                concordant += 1
            else:
                discordant += 1

    n_pairs = len(items) * (len(items) - 1) / 2
    n1 = concordant + discordant + tied_pred
    n2 = concordant + discordant + tied_ref

    if n1 == 0 or n2 == 0:
        return 0.0

    tau_b = (concordant - discordant) / ((n1 * n2) ** 0.5)
    return tau_b
