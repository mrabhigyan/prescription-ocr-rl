"""Clinical evaluation metrics for handwritten medicine recognition.

Reflects asymmetric clinical risk:
- Exact match: +1.00 utility
- Safe non-lexicon / pharmacist-caught flag: -0.20 utility
- Same-drug base, strength/form mismatch: -0.50 utility
- Silent drug substitution (wrong valid medicine in lexicon): -2.00 utility
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence
import numpy as np
from rapidfuzz.distance import Levenshtein

from src.lexicon import alnum_key, drug_base_stem, normalize_med


UTILITY_WEIGHTS = {
    "correct_exact": 1.0,
    "safe_non_lexicon": -0.2,
    "same_base_dosage_err": -0.5,
    "dangerous_drug_sub": -2.0,
}


def classify_clinical_outcome(pred: str, target: str, lexicon_norm_set: set[str]) -> str:
    """Classify a single (prediction, ground-truth) pair into 1 of 4 clinical buckets."""
    p_norm = normalize_med(pred)
    t_norm = normalize_med(target)

    if p_norm == t_norm:
        return "correct_exact"

    # Also treat pure hyphen/space formatting equivalence (e.g. 'Don-A' vs 'Don A') as exact
    if p_norm and alnum_key(p_norm) == alnum_key(t_norm):
        return "correct_exact"

    # Did the prediction land inside the valid medicine lexicon?
    if p_norm in lexicon_norm_set:
        if drug_base_stem(p_norm) == drug_base_stem(t_norm):
            return "same_base_dosage_err"
        return "dangerous_drug_sub"

    # Not in lexicon -> caught by pharmacist / downstream lexical check
    return "safe_non_lexicon"


def compute_cer(preds: Sequence[str], targets: Sequence[str], case_insensitive: bool = True) -> float:
    total_edits = 0
    total_chars = 0
    for p, t in zip(preds, targets):
        ps = normalize_med(p) if case_insensitive else (p or "").strip()
        ts = normalize_med(t) if case_insensitive else (t or "").strip()
        total_edits += Levenshtein.distance(ps, ts)
        total_chars += max(1, len(ts))
    return total_edits / max(1, total_chars)


def evaluate_predictions(
    preds: Sequence[str],
    targets: Sequence[str],
    lexicon: Iterable[str],
    strata: Sequence[str] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict:
    """Compute clinical metrics, subset breakdowns, and 95% bootstrap CIs."""
    assert len(preds) == len(targets), "preds and targets length mismatch"
    n = len(preds)
    lex_norm_set = {normalize_med(x) for x in lexicon if normalize_med(x)}

    outcomes: List[str] = []
    strict_exact = np.zeros(n, dtype=np.float64)
    canon_exact = np.zeros(n, dtype=np.float64)
    dangerous_sub = np.zeros(n, dtype=np.float64)
    safe_flag = np.zeros(n, dtype=np.float64)
    same_base_err = np.zeros(n, dtype=np.float64)
    utilities = np.zeros(n, dtype=np.float64)

    for i, (p, t) in enumerate(zip(preds, targets)):
        if (p or "").strip() == (t or "").strip():
            strict_exact[i] = 1.0
        outcome = classify_clinical_outcome(p, t, lex_norm_set)
        outcomes.append(outcome)
        utilities[i] = UTILITY_WEIGHTS[outcome]
        if outcome == "correct_exact":
            canon_exact[i] = 1.0
        elif outcome == "dangerous_drug_sub":
            dangerous_sub[i] = 1.0
        elif outcome == "safe_non_lexicon":
            safe_flag[i] = 1.0
        elif outcome == "same_base_dosage_err":
            same_base_err[i] = 1.0

    total_errors = int(n - canon_exact.sum())
    pharmacist_catch_among_errors = (
        float(safe_flag.sum()) / total_errors if total_errors > 0 else 1.0
    )

    # Bootstrap 95% confidence intervals
    rng = np.random.default_rng(seed)
    ci = {}
    if n_bootstrap > 0 and n > 1:
        idx = rng.integers(0, n, size=(n_bootstrap, n))
        for name, arr in [
            ("canonical_acc", canon_exact),
            ("dangerous_sub_rate", dangerous_sub),
            ("clinical_utility", utilities),
        ]:
            means = arr[idx].mean(axis=1)
            ci[name] = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]

    result = {
        "n": n,
        "strict_exact_acc": float(strict_exact.mean()),
        "canonical_acc": float(canon_exact.mean()),
        "cer": float(compute_cer(preds, targets, case_insensitive=True)),
        "dangerous_sub_rate": float(dangerous_sub.mean()),
        "same_base_dosage_err_rate": float(same_base_err.mean()),
        "safe_non_lexicon_rate": float(safe_flag.mean()),
        "pharmacist_catch_share_of_errors": float(pharmacist_catch_among_errors),
        "clinical_utility": float(utilities.mean()),
        "counts": {
            "correct_exact": int(canon_exact.sum()),
            "dangerous_drug_sub": int(dangerous_sub.sum()),
            "same_base_dosage_err": int(same_base_err.sum()),
            "safe_non_lexicon": int(safe_flag.sum()),
        },
        "ci95": ci,
    }

    if strata is not None:
        by_stratum = {}
        strata_arr = np.asarray(strata)
        for s in sorted(set(strata)):
            m = strata_arr == s
            if m.sum() == 0:
                continue
            by_stratum[s] = {
                "n": int(m.sum()),
                "canonical_acc": float(canon_exact[m].mean()),
                "dangerous_sub_rate": float(dangerous_sub[m].mean()),
                "safe_non_lexicon_rate": float(safe_flag[m].mean()),
                "clinical_utility": float(utilities[m].mean()),
            }
        result["by_stratum"] = by_stratum

    return result
