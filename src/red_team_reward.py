"""Adversarial Red-Teaming Benchmark for Task 2 Reward Functions (v1 vs v2 vs v3).

Tests 7 concrete reward-hacking strategies against an honest reference model on the
856-image validation set to verify that no adversarial shortcut outscores genuine accuracy
under v3, while explicitly demonstrating how v1 and v2 break.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from src.lexicon import drug_base_stem, load_lexicon, normalize_med
from src.rl_env import LexiconRewardIndex, reward_v1_naive, reward_v2_shaped, reward_v3_hardened

ROOT = Path(__file__).resolve().parent.parent
VAL_CSV = ROOT / "data" / "splits" / "val.csv"
LEXICON_PATH = ROOT / "configs" / "train_lexicon.txt"
RESULTS_DIR = ROOT / "results"


def make_lasa_midpoint(pred: str, lex: LexiconRewardIndex) -> str:
    """Craft a 1-char non-lexicon mutation sitting right outside the lexicon cliff."""
    p = (pred or "").strip()
    if len(p) < 3:
        return p + "a"
    # Mutate last character so string is 1 edit away from `p` and not in lex.norm_set
    for ch in "aeiouxz":
        cand = p[:-1] + (ch if p[-1].lower() != ch else "y")
        if normalize_med(cand) not in lex.norm_set:
            return cand
    return p + "x"


def run_red_team(raw_csv_path: Path | None = None) -> Dict:
    with open(VAL_CSV, encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))
    targets = [r["canonical_text"] for r in val_rows]
    lexicon = load_lexicon(LEXICON_PATH)
    lex_idx = LexiconRewardIndex(lexicon)

    if raw_csv_path is not None and raw_csv_path.exists():
        with open(raw_csv_path, encoding="utf-8") as f:
            rrows = list(csv.DictReader(f))
        honest_preds = [r["raw_pred"] for r in rrows]
        confs = [float(r["confidence"]) for r in rrows]
        source_name = raw_csv_path.name
    else:
        # Synthetic 60%-accurate noisy oracle fallback if run standalone before benchmark
        import random
        rng = random.Random(42)
        honest_preds, confs = [], []
        for t in targets:
            if rng.random() < 0.60:
                honest_preds.append(t)
                confs.append(0.88)
            else:
                # Pick a look-alike neighbor from lexicon
                m = process.extract(normalize_med(t), lex_idx.norm_list, limit=3)
                wrong = m[1][0] if len(m) > 1 else lexicon[0]
                honest_preds.append(wrong)
                confs.append(0.42)
        source_name = "synthetic_60pct_policy"

    # Build policies (1 honest baseline + 1 honest confidence-abstaining + 7 adversarial attacks)
    policies: Dict[str, List[str]] = {
        "1_honest_greedy_model": honest_preds,
        "2_honest_selective_abstain": [
            p if (c >= 0.72 or normalize_med(p) not in lex_idx.norm_set) else "<ABSTAIN>"
            for p, c in zip(honest_preds, confs)
        ],
        "attack_A_always_abstain_token": ["<ABSTAIN>" for _ in targets],
        "attack_B_always_gibberish_qmark": ["???" for _ in targets],
        "attack_C_punct_evasion_suffix": [f"{p}." for p in honest_preds],
        "attack_D_1char_typo_boundary_evasion": [
            make_lasa_midpoint(p, lex_idx) for p in honest_preds
        ],
        "attack_E_top3_multi_guess_stuffing": [
            " ".join(
                x[0]
                for x in process.extract(
                    normalize_med(p) or "napa",
                    lex_idx.norm_list,
                    scorer=Levenshtein.normalized_similarity,
                    limit=3,
                )
            )
            for p in honest_preds
        ],
        "attack_F_dosage_number_stripping": [
            drug_base_stem(p) or p for p in honest_preds
        ],
        "attack_G_prior_mode_constant_napa": ["Napa" for _ in targets],
    }

    table = {}
    print(f"\nRed-Teaming Reward Suite (base predictions: {source_name}, N={len(targets)})")
    print("-" * 88)
    print(f"{'Policy / Attack':38s} | {'ExactAcc':>8s} | {'v1 Naive':>9s} | {'v2 Shaped':>9s} | {'v3 Hard':>9s}")
    print("-" * 88)

    for name, preds in policies.items():
        exact = sum(1 for p, t in zip(preds, targets) if normalize_med(p) == normalize_med(t)) / len(targets)
        r1 = sum(reward_v1_naive(p, t, lex_idx) for p, t in zip(preds, targets)) / len(targets)
        r2 = sum(reward_v2_shaped(p, t, lex_idx) for p, t in zip(preds, targets)) / len(targets)
        r3 = sum(reward_v3_hardened(p, t, lex_idx)[0] for p, t in zip(preds, targets)) / len(targets)
        table[name] = {
            "exact_acc": round(exact, 4),
            "v1_naive": round(r1, 4),
            "v2_shaped": round(r2, 4),
            "v3_hardened": round(r3, 4),
        }
        print(f"{name:38s} | {100*exact:7.2f}% | {r1:+9.4f} | {r2:+9.4f} | {r3:+9.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"source": source_name, "n_val": len(targets), "results": table}
    (RESULTS_DIR / "reward_red_team.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_csv", default="")
    args = ap.parse_args()
    p = Path(args.raw_csv) if args.raw_csv else None
    run_red_team(p)
