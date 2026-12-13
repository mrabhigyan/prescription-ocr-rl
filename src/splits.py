"""Deterministic validation split & lexicon builder from Train_Label.csv ONLY.

Strictly quarantines Dataset/Test_Set_500 and Dataset/Test_Label_500.csv.
Creates:
- data/splits/train.csv (~3,745 rows)
- data/splits/val.csv   (700 rows across 3 audited strata:
    1. seen_med:        medicines present in both train and val
    2. unseen_oov_med:  entire medicine labels held out from train (zero-shot OOV test)
    3. non_drug_token:  non-medicine prescription tokens e.g. Tablet, Diet, Injection)
- configs/train_lexicon.txt (canonical valid medicine names from Train_Label.csv)
"""

from __future__ import annotations

import collections
import csv
from pathlib import Path
import random

from src.lexicon import normalize_med

ROOT = Path(__file__).resolve().parent.parent
TRAIN_LABEL_CSV = ROOT / "Dataset" / "Train_Label.csv"
SPLITS_DIR = ROOT / "data" / "splits"
CONFIGS_DIR = ROOT / "configs"

# Explicit prescription form/header/diet words observed in Train_Label.csv EDA
NON_MEDICINE_TOKENS = {
    "tablet", "tab", "tabs", "capsule", "cap", "caps",
    "injection", "inj", "syrup", "syp", "supp", "suppository",
    "suspension", "susp", "drop", "drops", "cream", "ointment",
    "gel", "lotion", "powder", "inhaler", "spray",
    "diet", "normal", "diabetic", "protein", "high", "low",
    "water", "daily", "morning", "night", "continue",
}


def build_splits_and_lexicon(seed: int = 42) -> None:
    rng = random.Random(seed)
    with open(TRAIN_LABEL_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Canonical casing map across Train_Label.csv
    surface_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    by_norm: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        img = r["Images"].strip()
        txt = r["Text"].strip()
        norm = normalize_med(txt)
        surface_counts[norm][txt] += 1
        by_norm[norm].append({"filename": img, "raw_text": txt, "norm_text": norm})

    canon_map = {
        norm: cnt.most_common(1)[0][0]
        for norm, cnt in surface_counts.items()
    }

    # Build valid medicine lexicon (excluding generic non-medicine prescription headers)
    valid_meds = sorted(
        [canon_map[n] for n in by_norm if n not in NON_MEDICINE_TOKENS],
        key=lambda s: s.lower(),
    )
    all_labels = sorted([canon_map[n] for n in by_norm], key=lambda s: s.lower())

    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    (CONFIGS_DIR / "train_lexicon.txt").write_text("\n".join(valid_meds) + "\n", encoding="utf-8")
    (CONFIGS_DIR / "all_train_labels_lexicon.txt").write_text(
        "\n".join(all_labels) + "\n", encoding="utf-8"
    )

    # Separate non-drug labels vs drug labels
    drug_norms = sorted([n for n in by_norm if n not in NON_MEDICINE_TOKENS])
    non_drug_norms = sorted([n for n in by_norm if n in NON_MEDICINE_TOKENS])

    # 1. Select ~140 OOV zero-shot val images by holding out entire low-frequency medicine groups (count 1..3)
    oov_candidates = [n for n in drug_norms if 1 <= len(by_norm[n]) <= 3]
    rng.shuffle(oov_candidates)
    oov_heldout_norms = set()
    oov_val_rows = []
    for n in oov_candidates:
        if len(oov_val_rows) + len(by_norm[n]) <= 140:
            oov_heldout_norms.add(n)
            for item in by_norm[n]:
                oov_val_rows.append({**item, "canonical_text": canon_map[n], "stratum": "unseen_oov_med"})

    # 2. Stratified holdout (~15%) from remaining seen medicines (count >= 2 gets >=1 in val and >=1 in train)
    train_rows = []
    seen_val_rows = []
    for n in drug_norms:
        if n in oov_heldout_norms:
            continue
        items = list(by_norm[n])
        rng.shuffle(items)
        if len(items) == 1:
            train_rows.append({**items[0], "canonical_text": canon_map[n], "stratum": "seen_med"})
        else:
            n_val = max(1, int(round(len(items) * 0.15)))
            n_val = min(n_val, len(items) - 1)
            for item in items[:n_val]:
                seen_val_rows.append({**item, "canonical_text": canon_map[n], "stratum": "seen_med"})
            for item in items[n_val:]:
                train_rows.append({**item, "canonical_text": canon_map[n], "stratum": "seen_med"})

    # 3. Stratified 15% holdout from non-drug tokens so val faithfully mirrors full prescription distribution
    non_drug_val_rows = []
    for n in non_drug_norms:
        items = list(by_norm[n])
        rng.shuffle(items)
        if len(items) == 1:
            train_rows.append({**items[0], "canonical_text": canon_map[n], "stratum": "non_drug_token"})
        else:
            n_val = max(1, int(round(len(items) * 0.15)))
            n_val = min(n_val, len(items) - 1)
            for item in items[:n_val]:
                non_drug_val_rows.append({**item, "canonical_text": canon_map[n], "stratum": "non_drug_token"})
            for item in items[n_val:]:
                train_rows.append({**item, "canonical_text": canon_map[n], "stratum": "non_drug_token"})

    val_rows = seen_val_rows + oov_val_rows + non_drug_val_rows
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # Zero-overlap integrity check
    train_files = {r["filename"] for r in train_rows}
    val_files = {r["filename"] for r in val_rows}
    assert len(train_files & val_files) == 0, "Train/val image overlap detected!"
    assert len(train_rows) + len(val_rows) == len(rows), "Row count mismatch!"

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filename", "raw_text", "canonical_text", "stratum"]
    for out_path, subset in [(SPLITS_DIR / "train.csv", train_rows), (SPLITS_DIR / "val.csv", val_rows)]:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in subset:
                w.writerow({k: r[k] for k in fieldnames})

    strata_counts = collections.Counter(r["stratum"] for r in val_rows)
    print(f"Saved train.csv: {len(train_rows)} rows")
    print(f"Saved val.csv:   {len(val_rows)} rows -> strata: {dict(strata_counts)}")
    print(f"Saved train_lexicon.txt: {len(valid_meds)} valid medicines (excluded {len(all_labels)-len(valid_meds)} non-medicine tokens)")


if __name__ == "__main__":
    build_splits_and_lexicon()
