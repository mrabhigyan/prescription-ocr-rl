import csv
import collections
import os
import re
from PIL import Image
import numpy as np

TRAIN_CSV = r"d:\bta\Dataset\Train_Label.csv"
TRAIN_DIR = r"d:\bta\Dataset\Train_Set"

rows = list(csv.DictReader(open(TRAIN_CSV, encoding="utf-8")))
texts = [r["Text"].strip() for r in rows]
lower_texts = [t.lower() for t in texts]

# Image resolution & ink bbox check on 300 samples
dims = collections.Counter()
aspect_ink = []
for r in rows[:300]:
    im = Image.open(os.path.join(TRAIN_DIR, r["Images"])).convert("L")
    dims[im.size] += 1
    arr = np.array(im)
    mask = arr < 200
    if mask.any():
        ys, xs = np.where(mask)
        h = ys.max() - ys.min() + 1
        w = xs.max() - xs.min() + 1
        aspect_ink.append(w / max(h, 1))

# Case variants (same lowercase, multiple casings)
case_map = collections.defaultdict(set)
for t in texts:
    case_map[t.lower()].add(t)
multi_case = {k: sorted(v) for k, v in case_map.items() if len(v) > 1}

# Non-drug / form words heuristic check
NON_DRUG_WORDS = {
    "tablet", "tab", "capsule", "cap", "injection", "inj", "syrup", "syp",
    "diet", "normal", "water", "drop", "drops", "cream", "ointment", "gel",
    "suspension", "inhaler", "daily", "morning", "night", "continue"
}
non_drug_rows = sum(1 for t in lower_texts if t in NON_DRUG_WORDS)

# Dosage/strength suffix presence (has digits)
with_digits = sum(1 for t in texts if re.search(r"\d", t))

# Base-name collision / LASA pairs (same base or edit distance <= 2 among unique lower names)
from rapidfuzz.distance import Levenshtein
uniq_lower = sorted(set(lower_texts))
lasa_pairs = 0
for i in range(len(uniq_lower)):
    a = uniq_lower[i]
    if len(a) < 4:
        continue
    for j in range(i + 1, len(uniq_lower)):
        b = uniq_lower[j]
        if len(b) < 4 or abs(len(a) - len(b)) > 2:
            continue
        if Levenshtein.distance(a, b) <= 2:
            lasa_pairs += 1

print("CUDA test via torch:")
import torch
print("  torch:", torch.__version__, "cuda:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print(f"Train rows: {len(rows)}")
print(f"Unique raw labels: {len(set(texts))} | Unique case-insensitive: {len(uniq_lower)}")
print(f"Labels with multiple casings: {len(multi_case)} (e.g. {list(multi_case.values())[:5]})")
print(f"Rows matching generic prescription/form words (Tablet, Diet, etc.): {non_drug_rows} ({100*non_drug_rows/len(rows):.1f}%)")
print(f"Rows containing dosage digits: {with_digits} ({100*with_digits/len(rows):.1f}%)")
print(f"Image dimensions (first 300): {dict(dims)}")
print(f"Ink bounding-box W/H median: {np.median(aspect_ink):.2f} (p10={np.percentile(aspect_ink,10):.2f}, p90={np.percentile(aspect_ink,90):.2f})")
print(f"Close look-alike label pairs (Levenshtein <= 2): {lasa_pairs}")
