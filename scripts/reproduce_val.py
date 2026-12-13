"""Verify predict.py end-to-end on the held-out 856-image validation split."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lexicon import load_lexicon
from src.metrics import evaluate_predictions
VAL_CSV = ROOT / "data" / "splits" / "val.csv"
TRAIN_IMG_DIR = ROOT / "Dataset" / "Train_Set"
LEXICON_PATH = ROOT / "configs" / "train_lexicon.txt"
RESULTS_DIR = ROOT / "results"


def main() -> None:
    with open(VAL_CSV, encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        val_img_dir = tmp_path / "val_images"
        val_img_dir.mkdir(parents=True, exist_ok=True)
        for r in val_rows:
            shutil.copy2(TRAIN_IMG_DIR / r["filename"], val_img_dir / r["filename"])

        out_csv = tmp_path / "val_preds.csv"
        cmd = [
            sys.executable,
            str(ROOT / "predict.py"),
            "--images",
            str(val_img_dir),
            "--lexicon",
            str(LEXICON_PATH),
            "--out",
            str(out_csv),
        ]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

        pred_map = {}
        with open(out_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == ["filename", "prediction"], f"Bad columns: {reader.fieldnames}"
            for row in reader:
                pred_map[row["filename"]] = row["prediction"]

    assert len(pred_map) == len(val_rows), f"Expected {len(val_rows)} rows, got {len(pred_map)}"
    preds = [pred_map[r["filename"]] for r in val_rows]
    targets = [r["canonical_text"] for r in val_rows]
    strata = [r["stratum"] for r in val_rows]
    lexicon = load_lexicon(LEXICON_PATH)

    metrics = evaluate_predictions(preds, targets, lexicon, strata=strata, n_bootstrap=1000)
    (RESULTS_DIR / "final_predict_py_val_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(
        f"Verified predict.py on val (N={metrics['n']}): "
        f"CanonicalAcc={100*metrics['canonical_acc']:.2f}% "
        f"(95% CI [{100*metrics['ci95']['canonical_acc'][0]:.2f}%, {100*metrics['ci95']['canonical_acc'][1]:.2f}%]) | "
        f"StrictAcc={100*metrics['strict_exact_acc']:.2f}% | "
        f"CER={100*metrics['cer']:.2f}% | "
        f"DangerousSub={100*metrics['dangerous_sub_rate']:.2f}% | "
        f"PharmCatch={100*metrics['pharmacist_catch_share_of_errors']:.1f}% | "
        f"Utility={metrics['clinical_utility']:+.4f}"
    )


if __name__ == "__main__":
    main()
