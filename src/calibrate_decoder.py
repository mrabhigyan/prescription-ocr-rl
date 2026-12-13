"""Pareto calibration of lexicon confidence & LASA margin thresholds on validation predictions."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

from src.lexicon import RiskCalibratedLexiconDecoder, force_snap_decode, load_lexicon
from src.metrics import evaluate_predictions

ROOT = Path(__file__).resolve().parent.parent
LEXICON_PATH = ROOT / "configs" / "train_lexicon.txt"
RESULTS_DIR = ROOT / "results"


def calibrate(raw_csv_path: Path, out_json_path: Path) -> dict:
    with open(raw_csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    targets = [r["target"] for r in rows]
    strata = [r["stratum"] for r in rows]
    raw_preds = [r["raw_pred"] for r in rows]
    confs = [float(r["confidence"]) for r in rows]
    lexicon = load_lexicon(LEXICON_PATH)

    raw_eval = evaluate_predictions(raw_preds, targets, lexicon, strata=strata, n_bootstrap=1000)
    force_preds = [force_snap_decode(p, lexicon) for p in raw_preds]
    force_eval = evaluate_predictions(force_preds, targets, lexicon, strata=strata, n_bootstrap=1000)

    grid_exact_conf = [0.25, 0.40, 0.55, 0.70]
    grid_fuzzy_conf = [0.45, 0.60, 0.75, 0.85]
    grid_sim = [0.75, 0.80, 0.85]
    grid_margin = [0.05, 0.08, 0.12, 0.16]

    pareto_points = []
    best_cfg = None
    best_utility = -1e9

    for ec, fc, sim, mar in itertools.product(
        grid_exact_conf, grid_fuzzy_conf, grid_sim, grid_margin
    ):
        if fc < ec:
            continue
        dec = RiskCalibratedLexiconDecoder(
            lexicon,
            min_exact_conf=ec,
            min_fuzzy_conf=fc,
            min_similarity=sim,
            min_margin=mar,
        )
        preds = [dec.decode(p, c).prediction for p, c in zip(raw_preds, confs)]
        m = evaluate_predictions(preds, targets, lexicon, strata=None, n_bootstrap=0)
        rec = {
            "min_exact_conf": ec,
            "min_fuzzy_conf": fc,
            "min_similarity": sim,
            "min_margin": mar,
            "canonical_acc": round(m["canonical_acc"], 5),
            "dangerous_sub_rate": round(m["dangerous_sub_rate"], 5),
            "safe_non_lexicon_rate": round(m["safe_non_lexicon_rate"], 5),
            "clinical_utility": round(m["clinical_utility"], 5),
        }
        pareto_points.append(rec)
        if m["clinical_utility"] > best_utility:
            best_utility = m["clinical_utility"]
            best_cfg = rec

    # Full bootstrap evaluation at best calibrated config
    best_dec = RiskCalibratedLexiconDecoder(
        lexicon,
        min_exact_conf=best_cfg["min_exact_conf"],
        min_fuzzy_conf=best_cfg["min_fuzzy_conf"],
        min_similarity=best_cfg["min_similarity"],
        min_margin=best_cfg["min_margin"],
    )
    best_preds = [best_dec.decode(p, c).prediction for p, c in zip(raw_preds, confs)]
    best_eval = evaluate_predictions(best_preds, targets, lexicon, strata=strata, n_bootstrap=1000)

    report = {
        "source_raw_csv": raw_csv_path.name,
        "best_thresholds": {
            k: best_cfg[k]
            for k in ["min_exact_conf", "min_fuzzy_conf", "min_similarity", "min_margin"]
        },
        "raw_decoding": raw_eval,
        "naive_force_snap": force_eval,
        "calibrated_decoding": best_eval,
        "grid_sweep": pareto_points,
    }
    out_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Best calibrated thresholds:", report["best_thresholds"])
    for label, ev in [
        ("Raw OCR output", raw_eval),
        ("Naive Force-Snap", force_eval),
        ("Risk-Calibrated", best_eval),
    ]:
        print(
            f"  {label:18s}: Acc={100*ev['canonical_acc']:5.2f}% | "
            f"DangerousSub={100*ev['dangerous_sub_rate']:5.2f}% | "
            f"PharmCatch={100*ev['pharmacist_catch_share_of_errors']:5.1f}% | "
            f"Utility={ev['clinical_utility']:+.4f}"
        )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_csv", required=True)
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "decoder_calibration.json"))
    args = ap.parse_args()
    calibrate(Path(args.raw_csv), Path(args.out_json))
