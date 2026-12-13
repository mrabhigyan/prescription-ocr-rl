"""Task 1 benchmark across open-weight OCR, HTR, and VLM model families.

Evaluates on data/splits/val.csv (856 images across seen_med, unseen_oov_med, non_drug_token)
and logs raw predictions, geometric-mean token confidences, inference latency, and
3 decoding strategies (Raw, Naive Force-Snap, Risk-Calibrated Lexicon Decoder).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".hf_cache"
if CACHE_DIR.exists():
    os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
from PIL import Image
import torch
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)

from src.lexicon import RiskCalibratedLexiconDecoder, force_snap_decode, load_lexicon
from src.metrics import evaluate_predictions
from src.preprocess import crop_ink_bbox

VAL_CSV = ROOT / "data" / "splits" / "val.csv"
TRAIN_IMG_DIR = ROOT / "Dataset" / "Train_Set"
LEXICON_PATH = ROOT / "configs" / "train_lexicon.txt"
RESULTS_DIR = ROOT / "results"


def load_val_rows() -> List[dict]:
    with open(VAL_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_easyocr(val_rows: List[dict], device: str) -> Tuple[List[str], List[float], float]:
    import easyocr

    easy_dir = CACHE_DIR / "easyocr"
    reader = easyocr.Reader(
        ["en"],
        gpu=(device == "cuda"),
        model_storage_directory=str(easy_dir) if easy_dir.exists() else None,
        user_network_directory=str(easy_dir / "user_network") if easy_dir.exists() else None,
        download_enabled=not easy_dir.exists(),
        verbose=False,
    )
    preds, confs = [], []
    t0 = time.perf_counter()
    for row in val_rows:
        im = Image.open(TRAIN_IMG_DIR / row["filename"])
        im = crop_ink_bbox(im, unstretch_ratio=1.35)
        res = reader.readtext(np.array(im), detail=1)
        if not res:
            preds.append("")
            confs.append(0.0)
        else:
            res_sorted = sorted(res, key=lambda item: item[0][0][0])
            text = " ".join(r[1].strip() for r in res_sorted if r[1].strip())
            conf = float(np.mean([r[2] for r in res_sorted]))
            preds.append(text)
            confs.append(conf)
    elapsed = time.perf_counter() - t0
    return preds, confs, elapsed


@torch.inference_mode()
def run_trocr(
    repo_or_path: str,
    val_rows: List[dict],
    device: str,
    batch_size: int = 32,
    use_ink_crop: bool = True,
    peft_adapter: str | None = None,
) -> Tuple[List[str], List[float], float]:
    processor = TrOCRProcessor.from_pretrained(repo_or_path)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = VisionEncoderDecoderModel.from_pretrained(repo_or_path, torch_dtype=dtype)
    if peft_adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, peft_adapter)
    model.to(device).eval()

    preds, confs = [], []
    t0 = time.perf_counter()
    for start in range(0, len(val_rows), batch_size):
        batch = val_rows[start : start + batch_size]
        imgs = []
        for r in batch:
            im = Image.open(TRAIN_IMG_DIR / r["filename"]).convert("RGB")
            if use_ink_crop:
                im = crop_ink_bbox(im)
            imgs.append(im)

        pixel_values = processor(images=imgs, return_tensors="pt").pixel_values.to(
            device, dtype=dtype
        )
        out = model.generate(
            pixel_values,
            max_new_tokens=24,
            num_beams=1,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        trans_scores = model.compute_transition_scores(
            out.sequences, out.scores, normalize_logits=True
        )
        texts = processor.batch_decode(out.sequences, skip_special_tokens=True)
        pad_id = processor.tokenizer.pad_token_id
        eos_id = processor.tokenizer.eos_token_id

        generated_tokens = out.sequences[:, 1:]  # strip decoder_start_token_id
        for i, txt in enumerate(texts):
            toks = generated_tokens[i]
            sc = trans_scores[i]
            valid_mask = (toks != pad_id) & (toks != eos_id)
            if valid_mask.any():
                mean_lp = float(sc[valid_mask].float().mean().item())
                conf = float(np.clip(np.exp(mean_lp), 0.0, 1.0))
            else:
                conf = 0.0
            preds.append(txt.strip())
            confs.append(conf)

    elapsed = time.perf_counter() - t0
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return preds, confs, elapsed


@torch.inference_mode()
def run_qwen_vl(
    val_rows: List[dict],
    device: str,
    batch_size: int = 4,
) -> Tuple[List[str], List[float], float]:
    repo = "Qwen/Qwen2.5-VL-3B-Instruct"
    processor = AutoProcessor.from_pretrained(repo)
    processor.tokenizer.padding_side = "left"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        repo,
        torch_dtype=dtype,
        device_map="cuda:0" if device == "cuda" else "cpu",
        use_kernels=False,
    ).eval()

    prompt_text = (
        "Read the handwritten medicine name in this prescription crop. "
        "Output ONLY the exact medicine name (and dosage if present), with no extra words."
    )

    preds, confs = [], []
    t0 = time.perf_counter()
    for start in range(0, len(val_rows), batch_size):
        batch = val_rows[start : start + batch_size]
        imgs = []
        texts_prompt = []
        for r in batch:
            im = Image.open(TRAIN_IMG_DIR / r["filename"]).convert("RGB")
            im = crop_ink_bbox(im, unstretch_ratio=1.35)
            im.thumbnail((336, 224), Image.Resampling.BICUBIC)
            imgs.append(im)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            texts_prompt.append(
                processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            )

        inputs = processor(
            text=texts_prompt,
            images=imgs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        prompt_len = inputs.input_ids.shape[1]
        out = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        gen_ids = out.sequences[:, prompt_len:]
        trans_scores = model.compute_transition_scores(
            out.sequences, out.scores, normalize_logits=True
        )
        decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)
        pad_id = processor.tokenizer.pad_token_id
        eos_id = processor.tokenizer.eos_token_id

        for i, txt in enumerate(decoded):
            toks = gen_ids[i]
            sc = trans_scores[i]
            valid = (toks != pad_id) & (toks != eos_id)
            if valid.any():
                mean_lp = float(sc[valid].float().mean().item())
                conf = float(np.clip(np.exp(mean_lp), 0.0, 1.0))
            else:
                conf = 0.0
            clean = txt.strip().splitlines()[0].strip().strip("\"'`.") if txt.strip() else ""
            preds.append(clean)
            confs.append(conf)
        if (start // batch_size) % 25 == 0:
            print(f"  Qwen2.5-VL progress: {len(preds)}/{len(val_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    elapsed = time.perf_counter() - t0
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return preds, confs, elapsed


def save_and_score_model(
    name: str,
    val_rows: List[dict],
    raw_preds: List[str],
    confs: List[float],
    elapsed_sec: float,
    lexicon: List[str],
) -> Dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_csv = RESULTS_DIR / f"val_raw_{name}.csv"
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "target", "stratum", "raw_pred", "confidence"])
        for r, p, c in zip(val_rows, raw_preds, confs):
            w.writerow([r["filename"], r["canonical_text"], r["stratum"], p, f"{c:.6f}"])

    targets = [r["canonical_text"] for r in val_rows]
    strata = [r["stratum"] for r in val_rows]

    force_preds = [force_snap_decode(p, lexicon) for p in raw_preds]
    cal_decoder = RiskCalibratedLexiconDecoder(lexicon)
    cal_preds = [cal_decoder.decode(p, c).prediction for p, c in zip(raw_preds, confs)]

    summary = {
        "model": name,
        "elapsed_sec": round(elapsed_sec, 2),
        "ms_per_image": round(1000.0 * elapsed_sec / len(val_rows), 2),
        "mean_confidence": round(float(np.mean(confs)), 4),
        "modes": {
            "raw": evaluate_predictions(raw_preds, targets, lexicon, strata=strata),
            "force_snap": evaluate_predictions(force_preds, targets, lexicon, strata=strata),
            "risk_calibrated": evaluate_predictions(cal_preds, targets, lexicon, strata=strata),
        },
    }
    with open(RESULTS_DIR / f"metrics_{name}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    for mode_name, m in summary["modes"].items():
        print(
            f"[{name:14s} | {mode_name:15s}] "
            f"Acc={100*m['canonical_acc']:5.2f}% | "
            f"CER={100*m['cer']:5.2f}% | "
            f"DangerousSub={100*m['dangerous_sub_rate']:5.2f}% | "
            f"PharmCatch={100*m['pharmacist_catch_share_of_errors']:5.1f}% | "
            f"Utility={m['clinical_utility']:+.3f}"
        )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["easyocr", "trocr_base", "trocr_large", "qwen25_vl_3b"],
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Benchmarking on device={device} ({len(load_val_rows())} val images)...")
    val_rows = load_val_rows()
    lexicon = load_lexicon(LEXICON_PATH)

    all_summaries = {}
    for m in args.models:
        print(f"\n--- Running {m} ---")
        if m == "easyocr":
            preds, confs, dt = run_easyocr(val_rows, device)
        elif m == "trocr_base":
            preds, confs, dt = run_trocr("microsoft/trocr-base-handwritten", val_rows, device)
        elif m == "trocr_large":
            preds, confs, dt = run_trocr("microsoft/trocr-large-handwritten", val_rows, device, batch_size=16)
        elif m == "qwen25_vl_3b":
            preds, confs, dt = run_qwen_vl(val_rows, device, batch_size=4)
        else:
            raise ValueError(f"Unknown model {m}")
        all_summaries[m] = save_and_score_model(m, val_rows, preds, confs, dt, lexicon)

    out_path = RESULTS_DIR / "benchmark_zero_shot.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        existing.update(all_summaries)
        all_summaries = existing
    out_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"\nSaved combined zero-shot benchmark to {out_path}")


if __name__ == "__main__":
    main()
