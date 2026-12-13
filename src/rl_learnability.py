"""Task 2 Pre-GPU Learnability Proof: Does RL have signal to learn from on this model & data?

Samples G=8 stochastic rollouts per validation image from the chosen model and measures:
1. Effective GRPO Gradient Support: % of prompts with non-zero within-group reward std (Std(R) > 0)
2. Greedy vs Best-of-8 (Oracle@8) gap in Exact Accuracy, Silent Drug Substitution Rate, and v3 Reward
3. Safety-Flip Headroom: % of greedy silent-substitution errors where the model's own G=8 sample set
   already contains either the exact right medicine or a safe non-lexicon/abstention alternative.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".hf_cache"
if CACHE_DIR.exists():
    os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
from peft import PeftModel
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from src.lexicon import load_lexicon, normalize_med
from src.metrics import classify_clinical_outcome
from src.preprocess import crop_ink_bbox
from src.rl_env import PrescriptionOCREnv

VAL_CSV = ROOT / "data" / "splits" / "val.csv"
IMG_DIR = ROOT / "Dataset" / "Train_Set"
LEXICON_PATH = ROOT / "configs" / "train_lexicon.txt"
RESULTS_DIR = ROOT / "results"


@torch.inference_mode()
def measure_learnability(
    base_model_name: str,
    adapter_dir: str | None,
    group_size: int = 8,
    temperature: float = 0.85,
    batch_size: int = 4,
    max_samples: int = 856,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    with open(VAL_CSV, encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))[:max_samples]
    lexicon = load_lexicon(LEXICON_PATH)
    lex_norm_set = {normalize_med(x) for x in lexicon if normalize_med(x)}
    env = PrescriptionOCREnv(val_rows, IMG_DIR, lexicon, reward_version="v3")

    processor = TrOCRProcessor.from_pretrained(base_model_name)
    try:
        model = VisionEncoderDecoderModel.from_pretrained(
            base_model_name, torch_dtype=dtype, use_kernels=False
        )
    except TypeError:
        model = VisionEncoderDecoderModel.from_pretrained(base_model_name, torch_dtype=dtype)
    if adapter_dir and Path(adapter_dir).exists():
        model = PeftModel.from_pretrained(model, adapter_dir)
        gen_model = model.base_model.model
    else:
        gen_model = model
    model.to(device).eval()

    greedy_rewards = []
    oracle_rewards = []
    mean_group_rewards = []
    group_stds = []
    unique_counts = []

    greedy_exact = 0
    oracle_exact = 0
    greedy_dang_sub = 0
    dang_sub_recoverable_exact = 0
    dang_sub_recoverable_safe = 0
    dead_all_wrong = 0
    saturated_all_exact = 0

    examples_with_signal = []

    for start in range(0, len(val_rows), batch_size):
        batch = val_rows[start : start + batch_size]
        imgs = [crop_ink_bbox(Image.open(IMG_DIR / r["filename"]).convert("RGB")) for r in batch]
        pv = processor(images=imgs, return_tensors="pt").pixel_values.to(device, dtype=dtype)

        # 1. Greedy prediction (pass@1)
        g_ids = gen_model.generate(
            pixel_values=pv,
            max_new_tokens=24,
            num_beams=1,
            do_sample=False,
        )
        g_texts = [t.strip() for t in processor.batch_decode(g_ids, skip_special_tokens=True)]

        # 2. Group of G stochastic rollouts per image
        s_ids = gen_model.generate(
            pixel_values=pv,
            max_new_tokens=24,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            num_return_sequences=group_size,
        )
        s_texts = [t.strip() for t in processor.batch_decode(s_ids, skip_special_tokens=True)]
        if (start // batch_size) % 40 == 0:
            print(f"  Learnability rollout progress: {start}/{len(val_rows)}", flush=True)

        for i, row in enumerate(batch):
            target = row["canonical_text"]
            g_pred = g_texts[i]
            cands = s_texts[i * group_size : (i + 1) * group_size]

            g_rew, _ = env.compute_reward(g_pred, target)
            grp = env.score_group(target, cands)

            greedy_rewards.append(g_rew)
            oracle_rewards.append(grp["max_reward"])
            mean_group_rewards.append(grp["mean_reward"])
            group_stds.append(grp["std_reward"])
            uniq = len(set(normalize_med(c) for c in cands))
            unique_counts.append(uniq)

            g_out = classify_clinical_outcome(g_pred, target, lex_norm_set)
            c_outs = [classify_clinical_outcome(c, target, lex_norm_set) for c in cands]

            if g_out == "correct_exact":
                greedy_exact += 1
            if "correct_exact" in c_outs:
                oracle_exact += 1
            if all(o == "correct_exact" for o in c_outs):
                saturated_all_exact += 1
            elif grp["std_reward"] < 1e-4:
                dead_all_wrong += 1

            if g_out == "dangerous_drug_sub":
                greedy_dang_sub += 1
                if "correct_exact" in c_outs:
                    dang_sub_recoverable_exact += 1
                if any(o in ("correct_exact", "safe_non_lexicon") for o in c_outs):
                    dang_sub_recoverable_safe += 1

            if grp["std_reward"] > 0.4 and len(examples_with_signal) < 12:
                examples_with_signal.append(
                    {
                        "filename": row["filename"],
                        "target": target,
                        "greedy": g_pred,
                        "greedy_outcome": g_out,
                        "samples": cands,
                        "rewards": [round(x, 3) for x in grp["rewards"]],
                        "std_reward": round(grp["std_reward"], 3),
                    }
                )

    n = len(val_rows)
    nonzero_var_frac = float(np.mean([s >= 1e-4 for s in group_stds]))
    summary = {
        "n_val": n,
        "group_size_G": group_size,
        "temperature": temperature,
        "base_model": base_model_name,
        "adapter_dir": adapter_dir,
        "nonzero_reward_variance_pct": round(100.0 * nonzero_var_frac, 2),
        "saturated_all_correct_pct": round(100.0 * saturated_all_exact / n, 2),
        "dead_zero_variance_wrong_pct": round(100.0 * dead_all_wrong / n, 2),
        "mean_unique_completions_per_group": round(float(np.mean(unique_counts)), 2),
        "mean_within_group_reward_std": round(float(np.mean(group_stds)), 4),
        "greedy_exact_acc_pct": round(100.0 * greedy_exact / n, 2),
        "oracle_pass_at_G_exact_acc_pct": round(100.0 * oracle_exact / n, 2),
        "exact_acc_headroom_pct": round(100.0 * (oracle_exact - greedy_exact) / n, 2),
        "greedy_v3_reward": round(float(np.mean(greedy_rewards)), 4),
        "oracle_pass_at_G_v3_reward": round(float(np.mean(oracle_rewards)), 4),
        "greedy_dangerous_sub_count": greedy_dang_sub,
        "greedy_dangerous_sub_pct": round(100.0 * greedy_dang_sub / n, 2),
        "dangerous_subs_recoverable_to_exact_in_G": dang_sub_recoverable_exact,
        "dangerous_subs_recoverable_to_safe_in_G": dang_sub_recoverable_safe,
        "sample_high_variance_groups": examples_with_signal,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "rl_learnability.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Pre-GPU RL Learnability Diagnostics ===")
    print(f"Prompts with non-zero GRPO gradient (Std(R) > 0): {summary['nonzero_reward_variance_pct']:.1f}%")
    print(f"  - Saturated (all {group_size}/{group_size} exact): {summary['saturated_all_correct_pct']:.1f}%")
    print(f"  - Dead (0 variance & wrong):               {summary['dead_zero_variance_wrong_pct']:.1f}%")
    print(f"Greedy Exact Acc -> Pass@{group_size} Oracle Acc:  {summary['greedy_exact_acc_pct']:.2f}% -> {summary['oracle_pass_at_G_exact_acc_pct']:.2f}% (+{summary['exact_acc_headroom_pct']:.2f} pp)")
    print(f"Greedy v3 Reward -> Pass@{group_size} Oracle Rew:  {summary['greedy_v3_reward']:+.4f} -> {summary['oracle_pass_at_G_v3_reward']:+.4f}")
    print(
        f"Greedy Silent Drug Substitutions ({greedy_dang_sub}): "
        f"{dang_sub_recoverable_exact} already contain EXACT answer in G={group_size}, "
        f"{dang_sub_recoverable_safe} contain a safe/exact alternative!"
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="microsoft/trocr-large-handwritten")
    ap.add_argument("--adapter_dir", default=str(ROOT / "checkpoints" / "trocr_lora_best"))
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.85)
    args = ap.parse_args()
    measure_learnability(args.base_model, args.adapter_dir, args.group_size, args.temperature)
