"""Task 2 BONUS: Group Relative Policy Optimization (GRPO) fine-tuning on prescription OCR.

Starting from the supervised LoRA checkpoint, optimizes our hardened clinical reward (v3)
directly via online group rollouts (G=6 per image) + KL regularization against the frozen
SFT reference policy:

    L_GRPO(theta) = -E_{x, {y_i}~pi_old} [ (1/G) sum_i A_i * log pi_theta(y_i | x) ]
                    + beta * KL(pi_theta || pi_ref)

where A_i = (R_v3(y_i, y*) - mean(R)) / (std(R) + eps).
Skips zero-variance groups (Std(R) == 0) automatically for compute efficiency.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
from pathlib import Path
import random
import time

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".hf_cache"
if CACHE_DIR.exists():
    os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
from peft import PeftModel
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from src.finetune_trocr import evaluate_val, seed_everything
from src.lexicon import load_lexicon
from src.preprocess import crop_ink_bbox
from src.rl_env import PrescriptionOCREnv

TRAIN_CSV = ROOT / "data" / "splits" / "train.csv"
VAL_CSV = ROOT / "data" / "splits" / "val.csv"
IMG_DIR = ROOT / "Dataset" / "Train_Set"
LEXICON_PATH = ROOT / "configs" / "train_lexicon.txt"
RESULTS_DIR = ROOT / "results"


@torch.no_grad()
def compute_ref_token_logprobs(
    policy: PeftModel,
    pixel_values_rep: torch.Tensor,
    seq_ids: torch.Tensor,
    chunk_size: int = 4,
) -> list[torch.Tensor]:
    """Compute reference token log-probs using frozen 'ref' adapter (0 extra base-model VRAM)."""
    policy.set_adapter("ref")
    policy.eval()
    ref_chunks = []
    for start in range(0, seq_ids.shape[0], chunk_size):
        pv_c = pixel_values_rep[start : start + chunk_size]
        sq_c = seq_ids[start : start + chunk_size]
        out_ref = policy.base_model.model(pixel_values=pv_c, decoder_input_ids=sq_c[:, :-1])
        logp_ref_all = F.log_softmax(out_ref.logits.float(), dim=-1)
        tok_logp_ref = logp_ref_all.gather(-1, sq_c[:, 1:].unsqueeze(-1)).squeeze(-1)
        ref_chunks.append(tok_logp_ref)
    policy.set_adapter("default")
    return ref_chunks


def accumulate_grpo_step(
    policy: PeftModel,
    pixel_values_rep: torch.Tensor,
    seq_ids: torch.Tensor,
    advantages: torch.Tensor,
    kl_beta: float,
    pad_token_id: int,
    dtype: torch.dtype,
    device: str,
    chunk_size: int = 3,
) -> tuple[float, float]:
    """Per-chunk backward() so peak VRAM never exceeds 3 sequences (~3.4 GB total)."""
    n_total = seq_ids.shape[0]
    ref_chunks = compute_ref_token_logprobs(policy, pixel_values_rep, seq_ids, chunk_size=chunk_size)
    policy.train()

    total_pg = 0.0
    total_kl = 0.0
    for c_idx, start in enumerate(range(0, n_total, chunk_size)):
        end = min(n_total, start + chunk_size)
        pv_c = pixel_values_rep[start:end]
        sq_c = seq_ids[start:end]
        adv_c = advantages[start:end]
        tok_logp_ref = ref_chunks[c_idx]

        dec_in = sq_c[:, :-1]
        targets = sq_c[:, 1:]
        mask = (targets != pad_token_id).float()
        tok_counts = mask.sum(dim=1).clamp(min=1.0)

        with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
            out_pi = policy.base_model.model(pixel_values=pv_c, decoder_input_ids=dec_in)
            logp_pi_all = F.log_softmax(out_pi.logits.float(), dim=-1)
            tok_logp_pi = logp_pi_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

            diff = tok_logp_ref - tok_logp_pi
            tok_kl = torch.exp(diff.clamp(max=10.0)) - diff - 1.0

            seq_logp = (tok_logp_pi * mask).sum(dim=1) / tok_counts
            seq_kl = (tok_kl * mask).sum(dim=1) / tok_counts

            weight = float(end - start) / float(n_total)
            pg_loss_c = -(adv_c * seq_logp).mean() * weight
            kl_loss_c = kl_beta * seq_kl.mean() * weight
            loss_c = pg_loss_c + kl_loss_c

        loss_c.backward()
        total_pg += float(pg_loss_c.item())
        total_kl += float(seq_kl.mean().item()) * weight

    return total_pg, total_kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="microsoft/trocr-large-handwritten")
    ap.add_argument("--sft_adapter", default=str(ROOT / "checkpoints" / "trocr_lora_best"))
    ap.add_argument("--out_dir", default=str(ROOT / "checkpoints" / "trocr_grpo_best"))
    ap.add_argument("--steps", type=int, default=90)
    ap.add_argument("--prompts_per_step", type=int, default=2)
    ap.add_argument("--group_size", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.90)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl_beta", type=float, default=0.04)
    ap.add_argument("--eval_every", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    with open(TRAIN_CSV, encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with open(VAL_CSV, encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))
    lexicon = load_lexicon(LEXICON_PATH)
    env = PrescriptionOCREnv(train_rows, IMG_DIR, lexicon, reward_version="v3")

    processor = TrOCRProcessor.from_pretrained(args.base_model)
    try:
        base_pi = VisionEncoderDecoderModel.from_pretrained(
            args.base_model, torch_dtype=dtype, use_kernels=False
        )
    except TypeError:
        base_pi = VisionEncoderDecoderModel.from_pretrained(args.base_model, torch_dtype=dtype)
    policy = PeftModel.from_pretrained(base_pi, args.sft_adapter, adapter_name="default", is_trainable=True)
    policy.load_adapter(args.sft_adapter, adapter_name="ref", is_trainable=False)
    policy.set_adapter("default")
    policy.to(device)

    meta_file = Path(args.sft_adapter) / "training_meta.json"
    if meta_file.exists():
        pre_metrics = json.loads(meta_file.read_text(encoding="utf-8"))["val_metrics"]
    else:
        print("Evaluating pre-GRPO (SFT) baseline on val...", flush=True)
        pre_metrics, _, _ = evaluate_val(policy, processor, val_rows, lexicon, device)
    pre_raw = pre_metrics["raw"]
    pre_cal = pre_metrics["risk_calibrated"]
    print(
        f"Pre-GRPO  | RawAcc={100*pre_raw['canonical_acc']:.2f}% RawDangSub={100*pre_raw['dangerous_sub_rate']:.2f}% RawUtil={pre_raw['clinical_utility']:+.4f} | "
        f"CalAcc={100*pre_cal['canonical_acc']:.2f}% CalDangSub={100*pre_cal['dangerous_sub_rate']:.2f}% CalUtil={pre_cal['clinical_utility']:+.4f}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0
    )

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_util = max(pre_raw["clinical_utility"], pre_cal["clinical_utility"])
    # Save initial copy so out_dir is always populated
    policy.save_pretrained(out_dir, selected_adapters=["default"], safe_serialization=True)

    logs = []
    t0 = time.perf_counter()
    active_groups_total = 0

    for step in range(1, args.steps + 1):
        batch_rows = rng.sample(train_rows, k=args.prompts_per_step)
        imgs = [crop_ink_bbox(Image.open(IMG_DIR / r["filename"]).convert("RGB")) for r in batch_rows]
        pv = processor(images=imgs, return_tensors="pt").pixel_values.to(device, dtype=dtype)

        # Rollout G completions per prompt under current policy
        policy.eval()
        with torch.no_grad():
            seq_ids = policy.base_model.model.generate(
                pixel_values=pv,
                max_new_tokens=22,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                num_return_sequences=args.group_size,
            )
        texts = [t.strip() for t in processor.batch_decode(seq_ids, skip_special_tokens=True)]

        # Score each group with v3 clinical reward
        adv_list = []
        rew_list = []
        keep_indices = []
        for i, r in enumerate(batch_rows):
            cands = texts[i * args.group_size : (i + 1) * args.group_size]
            grp = env.score_group(r["canonical_text"], cands)
            rew_list.extend(grp["rewards"])
            if grp["has_learning_signal"]:
                active_groups_total += 1
                for j, a in enumerate(grp["advantages"]):
                    keep_indices.append(i * args.group_size + j)
                    adv_list.append(a)

        if keep_indices:
            optimizer.zero_grad(set_to_none=True)

            pv_rep = pv.repeat_interleave(args.group_size, dim=0)[keep_indices]
            seq_active = seq_ids[keep_indices]
            adv_tensor = torch.tensor(adv_list, device=device, dtype=torch.float32)

            pg_val, kl_val = accumulate_grpo_step(
                policy=policy,
                pixel_values_rep=pv_rep,
                seq_ids=seq_active,
                advantages=adv_tensor,
                kl_beta=args.kl_beta,
                pad_token_id=processor.tokenizer.pad_token_id,
                dtype=dtype,
                device=device,
                chunk_size=3,
            )
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            if device == "cuda":
                torch.cuda.empty_cache()
        else:
            pg_val, kl_val = 0.0, 0.0

        rec = {
            "step": step,
            "mean_rollout_reward": round(float(np.mean(rew_list)), 4),
            "pg_loss": round(pg_val, 4),
            "kl": round(kl_val, 4),
            "active_completions": len(keep_indices),
        }

        if step % 10 == 0:
            print(
                f"  [GRPO step {step:03d}] rollout_rew={rec['mean_rollout_reward']:+.3f} kl={rec['kl']:.4f} active_seqs={len(keep_indices)}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            val_m, val_preds, val_confs = evaluate_val(policy, processor, val_rows, lexicon, device)
            v_raw = val_m["raw"]
            v_cal = val_m["risk_calibrated"]
            rec["val_raw_acc"] = v_raw["canonical_acc"]
            rec["val_raw_dang_sub"] = v_raw["dangerous_sub_rate"]
            rec["val_raw_utility"] = v_raw["clinical_utility"]
            rec["val_cal_acc"] = v_cal["canonical_acc"]
            rec["val_cal_dang_sub"] = v_cal["dangerous_sub_rate"]
            rec["val_cal_utility"] = v_cal["clinical_utility"]
            print(
                f"Step {step:03d}/{args.steps:03d} | RollRew={rec['mean_rollout_reward']:+.3f} KL={rec['kl']:.4f} | "
                f"RawAcc={100*v_raw['canonical_acc']:.2f}% RawDang={100*v_raw['dangerous_sub_rate']:.2f}% RawUtil={v_raw['clinical_utility']:+.4f} | "
                f"CalAcc={100*v_cal['canonical_acc']:.2f}% CalDang={100*v_cal['dangerous_sub_rate']:.2f}% CalUtil={v_cal['clinical_utility']:+.4f}",
                flush=True,
            )
            if v_cal["clinical_utility"] >= best_util:
                best_util = v_cal["clinical_utility"]
                policy.save_pretrained(out_dir, selected_adapters=["default"], safe_serialization=True)
                (out_dir / "grpo_meta.json").write_text(
                    json.dumps(
                        {
                            "base_model": args.base_model,
                            "step": step,
                            "pre_grpo": pre_metrics,
                            "post_grpo": val_m,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                with open(RESULTS_DIR / "val_raw_trocr_grpo.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["filename", "target", "stratum", "raw_pred", "confidence"])
                    for r, p, c in zip(val_rows, val_preds, val_confs):
                        w.writerow([r["filename"], r["canonical_text"], r["stratum"], p, f"{c:.6f}"])

        logs.append(rec)

    elapsed = time.perf_counter() - t0
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "grpo_training_log.json").write_text(
        json.dumps(
            {
                "elapsed_sec": round(elapsed, 1),
                "active_groups_total": active_groups_total,
                "pre_grpo": pre_metrics,
                "logs": logs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"GRPO bonus run completed in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
