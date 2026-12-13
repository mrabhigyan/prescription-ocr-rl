"""Domain fine-tuning of TrOCR on handwritten medicine crops using LoRA (encoder + decoder).

Uses generic PeftModel (task_type=None) so VisionEncoderDecoderModel receives pixel_values
cleanly during both forward() and generate(), and saves a ~15-25 MB safetensors adapter
under checkpoints/ that ships directly inside the git repository for clean-env reproducibility.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from src.lexicon import RiskCalibratedLexiconDecoder, force_snap_decode, load_lexicon
from src.metrics import evaluate_predictions
from src.preprocess import crop_ink_bbox

TRAIN_CSV = ROOT / "data" / "splits" / "train.csv"
VAL_CSV = ROOT / "data" / "splits" / "val.csv"
IMG_DIR = ROOT / "Dataset" / "Train_Set"
LEXICON_PATH = ROOT / "configs" / "train_lexicon.txt"
RESULTS_DIR = ROOT / "results"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PrescriptionCropDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        processor: TrOCRProcessor,
        augment: bool = False,
        use_ink_crop: bool = True,
    ):
        self.rows = rows
        self.processor = processor
        self.augment = augment
        self.use_ink_crop = use_ink_crop

    def __len__(self) -> int:
        return len(self.rows)

    def _augment_pil(self, im: Image.Image) -> Image.Image:
        if random.random() < 0.5:
            angle = random.uniform(-5.0, 5.0)
            im = im.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255))
        if random.random() < 0.4:
            w, h = im.size
            scale_x = random.uniform(0.90, 1.15)
            im = im.resize((max(16, int(w * scale_x)), h), Image.Resampling.BILINEAR)
        if random.random() < 0.3:
            im = ImageEnhance.Contrast(im).enhance(random.uniform(0.8, 1.25))
        return im

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        im = Image.open(IMG_DIR / row["filename"]).convert("RGB")
        if self.use_ink_crop:
            im = crop_ink_bbox(im)
        if self.augment:
            im = self._augment_pil(im)
        pixel_values = self.processor(images=im, return_tensors="pt").pixel_values.squeeze(0)
        # Train on canonical_text so model learns consistent brand casing
        text = row["canonical_text"]
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=24,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels}


@torch.inference_mode()
def evaluate_val(
    peft_model: PeftModel,
    processor: TrOCRProcessor,
    val_rows: list[dict],
    lexicon: list[str],
    device: str,
    batch_size: int = 32,
    use_ink_crop: bool = True,
) -> tuple[dict, list[str], list[float]]:
    peft_model.eval()
    base = peft_model.base_model.model
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    preds, confs = [], []
    for start in range(0, len(val_rows), batch_size):
        batch = val_rows[start : start + batch_size]
        imgs = []
        for r in batch:
            im = Image.open(IMG_DIR / r["filename"]).convert("RGB")
            if use_ink_crop:
                im = crop_ink_bbox(im)
            imgs.append(im)
        pv = processor(images=imgs, return_tensors="pt").pixel_values.to(device, dtype=dtype)
        out = base.generate(
            pixel_values=pv,
            max_new_tokens=24,
            num_beams=1,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        trans = base.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        texts = processor.batch_decode(out.sequences, skip_special_tokens=True)
        pad_id = processor.tokenizer.pad_token_id
        eos_id = processor.tokenizer.eos_token_id
        gen_toks = out.sequences[:, 1:]
        for i, txt in enumerate(texts):
            toks = gen_toks[i]
            sc = trans[i]
            valid = (toks != pad_id) & (toks != eos_id)
            if valid.any():
                conf = float(np.clip(np.exp(float(sc[valid].float().mean().item())), 0.0, 1.0))
            else:
                conf = 0.0
            preds.append(txt.strip())
            confs.append(conf)

    targets = [r["canonical_text"] for r in val_rows]
    strata = [r["stratum"] for r in val_rows]
    cal_dec = RiskCalibratedLexiconDecoder(lexicon)
    cal_preds = [cal_dec.decode(p, c).prediction for p, c in zip(preds, confs)]
    force_preds = [force_snap_decode(p, lexicon) for p in preds]

    metrics = {
        "raw": evaluate_predictions(preds, targets, lexicon, strata=strata, n_bootstrap=200),
        "force_snap": evaluate_predictions(force_preds, targets, lexicon, strata=strata, n_bootstrap=200),
        "risk_calibrated": evaluate_predictions(cal_preds, targets, lexicon, strata=strata, n_bootstrap=200),
    }
    return metrics, preds, confs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="microsoft/trocr-large-handwritten")
    parser.add_argument("--out_dir", default=str(ROOT / "checkpoints" / "trocr_lora_best"))
    parser.add_argument("--tag", default="trocr_large_lora")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--no_ink_crop", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_ink_crop = not args.no_ink_crop

    with open(TRAIN_CSV, encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with open(VAL_CSV, encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))
    lexicon = load_lexicon(LEXICON_PATH)

    processor = TrOCRProcessor.from_pretrained(args.base_model)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    try:
        base_model = VisionEncoderDecoderModel.from_pretrained(
            args.base_model, torch_dtype=dtype, use_kernels=False
        )
    except TypeError:
        base_model = VisionEncoderDecoderModel.from_pretrained(args.base_model, torch_dtype=dtype)
    base_model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    base_model.config.pad_token_id = processor.tokenizer.pad_token_id
    base_model.config.eos_token_id = processor.tokenizer.sep_token_id
    base_model.config.vocab_size = base_model.config.decoder.vocab_size

    # Apply LoRA across both ViT vision encoder and RoBERTa causal text decoder
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "query", "key", "value", "dense",
            "q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2",
        ],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.to(device)
    trainable, total = model.get_nb_trainable_parameters()
    print(
        f"Training {args.tag} ({args.base_model}) on {device} | "
        f"trainable={trainable:,} / {total:,} ({100*trainable/total:.2f}%) | ink_crop={use_ink_crop}"
    )

    train_ds = PrescriptionCropDataset(train_rows, processor, augment=True, use_ink_crop=use_ink_crop)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(10, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    history = []
    best_utility = -1e9
    step = 0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        t_ep = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for b_idx, batch in enumerate(train_loader, start=1):
            pv = batch["pixel_values"].to(device, dtype=dtype)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
                outputs = model.base_model.model(pixel_values=pv, labels=labels)
                loss = outputs.loss / args.grad_accum
            loss.backward()
            running_loss += float(outputs.loss.item())

            if b_idx % args.grad_accum == 0 or b_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

            if epoch == 1 and b_idx in (20, 150, 300):
                print(
                    f"  [Epoch 1 warmup] batch {b_idx}/{len(train_loader)} ({time.perf_counter()-t_ep:.1f}s) loss={running_loss/b_idx:.4f}",
                    flush=True,
                )

        avg_loss = running_loss / max(1, len(train_loader))
        val_metrics, val_preds, val_confs = evaluate_val(
            model, processor, val_rows, lexicon, device, use_ink_crop=use_ink_crop
        )
        cal = val_metrics["risk_calibrated"]
        raw = val_metrics["raw"]
        ep_sec = time.perf_counter() - t_ep
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({ep_sec:.1f}s) | loss={avg_loss:.4f} | "
            f"RawAcc={100*raw['canonical_acc']:.2f}% | "
            f"CalAcc={100*cal['canonical_acc']:.2f}% | "
            f"DangerousSub={100*cal['dangerous_sub_rate']:.2f}% | "
            f"Utility={cal['clinical_utility']:+.3f}",
            flush=True,
        )

        rec = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "epoch_sec": round(ep_sec, 2),
            "raw_acc": raw["canonical_acc"],
            "cal_acc": cal["canonical_acc"],
            "cal_dangerous_sub": cal["dangerous_sub_rate"],
            "cal_utility": cal["clinical_utility"],
        }
        history.append(rec)

        if cal["clinical_utility"] > best_utility:
            best_utility = cal["clinical_utility"]
            model.save_pretrained(out_dir, safe_serialization=True)
            meta = {
                "base_model": args.base_model,
                "tag": args.tag,
                "best_epoch": epoch,
                "use_ink_crop": use_ink_crop,
                "lora_r": args.lora_r,
                "val_metrics": val_metrics,
            }
            (out_dir / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            with open(RESULTS_DIR / f"val_raw_{args.tag}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["filename", "target", "stratum", "raw_pred", "confidence"])
                for r, p, c in zip(val_rows, val_preds, val_confs):
                    w.writerow([r["filename"], r["canonical_text"], r["stratum"], p, f"{c:.6f}"])

    total_sec = time.perf_counter() - t_start
    (RESULTS_DIR / f"history_{args.tag}.json").write_text(
        json.dumps({"total_sec": round(total_sec, 1), "history": history}, indent=2),
        encoding="utf-8",
    )
    print(f"Done in {total_sec:.1f}s. Best val clinical utility: {best_utility:+.4f} saved to {out_dir}")


if __name__ == "__main__":
    main()
