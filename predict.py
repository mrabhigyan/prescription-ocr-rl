"""CLI inference entrypoint for handwritten medicine name recognition.

Exact required interface:
    python predict.py --images <DIR> --lexicon <FILE> --out preds.csv

Writes a deterministic CSV with header `filename,prediction`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LOCAL_CACHE = ROOT / ".hf_cache"
if LOCAL_CACHE.exists():
    os.environ["HF_HOME"] = str(LOCAL_CACHE)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from peft import PeftModel
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from src.lexicon import RiskCalibratedLexiconDecoder, load_lexicon
from src.preprocess import crop_ink_bbox

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_CONFIG_PATH = ROOT / "configs" / "selected_model.json"


def select_device_and_dtype() -> tuple[str, torch.dtype]:
    # Use float32 universally (~2.2 GB VRAM) to prevent fp16 overflow on Turing T4 GPUs
    # and guarantee identical numerical behavior across T4, Ampere/Blackwell GPUs, and CPU.
    if torch.cuda.is_available():
        return "cuda", torch.float32
    return "cpu", torch.float32


@torch.inference_mode()
def run_inference(
    images_dir: Path,
    lexicon_file: Path,
    out_csv: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
    batch_size: int = 32,
) -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    if not images_dir.exists() or not images_dir.is_dir():
        raise FileNotFoundError(f"--images directory not found: {images_dir}")

    lexicon = load_lexicon(lexicon_file)

    if config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        cfg = {
            "base_model": "microsoft/trocr-large-handwritten",
            "adapter_dir": "checkpoints/best_adapter",
            "use_ink_crop": True,
            "decoder": {
                "min_exact_conf": 0.40,
                "min_fuzzy_conf": 0.60,
                "min_similarity": 0.80,
                "min_margin": 0.08,
            },
        }

    base_model_id = cfg["base_model"]
    adapter_rel = cfg.get("adapter_dir", "")
    adapter_path = (ROOT / adapter_rel) if adapter_rel else None
    use_ink_crop = bool(cfg.get("use_ink_crop", True))
    dec_cfg = cfg.get("decoder", {})

    decoder = RiskCalibratedLexiconDecoder(
        lexicon,
        min_exact_conf=float(dec_cfg.get("min_exact_conf", 0.40)),
        min_fuzzy_conf=float(dec_cfg.get("min_fuzzy_conf", 0.60)),
        min_similarity=float(dec_cfg.get("min_similarity", 0.80)),
        min_margin=float(dec_cfg.get("min_margin", 0.08)),
    )

    image_paths = sorted(
        [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: p.name,
    )

    device, dtype = select_device_and_dtype()
    processor = TrOCRProcessor.from_pretrained(base_model_id)
    try:
        base_model = VisionEncoderDecoderModel.from_pretrained(
            base_model_id, torch_dtype=dtype, use_kernels=False
        )
    except TypeError:
        base_model = VisionEncoderDecoderModel.from_pretrained(base_model_id, torch_dtype=dtype)

    if adapter_path is not None and adapter_path.exists():
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
        peft_model.to(device).eval()
        gen_model = peft_model.base_model.model
    else:
        base_model.to(device).eval()
        gen_model = base_model

    rows_out: list[tuple[str, str]] = []
    pad_id = processor.tokenizer.pad_token_id
    eos_id = processor.tokenizer.eos_token_id

    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        imgs = []
        for p in batch_paths:
            im = Image.open(p).convert("RGB")
            if use_ink_crop:
                im = crop_ink_bbox(im)
            imgs.append(im)

        pixel_values = processor(images=imgs, return_tensors="pt").pixel_values.to(
            device, dtype=dtype
        )
        out = gen_model.generate(
            pixel_values=pixel_values,
            max_new_tokens=24,
            num_beams=1,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        trans_scores = gen_model.compute_transition_scores(
            out.sequences, out.scores, normalize_logits=True
        )
        raw_texts = processor.batch_decode(out.sequences, skip_special_tokens=True)
        gen_tokens = out.sequences[:, 1:]

        for i, img_path in enumerate(batch_paths):
            toks = gen_tokens[i]
            sc = trans_scores[i]
            valid = (toks != pad_id) & (toks != eos_id)
            if valid.any():
                mean_lp = float(sc[valid].float().mean().item())
                conf = float(np.clip(np.exp(mean_lp), 0.0, 1.0))
            else:
                conf = 0.0

            decision = decoder.decode(raw_texts[i].strip(), confidence=conf)
            rows_out.append((img_path.name, decision.prediction))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "prediction"])
        writer.writerows(rows_out)

    print(f"Wrote {len(rows_out)} predictions to {out_csv} (device={device}, lexicon={len(lexicon)} entries)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read handwritten medicine names from prescription image crops."
    )
    parser.add_argument("--images", required=True, type=Path, help="Directory of prescription crop images")
    parser.add_argument("--lexicon", required=True, type=Path, help="File listing valid medicine names")
    parser.add_argument("--out", required=True, type=Path, help="Output CSV path (filename,prediction)")
    parser.add_argument("--batch_size", type=int, default=32, help="Inference batch size")
    args = parser.parse_args()

    run_inference(
        images_dir=args.images,
        lexicon_file=args.lexicon,
        out_csv=args.out,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
