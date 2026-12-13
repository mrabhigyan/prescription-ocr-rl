"""Download open-weight model checkpoints into workspace-local cache (d:/bta/.hf_cache)."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".hf_cache"
EASY_DIR = CACHE_DIR / "easyocr"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
EASY_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import easyocr
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)
import torch

print("1/4 Caching EasyOCR English recognizer...")
_ = easyocr.Reader(
    ["en"],
    gpu=False,
    model_storage_directory=str(EASY_DIR),
    user_network_directory=str(EASY_DIR / "user_network"),
    verbose=False,
)

for idx, repo in enumerate(
    ["microsoft/trocr-base-handwritten", "microsoft/trocr-large-handwritten"], start=2
):
    print(f"{idx}/4 Caching {repo}...")
    TrOCRProcessor.from_pretrained(repo)
    VisionEncoderDecoderModel.from_pretrained(repo)

print("4/4 Caching Qwen/Qwen2.5-VL-3B-Instruct...")
AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="cpu",
)
print("All 4 open-weight models cached in", CACHE_DIR)
