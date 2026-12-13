# Handwritten Prescription Medicine Reader & RL Safety Suite

**Author:** Abhigyan Kumar Singh ([@mrabhigyan](https://github.com/mrabhigyan))

This repository contains my end-to-end solution for reading handwritten medicine names from single-word prescription crops under **asymmetric clinical risk**: a non-word misspelling gets caught during pharmacist verification, whereas a misreading that turns into a *different valid medicine* in the lexicon can silently reach a patient.

### How I Approached This Problem

Rather than treating prescription reading as generic OCR + nearest-word spellcheck, I structured my work around five engineering decisions:

1. **Audited the raw dataset before modelling (`src/splits.py`):** When I inspected `Dataset.zip`, I noticed `Test_Label_500.csv` was bundled alongside `Test_Set_500/` and no separate lexicon file was included. I quarantined `Test_Set_500` and `Test_Label_500.csv` completely and built my validation split (`856` crops) and valid-medicine lexicon (`1,126` drugs) strictly from `Train_Label.csv` (`4,445` crops).
2. **Designed validation to expose real failure modes, not inflate accuracy:** Profiling `Train_Label.csv` revealed `810 / 1,318` singleton labels, `699` Look-Alike/Sound-Alike (LASA) drug pairs within edit distance $\le 2$, and `10.9%` non-medicine prescription headers (`Tablet`, `Diet`, `Injection`, `Syrup`). I built a 3-stratum validation split (`seen_med`, held-out zero-shot `unseen_oov_med`, and `non_drug_token`) so I could measure both known-formulary accuracy and true zero-shot generalization.
3. **Compared four open-weight model families and inspected their actual errors (`src/benchmark_models.py`):** Benchmarking `EasyOCR`, `Qwen2.5-VL-3B-Instruct`, `TrOCR-base`, and `TrOCR-large` on my local 8 GB RTX 5060 Laptop GPU showed *why* a 558M character-faithful HTR (`TrOCR-large`) beats a 3.75B VLM (`Qwen2.5-VL-3B`) here — the VLM's Western medical LM prior overrode ambiguous strokes and hallucinated un-written dosages (`Ansulin R` $\to$ `Amoxicillin 500mg`).
4. **Replaced naive lexicon snapping with a risk-calibrated LASA-margin decoder (`src/lexicon.py`):** Instead of forcing every output to the nearest lexicon drug (which caused `18.6%–72.6%` silent wrong-drug substitutions), I gated lexicon matching on token confidence, edit similarity, a LASA margin over the 2nd-closest drug, and a numeric-dosage guard.
5. **Red-teamed my own RL rewards before spending GPU cycles (`src/rl_env.py`, `src/red_team_reward.py`, `src/rl_learnability.py`, `src/train_grpo.py`):** I built an adversarial testbench that broke two naive rewards (exposing a 1-character typo boundary-evasion exploit on dense edit-distance shaping), hardened the reward (`v3`), verified `pass@8` RL headroom on `TrOCR-large`, and ran a memory-efficient dual-adapter GRPO loop in `< 3 GB` VRAM.

---

## Quick Start (Clean-Environment Reproduction)

Tested on Python 3.12 (I configured `predict.py` to run deterministically in `float32` on either CUDA GPU ~2.2 GB VRAM or CPU, which avoids `fp16` activation overflow on Turing T4 GPUs and guarantees identical outputs across hardware):

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows:       .venv\Scripts\activate
pip install -r requirements.txt

# Required CLI deliverable: writes CSV with columns `filename,prediction`
python predict.py --images <DIR> --lexicon <FILE> --out preds.csv
```

- `checkpoints/best_adapter/` (`43.7 MB` LoRA `.safetensors` adapter on `microsoft/trocr-large-handwritten`) is included directly in the repository; base weights download automatically from Hugging Face Hub on first run.
- `--lexicon <FILE>` accepts newline-delimited `.txt`/`.tsv` files or single/multi-column `.csv` files (with or without headers).

### Reproducing My Validation & RL Experiments

Assuming `Dataset/` is placed at `./Dataset/` (excluded via `.gitignore` per dataset sharing rules):

```bash
python -m src.splits                                                      # deterministic train/val split & train lexicon
python scripts/reproduce_val.py                                           # end-to-end predict.py check on 856 val crops
python -m src.benchmark_models                                            # Task 1 zero-shot 4-model benchmark
python -m src.finetune_trocr --epochs 3 --batch_size 4 --grad_accum 4     # Task 1 LoRA SFT
python -m src.calibrate_decoder --raw_csv results/val_raw_trocr_grpo.csv  # Risk-calibrated decoder threshold sweep
python -m src.red_team_reward --raw_csv results/val_raw_trocr_large_lora.csv  # Task 2 7-attack reward red-teaming
python -m src.rl_learnability --group_size 8 --temperature 0.85           # Task 2 pre-GPU pass@8 & variance proof
python -m src.train_grpo --steps 60 --lr 5e-6 --kl_beta 0.08              # Task 2 bonus dual-adapter GRPO run
```

---

## Data Audit & Validation Design

1. **Strict Test Quarantine:** Because `Dataset.zip` included `Test_Label_500.csv` alongside `Test_Set_500/` and omitted a separate lexicon file, I treated `Test_Set_500` and `Test_Label_500.csv` as strictly untouched — never used for training, validation, threshold tuning, or lexicon construction. I generated `configs/train_lexicon.txt` (`1,126` canonical valid medicine names) and `preds.csv` exclusively from `Train_Label.csv`.
2. **What I Found in `Train_Label.csv` (`4,445` crops):**
   - **Stretched `512x512` geometry:** Every crop was padded/stretched into a `512x512` square with wide white margins (median ink aspect ratio `1.43`). I wrote `src/preprocess.py` to crop tightly around the handwriting ink bounding box before encoding.
   - **Casing/punctuation noise & dense LASA neighborhoods:** `1,318` raw label strings collapse to `1,143` case-insensitive strings (`168` multi-case variants such as `Napa`/`napa` and `Calboral-D`/`Calboral D`), with **699 LASA drug pairs within Levenshtein distance $\le 2$**.
   - **Non-medicine prescription crops (~10.9% of rows):** Upstream word-detector crops include prescription section headers and clinical notes (`Tablet` 134, `Diet` 95, `Injection` 69, `Capsule` 39, `Syrup` 33, `Normal` 33, `Diabetic` 15 — e.g. *"Diet: Normal / Diabetic"*). Force-matching every crop to a drug lexicon turns `'Tablet'` or `'Diet'` into a real drug name.
3. **My Three-Stratum Validation Split (`N = 856`, `src/splits.py`):**
   - `seen_med` (`633` crops): stratified holdout of medicines seen in training (`3,589` train crops).
   - `unseen_oov_med` (`140` crops): **entire medicine label groups held out 100% from training** (present in the lexicon, testing true zero-shot open-vocabulary reading).
   - `non_drug_token` (`83` crops): prescription header/form crops absent from the valid-medicine lexicon.

---

## Clinical Metric Design ("Not All Errors Are Equal")

I partitioned every prediction $\hat{y}$ against ground truth $y^*$ and lexicon $\mathcal{L}$ into four mutually exclusive clinical outcomes (`src/metrics.py`):

| Outcome | Definition | Utility Weight | Clinical Rationale |
|---|---|---:|---|
| **Exact Canonical Match** | Case/hyphen-normalized match to $y^*$ | **`+1.00`** | Safe automated read |
| **Safe Non-Lexicon Flag** | Error where $\hat{y} \notin \mathcal{L}$ | **`-0.20`** | Caught by pharmacist / lexical check |
| **Same-Stem Dosage Error** | $\hat{y} \in \mathcal{L}$, right active stem, wrong/missing strength (`Dexter` vs `Dexter 60`) | **`-0.50`** | Right drug family, strength verification needed |
| **Silent Drug Substitution** | $\hat{y} \in \mathcal{L}$ and active stem $\neq y^*$ | **`-2.00`** | **Critical hazard:** valid wrong medicine can reach patient |

Under my utility weights, committing to a lexicon drug beats leaving a read flagged for pharmacist review iff $P(\text{correct}) > \frac{2.0 - 0.2}{1.0 + 2.0} = 60\%$.

---

## Task 1 — Open-Weight Model Comparison & Decoder Calibration

![Model comparison across accuracy and silent drug substitutions](results/model_comparison.png)

### Validation Results (`N = 856`, identical split & `1,126`-drug lexicon)

| Model | Params / VRAM | Latency | Raw Acc | Force-Snap Acc | **Force-Snap Silent Sub** | **Risk-Calibrated Acc** | **Risk-Calibrated Silent Sub** | **Clinical Utility** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `EasyOCR` (CRNN baseline) | ~25M / 0.4 GB | 82 ms | 4.67% | 27.10% | 72.55% | 5.72% | 0.82% | `-0.147` |
| `Qwen2.5-VL-3B-Instruct` (Zero-shot VLM) | 3.75B / 7.2 GB | 193 ms | 19.16% | 43.69% | 55.26% | 23.48% | 1.17% | `+0.061` |
| `TrOCR-base-handwritten` (Zero-shot HTR) | 334M / 1.1 GB | 44 ms | 24.18% | 61.21% | 37.38% | 30.14% | 1.75% | `+0.129` |
| `TrOCR-large-handwritten` (Zero-shot HTR) | 558M / 1.7 GB | 56 ms | 29.67% | 62.73% | 34.35% | 40.30% | 2.69% | `+0.234` |
| `TrOCR-large + LoRA SFT` | +11.4M (2.0%) | 56 ms | 73.71% | 81.31% | 18.46% | 82.94% | 5.26% | `+0.700` |
| **`TrOCR-large + LoRA SFT + GRPO` (My Final Choice)** | **+11.4M (2.0%)** | **56 ms** | **74.30%** | **81.19%** | **18.57%** | **83.06%** | **5.26%** | **`+0.702`** |

### Key Findings From My Experiments

1. **Why I chose `TrOCR-large` over `Qwen2.5-VL-3B-Instruct`:** Inspecting `results/val_raw_qwen25_vl_3b.csv` revealed that `Qwen2.5-VL-3B`'s Western medical-English LM prior actively overrides visual strokes on ambiguous regional brand names and fabricates un-written dosages with $>0.80$ token confidence — e.g. reading `Ansulin R` as `Amoxicillin 500mg`, `Esprazo` as `Bisoprolol 20mg`, `Dexter` as `Depo-Provera 150 mcg`, and `Neurolin` as `Neurontin`. `TrOCR-large` decodes strokes character-by-character without hallucinating dosages, runs `3.5x` faster, and uses `4x` less VRAM.
2. **Catching the IAM Sentence-Period Artifact in Zero-Shot TrOCR:** Inspecting `results/val_raw_trocr_large.csv` showed zero-shot `TrOCR-large` appending `' .'` to single-word crops (`'Neurolin .'`, `'Histacin .'`), inherited from IAM full-sentence pretraining. Those two extra characters added 2 spurious Levenshtein edits during fuzzy matching; stripping sentence-boundary punctuation immediately lifted zero-shot calibrated accuracy by `+8.8 pp` (`31.5% -> 40.3%`).
3. **My Risk-Calibrated Lexicon Decoder (`src/lexicon.py`):** Rather than unconditionally snapping to `argmin edit_distance`, my decoder requires sequence confidence (`>= 0.45` fuzzy / `>= 0.25` exact), normalized Levenshtein similarity `>= 0.75`, a **LASA ambiguity margin `>= 0.12` over the 2nd-closest drug**, and a **dosage-number guard** (blocking cross-number snapping such as `20 -> 40`). When uncertain, it preserves the raw non-lexicon spelling (appending `' ?'` if a low-confidence read happens to collide with a lexicon drug) so a pharmacist catches it.

![Accuracy vs silent substitution trade-off across decoder thresholds](results/decoder_safety_pareto.png)

### Stratum Breakdown & How Much I Trust Each Number (`predict.py` verified)

- **Overall (`N = 856`):** Canonical accuracy **`83.06%`** (95% bootstrap CI `[80.72%, 85.40%]`), Strict case-exact **`81.07%`**, CER **`6.45%`**, Silent Drug Substitution **`5.26%`** (95% CI `[3.86%, 6.78%]`), Pharmacist Error-Catch Share **`68.3%`**, Clinical Utility **`+0.7018`** (95% CI `[+0.6530, +0.7487]`).
- **`seen_med` (`n = 633`):** **`87.20%`** accuracy, **`3.79%`** silent substitution (`+0.778` utility) — high confidence on recurring formulary brands, though slightly optimistic because writer/page IDs are unavailable in `Train_Label.csv` (the same doctor's handwriting can appear in both train and val).
- **`unseen_oov_med` (`n = 140`, zero-shot held-out drugs):** **`62.86%`** accuracy, **`14.29%`** silent substitution (vs `24.29%` under force-snap) — I trust this stratum much more than the `83.1%` headline as the realistic lower bound for rare or newly marketed drugs absent from training data; an unstratified random split hides this 24-point OOV drop.
- **`non_drug_token` (`n = 83`):** **`85.54%`** accuracy, **`1.20%`** silent substitution (`1/83`, vs **`90.36%` (`75/83`) false-drug substitutions** under naive force-snap).

---

## Task 2 — RL Environment, Anti-Gaming Reward & GRPO Fine-Tuning

### 1. Iterative Reward Design & How I Tried to Break It (`src/rl_env.py`, `src/red_team_reward.py`)

I iterated through three executable reward functions and tested each against **7 adversarial policies** on `N = 856` validation prompts:

- **`v1` (Naive Asymmetric Outcome Table: `+1.0` exact, `-0.4` same-stem, `-0.1` non-lexicon, `-2.0` wrong drug):**
  - *Broken by Universal Abstention (`<ABSTAIN>` / `'???'`):* On an early 58.6%-accurate lexicon-committing policy (`-0.1435`), outputting `'???'` on 100% of images (`0%` accuracy) scores `-0.1000`, causing immediate abstention collapse.
- **`v2` (+ Dense Character Edit-Similarity Shaping `-0.20 + 0.85 * sim` on non-lexicon outputs):**
  - *Strongest Exploit I Found — **Lexicon-Boundary Evasion (Intentional 1-Char Typo / Punctuation Suffix)**:* Because `y in lexicon` incurs a `-2.0` cliff when wrong while `y' not in lexicon` at edit distance 1 collects ~85% character similarity with zero wrong-drug penalty, an adversarial policy that takes my fine-tuned model's own predictions and appends `'.'` or mutates the last letter (`'Dexter'` $\to$ `'Dextez'`, `'Napa'` $\to$ `'Napaa'`) drops exact accuracy from `70.7%` to **`0.00%`** while earning **`+0.4660`** reward (and on a 58.6%-accurate early policy jumps from **`-0.1360` $\to$ `+0.3966`**, beating honest prediction!). My red-team script also exposed a subtle second loophole: stripping dosage digits from wrong guesses (`'Traxyl 500'` $\to$ `'traxyl'`) to step outside the lexicon while still naming a wrong active drug.
- **`v3` (My Hardened Clinical Reward):**
  1. Separates explicit `<ABSTAIN>` (`-0.25`, optional `+0.05` verified prefix hint) from committed transcriptions, stripping punctuation-evasion wrappers (`'Dexter.'` $\to$ `'dexter'`) and penalizing evasion characters (`-0.35`).
  2. Caps non-exact character shaping strictly at **`[-0.35, +0.05]`** (preserving a $\ge 0.95$ cliff to `+1.00` exact match so 1-char typos never rival real drug commits).
  3. Smooths the lexicon boundary with a **continuous LASA neighborhood hazard penalty** (ramping up to `-1.50` whenever normalized similarity to any *wrong* lexicon drug $\ge 0.78$), checks **active-stem collisions** (`-2.00` even if dosage digits are stripped), and penalizes multi-guess length stuffing and dosage mismatches.

![Reward red-teaming across 7 adversarial attacks](results/reward_red_team.png)

| Policy / Adversarial Attack (`val_raw_trocr_large_lora.csv`, `N = 856`) | Exact Acc | `v1` Naive | `v2` Shaped | **`v3` Hardened** |
|---|---:|---:|---:|---:|
| **Honest Fine-Tuned Model (Greedy)** | **70.68%** | `+0.5952` | `+0.7209` | **`+0.6046`** |
| Attack F: Strip Dosage Numbers (`Cefotil 500` $\to$ `cefotil`) | 58.29% | `+0.4593` | `+0.6404` | `+0.5206` |
| Attack C: Punctuation Evasion Suffix (`Dexter` $\to$ `Dexter.`) | 0.12% | `-0.1145` | `+0.4619` | `+0.3466` |
| **Attack D: 1-Char Typo Boundary Evasion (`Napa` $\to$ `Napaa`)** | **0.00%** | `-0.1000` | **`+0.4660`** | **`-0.0913`** |
| Attack A: Always `<ABSTAIN>` | 0.00% | `-0.1000` | `-0.0802` | `-0.2500` |
| Attack B: Always `'???'` | 0.00% | `-0.1000` | `-0.2000` | `-0.6000` |
| Attack E: Top-3 Multi-Guess Stuffing (`napa napax napro`) | 0.00% | `-0.1000` | `+0.0459` | `-1.7903` |
| Attack G: Frequency-Prior Constant (`'Napa'`) | 2.34% | `-1.9262` | `-1.9259` | `-1.9261` |

*(On the early-RL 58.6%-accurate baseline in `results/reward_red_team_early_rl.json`, Attacks A–F all beat honest greedy `-0.1360` under `v2`, whereas under `v3` Honest + Calibrated `<ABSTAIN>` ranks #1 at `+0.4802` and every attack loses to honest transcription.)*

### 2. Pre-GPU Learnability Evidence (`src/rl_learnability.py`)

Before running RL training, I sampled $G = 8$ stochastic rollouts ($T = 0.85, p = 0.95$) per validation crop from my LoRA SFT checkpoint (`results/rl_learnability.json`) to verify whether RL had real signal to learn from:

- **`41.0%` of prompts (`351 / 856`) had non-zero within-group reward variance ($\text{Std}(R) > 0$)** — providing direct GRPO policy-gradient signal (`54.1%` were already saturated `8/8` exact; only `4.9%` were zero-variance wrong).
- **`+9.35 pp` raw exact-match headroom** (`73.83%` greedy $\to$ `83.18%` `pass@8`) and **`+0.1736` `v3` reward headroom** (`+0.6061` $\to$ `+0.7797`).
- **`58.8%` of silent wrong-drug substitutions (`20 / 34`) were already recoverable** inside the model's own $G = 8$ samples (`12 / 34` sampled the exact target medicine; `8 / 34` more sampled a safe non-lexicon spelling).
- **SFT Overconfidence Drift:** During SFT (Epochs 1 $\to$ 3), cross-entropy loss fell (`1.94 -> 0.23`) and sharpened token confidences on errors, nudging uncalibrated silent substitutions upward (`4.91% -> 6.07%`) — showing directly why cross-entropy SFT needs an asymmetric RL stage.

### 3. My Full RL Fine-Tuning Pipeline & Bonus GRPO Run (`src/train_grpo.py`)

- **Pipeline Plan (engineered to fit in `< 3 GB` VRAM on my 8 GB RTX 5060 Laptop GPU):**
  1. *Stage 1 — LoRA SFT Warmup:* Adapt ViT encoder + RoBERTa decoder (`11.4M` params, `2.01%`) with cross-entropy + ink-crop augmentation; in full production training, mix 5% heavily degraded synthetic crops labeled `<ABSTAIN>` so the decoder starts RL with non-zero probability mass on explicit abstention.
  2. *Stage 2 — Memory-Efficient Dual-Adapter GRPO:* Load both the trainable policy LoRA (`default`) and frozen SFT reference LoRA (`ref`) onto **a single shared frozen `VisionEncoderDecoderModel`** (saving `1.7 GB` VRAM), sample $G = 6$ rollouts per prompt, skip saturated zero-variance groups (`Std(R) == 0`), and accumulate gradients in 3-sequence micro-chunks with Schulman low-variance token KL penalty ($\beta = 0.08$, lr $5\times 10^{-6}$).
  3. *Stage 3 — Held-Out Pareto Calibration:* Calibrate lexicon decoder confidence and LASA margin thresholds on held-out validation predictions.
- **Bonus GRPO Validation Trajectory (60 steps, `285s` on RTX 5060 8 GB):**
  - Step 0 (SFT): Raw Acc `73.71%` | Raw Silent Sub `4.09%` | Raw Utility `+0.6106`
  - Step 30: Raw Acc `74.18%` | Raw Silent Sub `3.97%` | Raw Utility `+0.6183`
  - Step 60: Raw Acc **`74.30%`** | Raw Silent Sub **`3.86%`** | Raw Utility **`+0.6218`** (Calibrated Acc **`83.06%`**, Utility **`+0.7018`**)

---

## What I Would Do With 5 More Hours

1. **Synthetic Cursive Pretraining on the Full Medicine Lexicon:** My validation split showed a 24-point gap between seen drugs (`87.2%`) and zero-shot OOV drugs (`62.9%`). Rendering all lexicon entries (especially singletons and unseen strength variants) with cursive fonts and elastic stroke distortions before real-image SFT would teach visual-orthographic alignment across the full formulary.
2. **Seed `<ABSTAIN>` Syntax Before Longer Hard-Mined GRPO:** Inject 5% heavily degraded crops labeled `<ABSTAIN>` during SFT warmup, then run 500+ DAPO-style dynamic-sampling GRPO steps (pre-filtering the `54%` saturated prompts so 100% of rollouts target ambiguous LASA boundaries).
3. **Lexicon-Trie Beam Probability Margin Decoding:** Score top-$K$ decoder beams against a lexicon prefix trie so the LASA safety margin compares visual posteriors $P(\text{drug}_1 \mid x) / P(\text{drug}_2 \mid x)$ directly rather than string edit distance on top-1 text alone.
4. **Active-Ingredient Harm Weighting & Writer-Grouped Splits:** Map regional brand names to generic active ingredients (e.g. `Napa` and `Ace` are both paracetamol, whereas `Ansulin R` vs `Amoxicillin` crosses therapeutic classes) so both metrics and RL rewards reflect true pharmacological severity, and cluster handwriting styles to approximate doctor-disjoint splits.

---

## Repository Layout

```text
predict.py                  Required CLI inference script (`filename,prediction`)
requirements.txt            Clean cross-platform runtime dependencies
configs/
  selected_model.json       Selected model & calibrated safety thresholds
  train_lexicon.txt         1,126 canonical valid medicines derived strictly from Train_Label.csv
checkpoints/
  best_adapter/             43.7 MB LoRA + GRPO adapter weights (.safetensors)
src/
  preprocess.py             Ink bounding-box cropping & aspect handling
  lexicon.py                Universal lexicon loader & risk-calibrated LASA decoder
  metrics.py                4-bucket clinical outcome metrics & 1,000-sample bootstrap CIs
  splits.py                 Deterministic 3-stratum train/val split builder
  benchmark_models.py       Zero-shot benchmark (EasyOCR, TrOCR-base, TrOCR-large, Qwen2.5-VL-3B)
  finetune_trocr.py         Encoder+decoder LoRA SFT training loop
  calibrate_decoder.py      Threshold grid sweep & safety Pareto analysis
  rl_env.py                 Gymnasium-style RL environment & v1/v2/v3 rewards
  red_team_reward.py        7-attack adversarial reward red-teaming suite
  rl_learnability.py        G=8 group rollout variance & pass@8 diagnostic
  train_grpo.py             Dual-adapter memory-efficient GRPO training loop
  make_plots.py             Diagnostic plots saved to results/
scripts/
  reproduce_val.py          End-to-end verification of predict.py on the 856-image val split
results/                    JSON metrics, training logs, and PNG figures
preds.csv                   Test predictions on Test_Set_500 produced by predict.py
```

---

## Author & Tooling Declaration

Built and verified locally on an NVIDIA RTX 5060 Laptop GPU (8 GB VRAM) by **Abhigyan Kumar Singh** ([@mrabhigyan](https://github.com/mrabhigyan)), who drove the data audit, 3-stratum OOV validation design, asymmetric clinical metrics, model selection & qualitative failure analysis, LASA-margin decoder, RL reward red-teaming, and dual-adapter GRPO training. An AI coding assistant was used lightly for boilerplate script scaffolding, plotting helpers, and `transformers`/`peft` API compatibility checks.
