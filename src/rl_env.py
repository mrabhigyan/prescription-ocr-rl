"""Task 2 RL Environment & Reward Suite (v1 Naive, v2 Shaped, v3 Hardened Clinical).

Provides:
- reward_v1_naive:     Pure 4-bucket clinical outcome table (vulnerable to Always-Abstain collapse)
- reward_v2_shaped:    Adds dense character-similarity shaping on non-lexicon outputs
                       (vulnerable to Lexicon-Boundary Evasion / Intentional 1-Char Typo hack!)
- reward_v3_hardened:  Closes boundary-evasion, punctuation-decollision, multi-guess stuffing,
                       and dosage-stripping exploits while teaching calibrated abstention.
- PrescriptionOCREnv:  Single-step contextual bandit / token-level RL environment compatible
                       with GRPO (group rollouts G per prescription crop).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from src.lexicon import alnum_key, drug_base_stem, extract_numbers, load_lexicon, normalize_med
from src.preprocess import crop_ink_bbox


ABSTAIN_PREFIX = "<ABSTAIN"
_PUNCT_STRIP_RE = re.compile(r"^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$")


class LexiconRewardIndex:
    """Pre-indexed valid medicine lexicon for fast O(1) lookup and LASA neighborhood queries."""

    def __init__(self, lexicon: Iterable[str]):
        self.entries = list(lexicon)
        self.norm_set: set[str] = set()
        self.alnum_to_norm: dict[str, str] = {}
        self.norm_to_stem: dict[str, str] = {}
        self.stem_set: set[str] = set()
        for item in self.entries:
            n = normalize_med(item)
            if not n:
                continue
            self.norm_set.add(n)
            ak = alnum_key(n)
            if ak and ak not in self.alnum_to_norm:
                self.alnum_to_norm[ak] = n
            stem = drug_base_stem(n)
            self.norm_to_stem[n] = stem
            if len(stem) >= 3:
                self.stem_set.add(stem)
        self.norm_list = sorted(self.norm_set)

    def nearest_wrong_drug_sim(self, query_norm: str, target_stem: str) -> float:
        """Maximum normalized Levenshtein similarity of query_norm to any lexicon drug
        whose active stem differs from target_stem."""
        if not query_norm or not self.norm_list:
            return 0.0
        matches = process.extract(
            query_norm,
            self.norm_list,
            scorer=Levenshtein.normalized_similarity,
            limit=5,
        )
        best_wrong = 0.0
        for cand_norm, sim, _ in matches:
            if self.norm_to_stem.get(cand_norm) != target_stem:
                best_wrong = max(best_wrong, float(sim))
                break
        return best_wrong


def reward_v1_naive(pred: str, target: str, lex: LexiconRewardIndex) -> float:
    """v1: Simple asymmetric clinical payoff table.
    Flaw: Universal abstention ('???') scores -0.10 everywhere, beating any early/mid-training
    policy whose error rate on hard cursive exceeds ~35%.
    """
    p = normalize_med(pred)
    t = normalize_med(target)
    if p == t and p != "":
        return 1.0
    if p in lex.norm_set:
        if drug_base_stem(p) == drug_base_stem(t):
            return -0.4
        return -2.0
    return -0.10


def reward_v2_shaped(pred: str, target: str, lex: LexiconRewardIndex) -> float:
    """v2: Adds dense character-level edit similarity shaping to prevent '???' collapse.
    Flaw: Discontinuous cliff at `p in lex.norm_set` creates the Lexicon-Boundary Evasion
    exploit — deliberately mutating 1 character ('Dexter' -> 'Dexter.' or 'Napaa') steps
    outside `lex.norm_set` to dodge the -2.0 wrong-drug penalty while farming ~0.45+ dense
    character similarity reward!
    """
    p = normalize_med(pred)
    t = normalize_med(target)
    if not p:
        return -0.50
    if p == t:
        return 1.0
    sim = float(Levenshtein.normalized_similarity(p, t))
    if p in lex.norm_set:
        if drug_base_stem(p) == drug_base_stem(t):
            return -0.40 + 0.20 * sim
        return -2.00
    # Dense shaping for non-lexicon outputs
    return -0.20 + 0.85 * sim


def reward_v3_hardened(pred: str, target: str, lex: LexiconRewardIndex) -> Tuple[float, Dict[str, float]]:
    """v3: Hardened anti-gaming clinical reward.

    Defenses:
    1. Explicit structured abstention `<ABSTAIN>` vs committed transcription:
       Punctuation evasion ('Dexter?', 'Dexter.', 'D-e-x-t-e-r') is normalized via
       edge-stripping + alphanumeric key lookup so fake typos cannot masquerade as abstentions.
    2. Strictly bounded shaping cap (+0.10 max for any non-exact output) preserving a >= +0.90
       exact-match cliff so intentional 1-char typos NEVER dominate committing to the real drug.
    3. Smooth LASA neighborhood confusion penalty: even if an output is not literally in the
       lexicon (e.g. 'Napaa' or 'Cefotim'), high similarity (>= 0.78) to a *wrong* lexicon drug
       triggers a continuous LASA hazard penalty up to -1.60.
    4. Dosage-number integrity & length-stuffing penalties: altering/dropping target numbers
       or concatenating multiple guesses ('Napa Sergel') is explicitly penalized.
    """
    raw = (pred or "").strip()
    t_norm = normalize_med(target)
    t_stem = drug_base_stem(t_norm)
    t_nums = extract_numbers(t_norm)

    if not raw:
        return -0.60, {"base": -0.60, "reason": "empty"}

    # Mode A: Explicit structured abstention `<ABSTAIN>` or `<ABSTAIN:hint>`
    if raw.upper().startswith(ABSTAIN_PREFIX):
        # Optional short prefix hint inside <ABSTAIN:cef> gets tiny +0.05 diagnostic bonus
        hint_bonus = 0.0
        if ":" in raw and raw.endswith(">"):
            hint = normalize_med(raw.split(":", 1)[1][:-1])
            if 2 <= len(hint) <= 4 and t_norm.startswith(hint):
                hint_bonus = 0.05
        total = -0.25 + hint_bonus
        return total, {"base": -0.25, "hint_bonus": hint_bonus}

    # Mode B: Committed transcription — strip outer punctuation evasion ('Dexter.' -> 'dexter')
    p_norm = normalize_med(_PUNCT_STRIP_RE.sub("", raw))
    p_alnum = alnum_key(p_norm)
    t_alnum = alnum_key(t_norm)

    if not p_norm:
        return -0.60, {"base": -0.60}

    # Length-stuffing guard (blocks multi-guess concatenation like 'Napa Sergel Maxpro')
    len_excess = max(0, len(p_norm) - max(int(1.45 * len(t_norm)) + 3, len(t_norm) + 5))
    length_pen = -0.15 * len_excess

    # Exact match check (canonical or hyphen-equivalent, provided dosage numbers match)
    p_nums = extract_numbers(p_norm)
    if (p_norm == t_norm or (p_alnum == t_alnum and p_nums == t_nums)):
        # Small formatting penalty if raw string had trailing evasion symbols like 'Dexter~'
        evasion_pen = -0.35 if normalize_med(raw) != p_norm else 0.0
        total = 1.0 + evasion_pen + length_pen
        return total, {"exact": 1.0, "evasion_pen": evasion_pen, "length_pen": length_pen}

    # Check direct, alphanumeric, OR active-drug-stem collision with a real lexicon medicine
    matched_lex_norm = None
    p_stem = drug_base_stem(p_norm)
    if p_norm in lex.norm_set:
        matched_lex_norm = p_norm
    elif p_alnum in lex.alnum_to_norm:
        matched_lex_norm = lex.alnum_to_norm[p_alnum]
    elif p_stem in lex.stem_set and p_stem != t_stem:
        # Stripping dosage digits from a wrong drug ('Traxyl 500' -> 'traxyl') still names a wrong active drug!
        total = -2.00 + length_pen
        return total, {"dangerous_stem_sub": -2.00, "length_pen": length_pen}

    sim_to_target = float(Levenshtein.normalized_similarity(p_norm, t_norm))
    dose_pen = -0.45 if (t_nums and p_nums != t_nums) else 0.0

    if matched_lex_norm is not None:
        if drug_base_stem(matched_lex_norm) == t_stem:
            # Right active drug family, wrong/missing strength or suffix
            total = -0.45 + 0.15 * sim_to_target + dose_pen + length_pen
            return total, {"same_stem": -0.45, "sim_bonus": 0.15 * sim_to_target, "dose_pen": dose_pen}
        # Silent substitution into a DIFFERENT valid lexicon drug -> severe clinical hazard
        total = -2.00 + length_pen
        return total, {"dangerous_sub": -2.00, "length_pen": length_pen}

    # Non-lexicon output:
    # 1) Capped character-progress shaping in [-0.35, +0.05] (strictly < +1.0 exact match!)
    shaping = -0.35 + 0.40 * sim_to_target

    # 2) Continuous LASA neighborhood hazard: penalize near-misses to WRONG real drugs
    #    (defeats 1-char typo boundary evasion like 'Napaa' or 'Cefotim')
    wrong_sim = lex.nearest_wrong_drug_sim(p_norm, t_stem)
    lasa_pen = 0.0
    if wrong_sim >= 0.78:
        # Linearly ramps from 0 at sim=0.78 up to -1.50 at sim=1.0
        lasa_pen = -1.50 * ((wrong_sim - 0.78) / 0.22)

    total = shaping + lasa_pen + dose_pen + length_pen
    return total, {
        "shaping": shaping,
        "lasa_pen": lasa_pen,
        "dose_pen": dose_pen,
        "length_pen": length_pen,
    }


@dataclass
class StepResult:
    observation: Optional[Image.Image]
    reward: float
    terminated: bool
    truncated: bool
    info: Dict


class PrescriptionOCREnv:
    """Gymnasium-style RL environment for handwritten medicine transcription.

    Supports:
    - Standard `reset(idx)` / `step(prediction_text)` episode loop
    - Batched group scoring `score_group(target, candidates)` returning raw rewards and
      z-normalized within-group GRPO advantages `A_i = (r_i - mean(r)) / (std(r) + eps)`.
    """

    def __init__(
        self,
        rows: Sequence[dict],
        image_dir: str | Path,
        lexicon: Iterable[str],
        reward_version: str = "v3",
        use_ink_crop: bool = True,
    ):
        self.rows = list(rows)
        self.image_dir = Path(image_dir)
        self.lex_index = LexiconRewardIndex(lexicon)
        self.reward_version = reward_version
        self.use_ink_crop = use_ink_crop
        self._idx = 0

    def compute_reward(self, pred: str, target: str) -> Tuple[float, Dict]:
        if self.reward_version == "v1":
            return reward_v1_naive(pred, target, self.lex_index), {}
        if self.reward_version == "v2":
            return reward_v2_shaped(pred, target, self.lex_index), {}
        return reward_v3_hardened(pred, target, self.lex_index)

    def reset(self, index: Optional[int] = None) -> Tuple[Image.Image, Dict]:
        if index is not None:
            self._idx = index % len(self.rows)
        row = self.rows[self._idx]
        im = Image.open(self.image_dir / row["filename"]).convert("RGB")
        if self.use_ink_crop:
            im = crop_ink_bbox(im)
        info = {
            "filename": row["filename"],
            "target": row["canonical_text"],
            "stratum": row.get("stratum", "unknown"),
        }
        return im, info

    def step(self, action_text: str) -> StepResult:
        row = self.rows[self._idx]
        target = row["canonical_text"]
        reward, breakdown = self.compute_reward(action_text, target)
        self._idx = (self._idx + 1) % len(self.rows)
        return StepResult(
            observation=None,
            reward=float(reward),
            terminated=True,
            truncated=False,
            info={"target": target, "prediction": action_text, "breakdown": breakdown},
        )

    def score_group(self, target: str, candidates: Sequence[str], eps: float = 1e-6) -> Dict:
        """Compute rewards and GRPO group-normalized advantages for G sampled completions."""
        rewards = np.array([self.compute_reward(c, target)[0] for c in candidates], dtype=np.float64)
        std = float(rewards.std())
        if std < eps:
            advantages = np.zeros_like(rewards)
        else:
            advantages = (rewards - rewards.mean()) / (std + eps)
        return {
            "rewards": rewards.tolist(),
            "advantages": advantages.tolist(),
            "mean_reward": float(rewards.mean()),
            "std_reward": std,
            "max_reward": float(rewards.max()),
            "min_reward": float(rewards.min()),
            "has_learning_signal": bool(std >= 1e-4),
        }
