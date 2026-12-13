"""Universal lexicon loader and risk-calibrated LASA-aware lexicon decoder."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable, List, Optional, Tuple

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein


_WS_RE = re.compile(r"\s+")
_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_TRAILING_DOSE_RE = re.compile(
    r"[\s\-]+(?:\d+(?:\.\d+)?(?:\s*(?:mg|ml|mcg|gm|g|iu|%))?|ds|dx|plus|max|mups|xr|sr|er|gel|one)$",
    re.IGNORECASE,
)

HEADER_CANDIDATES = {
    "text", "medicine", "medicine_name", "drug", "drug_name",
    "name", "label", "lexicon", "valid_medicine", "brand",
}


def normalize_med(text: str) -> str:
    """Case-fold and collapse internal whitespace."""
    if not text:
        return ""
    return _WS_RE.sub(" ", str(text).strip()).lower()


def alnum_key(text: str) -> str:
    """Punctuation/hyphen-insensitive key ('Don-A' == 'Don A' -> 'dona')."""
    return _ALNUM_RE.sub("", normalize_med(text))


def extract_numbers(text: str) -> Tuple[str, ...]:
    """Return all numeric tokens ('Bislol 2.5mg' -> ('2.5',))."""
    return tuple(_NUM_RE.findall(normalize_med(text)))


def drug_base_stem(text: str) -> str:
    """Extract primary drug stem without strength/form suffix ('Dexter 60' -> 'dexter')."""
    norm = normalize_med(text)
    if not norm:
        return ""
    stripped = _TRAILING_DOSE_RE.sub("", norm).strip()
    # Second pass in case of compound suffix like 'Cefotil Plus 500'
    stripped = _TRAILING_DOSE_RE.sub("", stripped).strip()
    base = _ALNUM_RE.sub("", stripped)
    return base if base else alnum_key(norm)


def load_lexicon(path: str | Path) -> List[str]:
    """Load valid medicine names from .txt, .tsv, or .csv (single or multi-column).

    Preserves canonical casing of first/most-frequent occurrence while deduplicating
    case-insensitively.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Lexicon file not found: {p}")

    raw_text = p.read_text(encoding="utf-8-sig")
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return []

    entries: List[str] = []
    suffix = p.suffix.lower()
    if suffix == ".csv" or ("," in lines[0] and len(lines) > 1):
        reader = list(csv.reader(lines))
        header = [c.strip().lower() for c in reader[0]]
        col_idx = 0
        start_row = 0
        for idx, col_name in enumerate(header):
            if col_name in HEADER_CANDIDATES:
                col_idx = idx
                start_row = 1
                break
        if start_row == 0 and len(header) == 1 and header[0] in HEADER_CANDIDATES:
            start_row = 1
        for row in reader[start_row:]:
            if col_idx < len(row) and row[col_idx].strip():
                entries.append(row[col_idx].strip())
    else:
        start_idx = 1 if lines[0].strip().lower() in HEADER_CANDIDATES else 0
        entries = [ln.strip() for ln in lines[start_idx:] if ln.strip()]

    # Deduplicate case-insensitively, keeping canonical most-frequent casing
    counts: dict[str, dict[str, int]] = {}
    order: List[str] = []
    for item in entries:
        key = normalize_med(item)
        if not key:
            continue
        if key not in counts:
            counts[key] = {}
            order.append(key)
        counts[key][item] = counts[key].get(item, 0) + 1

    canonical_list = []
    for key in order:
        best_surface = max(counts[key].items(), key=lambda kv: kv[1])[0]
        canonical_list.append(best_surface)
    return canonical_list


@dataclass
class DecodeDecision:
    prediction: str
    raw_text: str
    confidence: float
    action: str  # 'exact_lexicon', 'fuzzy_lexicon', 'abstain_raw', 'abstain_decollide'
    top1_med: Optional[str] = None
    top1_sim: float = 0.0
    top2_sim: float = 0.0


class RiskCalibratedLexiconDecoder:
    """Maps raw OCR/HTR outputs + confidence to a lexicon entry ONLY when safe.

    Safety invariants:
    1. Dosage-number guard: never fuzzy-snap across conflicting explicit numbers
       (e.g. 'Sergel 20' -> 'Sergel 40').
    2. LASA ambiguity margin: top-1 similarity must exceed top-2 similarity by >= min_margin,
       preventing blind guesses in dense Look-Alike/Sound-Alike clusters.
    3. Confidence gate & de-collision: if sequence confidence is too low even when raw tokens
       happen to match a lexicon drug, append '?' so uncertain reads cannot pass silently
       as verified prescriptions.
    """

    def __init__(
        self,
        lexicon: Iterable[str],
        min_exact_conf: float = 0.45,
        min_fuzzy_conf: float = 0.60,
        min_similarity: float = 0.80,
        min_margin: float = 0.08,
        max_edit_dist: int = 2,
    ):
        self.entries: List[str] = list(lexicon)
        self.norm_to_canon: dict[str, str] = {}
        self.alnum_to_canon: dict[str, List[str]] = {}
        for entry in self.entries:
            n = normalize_med(entry)
            if n and n not in self.norm_to_canon:
                self.norm_to_canon[n] = entry
            ak = alnum_key(entry)
            if ak:
                self.alnum_to_canon.setdefault(ak, []).append(entry)

        self.norm_keys: List[str] = list(self.norm_to_canon.keys())
        self.min_exact_conf = min_exact_conf
        self.min_fuzzy_conf = min_fuzzy_conf
        self.min_similarity = min_similarity
        self.min_margin = min_margin
        self.max_edit_dist = max_edit_dist

    def in_lexicon(self, text: str) -> bool:
        return normalize_med(text) in self.norm_to_canon

    def _safe_non_lexicon(self, raw_clean: str) -> Tuple[str, str]:
        if not raw_clean:
            return "[UNREADABLE]", "abstain_raw"
        if normalize_med(raw_clean) in self.norm_to_canon:
            return f"{raw_clean} ?", "abstain_decollide"
        return raw_clean, "abstain_raw"

    def decode(self, raw_text: str, confidence: float = 1.0) -> DecodeDecision:
        # Strip IAM sentence-boundary artifacts (e.g. 'Neurolin .' -> 'Neurolin')
        cleaned = (raw_text or "").strip().strip(".,;:'\"`~")
        raw_clean = _WS_RE.sub(" ", cleaned.strip())
        norm = normalize_med(raw_clean)
        if not norm:
            return DecodeDecision("[UNREADABLE]", raw_clean, confidence, "abstain_raw")

        # 1. Direct case-insensitive or punctuation-normalized match
        if norm in self.norm_to_canon:
            canon = self.norm_to_canon[norm]
            if confidence >= self.min_exact_conf:
                return DecodeDecision(canon, raw_clean, confidence, "exact_lexicon", canon, 1.0, 0.0)
            pred, act = self._safe_non_lexicon(raw_clean)
            return DecodeDecision(pred, raw_clean, confidence, act, canon, 1.0, 0.0)

        ak = alnum_key(raw_clean)
        if ak in self.alnum_to_canon and len(self.alnum_to_canon[ak]) == 1:
            canon = self.alnum_to_canon[ak][0]
            if confidence >= self.min_exact_conf:
                return DecodeDecision(canon, raw_clean, confidence, "exact_lexicon", canon, 0.99, 0.0)

        if not self.norm_keys or len(norm) < 3:
            pred, act = self._safe_non_lexicon(raw_clean)
            return DecodeDecision(pred, raw_clean, confidence, act)

        # 2. Retrieve top fuzzy candidates by normalized Levenshtein similarity
        matches = process.extract(
            norm,
            self.norm_keys,
            scorer=Levenshtein.normalized_similarity,
            limit=5,
        )
        raw_nums = extract_numbers(norm)
        filtered: List[Tuple[str, float, int]] = []
        for cand_norm, sim, _ in matches:
            cand_nums = extract_numbers(cand_norm)
            # Dosage-number guard: if raw read has explicit numbers and candidate has different explicit numbers, block
            if raw_nums and cand_nums and raw_nums != cand_nums:
                continue
            dist = Levenshtein.distance(norm, cand_norm)
            filtered.append((cand_norm, float(sim), int(dist)))

        if not filtered:
            pred, act = self._safe_non_lexicon(raw_clean)
            return DecodeDecision(pred, raw_clean, confidence, act)

        top1_norm, top1_sim, top1_dist = filtered[0]
        top2_sim = filtered[1][1] if len(filtered) > 1 else 0.0
        top1_canon = self.norm_to_canon[top1_norm]
        margin = top1_sim - top2_sim

        # Short words (len <= 4) allow at most 1 edit; longer words up to max_edit_dist
        allowed_dist = 1 if len(norm) <= 4 else self.max_edit_dist

        if (
            confidence >= self.min_fuzzy_conf
            and top1_dist <= allowed_dist
            and top1_sim >= self.min_similarity
            and margin >= self.min_margin
        ):
            return DecodeDecision(
                top1_canon, raw_clean, confidence, "fuzzy_lexicon", top1_canon, top1_sim, top2_sim
            )

        pred, act = self._safe_non_lexicon(raw_clean)
        return DecodeDecision(pred, raw_clean, confidence, act, top1_canon, top1_sim, top2_sim)


def force_snap_decode(raw_text: str, lexicon: Iterable[str]) -> str:
    """Baseline naive decoder: unconditionally snaps every string to nearest lexicon medicine."""
    entries = list(lexicon)
    if not entries:
        return raw_text.strip()
    norm_to_canon = {}
    for e in entries:
        n = normalize_med(e)
        if n and n not in norm_to_canon:
            norm_to_canon[n] = e
    q = normalize_med(raw_text)
    if not q:
        return entries[0]
    if q in norm_to_canon:
        return norm_to_canon[q]
    best = process.extractOne(q, list(norm_to_canon.keys()), scorer=Levenshtein.normalized_similarity)
    return norm_to_canon[best[0]] if best else entries[0]
