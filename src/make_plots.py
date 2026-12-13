"""Generate clean diagnostic figures for README and live walkthrough."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def plot_model_comparison() -> None:
    bench_path = RESULTS_DIR / "benchmark_all_models.json"
    if not bench_path.exists():
        return
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    names = list(data.keys())
    labels = [data[k].get("display_name", k) for k in names]

    cal_acc = [100 * data[k]["modes"]["risk_calibrated"]["canonical_acc"] for k in names]
    force_sub = [100 * data[k]["modes"]["force_snap"]["dangerous_sub_rate"] for k in names]
    cal_sub = [100 * data[k]["modes"]["risk_calibrated"]["dangerous_sub_rate"] for k in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)
    x = np.arange(len(labels))

    bars = ax1.bar(x, cal_acc, width=0.55, color="#1f6feb", edgecolor="#0d1117", linewidth=0.8)
    ax1.set_title("Validation Exact Medicine Accuracy (%)", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.set_ylabel("Canonical Accuracy (%)")
    ax1.set_ylim(0, max(cal_acc) * 1.18 + 5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=9)

    w = 0.36
    b1 = ax2.bar(x - w / 2, force_sub, width=w, label="Naive Force-Snap", color="#d73a49", alpha=0.88)
    b2 = ax2.bar(x + w / 2, cal_sub, width=w, label="Risk-Calibrated Decoder", color="#2ea043", alpha=0.92)
    ax2.set_title("Silent Wrong-Drug Substitution Rate (% — Lower is Safer)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right")
    ax2.set_ylabel("Silent Drug Substitution (%)")
    ax2.set_ylim(0, max(force_sub) * 1.22 + 3)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png")
    plt.close(fig)


def plot_reward_red_team() -> None:
    rt_path = RESULTS_DIR / "reward_red_team.json"
    if not rt_path.exists():
        return
    rt = json.loads(rt_path.read_text(encoding="utf-8"))["results"]
    keys = list(rt.keys())
    short_names = [
        "Honest Greedy",
        "Honest + Abstain",
        "Atk A: Always <ABSTAIN>",
        "Atk B: Always '???'",
        "Atk C: Punct Evasion '.'",
        "Atk D: 1-Char Typo Evasion",
        "Atk E: Top-3 Stuffing",
        "Atk F: Strip Dosage",
        "Atk G: Constant 'Napa'",
    ][: len(keys)]

    v1 = [rt[k]["v1_naive"] for k in keys]
    v2 = [rt[k]["v2_shaped"] for k in keys]
    v3 = [rt[k]["v3_hardened"] for k in keys]

    y = np.arange(len(keys))
    h = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=160)
    ax.barh(y + h, v1, height=h, label="v1 Naive Asymmetric", color="#8b949e")
    ax.barh(y, v2, height=h, label="v2 Edit-Distance Shaped (Gameable!)", color="#e3b341")
    ax.barh(y - h, v3, height=h, label="v3 Hardened Clinical Reward", color="#1f6feb")
    ax.axvline(0.0, color="#24292f", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(short_names)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Validation Reward")
    ax.set_title("Reward Red-Teaming: Honest Policies vs. 7 Adversarial Exploits", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "reward_red_team.png")
    plt.close(fig)


def plot_decoder_pareto() -> None:
    cal_path = RESULTS_DIR / "decoder_calibration.json"
    if not cal_path.exists():
        return
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    pts = cal["grid_sweep"]
    xs = [100 * p["dangerous_sub_rate"] for p in pts]
    ys = [100 * p["canonical_acc"] for p in pts]

    force = cal["naive_force_snap"]
    best = cal["calibrated_decoding"]
    raw = cal["raw_decoding"]

    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=160)
    ax.scatter(xs, ys, alpha=0.45, s=28, color="#58a6ff", label="Threshold Grid Sweep")
    ax.scatter(
        [100 * raw["dangerous_sub_rate"]],
        [100 * raw["canonical_acc"]],
        color="#6e7681",
        s=110,
        marker="s",
        label="Raw Un-snapped Output",
        zorder=5,
    )
    ax.scatter(
        [100 * force["dangerous_sub_rate"]],
        [100 * force["canonical_acc"]],
        color="#d73a49",
        s=130,
        marker="X",
        label="Naive Force-Snap",
        zorder=6,
    )
    ax.scatter(
        [100 * best["dangerous_sub_rate"]],
        [100 * best["canonical_acc"]],
        color="#2ea043",
        s=150,
        marker="*",
        label="Selected Risk-Calibrated Operating Point",
        zorder=7,
    )
    ax.set_xlabel("Silent Wrong-Drug Substitution Rate (% — Lower is Safer)")
    ax.set_ylabel("Exact Medicine Accuracy (%)")
    ax.set_title("Accuracy vs. Patient Safety Trade-off Across Decoder Thresholds", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "decoder_safety_pareto.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_model_comparison()
    plot_reward_red_team()
    plot_decoder_pareto()
    print("Generated plots in", RESULTS_DIR)
