#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate 11 key figures for the paper from existing data.
Run: python paper/generate_figures.py
Output: paper/figures/fig{N}_{name}.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

PROJECT = Path(__file__).parent.parent
FIG_DIR = PROJECT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 110,
})

C = {"p": "#1f77b4", "s": "#ff7f0e", "a": "#2ca02c", "w": "#d62728",
     "m": "#7f7f7f", "h": "#9467bd"}


def fig2_dataset_distribution():
    """Fig2: Class distribution bar chart."""
    fig, ax = plt.subplots(figsize=(8, 5))
    classes = ["cloudy", "rainy", "snowy", "sunny"]
    counts = [1248, 1750, 1000, 1000]
    pct = [c / sum(counts) * 100 for c in counts]
    bars = ax.bar(classes, counts, color=[C["p"], C["s"], C["a"], C["h"]],
                  edgecolor="black", linewidth=0.6)
    for bar, p in zip(bars, pct):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                f"{int(bar.get_height())}\n({p:.1f}%)",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Sample Count")
    ax.set_title("Fig 2: Dataset Class Distribution (n=4993, 5.43:1 imbalance)")
    ax.set_ylim(0, max(counts) * 1.15)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_dataset_distribution.png", bbox_inches="tight")
    plt.close()


def fig6_experiment_timeline():
    """Fig6: Experiment timeline."""
    fig, ax = plt.subplots(figsize=(13, 4))
    events = [
        (1, "E01 Baseline\n(RN50, Plat 0.8907)"),
        (2, "E02-E03\nEffNet ablations"),
        (3, "F1 Noise OFF\n(Plat 0.9077)"),
        (4, "N1-N5 Noise\nablation"),
        (5, "CLIP-FT/LP\n(un-deployable)"),
        (6, "F2 @ 256\n(FAILED 0.8891)"),
        (7, "ENS1 F1+RN50\n(0.9137 CHAMPION)"),
        (8, "Knowledge\nSedimentation"),
    ]
    ax.axhline(y=0.5, color=C["m"], linewidth=2)
    for i, (x, label) in enumerate(events):
        c = C["w"] if i in [3, 5, 7] else C["p"]
        ax.scatter(x, 0.5, s=180, color=c, zorder=3, edgecolor="black", linewidth=0.8)
        offset = 0.18 + (0.07 if i % 2 == 0 else -0.07)
        ax.annotate(label, xy=(x, 0.5), xytext=(x, 0.5 + offset),
                    ha="center", va="center", fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=C["m"], lw=0.8))
    ax.set_xlim(0.5, 8.5); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Fig 6: Experiment Timeline (red = negative evidence)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_experiment_timeline.png", bbox_inches="tight")
    plt.close()


def fig8_noise_ablation():
    """Fig8: Noise ablation bar chart."""
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = ["Noise OFF\n(F1)", "JPEG\n(N1)", "Motion Blur\n(N2)", "Gaussian\nBlur (N3)",
              "Gaussian\nNoise (N4)", "Salt&Pepper\n(N5)"]
    local = [0.9329, 0.9307, 0.9316, 0.9292, 0.9350, 0.9339]
    x = np.arange(len(labels))
    w = 0.45
    bars = ax.bar(x - w / 2, local, w, label="Local F1",
                  color=C["p"], edgecolor="black", linewidth=0.5)
    for i, v in enumerate(local):
        ax.text(i - w / 2, v + 0.0005, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    plat_y = [0.9077, 0, 0, 0, 0, 0]
    plat_colors = [C["a"]] + [C["m"]] * 5
    ax.bar(x + w / 2, plat_y, w, label="Platform F1",
           color=plat_colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.text(0 + w / 2, 0.9077 + 0.003, "0.9077", ha="center", va="bottom",
            fontsize=10, fontweight="bold", color=C["a"])
    for i in range(1, 6):
        ax.text(i + w / 2, 0.005, "n/a", ha="center", va="bottom",
                fontsize=8, color=C["m"], style="italic")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Macro F1")
    ax.set_title("Fig 8: Noise Ablation - Local effect small (±0.004); only F1 verified on Platform")
    ax.set_ylim(0.91, 0.95)
    ax.axhline(y=0.9329, color=C["p"], linestyle="--", alpha=0.4)
    ax.text(5.4, 0.9332, "F1 baseline", color=C["p"], fontsize=8)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig8_noise_ablation.png", bbox_inches="tight")
    plt.close()


def fig14_local_vs_platform():
    """Fig14: Local vs Platform comparison."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    models = ["ResNet50\n(E01)", "EffNet Full\n(E03)", "EffNet F1\nNoise OFF", "F1+RN50\n(ENS1)"]
    local = [0.9017, 0.9059, 0.9329, 0.9341]
    plat_real = [0.8907, None, 0.9077, 0.9137]
    x = np.arange(len(models)); w = 0.32
    ax.bar(x - w / 2, local, w, label="Local F1 (499 val)", color=C["p"], edgecolor="black")
    plat_y = [v if v is not None else 0 for v in plat_real]
    plat_colors = [C["a"] if v is not None else C["m"] for v in plat_real]
    ax.bar(x + w / 2, plat_y, w, label="Platform F1",
           color=plat_colors, edgecolor="black", alpha=0.85)
    for i, v in enumerate(local):
        ax.text(i - w / 2, v + 0.001, f"{v:.4f}", ha="center", fontsize=8)
    for i, v in enumerate(plat_real):
        if v is not None:
            ax.text(i + w / 2, v + 0.001, f"{v:.4f}", ha="center", fontsize=8,
                    fontweight="bold", color=C["a"])
        else:
            ax.text(i + w / 2, 0.001, "n/a", ha="center", fontsize=8,
                    color=C["m"], style="italic")
    for i in range(len(models)):
        if plat_real[i] is not None:
            gap = local[i] - plat_real[i]
            ax.annotate(f"gap={gap:.4f}",
                        xy=(i, max(local[i], plat_real[i]) + 0.006),
                        ha="center", fontsize=9,
                        color=C["w"] if gap > 0.025 else C["m"])
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("Macro F1")
    ax.set_title("Fig 14: Local vs Platform F1 - ENS1 wins on both metrics")
    ax.set_ylim(0.85, 0.96); ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig14_local_vs_platform.png", bbox_inches="tight")
    plt.close()


def fig15_platform_gap():
    """Fig15: Platform gap comparison."""
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["E01\n(RN50)", "F1\n(EffNet OFF)", "F2\n(EffNet 256)", "ENS1\n(F1+RN50)"]
    gaps = [0.011, 0.025, 0.048, 0.020]
    colors = [C["m"], C["p"], C["w"], C["a"]]
    bars = ax.bar(labels, gaps, color=colors, edgecolor="black")
    for bar, g in zip(bars, gaps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f"{g:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Local - Platform F1")
    ax.set_title("Fig 15: Platform Gap - F2 (256) has 4x bigger gap than E01")
    ax.axhline(y=0.025, color=C["p"], linestyle="--", alpha=0.5, label="F1 reference (0.025)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig15_platform_gap.png", bbox_inches="tight")
    plt.close()


def fig17_weight_sweep():
    """Fig17: Ensemble weight sweep."""
    fig, ax = plt.subplots(figsize=(9, 5))
    weights = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    local_f1 = [0.9312, 0.9332, 0.9340, 0.9341, 0.9341, 0.9341, 0.9341, 0.9341, 0.9340]
    plat_f1_map = {0.2: 0.9126, 0.7: 0.9137}
    ax.plot(weights, local_f1, "o-", color=C["p"], label="Local F1 (499 val)",
            linewidth=2, markersize=8)
    plat_x = list(plat_f1_map.keys()); plat_y = list(plat_f1_map.values())
    ax.plot(plat_x, plat_y, "s", color=C["w"], label="Platform F1 (verified)",
            markersize=14, zorder=5)
    ax.scatter([0.7, 0.7], [0.9341, 0.9137], s=300,
               facecolors="none", edgecolors=C["a"], linewidth=2.5,
               label="Chosen ENS1 (0.7/0.3)")
    ax.annotate("Local plateau 0.75-0.90\n(5/499 val can't distinguish)",
                xy=(0.82, 0.9341), xytext=(0.45, 0.9290),
                arrowprops=dict(arrowstyle="->", color=C["m"]),
                fontsize=9, color=C["m"])
    ax.annotate("Plat -0.0011\nvs 0.7/0.3",
                xy=(0.75, 0.9126), xytext=(0.3, 0.9180),
                arrowprops=dict(arrowstyle="->", color=C["w"]),
                fontsize=9, color=C["w"])
    ax.set_xlabel("Weight on F1 (F1+RN50)")
    ax.set_ylabel("Macro F1")
    ax.set_title("Fig 17: Weight Sweep - Local plateau misleads; Platform has 0.0011 spread")
    ax.legend(loc="lower left"); ax.grid(alpha=0.3); ax.set_ylim(0.905, 0.94)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig17_weight_sweep.png", bbox_inches="tight")
    plt.close()


def fig21_training_curve():
    """Fig21: Training loss/F1 curve from F1 model JSON."""
    hist_path = PROJECT / "models" / "training_history.json"
    with open(hist_path) as f:
        h = json.load(f)
    epochs = np.arange(1, len(h["train_loss"]) + 1)
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(epochs, h["train_loss"], "o-", color=C["p"], label="Train Loss", linewidth=2)
    ax1.plot(epochs, h["val_loss"], "s-", color=C["s"], label="Val Loss", linewidth=2)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend(loc="upper right"); ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(epochs, h["val_f1"], "^-", color=C["a"], label="Val F1", linewidth=2)
    best_ep = int(np.argmax(h["val_f1"])) + 1
    ax2.axvline(x=best_ep, color=C["w"], linestyle="--", alpha=0.6)
    ax2.text(best_ep + 0.3, max(h["val_f1"]) - 0.005,
             f"Best F1={max(h['val_f1']):.4f}\n@ epoch {best_ep}",
             color=C["w"], fontsize=9)
    ax2.set_ylabel("Macro F1"); ax2.set_ylim(0.85, 0.95)
    ax2.legend(loc="lower right")
    plt.title("Fig 21: F1 Model Training (Full FT, Noise OFF, EMA, LS=0.1)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig21_training_curve.png", bbox_inches="tight")
    plt.close()


def fig22_noise_curves():
    """Fig22: Val F1 curves across noise experiments."""
    files = {
        "F1 (Noise OFF)": "training_history.json",
        "N1 jpeg": "training_history_N1_jpeg.json",
        "N2 motion": "training_history_N2_motion_blur.json",
        "N3 blur": "training_history_N3_gaussian_blur.json",
        "N4 gaussian": "training_history_N4_gaussian.json",
        "N5 s&p": "training_history_N5_salt_pepper.json",
    }
    fig, ax = plt.subplots(figsize=(10, 5.5))
    palette = ["#000000", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for i, (label, fname) in enumerate(files.items()):
        p = PROJECT / "models" / fname
        if not p.exists():
            continue
        with open(p) as f:
            h = json.load(f)
        epochs = np.arange(1, len(h["val_f1"]) + 1)
        ls = "-" if "F1" in label else "--"
        ax.plot(epochs, h["val_f1"], ls, color=palette[i], label=label, linewidth=1.8)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation Macro F1")
    ax.set_title("Fig 22: Validation F1 across Noise Ablations (Local)")
    ax.legend(loc="lower right", fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig22_noise_curves.png", bbox_inches="tight")
    plt.close()


def fig24_research_loop():
    """Fig24: Research loop schematic."""
    fig, ax = plt.subplots(figsize=(8, 7))
    boxes = [
        ("Hypothesis", 0.5, 0.92, C["p"]),
        ("Experiment", 0.5, 0.65, C["a"]),
        ("Evidence", 0.5, 0.38, C["h"]),
        ("New\nHypothesis", 0.5, 0.12, C["s"]),
    ]
    for text, x, y, c in boxes:
        box = FancyBboxPatch((x - 0.18, y - 0.06), 0.36, 0.12,
                             boxstyle="round,pad=0.02", linewidth=2,
                             edgecolor="black", facecolor=c, alpha=0.85)
        ax.add_patch(box)
        ax.text(x, y, text, ha="center", va="center", fontsize=12,
                fontweight="bold", color="white")
    for y1, y2 in [(0.86, 0.71), (0.59, 0.44), (0.32, 0.18)]:
        ax.annotate("", xy=(0.5, y2), xytext=(0.5, y1),
                    arrowprops=dict(arrowstyle="->", lw=2, color="black"))
    ax.annotate("", xy=(0.32, 0.38), xytext=(0.5, 0.12),
                arrowprops=dict(arrowstyle="->", lw=2, color=C["w"],
                                connectionstyle="arc3,rad=0.4"))
    ax.text(0.22, 0.24, "negative\nresult", color=C["w"], fontsize=9, ha="center")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Fig 24: Research Loop - Hypothesis -> Experiment -> Evidence",
                 fontsize=12, pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig24_research_loop.png", bbox_inches="tight")
    plt.close()


def fig16_ensemble_framework():
    """Fig16: Ensemble framework schematic."""
    fig, ax = plt.subplots(figsize=(10, 5))
    f1_box = FancyBboxPatch((0.05, 0.65), 0.25, 0.18, boxstyle="round,pad=0.02",
                             linewidth=1.5, edgecolor="black", facecolor=C["p"], alpha=0.85)
    rn_box = FancyBboxPatch((0.05, 0.30), 0.25, 0.18, boxstyle="round,pad=0.02",
                             linewidth=1.5, edgecolor="black", facecolor=C["s"], alpha=0.85)
    ax.add_patch(f1_box); ax.add_patch(rn_box)
    ax.text(0.175, 0.74, "EffNet-B0\n(F1)", ha="center", va="center", fontsize=11,
            fontweight="bold", color="white")
    ax.text(0.175, 0.39, "ResNet50\n(ABL0)", ha="center", va="center", fontsize=11,
            fontweight="bold", color="white")
    ax.annotate("", xy=(0.55, 0.55), xytext=(0.31, 0.55),
                arrowprops=dict(arrowstyle="->", lw=2))
    sum_box = FancyBboxPatch((0.40, 0.45), 0.30, 0.20, boxstyle="round,pad=0.02",
                             linewidth=1.5, edgecolor="black", facecolor=C["a"], alpha=0.85)
    ax.add_patch(sum_box)
    ax.text(0.55, 0.58, "Weighted Logit\nAverage", ha="center", va="center", fontsize=11,
            fontweight="bold", color="white")
    ax.text(0.55, 0.49, "0.7 x F1 + 0.3 x RN50\n+ h-flip TTA", ha="center", va="center",
            fontsize=9, color="white", style="italic")
    ax.annotate("", xy=(0.85, 0.55), xytext=(0.71, 0.55),
                arrowprops=dict(arrowstyle="->", lw=2))
    out_box = FancyBboxPatch((0.78, 0.45), 0.18, 0.20, boxstyle="round,pad=0.02",
                              linewidth=1.5, edgecolor="black", facecolor=C["w"], alpha=0.85)
    ax.add_patch(out_box)
    ax.text(0.87, 0.55, "argmax\n-> Label", ha="center", va="center", fontsize=10,
            fontweight="bold", color="white")
    ax.text(0.36, 0.61, "0.7", fontsize=12, color=C["p"], fontweight="bold")
    ax.text(0.36, 0.50, "0.3", fontsize=12, color=C["s"], fontweight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Fig 16: Ensemble Framework (F1 + ResNet50, 0.7/0.3)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig16_ensemble_framework.png", bbox_inches="tight")
    plt.close()


def fig4_pipeline():
    """Fig4: End-to-end pipeline schematic."""
    fig, ax = plt.subplots(figsize=(7, 9))
    steps = [
        ("Dataset\n(4494 train / 499 val)", C["m"]),
        ("Augmentation\n(RRC, Flip, Rot, ColorJitter)", C["p"]),
        ("Backbone\n(EffNet-B0 / ResNet50)", C["a"]),
        ("Classifier\n(4-way FC)", C["h"]),
        ("EMA\n(decay=0.999)", C["s"]),
        ("Inference\n(Resize 256 + CC 224)", C["p"]),
        ("TTA\n(h-flip x2 models)", C["a"]),
        ("Logit Average\n(0.7/0.3)", C["h"]),
        ("Submission\n(F1+RN50)", C["w"]),
    ]
    for i, (text, c) in enumerate(steps):
        y = 1 - (i + 1) * 0.105
        box = FancyBboxPatch((0.15, y - 0.04), 0.7, 0.08, boxstyle="round,pad=0.01",
                             linewidth=1.2, edgecolor="black", facecolor=c, alpha=0.85)
        ax.add_patch(box)
        ax.text(0.5, y, text, ha="center", va="center", fontsize=10,
                fontweight="bold", color="white")
        if i < len(steps) - 1:
            ax.annotate("", xy=(0.5, y - 0.045), xytext=(0.5, y - 0.06),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Fig 4: End-to-End Pipeline (Training + Inference)", fontsize=12, pad=15)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_pipeline.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    print("Generating 11 key figures...")
    fig2_dataset_distribution(); print("  Fig 2: Dataset distribution")
    fig4_pipeline(); print("  Fig 4: Pipeline")
    fig6_experiment_timeline(); print("  Fig 6: Experiment timeline")
    fig8_noise_ablation(); print("  Fig 8: Noise ablation")
    fig14_local_vs_platform(); print("  Fig 14: Local vs Platform")
    fig15_platform_gap(); print("  Fig 15: Platform gap")
    fig16_ensemble_framework(); print("  Fig 16: Ensemble framework")
    fig17_weight_sweep(); print("  Fig 17: Weight sweep")
    fig21_training_curve(); print("  Fig 21: Training curve (F1)")
    fig22_noise_curves(); print("  Fig 22: Noise curves")
    fig24_research_loop(); print("  Fig 24: Research loop")
    print(f"\nAll figures saved to: {FIG_DIR}")
    for f in sorted(FIG_DIR.glob("fig*.png")):
        print(f"  {f.name} ({f.stat().st_size // 1024} KB)")