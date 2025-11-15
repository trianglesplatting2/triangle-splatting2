"""
plot_training_metrics.py
Generates a PNG with four plots showing the evolution of the training
[L1, PSNR, SSIM, LPIPS]
Input: train.log
Output: metrics.png
"""

import re
import numpy as np
import matplotlib.pyplot as plt

LOGFILE = "train.log"
OUTFILE = "metrics.png"

# Regex for parsing logs
pattern = re.compile(
    r"\[ITER (\d+)\] Evaluating (train|test): "
    r"L1 ([0-9.]+).*?PSNR ([0-9.]+).*?SSIM ([0-9.]+).*?LPIPS ([0-9.]+)"
)

# Storage
metrics = {"train": {"L1": [], "PSNR": [], "SSIM": [], "LPIPS": [], "iter": []},
           "test":  {"L1": [], "PSNR": [], "SSIM": [], "LPIPS": [], "iter": []}}

with open(LOGFILE, "r") as f:
    for line in f:
        m = pattern.search(line)
        if m:
            iter_num = int(m.group(1))
            split = m.group(2)
            metrics[split]["iter"].append(iter_num)
            metrics[split]["L1"].append(float(m.group(3)))
            metrics[split]["PSNR"].append(float(m.group(4)))
            metrics[split]["SSIM"].append(float(m.group(5)))
            metrics[split]["LPIPS"].append(float(m.group(6)))

# Reference lines
REFERENCE = {
    "L1":    {"good": 0.02,  "excellent": 0.015},
    "PSNR":  {"good": 28.0,  "excellent": 30.0},
    "SSIM":  {"good": 0.92,  "excellent": 0.95},
    "LPIPS": {"good": 0.25,  "excellent": 0.20},
}

# Metric + dataset explanation
EXPLANATION_TEXT = (
    "Metric explanations:\n"
    "• L1 Loss  – Pixel absolute error (lower = better)\n"
    "• PSNR     – Reconstruction quality in dB (higher = better)\n"
    "• SSIM     – Structural similarity (higher = better)\n"
    "• LPIPS    – Perceptual difference (lower = better)\n\n"
    "Dataset splits:\n"
    "• Train – Images the model learns from during training\n"
    "• Test  – Unseen images used to measure generalization\n"
    "           (Test metrics usually lower than Train)"
)

# Create figure with 2x2 grid for metrics
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
metrics_list = ["L1", "PSNR", "SSIM", "LPIPS"]

for ax, mname in zip(axes, metrics_list):
    ax.plot(metrics["train"]["iter"], metrics["train"][mname], label="train")
    ax.plot(metrics["test"]["iter"],  metrics["test"][mname],  label="test")
    ax.axhline(REFERENCE[mname]["good"], linestyle="--", linewidth=1, label="good value")
    ax.axhline(REFERENCE[mname]["excellent"], linestyle=":", linewidth=1, label="excellent value")
    ax.set_title(mname)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(mname)
    ax.grid(True)

# Combined legend
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=10)

# Add explanation as a text box at the bottom, aligned left
fig.text(
    0.01, 0.01,  # slightly inside the figure
    EXPLANATION_TEXT,
    ha="left", va="bottom",
    fontsize=10,
    family="monospace"
)

# Adjust layout so nothing overlaps
plt.tight_layout(rect=[0, 0.15, 1, 0.95])
plt.savefig(OUTFILE, dpi=200)
plt.close(fig)

print(f"Saved combined metric plot to {OUTFILE}")