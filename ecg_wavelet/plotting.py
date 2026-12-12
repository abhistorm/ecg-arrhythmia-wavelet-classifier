"""Figure generation (matplotlib, headless Agg backend).

All three figures are drawn from the actual run data of
``scripts/demo.py``: example synthetic beats per class, the test
confusion matrix, and training curves with per-class F1.  Every
figure is labelled as synthetic-data simulation output.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import CLASS_NAMES, R_PEAK_INDEX, SAMPLE_RATE_HZ  # noqa: E402

SYNTHETIC_NOTE = "Synthetic data simulation -- not real patient ECG"


def plot_example_beats(
    beats: np.ndarray, labels: np.ndarray, out_path: str | Path, seed: int = 0
) -> Path:
    """Mean beat +/- 1 SD and example traces for each class."""
    rng = np.random.default_rng(seed)
    t_ms = (np.arange(beats.shape[1]) - R_PEAK_INDEX) * (1000.0 / SAMPLE_RATE_HZ)
    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(15, 3.2), sharey=True)
    for c, ax in enumerate(axes):
        members = beats[labels == c]
        mean = members.mean(axis=0)
        std = members.std(axis=0)
        examples = members[rng.choice(len(members), size=min(6, len(members)),
                                       replace=False)]
        for ex in examples:
            ax.plot(t_ms, ex, color="0.75", linewidth=0.7, alpha=0.8)
        ax.fill_between(t_ms, mean - std, mean + std, color="tab:blue",
                        alpha=0.25, label="mean +/- 1 SD")
        ax.plot(t_ms, mean, color="tab:blue", linewidth=1.8, label="class mean")
        ax.axhline(0, color="0.4", linewidth=0.6)
        ax.axvline(0, color="0.4", linewidth=0.6, linestyle="--")
        ax.set_title(f"{CLASS_NAMES[c]}\n(n={len(members)})", fontsize=10)
        ax.set_xlabel("ms rel. to R peak")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("amplitude (a.u.)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Synthetic ECG beat classes\n{SYNTHETIC_NOTE}", fontsize=12)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm: np.ndarray, out_path: str | Path, title: str = "Test confusion matrix"
) -> Path:
    """Annotated confusion matrix with counts and row percentages."""
    cm = np.asarray(cm, dtype=int)
    row_totals = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row_totals, out=np.zeros_like(cm, dtype=float),
                    where=row_totals > 0) * 100.0
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30, ha="left")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    threshold = 55.0
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(
                j, i, f"{cm[i, j]}\n{pct[i, j]:.1f}%",
                ha="center", va="center", fontsize=9,
                color="white" if pct[i, j] > threshold else "black",
            )
    fig.colorbar(image, ax=ax, label="row %")
    ax.set_title(f"{title} (MLP)\n{SYNTHETIC_NOTE}", fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_training_and_f1(
    history: dict,
    per_class_f1: dict[str, float],
    baseline_per_class_f1: dict[str, float],
    out_path: str | Path,
) -> Path:
    """Training/validation curves (left) and per-class F1 bars (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="train loss", color="tab:blue")
    if history.get("val_loss"):
        ax1.plot(epochs, history["val_loss"], label="validation loss",
                 color="tab:orange")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("cross-entropy + L2")
    ax1.grid(alpha=0.25)
    ax1b = ax1.twinx()
    if history.get("val_macro_f1"):
        ax1b.plot(epochs, history["val_macro_f1"], label="val macro-F1",
                  color="tab:green", linestyle="--")
        best = int(history.get("best_epoch", -1))
        if 0 <= best < len(epochs):
            ax1b.axvline(best + 1, color="tab:green", alpha=0.4, linestyle=":")
            ax1b.annotate(f"best epoch {best + 1}", (best + 1, 0.55),
                           fontsize=8, color="tab:green")
    ax1b.set_ylabel("validation macro-F1")
    ax1b.set_ylim(0.4, 1.02)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="center right")
    ax1.set_title("Training curves")

    x = np.arange(len(CLASS_NAMES))
    mlp_f1 = [per_class_f1[name] for name in CLASS_NAMES]
    base_f1 = [baseline_per_class_f1[name] for name in CLASS_NAMES]
    ax2.bar(x - 0.2, mlp_f1, width=0.4, label="MLP", color="tab:blue")
    ax2.bar(x + 0.2, base_f1, width=0.4, label="nearest centroid",
            color="tab:grey")
    for xi, value in zip(x - 0.2, mlp_f1):
        ax2.text(xi, value + 0.012, f"{value:.3f}", ha="center", fontsize=8)
    for xi, value in zip(x + 0.2, base_f1):
        ax2.text(xi, value + 0.012, f"{value:.3f}", ha="center", fontsize=8)
    ax2.set_xticks(x, CLASS_NAMES, rotation=20, ha="left")
    ax2.set_ylabel("test F1")
    ax2.set_ylim(0, 1.18)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.set_title("Per-class test F1: MLP vs baseline")

    fig.suptitle(SYNTHETIC_NOTE, fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
