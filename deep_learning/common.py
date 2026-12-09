"""Shared helpers for the deep-learning experiments."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_science.config import FIGURES_DIR


def plot_history(loss, val_loss, acc, val_acc, title: str, filename: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(loss, label="train"); axes[0].plot(val_loss, label="validation")
    axes[0].set_title(f"{title} - loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
    axes[1].plot(acc, label="train"); axes[1].plot(val_acc, label="validation")
    axes[1].set_title(f"{title} - accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=120)
    plt.close(fig)
