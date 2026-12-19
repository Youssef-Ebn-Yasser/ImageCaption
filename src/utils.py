"""Utility helpers: reproducibility, device selection, BLEU, and visualization."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preference: str = "auto") -> torch.device:
    pref = preference.lower()
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("CUDA requested but not available.")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Dict, path: str | Path) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _ngram_counts(tokens: Sequence[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_corpus_bleu(
    references_list: Sequence[Sequence[Sequence[str]]],
    hypotheses: Sequence[Sequence[str]],
    max_n: int = 4,
) -> Dict[str, float]:
    """Compute smoothed corpus BLEU-1..BLEU-N without external NLTK data."""
    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    ref_len = 0
    hyp_len = 0

    for refs, hyp in zip(references_list, hypotheses):
        hyp_len += len(hyp)
        if refs:
            closest_ref = min(refs, key=lambda r: (abs(len(r) - len(hyp)), len(r)))
            ref_len += len(closest_ref)

        for n in range(1, max_n + 1):
            hyp_ngrams = _ngram_counts(hyp, n)
            max_ref_ngrams: Counter = Counter()
            for ref in refs:
                ref_ngrams = _ngram_counts(ref, n)
                for ng, cnt in ref_ngrams.items():
                    if cnt > max_ref_ngrams[ng]:
                        max_ref_ngrams[ng] = cnt
            for ng, cnt in hyp_ngrams.items():
                clipped_counts[n - 1] += min(cnt, max_ref_ngrams[ng])
            total_counts[n - 1] += sum(hyp_ngrams.values())

    if hyp_len == 0:
        return {f"bleu_{k}": 0.0 for k in range(1, max_n + 1)}

    if hyp_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1.0 - ref_len / max(hyp_len, 1))

    # Add-1 smoothing for zero counts on small datasets
    precisions = []
    for n in range(max_n):
        c = clipped_counts[n]
        t = total_counts[n]
        if t == 0:
            precisions.append(1e-9)
        elif c == 0:
            precisions.append(1.0 / (t + 1.0))
        else:
            precisions.append(c / t)

    scores = {}
    for k in range(1, max_n + 1):
        log_avg = sum(math.log(max(p, 1e-12)) for p in precisions[:k]) / k
        scores[f"bleu_{k}"] = float(bp * math.exp(log_avg))
    return scores


def plot_training_curves(
    text_ae_history: Dict[str, List[float]],
    vae_history: Dict[str, List[float]],
    save_path: str | Path,
) -> None:
    """Save clean training & validation curves for Stage 1 and Stage 2."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Residual Additive VAE — Training Progress", fontsize=14, fontweight="bold")

    # 1. Stage 1 Text AE loss
    ax = axes[0, 0]
    if text_ae_history.get("train_loss"):
        epochs = range(1, len(text_ae_history["train_loss"]) + 1)
        ax.plot(epochs, text_ae_history["train_loss"], label="Train CE Loss", lw=2)
        if text_ae_history.get("val_loss"):
            ax.plot(epochs, text_ae_history["val_loss"], label="Val CE Loss", lw=2, linestyle="--")
    ax.set_title("Stage 1: Text Autoencoder Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. Stage 2 VAE Total & Reconstruction Loss
    ax = axes[0, 1]
    if vae_history.get("train_total"):
        epochs = range(1, len(vae_history["train_total"]) + 1)
        ax.plot(epochs, vae_history["train_total"], label="Train Total", lw=2)
        ax.plot(epochs, vae_history["train_recon"], label="Train MSE (img+txt)", lw=1.8)
        ax.plot(epochs, vae_history["train_kl"], label="Train KL", lw=1.5, linestyle=":")
        if vae_history.get("val_recon"):
            ax.plot(epochs, vae_history["val_recon"], label="Val MSE (img+txt)", lw=1.8, linestyle="--")
    ax.set_title("Stage 2: Residual VAE Losses")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. Subtraction Recovery Cosine Similarity
    ax = axes[1, 0]
    if vae_history.get("val_txt_cosine"):
        epochs = range(1, len(vae_history["val_txt_cosine"]) + 1)
        ax.plot(
            epochs,
            vae_history["val_txt_cosine"],
            label="cos(y_hat - v_img, e_txt)",
            lw=2,
            color="#2a9d8f",
        )
        ax.plot(
            epochs,
            vae_history["val_comb_cosine"],
            label="cos(y_hat, v_img + e_txt)",
            lw=2,
            color="#e76f51",
            linestyle="--",
        )
    ax.set_title("Embedding Recovery (After Image Subtraction)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cosine Similarity")
    ax.set_ylim(-0.2, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. Validation BLEU Scores
    ax = axes[1, 1]
    if vae_history.get("val_bleu1"):
        epochs = range(1, len(vae_history["val_bleu1"]) + 1)
        ax.plot(epochs, vae_history["val_bleu1"], label="BLEU-1", lw=2, color="#264653")
        ax.plot(epochs, vae_history["val_bleu4"], label="BLEU-4", lw=2, color="#f4a261")
    ax.set_title("Validation Caption Quality (Greedy Decode)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    ensure_dir(Path(save_path).parent)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_grid(
    samples: List[Dict],
    save_path: str | Path,
    cols: int = 2,
) -> None:
    """Save a visual grid of images with GT, predicted, sampled, and retrieved captions."""
    if not samples:
        return
    n = len(samples)
    cols = min(cols, n)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(7.5 * cols, 4.6 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    elif cols == 1:
        axes = np.array([[a] for a in axes])

    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        if idx >= n:
            ax.axis("off")
            continue

        item = samples[idx]
        img = Image.open(item["image_path"]).convert("RGB")
        ax.imshow(img)
        ax.axis("off")

        gt = item["ground_truth"]
        pred = item["predicted"]
        retrieved = item.get("retrieved", "")
        sim = item.get("txt_cosine", 0.0)
        lines = [
            f"GT: {gt}",
            f"Pred (y_hat - img): {pred}",
        ]
        if retrieved:
            lines.append(f"Nearest GT: {retrieved}")
        if item.get("diverse"):
            lines.append(f"Sampled: {item['diverse'][0]}")
        lines.append(f"Recovery cos(e_hat, e_gt) = {sim:.3f}")

        ax.set_title("\n".join(lines), fontsize=9.5, loc="left", pad=8)

    fig.suptitle(
        "Residual Additive VAE — Test Predictions (Image -> VAE -> y_hat -> y_hat - Image -> Text)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    ensure_dir(Path(save_path).parent)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
