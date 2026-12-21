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


def compute_diversity_metrics(caption_sets: Sequence[Sequence[Sequence[str]]]) -> Dict[str, float]:
    """Compute mean Div-1 and Div-2 (unique unigram/bigram ratios) across K captions per image."""
    div1_list: List[float] = []
    div2_list: List[float] = []
    for caps in caption_sets:
        unigrams: List[str] = []
        bigrams: List[Tuple[str, str]] = []
        for toks in caps:
            unigrams.extend(toks)
            if len(toks) >= 2:
                bigrams.extend(zip(toks[:-1], toks[1:]))
        if unigrams:
            div1_list.append(len(set(unigrams)) / len(unigrams))
        if bigrams:
            div2_list.append(len(set(bigrams)) / len(bigrams))
    return {
        "div_1": float(np.mean(div1_list)) if div1_list else 0.0,
        "div_2": float(np.mean(div2_list)) if div2_list else 0.0,
    }


def compute_cider_d(
    references_list: Sequence[Sequence[Sequence[str]]],
    hypotheses: Sequence[Sequence[str]],
    max_n: int = 4,
    sigma: float = 6.0,
) -> float:
    """Compute corpus CIDEr-D (Vedantam et al., CVPR 2015) in pure Python (no Java/NLTK).

    Returns standard pycocoevalcap decimal scale (e.g., 0.30 - 1.50; multiply by 100 for MS COCO
    leaderboard notation like 144.5).
    """
    n_imgs = len(references_list)
    if n_imgs == 0:
        return 0.0

    # Document frequency per n-gram across images (each image counts once per n-gram)
    doc_freq: List[Counter] = [Counter() for _ in range(max_n)]
    ref_counts_all: List[List[List[Counter]]] = []
    for refs in references_list:
        per_ref_n: List[List[Counter]] = []
        seen_per_n: List[set] = [set() for _ in range(max_n)]
        for ref in refs:
            counts_n = [_ngram_counts(ref, n) for n in range(1, max_n + 1)]
            per_ref_n.append(counts_n)
            for idx in range(max_n):
                seen_per_n[idx].update(counts_n[idx].keys())
        for idx in range(max_n):
            for ng in seen_per_n[idx]:
                doc_freq[idx][ng] += 1
        ref_counts_all.append(per_ref_n)

    ref_log_n = math.log(max(float(n_imgs), 1.0))

    def _to_tfidf_vec(counts: Counter, n_idx: int) -> Tuple[Dict, float]:
        total = max(float(sum(counts.values())), 1.0)
        vec: Dict = {}
        norm_sq = 0.0
        for ng, cnt in counts.items():
            df = max(float(doc_freq[n_idx].get(ng, 0)), 1.0)
            idf = ref_log_n - math.log(df) if ref_log_n > math.log(df) else 0.0
            val = (cnt / total) * idf
            vec[ng] = val
            norm_sq += val * val
        return vec, math.sqrt(norm_sq)

    scores: List[float] = []
    for refs, per_ref_n, hyp in zip(references_list, ref_counts_all, hypotheses):
        if not refs:
            scores.append(0.0)
            continue
        hyp_len = len(hyp)
        hyp_counts_n = [_ngram_counts(hyp, n) for n in range(1, max_n + 1)]

        n_scores: List[float] = []
        for n_idx in range(max_n):
            vec_h, norm_h = _to_tfidf_vec(hyp_counts_n[n_idx], n_idx)
            ref_sim_sum = 0.0
            for ref, ref_counts_n in zip(refs, per_ref_n):
                vec_r, norm_r = _to_tfidf_vec(ref_counts_n[n_idx], n_idx)
                if norm_h > 0.0 and norm_r > 0.0:
                    dot = 0.0
                    for ng, vh in vec_h.items():
                        vr = vec_r.get(ng)
                        if vr is not None:
                            dot += min(vh, vr) * vr
                    sim = dot / (norm_h * norm_r)
                else:
                    sim = 0.0
                delta = float(hyp_len - len(ref))
                sim *= math.exp(-(delta * delta) / (2.0 * sigma * sigma))
                ref_sim_sum += sim
            n_scores.append(ref_sim_sum / max(len(refs), 1))
        scores.append(sum(n_scores) / max_n)

    # Standard CIDEr-D scaling factor is 10.0
    return float(10.0 * (sum(scores) / n_imgs))


def compute_pycocoevalcap_metrics(
    references_str_list: Sequence[Sequence[str]],
    hypotheses_str_list: Sequence[str],
) -> Dict[str, float]:
    """Evaluate using standard pycocoevalcap (PTBTokenizer + BLEU-1..4, METEOR, ROUGE-L, CIDEr, SPICE).

    Gracefully falls back per-metric (e.g., if Java is missing for METEOR/SPICE) and reports
    exactly which evaluator ran.
    """
    metrics: Dict[str, float] = {}
    gts = {i: [{"caption": c} for c in refs] for i, refs in enumerate(references_str_list)}
    res = {i: [{"caption": h}] for i, h in enumerate(hypotheses_str_list)}

    try:
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.cider.cider import Cider

        tokenizer = PTBTokenizer()
        gts_tok = tokenizer.tokenize(gts)
        res_tok = tokenizer.tokenize(res)

        bleu_scores, _ = Bleu(4).compute_score(gts_tok, res_tok)
        for k in range(4):
            metrics[f"bleu_{k + 1}"] = float(bleu_scores[k])

        rouge_score, _ = Rouge().compute_score(gts_tok, res_tok)
        metrics["rouge_l"] = float(rouge_score)

        cider_score, _ = Cider().compute_score(gts_tok, res_tok)
        metrics["cider"] = float(cider_score)
        metrics["cider_100"] = float(cider_score * 100.0)
        metrics["evaluator"] = "pycocoevalcap"

        try:
            from pycocoevalcap.meteor.meteor import Meteor

            meteor_score, _ = Meteor().compute_score(gts_tok, res_tok)
            metrics["meteor"] = float(meteor_score)
        except Exception:
            pass

        try:
            from pycocoevalcap.spice.spice import Spice

            spice_score, _ = Spice().compute_score(gts_tok, res_tok)
            metrics["spice"] = float(spice_score)
        except Exception:
            pass
        return metrics
    except Exception:
        # Pure-Python fallback sanity metrics
        from src.tokenizer import clean_and_tokenize

        ref_toks = [[clean_and_tokenize(c) for c in refs] for refs in references_str_list]
        hyp_toks = [clean_and_tokenize(h) for h in hypotheses_str_list]
        bleu = compute_corpus_bleu(ref_toks, hyp_toks, max_n=4)
        cider = compute_cider_d(ref_toks, hyp_toks)
        metrics.update(bleu)
        metrics["cider"] = float(cider)
        metrics["cider_100"] = float(cider * 100.0)
        metrics["evaluator"] = "builtin_fallback"
        return metrics


def select_mbr_consensus_caption(slot_captions: Sequence[str]) -> Tuple[int, str]:
    """Minimum Bayes Risk (MBR) consensus slot selection across K predicted slot captions.

    Selects the caption with highest mean pairwise unigram/bigram F1 + CIDEr-like agreement
    against the other K-1 slots.
    """
    from src.tokenizer import clean_and_tokenize

    if len(slot_captions) <= 1:
        return 0, slot_captions[0] if slot_captions else ""

    toks_list = [clean_and_tokenize(c) for c in slot_captions]
    best_idx = 0
    best_score = -1.0
    for i, hi in enumerate(toks_list):
        if not hi:
            continue
        score_sum = 0.0
        for j, rj in enumerate(toks_list):
            if i == j or not rj:
                continue
            # Fast smoothed pairwise BLEU-4 proxy agreement between slot i and slot j
            pair_b = compute_corpus_bleu([[rj]], [hi], max_n=4)
            score_sum += 0.5 * pair_b["bleu_1"] + 0.5 * pair_b["bleu_4"]
        avg_score = score_sum / max(len(toks_list) - 1, 1)
        if avg_score > best_score:
            best_score = avg_score
            best_idx = i
    return best_idx, slot_captions[best_idx]


def plot_noise_robustness(
    results: Dict,
    save_path: str | Path,
) -> None:
    """Plot CIDEr-D vs repeat count R across Gaussian noise levels injected into Y_hat."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    r_values = results["repeat_counts"]
    curves = results["curves"]

    for std_str, scores in curves.items():
        ax.plot(r_values, scores, marker="o", lw=2.2, label=f"noise std = {std_str}")

    ax.set_title(
        "Repeat-Averaging Robustness: CIDEr-D vs. Repeat Count R\n(Noise injected into Ŷ BEFORE subtracting X)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlabel("Repeat Count R")
    ax.set_ylabel("CIDEr-D (×100)")
    ax.set_xticks(r_values)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    ensure_dir(Path(save_path).parent)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def format_ablation_latex(rows: Sequence[Dict], caption: str = "Ablation results.") -> str:
    """Format ablation results as a Q1-ready booktabs LaTeX table."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Variant & B-1 & B-4 & M & R-L & CIDEr & SPICE & $\cos(\hat{e}, e)$ \\",
        r"\midrule",
    ]
    for r in rows:
        def _fmt(key: str, scale: float = 100.0, decimals: int = 1) -> str:
            val = r.get(key)
            return f"{val * scale:.{decimals}f}" if isinstance(val, (int, float)) else "--"
        name = str(r["name"]).replace("_", r"\_")
        lines.append(
            f"{name} & {_fmt('bleu_1')} & {_fmt('bleu_4')} & {_fmt('meteor')} & "
            f"{_fmt('rouge_l')} & {_fmt('cider')} & {_fmt('spice')} & {_fmt('txt_cosine', 1.0, 3)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def plot_training_curves(
    text_ae_history: Dict[str, List[float]],
    vae_history: Dict[str, List[float]],
    save_path: str | Path,
) -> None:
    """Save clean training & validation curves for Stage 1 and Stage 2."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Residual Additive VAE — Training Progress", fontsize=14, fontweight="bold")

    # 1. Stage 1 Text AE loss (or Retrieval Bank note when Stage 1 is skipped!)
    ax = axes[0, 0]
    if text_ae_history.get("train_loss"):
        epochs = range(1, len(text_ae_history["train_loss"]) + 1)
        ax.plot(epochs, text_ae_history["train_loss"], label="Train CE Loss", lw=2)
        if text_ae_history.get("val_loss"):
            ax.plot(epochs, text_ae_history["val_loss"], label="Val CE Loss", lw=2, linestyle="--")
        ax.set_title("Stage 1: BERT -> Text Decoder Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()
    else:
        ax.text(
            0.5, 0.5, "Stage 1 Skipped\n(Nearest-Neighbor BERT\nRetrieval Bank Active)",
            ha="center", va="center", fontsize=12, fontweight="bold", color="#2a9d8f",
            transform=ax.transAxes,
        )
        ax.set_title("Stage 1: Retrieval Bank (0 Epochs)")
        ax.set_xticks([])
        ax.set_yticks([])

    # 2. Stage 2 VAE Total & Reconstruction Loss
    ax = axes[0, 1]
    if vae_history.get("train_total"):
        epochs = range(1, len(vae_history["train_total"]) + 1)
        ax.plot(epochs, vae_history["train_total"], label="Train Total", lw=2)
        ax.plot(epochs, vae_history["train_recon"], label="Train Pixel MSE (X+αE)", lw=1.8)
        ax.plot(epochs, vae_history["train_kl"], label="Train KL (scaled)", lw=1.5, linestyle=":")
        if vae_history.get("val_recon"):
            ax.plot(epochs, vae_history["val_recon"], label="Val Pixel MSE (X+αE)", lw=1.8, linestyle="--")
    ax.set_title("Stage 2: 3x378x500 Conv-VAE Losses")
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
            label="cos(avg100((Ŷ - X)/α), e_bert)",
            lw=2,
            color="#2a9d8f",
        )
        ax.plot(
            epochs,
            vae_history["val_comb_cosine"],
            label="cos(Ŷ, X + αE)",
            lw=2,
            color="#e76f51",
            linestyle="--",
        )
    ax.set_title("BERT Embedding Recovery (After Subtracting X & Averaging 100x)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cosine Similarity")
    ax.set_ylim(-0.2, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. Validation BLEU & CIDEr Scores
    ax = axes[1, 1]
    if vae_history.get("val_bleu1"):
        epochs = range(1, len(vae_history["val_bleu1"]) + 1)
        ax.plot(epochs, vae_history["val_bleu1"], label="BLEU-1", lw=2, color="#264653")
        ax.plot(epochs, vae_history["val_bleu4"], label="BLEU-4", lw=2, color="#f4a261")
        if vae_history.get("val_cider"):
            ax.plot(epochs, vae_history["val_cider"], label="CIDEr-D", lw=2, color="#9b2226", linestyle="-.")
    ax.set_title("Validation Caption Quality (BLEU & CIDEr-D)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, max(1.05, max(vae_history.get("val_cider", [0.0])) * 1.15))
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
            f"Pred ((Ŷ - X)/α): {pred}",
        ]
        if retrieved:
            lines.append(f"Nearest GT: {retrieved}")
        if item.get("diverse"):
            lines.append(f"Sampled: {item['diverse'][0]}")
        lines.append(f"Recovery cos(ê, e) = {sim:.3f}")

        ax.set_title("\n".join(lines), fontsize=9.5, loc="left", pad=8)

    fig.suptitle(
        "Element-Wise Conv-VAE — Test Predictions (X -> ConvVAE -> Ŷ -> (Ŷ - X)/α -> Text)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    ensure_dir(Path(save_path).parent)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _tensor_to_vis_rgb(t: torch.Tensor, scale: str = "image") -> np.ndarray:
    """Convert [3, H, W] tensor into uint8 RGB array for visualization."""
    x = t.detach().cpu().float()
    if scale == "image":
        x = (x.clamp(-1.0, 1.0) + 1.0) * 0.5
    elif scale == "combined":
        lo = x.min()
        hi = x.max()
        x = (x - lo) / (hi - lo).clamp(min=1e-6)
    else:  # embedding residual centered around 0 -> gray 0.5
        abs_max = x.abs().quantile(0.99).clamp(min=1e-3)
        x = (x / (2.0 * abs_max) + 0.5).clamp(0.0, 1.0)
    return (x.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)


def plot_pixel_decomposition(
    items: List[Dict],
    save_path: str | Path,
) -> None:
    """Visualize the literal element-wise pipeline: X, E_gt, X+αE, Ŷ, and (Ŷ-X)/α."""
    if not items:
        return
    n = len(items)
    fig, axes = plt.subplots(n, 5, figsize=(16, 3.2 * n))
    if n == 1:
        axes = np.array([axes])

    col_titles = [
        "Input Image\nX",
        "Target Text Map\nE_img (from GT)",
        "Target Combined\nY = X + α·E_img",
        "Conv-VAE Output\nŶ = ConvVAE(X)",
        "Subtracted Residual\nÊ = (Ŷ - X) / α",
    ]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=11, fontweight="bold", pad=10)

    for r, item in enumerate(items):
        panels = [
            (item["x_img"], "image"),
            (item["e_img_gt"], "residual"),
            (item["y_target"], "combined"),
            (item["y_hat"], "combined"),
            (item["e_img_hat"], "residual"),
        ]
        for c, (tensor, mode) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(_tensor_to_vis_rgb(tensor, scale=mode))
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(
                    f"cos={item['txt_cosine']:.3f}",
                    fontsize=9.5,
                    fontweight="bold",
                )
        caption_note = f"GT: {item['ground_truth']}   |   Pred: {item['predicted']}"
        axes[r, 2].set_xlabel(caption_note, fontsize=8.5, labelpad=6)

    fig.suptitle(
        "Pixel-Space Element-Wise Addition & Subtraction Decomposition",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    ensure_dir(Path(save_path).parent)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
