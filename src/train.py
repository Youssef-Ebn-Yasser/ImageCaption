"""Two-stage training for Element-Wise Pixel-Space Additive/Subtractive Conv-VAE.

Stage 1: Train Text Autoencoder (TextEncoder + TextDecoder) so caption embeddings
         e_txt (dim = 3 * grid_size * grid_size) decode fluently back into words.
Stage 2: Train PixelResidualCaptionVAE (pure image-to-image Conv-VAE):
           Input (train & test): ONLY image tensor X in [-1, 1]^{3 x H x W}
           Target (train)      : Y_target = X + alpha * embed_to_image(e_txt)
           Recovery (test)     : E_hat = (Y_hat - X) / alpha -> image_to_embed(E_hat) -> TextDecoder
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ProjectConfig, load_config
from src.dataset import (
    CaptionDataset,
    CaptionRecord,
    PixelImageCaptionDataset,
    cache_resized_images,
    group_captions_by_image,
    load_records,
    split_records_by_image,
)
from src.models import PixelResidualCaptionVAE, TextAutoencoder
from src.tokenizer import CaptionTokenizer, clean_and_tokenize
from src.utils import (
    compute_corpus_bleu,
    ensure_dir,
    get_device,
    plot_training_curves,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Element-Wise Pixel-Space Conv-VAE for Image Captioning"
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default=None, choices=["auto", "flickr8k", "demo"])
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--grid-size", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--text-epochs", type=int, default=None)
    parser.add_argument("--vae-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--use-skip", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-infer", action="store_true")
    return parser.parse_args()


def apply_overrides(cfg: ProjectConfig, args: argparse.Namespace) -> ProjectConfig:
    if args.dataset is not None:
        cfg.dataset.name = args.dataset
    if args.data_dir is not None:
        cfg.dataset.data_dir = args.data_dir
    if args.image_size is not None:
        cfg.dataset.image_size = args.image_size
    if args.grid_size is not None:
        cfg.model.grid_size = args.grid_size
    if args.alpha is not None:
        cfg.model.residual_alpha = args.alpha
    if args.text_epochs is not None:
        cfg.text_ae.epochs = args.text_epochs
    if args.vae_epochs is not None:
        cfg.vae.epochs = args.vae_epochs
    if args.batch_size is not None:
        cfg.text_ae.batch_size = args.batch_size
        cfg.vae.batch_size = args.batch_size
    if args.max_samples is not None:
        cfg.dataset.max_samples = args.max_samples
    if args.use_skip:
        cfg.model.use_skip_connection = True
    if args.output_dir is not None:
        cfg.runtime.output_dir = args.output_dir
    if args.device is not None:
        cfg.runtime.device = args.device
    if args.seed is not None:
        cfg.runtime.seed = args.seed

    if cfg.dataset.image_size % cfg.model.grid_size != 0:
        raise ValueError(
            f"image_size ({cfg.dataset.image_size}) must be divisible by grid_size ({cfg.model.grid_size})"
        )
    if cfg.dataset.image_size % 16 != 0:
        raise ValueError(f"image_size ({cfg.dataset.image_size}) must be divisible by 16")
    return cfg


def train_text_autoencoder(
    text_ae: TextAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    tokenizer: CaptionTokenizer,
    cfg: ProjectConfig,
    device: torch.device,
) -> Dict[str, List[float]]:
    print(
        f"\n=== Stage 1: Training Text Autoencoder "
        f"(embed_dim={cfg.model.embed_dim} = 3x{cfg.model.grid_size}x{cfg.model.grid_size}, "
        f"epochs={cfg.text_ae.epochs}) ==="
    )
    text_ae = text_ae.to(device)
    optimizer = torch.optim.AdamW(
        text_ae.parameters(), lr=cfg.text_ae.lr, weight_decay=cfg.text_ae.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.text_ae.epochs, 1))
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None

    for epoch in range(1, cfg.text_ae.epochs + 1):
        text_ae.train()
        total_loss = 0.0
        n_batches = 0
        for tokens in train_loader:
            tokens = tokens.to(device, non_blocking=True)
            logits, _ = text_ae(tokens)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(text_ae.parameters(), 2.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        scheduler.step()
        train_loss = total_loss / max(n_batches, 1)

        text_ae.eval()
        val_total = 0.0
        val_batches = 0
        with torch.no_grad():
            for tokens in val_loader:
                tokens = tokens.to(device, non_blocking=True)
                logits, _ = text_ae(tokens)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
                val_total += loss.item()
                val_batches += 1
        val_loss = val_total / max(val_batches, 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in text_ae.state_dict().items()}

        if epoch == 1 or epoch % max(1, cfg.text_ae.epochs // 10) == 0 or epoch == cfg.text_ae.epochs:
            print(
                f"  [TextAE] Epoch {epoch:02d}/{cfg.text_ae.epochs:02d} | "
                f"train_ce={train_loss:.4f} | val_ce={val_loss:.4f}"
            )

    if best_state is not None:
        text_ae.load_state_dict(best_state)
    return history


@torch.no_grad()
def evaluate_pixel_vae(
    vae: PixelResidualCaptionVAE,
    text_ae: TextAutoencoder,
    val_loader: DataLoader,
    val_records_by_img: Dict[str, List[CaptionRecord]],
    image_cache: Dict[str, torch.Tensor],
    tokenizer: CaptionTokenizer,
    device: torch.device,
) -> Dict[str, float]:
    vae.eval()
    text_ae.eval()

    total_recon = 0.0
    total_txt_cos = 0.0
    total_comb_cos = 0.0
    total_img_rec_err = 0.0
    n_batches = 0

    for x_img, tokens, _, _ in val_loader:
        x_img = x_img.to(device, non_blocking=True)
        tokens = tokens.to(device, non_blocking=True)
        e_txt_unit = text_ae.encoder(tokens)
        e_img_gt = vae.embed_to_image(e_txt_unit)
        y_target = vae.combine(x_img, e_img_gt)

        # Inference uses ONLY image X!
        out = vae(x_img, sample=False)
        y_hat = out["y_hat"]
        e_txt_hat_unit = out["e_txt_hat_unit"]

        recon = F.mse_loss(y_hat, y_target).item()
        txt_cos = F.cosine_similarity(e_txt_hat_unit, e_txt_unit, dim=-1).mean().item()
        comb_cos = F.cosine_similarity(y_hat.flatten(1), y_target.flatten(1), dim=-1).mean().item()
        # Sanity check exact pixel error of recovered residual E_hat vs E_gt
        res_mse = F.mse_loss(out["e_img_hat"], e_img_gt).item()

        total_recon += recon
        total_txt_cos += txt_cos
        total_comb_cos += comb_cos
        total_img_rec_err += res_mse
        n_batches += 1

    # Greedy BLEU per unique image
    img_ids = sorted(val_records_by_img.keys())
    hyp_tokens: List[List[str]] = []
    ref_tokens_list: List[List[List[str]]] = []

    chunk_size = 64
    for start in range(0, len(img_ids), chunk_size):
        chunk_ids = img_ids[start : start + chunk_size]
        x_batch = torch.stack(
            [image_cache[iid].float() / 255.0 * 2.0 - 1.0 for iid in chunk_ids], dim=0
        ).to(device)
        out = vae.predict(x_batch, sample=False)
        gen_ids = text_ae.decoder.generate(
            out["e_txt_hat_unit"],
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            max_len=tokenizer.max_len,
            temperature=0.0,
        )
        for row_ids, iid in zip(gen_ids.cpu().tolist(), chunk_ids):
            hyp_tokens.append(tokenizer.decode_tokens(row_ids))
            ref_tokens_list.append([clean_and_tokenize(r.caption) for r in val_records_by_img[iid]])

    bleu = compute_corpus_bleu(ref_tokens_list, hyp_tokens, max_n=4)
    return {
        "val_recon": total_recon / max(n_batches, 1),
        "val_residual_mse": total_img_rec_err / max(n_batches, 1),
        "val_txt_cosine": total_txt_cos / max(n_batches, 1),
        "val_comb_cosine": total_comb_cos / max(n_batches, 1),
        "val_bleu1": bleu["bleu_1"],
        "val_bleu4": bleu["bleu_4"],
    }


def train_pixel_vae(
    vae: PixelResidualCaptionVAE,
    text_ae: TextAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_records_by_img: Dict[str, List[CaptionRecord]],
    image_cache: Dict[str, torch.Tensor],
    tokenizer: CaptionTokenizer,
    cfg: ProjectConfig,
    device: torch.device,
) -> Tuple[Dict[str, List[float]], Dict[str, float]]:
    print(
        f"\n=== Stage 2: Training Pixel-Space Conv-VAE "
        f"(X[3x{cfg.dataset.image_size}x{cfg.dataset.image_size}] -> "
        f"X + {cfg.model.residual_alpha}*E_img, "
        f"skip={cfg.model.use_skip_connection}, epochs={cfg.vae.epochs}) ==="
    )
    vae = vae.to(device)
    text_ae = text_ae.to(device)

    # Freeze TextEncoder so target embedding map E_img stays fixed & never collapses
    for p in text_ae.encoder.parameters():
        p.requires_grad = False
    text_ae.encoder.eval()

    param_groups = [{"params": vae.parameters(), "lr": cfg.vae.lr}]
    if cfg.vae.finetune_text_decoder:
        param_groups.append(
            {
                "params": text_ae.decoder.parameters(),
                "lr": cfg.vae.lr * cfg.vae.text_decoder_lr_scale,
            }
        )
    else:
        for p in text_ae.decoder.parameters():
            p.requires_grad = False
        text_ae.decoder.eval()

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.vae.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.vae.epochs, 1))
    ce_criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    history: Dict[str, List[float]] = {
        "train_total": [],
        "train_recon": [],
        "train_kl": [],
        "train_cos": [],
        "train_cap_ce": [],
        "val_recon": [],
        "val_residual_mse": [],
        "val_txt_cosine": [],
        "val_comb_cosine": [],
        "val_bleu1": [],
        "val_bleu4": [],
    }

    best_score = -1.0
    best_vae_state = None
    best_dec_state = None
    best_metrics: Dict[str, float] = {}

    for epoch in range(1, cfg.vae.epochs + 1):
        vae.train()
        text_ae.encoder.eval()
        if cfg.vae.finetune_text_decoder:
            text_ae.decoder.train()
        else:
            text_ae.decoder.eval()

        warmup = max(cfg.vae.kl_warmup_epochs, 1)
        kl_scale = cfg.vae.kl_weight * min(1.0, epoch / warmup)

        sums = {"total": 0.0, "recon": 0.0, "kl": 0.0, "cos": 0.0, "cap_ce": 0.0}
        n_batches = 0

        for x_img, tokens, _, _ in train_loader:
            x_img = x_img.to(device, non_blocking=True)
            tokens = tokens.to(device, non_blocking=True)

            with torch.no_grad():
                e_txt_unit = text_ae.encoder(tokens)
                e_img_gt = vae.embed_to_image(e_txt_unit)
                # LITERAL element-wise addition: Y_target = X + alpha * E_img
                y_target = vae.combine(x_img, e_img_gt)

            # Conv-VAE receives ONLY the input image X!
            out = vae(x_img, sample=True)
            y_hat = out["y_hat"]
            e_txt_hat_unit = out["e_txt_hat_unit"]

            # 1. Element-wise pixel MSE between Y_hat and (X + alpha * E_img)
            recon_loss = F.mse_loss(y_hat, y_target)
            # 2. Cosine alignment of recovered embedding after subtracting X
            cos_loss = (1.0 - F.cosine_similarity(e_txt_hat_unit, e_txt_unit, dim=-1)).mean()
            # 3. KL divergence regularization
            kl_loss = out["kl_loss"]
            # 4. End-to-end caption decoding CE loss directly from recovered embedding
            cap_ce_loss = torch.tensor(0.0, device=device)
            if cfg.vae.caption_ce_weight > 0.0:
                logits = text_ae.decoder(e_txt_hat_unit, tokens[:, :-1])
                cap_ce_loss = ce_criterion(
                    logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1)
                )

            total_loss = (
                cfg.vae.recon_weight * recon_loss
                + cfg.vae.cosine_weight * cos_loss
                + kl_scale * kl_loss
                + cfg.vae.caption_ce_weight * cap_ce_loss
            )

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 2.0)
            if cfg.vae.finetune_text_decoder:
                torch.nn.utils.clip_grad_norm_(text_ae.decoder.parameters(), 2.0)
            optimizer.step()

            sums["total"] += total_loss.item()
            sums["recon"] += recon_loss.item()
            sums["kl"] += (kl_scale * kl_loss).item()
            sums["cos"] += cos_loss.item()
            sums["cap_ce"] += cap_ce_loss.item()
            n_batches += 1

        scheduler.step()
        for k in sums:
            history[f"train_{k}"].append(sums[k] / max(n_batches, 1))

        val_metrics = evaluate_pixel_vae(
            vae, text_ae, val_loader, val_records_by_img, image_cache, tokenizer, device
        )
        for k, v in val_metrics.items():
            history[k].append(v)

        selection_score = 0.5 * val_metrics["val_txt_cosine"] + 0.5 * val_metrics["val_bleu1"]
        if selection_score > best_score:
            best_score = selection_score
            best_metrics = dict(val_metrics)
            best_vae_state = {k: v.cpu().clone() for k, v in vae.state_dict().items()}
            best_dec_state = {k: v.cpu().clone() for k, v in text_ae.decoder.state_dict().items()}

        if epoch == 1 or epoch % max(1, cfg.vae.epochs // 10) == 0 or epoch == cfg.vae.epochs:
            print(
                f"  [ConvVAE] Epoch {epoch:02d}/{cfg.vae.epochs:02d} | "
                f"px_mse={history['train_recon'][-1]:.4f} | "
                f"cos(ê,e)={val_metrics['val_txt_cosine']:.3f} | "
                f"cos(Ŷ,Y)={val_metrics['val_comb_cosine']:.3f} | "
                f"BLEU-1={val_metrics['val_bleu1']:.3f} | BLEU-4={val_metrics['val_bleu4']:.3f}"
            )

    if best_vae_state is not None:
        vae.load_state_dict(best_vae_state)
    if best_dec_state is not None:
        text_ae.decoder.load_state_dict(best_dec_state)
    return history, best_metrics


def main() -> None:
    start_time = time.time()
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)

    set_seed(cfg.runtime.seed)
    device = get_device(cfg.runtime.device)
    out_dir = ensure_dir(cfg.runtime.output_dir)

    print(
        f"[Run] Device: {device} | Image: 3x{cfg.dataset.image_size}x{cfg.dataset.image_size} | "
        f"Grid: {cfg.model.grid_size}x{cfg.model.grid_size} (embed_dim={cfg.model.embed_dim}) | "
        f"alpha={cfg.model.residual_alpha} | Output: {out_dir}"
    )

    records, resolved_dataset = load_records(
        dataset_name=cfg.dataset.name,
        data_dir=cfg.dataset.data_dir,
        auto_download=cfg.dataset.auto_download,
        max_samples=cfg.dataset.max_samples,
        demo_num_images=cfg.dataset.demo_num_images,
        image_size=cfg.dataset.image_size,
        seed=cfg.runtime.seed,
    )
    train_recs, val_recs, test_recs = split_records_by_image(
        records,
        val_ratio=cfg.dataset.val_ratio,
        test_ratio=cfg.dataset.test_ratio,
        seed=cfg.runtime.seed,
    )
    print(
        f"[Dataset] {resolved_dataset}: "
        f"train={len(train_recs)} caps ({len(group_captions_by_image(train_recs))} imgs), "
        f"val={len(val_recs)} caps ({len(group_captions_by_image(val_recs))} imgs), "
        f"test={len(test_recs)} caps ({len(group_captions_by_image(test_recs))} imgs)"
    )

    tokenizer = CaptionTokenizer.fit(
        [r.caption for r in train_recs],
        min_freq=cfg.dataset.min_word_freq,
        max_len=cfg.dataset.max_caption_len,
    )
    tokenizer.save(out_dir / "tokenizer.json")
    print(f"[Tokenizer] Vocab size: {tokenizer.vocab_size} (max_len={tokenizer.max_len})")

    image_cache = cache_resized_images(
        records=records,
        cache_dir=cfg.dataset.cache_dir,
        dataset_name=resolved_dataset,
        image_size=cfg.dataset.image_size,
    )

    # Stage 1: Text Autoencoder
    text_ae = TextAutoencoder(
        vocab_size=tokenizer.vocab_size,
        word_embed_dim=cfg.model.word_embed_dim,
        hidden_dim=cfg.model.text_hidden_dim,
        embed_dim=cfg.model.embed_dim,
        pad_id=tokenizer.pad_id,
        unk_id=tokenizer.unk_id,
        dropout=cfg.model.dropout,
        token_dropout=cfg.model.text_token_dropout,
    )
    text_train_loader = DataLoader(
        CaptionDataset(train_recs, tokenizer),
        batch_size=cfg.text_ae.batch_size,
        shuffle=True,
    )
    text_val_loader = DataLoader(
        CaptionDataset(val_recs, tokenizer),
        batch_size=cfg.text_ae.batch_size,
        shuffle=False,
    )
    text_ae_history = train_text_autoencoder(
        text_ae, text_train_loader, text_val_loader, tokenizer, cfg, device
    )

    # Stage 2: Image-to-Image Conv-VAE (X -> X + alpha * E_img)
    vae = PixelResidualCaptionVAE(
        image_size=cfg.dataset.image_size,
        grid_size=cfg.model.grid_size,
        embed_scale=cfg.model.embed_scale,
        residual_alpha=cfg.model.residual_alpha,
        latent_dim=cfg.model.latent_dim,
        base_channels=cfg.model.base_channels,
        use_skip_connection=cfg.model.use_skip_connection,
        dropout=cfg.model.dropout * 0.5,
    )
    # Sanity check exact invertibility of embed_to_image <-> image_to_embed once!
    with torch.no_grad():
        dummy_e = F.normalize(torch.randn(2, cfg.model.embed_dim), p=2, dim=-1)
        dummy_x = torch.randn(2, 3, cfg.dataset.image_size, cfg.dataset.image_size)
        dummy_y = vae.combine(dummy_x, vae.embed_to_image(dummy_e))
        roundtrip_e = vae.image_to_embed(vae.subtract_image(dummy_y, dummy_x))
        rt_err = (roundtrip_e - dummy_e).abs().max().item()
        print(f"[Check] Exact element-wise roundtrip error |(X + αE - X)/α - E|_max = {rt_err:.2e}")

    vae_train_loader = DataLoader(
        PixelImageCaptionDataset(train_recs, image_cache, tokenizer),
        batch_size=cfg.vae.batch_size,
        shuffle=True,
        num_workers=0,
    )
    vae_val_loader = DataLoader(
        PixelImageCaptionDataset(val_recs, image_cache, tokenizer),
        batch_size=cfg.vae.batch_size,
        shuffle=False,
        num_workers=0,
    )
    val_by_img = group_captions_by_image(val_recs)
    vae_history, best_val_metrics = train_pixel_vae(
        vae, text_ae, vae_train_loader, vae_val_loader, val_by_img, image_cache, tokenizer, cfg, device
    )

    # Test evaluation
    test_loader = DataLoader(
        PixelImageCaptionDataset(test_recs, image_cache, tokenizer),
        batch_size=cfg.vae.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_by_img = group_captions_by_image(test_recs)
    test_metrics = evaluate_pixel_vae(
        vae, text_ae, test_loader, test_by_img, image_cache, tokenizer, device
    )
    print(
        "\n=== Test Set Results (X -> ConvVAE -> Ŷ -> (Ŷ - X)/α -> Text) ===\n"
        f"  Pixel MSE (Ŷ vs X+αE) : {test_metrics['val_recon']:.5f}\n"
        f"  Residual MSE (Ê vs E) : {test_metrics['val_residual_mse']:.5f}\n"
        f"  cos(Ŷ, X + αE)        : {test_metrics['val_comb_cosine']:.4f}\n"
        f"  cos(ê, e_gt)          : {test_metrics['val_txt_cosine']:.4f}  (after subtracting X!)\n"
        f"  BLEU-1                : {test_metrics['val_bleu1']:.4f}\n"
        f"  BLEU-4                : {test_metrics['val_bleu4']:.4f}"
    )

    # Build nearest-neighbor caption bank
    seen_caps = set()
    unique_train_recs = []
    for r in train_recs:
        if r.caption not in seen_caps:
            seen_caps.add(r.caption)
            unique_train_recs.append(r)

    bank_embs: List[torch.Tensor] = []
    text_ae.eval()
    with torch.no_grad():
        cap_loader = DataLoader(CaptionDataset(unique_train_recs, tokenizer), batch_size=256, shuffle=False)
        for batch_tokens in cap_loader:
            bank_embs.append(text_ae.encoder(batch_tokens.to(device)).cpu())
    bank_tensor = torch.cat(bank_embs, dim=0) if bank_embs else torch.empty(0, cfg.model.embed_dim)
    bank_caps = [r.caption for r in unique_train_recs]

    ckpt_path = out_dir / "pixel_residual_vae.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "dataset_name": resolved_dataset,
            "vocab_size": tokenizer.vocab_size,
            "text_ae_state": text_ae.state_dict(),
            "vae_state": vae.state_dict(),
            "retrieval_bank_embs": bank_tensor,
            "retrieval_bank_caps": bank_caps,
        },
        ckpt_path,
    )
    save_json(
        {
            "dataset": resolved_dataset,
            "num_train_records": len(train_recs),
            "num_val_records": len(val_recs),
            "num_test_records": len(test_recs),
            "test_items": [
                {"image_id": r.image_id, "image_path": r.image_path, "caption": r.caption}
                for r in test_recs
            ],
        },
        out_dir / "splits.json",
    )
    save_json(
        {
            "dataset": resolved_dataset,
            "image_size": cfg.dataset.image_size,
            "grid_size": cfg.model.grid_size,
            "embed_dim": cfg.model.embed_dim,
            "residual_alpha": cfg.model.residual_alpha,
            "roundtrip_max_error": rt_err,
            "best_val": best_val_metrics,
            "test": test_metrics,
            "elapsed_seconds": round(time.time() - start_time, 2),
        },
        out_dir / "metrics.json",
    )
    plot_training_curves(text_ae_history, vae_history, out_dir / "training_curves.png")
    print(f"[Saved] Checkpoint : {ckpt_path}")
    print(f"[Saved] Curves     : {out_dir / 'training_curves.png'}")
    print(f"[Saved] Metrics    : {out_dir / 'metrics.json'}")

    if not args.no_infer:
        from src.infer import run_test_visualization

        run_test_visualization(
            checkpoint_path=ckpt_path,
            tokenizer_path=out_dir / "tokenizer.json",
            splits_path=out_dir / "splits.json",
            output_path=out_dir / "sample_predictions.png",
            decomp_path=out_dir / "pixel_decomposition.png",
            num_samples=cfg.runtime.num_vis_samples,
            num_diverse=cfg.runtime.num_diverse_samples,
            temperature=cfg.runtime.sample_temperature,
            device=device,
        )

    print(f"\n[Done] Finished in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    main()
