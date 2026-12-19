"""Two-stage training script for Residual Additive VAE Image Captioning.

Stage 1: Train Text Autoencoder (TextEncoder + TextDecoder) to learn a smooth,
         decodable D-dimensional caption embedding space.
Stage 2: Train ResidualCaptionVAE where:
           Target (train):   y_target  = v_img + alpha * e_txt
           Recovery (test):  e_txt_hat = (y_hat - v_img) / alpha
         Evaluates subtraction recovery cosine similarity & corpus BLEU every epoch.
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
from tqdm import tqdm

# Allow running directly as `python src/train.py` or `python -m src.train`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ProjectConfig, load_config
from src.dataset import (
    CaptionDataset,
    CaptionRecord,
    ImageCaptionFeatureDataset,
    extract_and_cache_image_features,
    group_captions_by_image,
    load_records,
    split_records_by_image,
)
from src.models import ImageFeatureBackbone, ResidualCaptionVAE, TextAutoencoder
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
    parser = argparse.ArgumentParser(description="Train Residual Additive VAE for Image Captioning")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default=None, choices=["auto", "flickr8k", "demo"])
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--mode", type=str, default=None, choices=["vae", "cvae"])
    parser.add_argument("--backbone", type=str, default=None, choices=["resnet18", "resnet50", "simple_cnn"])
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--text-epochs", type=int, default=None)
    parser.add_argument("--vae-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--use-skip", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-infer", action="store_true", help="Skip post-training visual inference")
    return parser.parse_args()


def apply_overrides(cfg: ProjectConfig, args: argparse.Namespace) -> ProjectConfig:
    if args.dataset is not None:
        cfg.dataset.name = args.dataset
    if args.data_dir is not None:
        cfg.dataset.data_dir = args.data_dir
    if args.mode is not None:
        cfg.model.mode = args.mode
    if args.backbone is not None:
        cfg.model.backbone = args.backbone
    if args.no_pretrained:
        cfg.model.pretrained_backbone = False
    if args.text_epochs is not None:
        cfg.text_ae.epochs = args.text_epochs
    if args.vae_epochs is not None:
        cfg.vae.epochs = args.vae_epochs
    if args.batch_size is not None:
        cfg.text_ae.batch_size = args.batch_size
        cfg.vae.batch_size = args.batch_size
    if args.max_samples is not None:
        cfg.dataset.max_samples = args.max_samples
    if args.alpha is not None:
        cfg.model.residual_alpha = args.alpha
    if args.use_skip:
        cfg.model.use_skip_connection = True
    if args.output_dir is not None:
        cfg.runtime.output_dir = args.output_dir
    if args.device is not None:
        cfg.runtime.device = args.device
    if args.seed is not None:
        cfg.runtime.seed = args.seed
    return cfg


def train_text_autoencoder(
    text_ae: TextAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    tokenizer: CaptionTokenizer,
    cfg: ProjectConfig,
    device: torch.device,
) -> Dict[str, List[float]]:
    print(f"\n=== Stage 1: Training Text Autoencoder ({cfg.text_ae.epochs} epochs) ===")
    text_ae = text_ae.to(device)
    optimizer = torch.optim.AdamW(
        text_ae.parameters(),
        lr=cfg.text_ae.lr,
        weight_decay=cfg.text_ae.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.text_ae.epochs, 1)
    )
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
            targets = tokens[:, 1:]
            logits, _ = text_ae(tokens)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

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
                targets = tokens[:, 1:]
                logits, _ = text_ae(tokens)
                loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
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
def evaluate_vae(
    vae: ResidualCaptionVAE,
    text_ae: TextAutoencoder,
    val_loader: DataLoader,
    val_records_by_img: Dict[str, List[CaptionRecord]],
    image_features: Dict[str, torch.Tensor],
    tokenizer: CaptionTokenizer,
    cfg: ProjectConfig,
    device: torch.device,
) -> Dict[str, float]:
    vae.eval()
    text_ae.eval()

    total_recon = 0.0
    total_txt_cos = 0.0
    total_comb_cos = 0.0
    n_batches = 0

    for raw_feats, tokens, _, _ in val_loader:
        raw_feats = raw_feats.to(device, non_blocking=True)
        tokens = tokens.to(device, non_blocking=True)
        e_txt = text_ae.encoder(tokens)
        # Test-time forward: NO text given to encoder/posterior!
        out = vae(raw_feats, e_txt=None, sample=False)
        y_target = vae.combine(out["v_img"], e_txt)

        recon = ((out["y_hat"] - y_target) ** 2).sum(dim=-1).mean().item()
        txt_cos = F.cosine_similarity(out["e_txt_hat"], e_txt, dim=-1).mean().item()
        comb_cos = F.cosine_similarity(out["y_hat"], y_target, dim=-1).mean().item()

        total_recon += recon
        total_txt_cos += txt_cos
        total_comb_cos += comb_cos
        n_batches += 1

    # Compute greedy caption BLEU per unique image in validation split
    img_ids = sorted(val_records_by_img.keys())
    raw_batch = torch.stack([image_features[iid] for iid in img_ids], dim=0).to(device)
    hyp_tokens: List[List[str]] = []
    ref_tokens_list: List[List[List[str]]] = []

    chunk_size = 128
    for start in range(0, len(img_ids), chunk_size):
        chunk = raw_batch[start : start + chunk_size]
        e_txt_hat, _, _ = vae.predict_text_embedding(chunk, sample=False)
        if cfg.model.normalize_embeddings:
            e_txt_hat = F.normalize(e_txt_hat, p=2, dim=-1)
        gen_ids = text_ae.decoder.generate(
            e_txt_hat,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            max_len=tokenizer.max_len,
            temperature=0.0,
        )
        for row_ids, iid in zip(gen_ids.cpu().tolist(), img_ids[start : start + chunk_size]):
            hyp_tokens.append(tokenizer.decode_tokens(row_ids))
            refs = [clean_and_tokenize(r.caption) for r in val_records_by_img[iid]]
            ref_tokens_list.append(refs)

    bleu = compute_corpus_bleu(ref_tokens_list, hyp_tokens, max_n=4)
    return {
        "val_recon": total_recon / max(n_batches, 1),
        "val_txt_cosine": total_txt_cos / max(n_batches, 1),
        "val_comb_cosine": total_comb_cos / max(n_batches, 1),
        "val_bleu1": bleu["bleu_1"],
        "val_bleu4": bleu["bleu_4"],
    }


def train_residual_vae(
    vae: ResidualCaptionVAE,
    text_ae: TextAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_records_by_img: Dict[str, List[CaptionRecord]],
    image_features: Dict[str, torch.Tensor],
    tokenizer: CaptionTokenizer,
    cfg: ProjectConfig,
    device: torch.device,
) -> Tuple[Dict[str, List[float]], Dict[str, float]]:
    print(
        f"\n=== Stage 2: Training Residual Additive VAE "
        f"(mode={cfg.model.mode}, alpha={cfg.model.residual_alpha}, "
        f"skip={cfg.model.use_skip_connection}, epochs={cfg.vae.epochs}) ==="
    )
    vae = vae.to(device)
    text_ae = text_ae.to(device)

    # Freeze text encoder so target embedding space e_txt never collapses!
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

        for raw_feats, tokens, _, _ in train_loader:
            raw_feats = raw_feats.to(device, non_blocking=True)
            tokens = tokens.to(device, non_blocking=True)

            with torch.no_grad():
                e_txt = text_ae.encoder(tokens)

            out = vae(raw_feats, e_txt=e_txt, sample=True)
            y_target = out["y_target"]
            y_hat = out["y_hat"]
            e_txt_hat = out["e_txt_hat"]

            # 1. Combined output reconstruction: y_hat ≈ v_img + alpha * e_txt
            #    Sum over embedding dim (mean over batch) to match KL sum scale in ELBO.
            recon_loss = ((y_hat - y_target) ** 2).sum(dim=-1).mean()
            # 2. Subtracted embedding alignment: (y_hat - v_img)/alpha ≈ e_txt
            cos_loss = (1.0 - F.cosine_similarity(e_txt_hat, e_txt, dim=-1)).mean()
            # 3. KL divergence regularization
            kl_loss = out["kl_loss"]

            # 4. End-to-end caption decoding loss directly from subtracted embedding
            cap_ce_loss = torch.tensor(0.0, device=device)
            if cfg.vae.caption_ce_weight > 0.0:
                dec_emb = (
                    F.normalize(e_txt_hat, p=2, dim=-1)
                    if cfg.model.normalize_embeddings
                    else e_txt_hat
                )
                logits = text_ae.decoder(dec_emb, tokens[:, :-1])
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
            sums["kl"] += kl_loss.item()
            sums["cos"] += cos_loss.item()
            sums["cap_ce"] += cap_ce_loss.item()
            n_batches += 1

        scheduler.step()
        for k in sums:
            history[f"train_{k}"].append(sums[k] / max(n_batches, 1))

        val_metrics = evaluate_vae(
            vae,
            text_ae,
            val_loader,
            val_records_by_img,
            image_features,
            tokenizer,
            cfg,
            device,
        )
        for k, v in val_metrics.items():
            history[k].append(v)

        # Select checkpoint balancing embedding recovery and caption BLEU
        selection_score = 0.5 * val_metrics["val_txt_cosine"] + 0.5 * val_metrics["val_bleu1"]
        if selection_score > best_score:
            best_score = selection_score
            best_metrics = dict(val_metrics)
            best_vae_state = {k: v.cpu().clone() for k, v in vae.state_dict().items()}
            best_dec_state = {k: v.cpu().clone() for k, v in text_ae.decoder.state_dict().items()}

        if epoch == 1 or epoch % max(1, cfg.vae.epochs // 10) == 0 or epoch == cfg.vae.epochs:
            print(
                f"  [VAE] Epoch {epoch:02d}/{cfg.vae.epochs:02d} | "
                f"mse={history['train_recon'][-1]:.5f} | kl={history['train_kl'][-1]:.3f} | "
                f"val_cos(e_hat,e)={val_metrics['val_txt_cosine']:.3f} | "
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

    print(f"[Run] Device: {device} | Mode: {cfg.model.mode} | Output dir: {out_dir}")

    # 1. Load records and split strictly by image ID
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

    # 2. Build tokenizer on training captions only (no leakage)
    tokenizer = CaptionTokenizer.fit(
        [r.caption for r in train_recs],
        min_freq=cfg.dataset.min_word_freq,
        max_len=cfg.dataset.max_caption_len,
    )
    tokenizer.save(out_dir / "tokenizer.json")
    print(f"[Tokenizer] Vocab size: {tokenizer.vocab_size} (max_len={tokenizer.max_len})")

    # 3. Extract & cache frozen image backbone features
    backbone = ImageFeatureBackbone(
        name=cfg.model.backbone,
        pretrained=cfg.model.pretrained_backbone,
    )
    raw_img_dim = backbone.out_dim
    image_features = extract_and_cache_image_features(
        records=records,
        backbone=backbone,
        cache_dir=cfg.dataset.cache_dir,
        backbone_name=cfg.model.backbone,
        dataset_name=resolved_dataset,
        image_size=cfg.dataset.image_size,
        device=device,
        batch_size=64,
        num_workers=cfg.runtime.num_workers,
    )

    # 4. Stage 1: Train Text Autoencoder
    text_ae = TextAutoencoder(
        vocab_size=tokenizer.vocab_size,
        word_embed_dim=cfg.model.word_embed_dim,
        hidden_dim=cfg.model.hidden_dim,
        embed_dim=cfg.model.embed_dim,
        pad_id=tokenizer.pad_id,
        dropout=cfg.model.dropout,
        token_dropout=cfg.model.text_token_dropout,
        normalize=cfg.model.normalize_embeddings,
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

    # 5. Stage 2: Train Residual Additive VAE
    vae = ResidualCaptionVAE(
        raw_img_dim=raw_img_dim,
        embed_dim=cfg.model.embed_dim,
        latent_dim=cfg.model.latent_dim,
        hidden_dim=cfg.model.hidden_dim,
        mode=cfg.model.mode,
        residual_alpha=cfg.model.residual_alpha,
        normalize_embeddings=cfg.model.normalize_embeddings,
        use_skip_connection=cfg.model.use_skip_connection,
        dropout=cfg.model.dropout,
    )
    vae_train_loader = DataLoader(
        ImageCaptionFeatureDataset(train_recs, image_features, tokenizer),
        batch_size=cfg.vae.batch_size,
        shuffle=True,
    )
    vae_val_loader = DataLoader(
        ImageCaptionFeatureDataset(val_recs, image_features, tokenizer),
        batch_size=cfg.vae.batch_size,
        shuffle=False,
    )
    val_by_img = group_captions_by_image(val_recs)
    vae_history, best_val_metrics = train_residual_vae(
        vae,
        text_ae,
        vae_train_loader,
        vae_val_loader,
        val_by_img,
        image_features,
        tokenizer,
        cfg,
        device,
    )

    # 6. Evaluate on held-out test split (image -> VAE -> y_hat -> subtract image -> text)
    test_loader = DataLoader(
        ImageCaptionFeatureDataset(test_recs, image_features, tokenizer),
        batch_size=cfg.vae.batch_size,
        shuffle=False,
    )
    test_by_img = group_captions_by_image(test_recs)
    test_metrics = evaluate_vae(
        vae, text_ae, test_loader, test_by_img, image_features, tokenizer, cfg, device
    )
    print(
        "\n=== Test Set Results (Image -> VAE -> y_hat -> y_hat - Image -> Text) ===\n"
        f"  Combined MSE   : {test_metrics['val_recon']:.5f}\n"
        f"  cos(y_hat, y)  : {test_metrics['val_comb_cosine']:.4f}\n"
        f"  cos(e_hat, e)  : {test_metrics['val_txt_cosine']:.4f}  (after subtracting image!)\n"
        f"  BLEU-1         : {test_metrics['val_bleu1']:.4f}\n"
        f"  BLEU-4         : {test_metrics['val_bleu4']:.4f}"
    )

    # 7. Precompute training caption embedding bank for nearest-neighbor retrieval inspection
    bank_caps: List[str] = []
    bank_embs: List[torch.Tensor] = []
    seen_caps = set()
    text_ae.eval()
    unique_train_recs = []
    for r in train_recs:
        if r.caption not in seen_caps:
            seen_caps.add(r.caption)
            unique_train_recs.append(r)

    with torch.no_grad():
        cap_ds = CaptionDataset(unique_train_recs, tokenizer)
        cap_loader = DataLoader(cap_ds, batch_size=256, shuffle=False)
        for batch_tokens in cap_loader:
            emb = text_ae.encoder(batch_tokens.to(device)).cpu()
            bank_embs.append(F.normalize(emb, p=2, dim=-1))
        bank_caps = [r.caption for r in unique_train_recs]
    bank_tensor = torch.cat(bank_embs, dim=0) if bank_embs else torch.empty(0, cfg.model.embed_dim)

    # 8. Save checkpoint, splits, metrics, and training curves
    ckpt_path = out_dir / "residual_caption_vae.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "dataset_name": resolved_dataset,
            "raw_img_dim": raw_img_dim,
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
            "mode": cfg.model.mode,
            "residual_alpha": cfg.model.residual_alpha,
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

    # 9. Run visual sample predictions on held-out test images
    if not args.no_infer:
        from src.infer import run_test_visualization

        run_test_visualization(
            checkpoint_path=ckpt_path,
            tokenizer_path=out_dir / "tokenizer.json",
            splits_path=out_dir / "splits.json",
            output_path=out_dir / "sample_predictions.png",
            num_samples=cfg.runtime.num_vis_samples,
            num_diverse=cfg.runtime.num_diverse_samples,
            temperature=cfg.runtime.sample_temperature,
            device=device,
        )

    print(f"\n[Done] Finished in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    main()
