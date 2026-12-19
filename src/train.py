"""Two-stage training for 3x378x500 Element-Wise Additive/Subtractive VAE + HuggingFace BERT (v2).

Key BLEU-4 & CIDEr-D upgrades (keeping X + alpha*E_img / (Y_hat - X)/alpha 100% intact):
  1. BERT embedding centering (subtracts training mean mu_bert to eliminate anisotropy).
  2. Upgraded 2-layer GRU decoder (hidden=768, label_smoothing=0.05, 30 epochs).
  3. Pretrained ResNet-50 visual backbone with differential LR.
  4. End-to-end word-level caption CE loss through frozen TextDecoder from recovered (Y_hat-X)/alpha.
  5. In-batch contrastive InfoNCE loss to prevent mean-caption collapse.
  6. Exact 120-perm optimal matching reordering BOTH BERT targets AND token targets.
  7. Length-normalized beam search decoding (beam_size=3) for Oracle ceiling, test eval & inference.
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

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bert_encoder import extract_and_cache_bert_embeddings
from src.config import ProjectConfig, load_config
from src.dataset import (
    BertCaptionDataset,
    FullImageBertVAEDataset,
    load_grouped_dataset,
    split_grouped_dataset,
)
from src.models import BertTextDecoder, FullResAdditiveConvVAE, match_caption_set
from src.tokenizer import CaptionTokenizer, clean_and_tokenize
from src.utils import (
    compute_cider_d,
    compute_corpus_bleu,
    compute_diversity_metrics,
    ensure_dir,
    get_device,
    plot_training_curves,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 3x378x500 Element-Wise Additive/Subtractive VAE with HuggingFace BERT"
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default=None, choices=["auto", "flickr8k", "demo"])
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--bert-model", type=str, default=None)
    parser.add_argument("--arch", type=str, default=None, choices=["residual", "pixel_conv"])
    parser.add_argument("--backbone", type=str, default=None, choices=["resnet50", "resnet18"])
    parser.add_argument("--image-height", type=int, default=None)
    parser.add_argument("--image-width", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--text-epochs", type=int, default=None)
    parser.add_argument("--vae-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--use-skip", action="store_true")
    parser.add_argument("--no-set-matching", action="store_true")
    parser.add_argument("--no-centering", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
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
    if args.bert_model is not None:
        cfg.text_encoder.model_name = args.bert_model
    if args.arch is not None:
        cfg.model.arch = args.arch
    if args.backbone is not None:
        cfg.model.backbone = args.backbone
    if args.image_height is not None:
        cfg.dataset.image_height = args.image_height
    if args.image_width is not None:
        cfg.dataset.image_width = args.image_width
    if args.repeats is not None:
        cfg.text_encoder.repeat_count = args.repeats
    if args.alpha is not None:
        cfg.model.residual_alpha = args.alpha
    if args.text_epochs is not None:
        cfg.text_decoder.epochs = args.text_epochs
    if args.vae_epochs is not None:
        cfg.vae.epochs = args.vae_epochs
    if args.batch_size is not None:
        cfg.vae.batch_size = args.batch_size
    if args.beam_size is not None:
        cfg.runtime.beam_size = args.beam_size
    if args.max_samples is not None:
        cfg.dataset.max_samples = args.max_samples
    if args.use_skip:
        cfg.model.use_skip_connection = True
    if args.no_set_matching:
        cfg.model.set_matching = False
    if args.no_centering:
        cfg.text_encoder.center_embeddings = False
    if args.no_pretrained:
        cfg.model.pretrained_encoder = False
    if args.no_amp:
        cfg.vae.use_amp = False
    if args.output_dir is not None:
        cfg.runtime.output_dir = args.output_dir
    if args.device is not None:
        cfg.runtime.device = args.device
    if args.seed is not None:
        cfg.runtime.seed = args.seed

    total = 3 * cfg.dataset.image_height * cfg.dataset.image_width
    packed = cfg.dataset.num_captions * cfg.text_encoder.embed_dim * cfg.text_encoder.repeat_count
    if packed > total:
        raise ValueError(
            f"Packed BERT tensor ({packed}) exceeds image elements 3x{cfg.dataset.image_height}x"
            f"{cfg.dataset.image_width} ({total})!"
        )
    return cfg


def center_bert_embeddings(
    bert_embs: Dict[str, torch.Tensor],
    train_items: List[Dict],
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Subtract training-set mean vector (eliminates BERT anisotropy, zero leakage)."""
    train_stack = torch.cat([bert_embs[it["image_id"]] for it in train_items], dim=0)  # [N*5, 768]
    bert_mean = train_stack.mean(dim=0, keepdim=True)  # [1, 768]
    centered: Dict[str, torch.Tensor] = {}
    for k, v in bert_embs.items():
        centered[k] = F.normalize(v - bert_mean, p=2, dim=-1).contiguous()
    # Report anisotropy reduction!
    sample = train_stack[: min(512, len(train_stack))]
    raw_cos = (sample @ sample.T).fill_diagonal_(0.0).sum().item() / max(len(sample) * (len(sample) - 1), 1)
    c_sample = F.normalize(sample - bert_mean, p=2, dim=-1)
    ctr_cos = (c_sample @ c_sample.T).fill_diagonal_(0.0).sum().item() / max(len(sample) * (len(sample) - 1), 1)
    print(
        f"[BERT Centering] Random-pair avg cosine dropped: {raw_cos:.3f} -> {ctr_cos:.3f}",
        flush=True,
    )
    return centered, bert_mean.squeeze(0).contiguous()


def infonce_loss(e_hat_unit: torch.Tensor, e_gt_unit: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    """Symmetric in-batch InfoNCE loss aligning image-mean recovered embeddings with true captions."""
    B = e_hat_unit.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=e_hat_unit.device)
    q = F.normalize(e_hat_unit.mean(dim=1), p=2, dim=-1)  # [B, D]
    k = F.normalize(e_gt_unit.mean(dim=1), p=2, dim=-1)   # [B, D]
    logits = (q @ k.T) / max(temp, 1e-3)                  # [B, B]
    labels = torch.arange(B, device=e_hat_unit.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def train_text_decoder(
    decoder: BertTextDecoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    tokenizer: CaptionTokenizer,
    cfg: ProjectConfig,
    device: torch.device,
) -> Dict[str, List[float]]:
    print(
        f"\n=== Stage 1: Training BERT -> Text Decoder "
        f"({cfg.model.text_num_layers}-layer GRU, hidden={cfg.model.text_hidden_dim}, "
        f"ls={cfg.text_decoder.label_smoothing}, epochs={cfg.text_decoder.epochs}) ===",
        flush=True,
    )
    decoder = decoder.to(device)
    optimizer = torch.optim.AdamW(
        decoder.parameters(), lr=cfg.text_decoder.lr, weight_decay=cfg.text_decoder.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.text_decoder.epochs, 1)
    )
    train_crit = nn.CrossEntropyLoss(
        ignore_index=tokenizer.pad_id,
        label_smoothing=cfg.text_decoder.label_smoothing,
    )
    val_crit = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None

    for epoch in range(1, cfg.text_decoder.epochs + 1):
        decoder.train()
        total_loss = 0.0
        n_batches = 0
        pbar = tqdm(
            train_loader,
            desc=f"[Step 2/4] TextDec Ep {epoch:02d}/{cfg.text_decoder.epochs:02d}",
            file=sys.stdout,
            dynamic_ncols=True,
            leave=False,
            disable=not sys.stdout.isatty(),
        )
        for e_bert, tokens in pbar:
            e_bert = e_bert.to(device, non_blocking=True)
            tokens = tokens.to(device, non_blocking=True)
            logits = decoder(e_bert, tokens[:, :-1], emb_noise_std=0.06)
            loss = train_crit(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 2.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        scheduler.step()
        train_loss = total_loss / max(n_batches, 1)

        decoder.eval()
        val_total = 0.0
        val_batches = 0
        with torch.no_grad():
            for e_bert, tokens in val_loader:
                e_bert = e_bert.to(device, non_blocking=True)
                tokens = tokens.to(device, non_blocking=True)
                logits = decoder(e_bert, tokens[:, :-1], emb_noise_std=0.0)
                loss = val_crit(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
                val_total += loss.item()
                val_batches += 1
        val_loss = val_total / max(val_batches, 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in decoder.state_dict().items()}

        print(
            f"  [TextDec] Epoch {epoch:02d}/{cfg.text_decoder.epochs:02d} | "
            f"train_ce={train_loss:.4f} | val_ce={val_loss:.4f} | best_val={best_val:.4f}",
            flush=True,
        )

    if best_state is not None:
        decoder.load_state_dict(best_state)
    return history


@torch.no_grad()
def evaluate_oracle_bert(
    decoder: BertTextDecoder,
    val_items: List[Dict],
    bert_embs: Dict[str, torch.Tensor],
    tokenizer: CaptionTokenizer,
    device: torch.device,
    beam_size: int = 3,
) -> Dict[str, float]:
    decoder.eval()
    hyp_tokens: List[List[str]] = []
    ref_tokens_list: List[List[List[str]]] = []

    for start in tqdm(
        range(0, len(val_items), 64),
        desc="[Step 2/4] Oracle BERT ceiling check",
        file=sys.stdout,
        dynamic_ncols=True,
        leave=False,
        disable=not sys.stdout.isatty(),
    ):
        chunk = val_items[start : start + 64]
        e_batch = torch.stack([bert_embs[it["image_id"]][0] for it in chunk], dim=0).to(device)
        gen_ids = decoder.generate_beam(
            e_batch,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            max_len=tokenizer.max_len,
            beam_size=beam_size,
        )
        for row, it in zip(gen_ids.cpu().tolist(), chunk):
            hyp_tokens.append(tokenizer.decode_tokens(row))
            ref_tokens_list.append([clean_and_tokenize(c) for c in it["captions"]])

    bleu = compute_corpus_bleu(ref_tokens_list, hyp_tokens, max_n=4)
    cider = compute_cider_d(ref_tokens_list, hyp_tokens)
    print(
        f"  [Oracle BERT Ceiling] (cos=1.000, beam={beam_size}) | "
        f"BLEU-1={bleu['bleu_1']:.4f} | BLEU-4={bleu['bleu_4']:.4f} | "
        f"CIDEr={cider:.4f} ({cider * 100:.1f})",
        flush=True,
    )
    return {**bleu, "cider": cider, "cider_100": cider * 100.0}


@torch.no_grad()
def evaluate_vae(
    vae: FullResAdditiveConvVAE,
    decoder: BertTextDecoder,
    loader: DataLoader,
    grouped_map: Dict[str, List[str]],
    tokenizer: CaptionTokenizer,
    device: torch.device,
    use_amp: bool,
    set_matching: bool,
    beam_size: int = 1,
    desc: str = "Evaluating",
) -> Dict[str, float]:
    vae.eval()
    decoder.eval()

    total_recon = 0.0
    total_res_mse = 0.0
    total_txt_cos = 0.0
    total_comb_cos = 0.0
    n_batches = 0

    hyp_tokens: List[List[str]] = []
    ref_tokens_list: List[List[List[str]]] = []
    div_sets: List[List[List[str]]] = []

    amp_enabled = use_amp and (device.type == "cuda")
    for x_img, e_bert_unit, _, img_ids in tqdm(
        loader,
        desc=desc,
        file=sys.stdout,
        dynamic_ncols=True,
        leave=False,
        disable=not sys.stdout.isatty(),
    ):
        x_img = x_img.to(device, non_blocking=True)
        e_bert_unit = e_bert_unit.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            out = vae(x_img, sample=False)
            y_hat = out["y_hat"]
            e_hat_unit = out["e_bert_hat_unit"]

            target_bert = match_caption_set(e_hat_unit, e_bert_unit) if set_matching else e_bert_unit
            e_img_gt = vae.embed_to_image(target_bert)
            y_target = vae.combine(x_img, e_img_gt)

            recon = F.mse_loss(y_hat, y_target).item()
            res_mse = F.mse_loss(out["e_img_hat"], e_img_gt).item()
            txt_cos = F.cosine_similarity(e_hat_unit, target_bert, dim=-1).mean().item()
            comb_cos = F.cosine_similarity(
                y_hat.flatten(1), y_target.flatten(1), dim=-1
            ).mean().item()

        total_recon += recon
        total_res_mse += res_mse
        total_txt_cos += txt_cos
        total_comb_cos += comb_cos
        n_batches += 1

        B, K, D = e_hat_unit.shape
        # Beam search for slot 0 (primary scored caption), fast greedy for diversity slots 1..4
        slot0 = decoder.generate_beam(
            e_hat_unit[:, 0, :].float(),
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            max_len=tokenizer.max_len,
            beam_size=beam_size,
        ).cpu().tolist()
        rest = decoder.generate(
            e_hat_unit[:, 1:, :].reshape(B * (K - 1), D).float(),
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            max_len=tokenizer.max_len,
            temperature=0.0,
        ).view(B, K - 1, -1).cpu().tolist()

        for s0, rs, iid in zip(slot0, rest, img_ids):
            decoded_slots = [tokenizer.decode_tokens(s0)] + [tokenizer.decode_tokens(r) for r in rs]
            hyp_tokens.append(decoded_slots[0])
            ref_tokens_list.append([clean_and_tokenize(c) for c in grouped_map[iid]])
            div_sets.append(decoded_slots)

    bleu = compute_corpus_bleu(ref_tokens_list, hyp_tokens, max_n=4)
    cider = compute_cider_d(ref_tokens_list, hyp_tokens)
    div = compute_diversity_metrics(div_sets)
    return {
        "val_recon": total_recon / max(n_batches, 1),
        "val_residual_mse": total_res_mse / max(n_batches, 1),
        "val_txt_cosine": total_txt_cos / max(n_batches, 1),
        "val_comb_cosine": total_comb_cos / max(n_batches, 1),
        "val_bleu1": bleu["bleu_1"],
        "val_bleu4": bleu["bleu_4"],
        "val_cider": cider,
        "val_cider_100": cider * 100.0,
        "div_1": div["div_1"],
        "div_2": div["div_2"],
    }


def train_vae(
    vae: FullResAdditiveConvVAE,
    decoder: BertTextDecoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_map: Dict[str, List[str]],
    tokenizer: CaptionTokenizer,
    cfg: ProjectConfig,
    device: torch.device,
) -> Tuple[Dict[str, List[float]], Dict[str, float]]:
    print(
        f"\n=== Stage 2: Training 3x{cfg.dataset.image_height}x{cfg.dataset.image_width} VAE "
        f"(arch={cfg.model.arch}, backbone={cfg.model.backbone}, "
        f"center={cfg.text_encoder.center_embeddings}, set_match={cfg.model.set_matching}, "
        f"cap_ce={cfg.vae.caption_ce_weight}, infonce={cfg.vae.contrastive_weight}, "
        f"epochs={cfg.vae.epochs}) ===",
        flush=True,
    )
    vae = vae.to(device)
    decoder = decoder.to(device)
    # Freeze Stage-1 decoder weights so gradients flow straight back into VAE residual head!
    for p in decoder.parameters():
        p.requires_grad = False
    decoder.eval()

    if cfg.model.arch == "residual":
        backbone_params = list(vae.backbone.parameters())
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [p for p in vae.parameters() if id(p) not in backbone_ids]
        param_groups = [
            {"params": backbone_params, "lr": cfg.vae.lr * cfg.vae.backbone_lr_scale},
            {"params": head_params, "lr": cfg.vae.lr},
        ]
    else:
        param_groups = [{"params": vae.parameters(), "lr": cfg.vae.lr}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.vae.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.vae.epochs, 1))
    ce_crit = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    amp_enabled = cfg.vae.use_amp and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history: Dict[str, List[float]] = {
        "train_total": [],
        "train_recon": [],
        "train_kl": [],
        "train_cos": [],
        "train_nce": [],
        "train_cap_ce": [],
        "val_recon": [],
        "val_residual_mse": [],
        "val_txt_cosine": [],
        "val_comb_cosine": [],
        "val_bleu1": [],
        "val_bleu4": [],
        "val_cider": [],
        "val_cider_100": [],
        "div_1": [],
        "div_2": [],
    }
    best_score = -1.0
    best_state = None
    best_metrics: Dict[str, float] = {}

    for epoch in range(1, cfg.vae.epochs + 1):
        vae.train()
        warmup = max(cfg.vae.kl_warmup_epochs, 1)
        kl_scale = cfg.vae.kl_weight * min(1.0, epoch / warmup)

        sums = {"total": 0.0, "recon": 0.0, "kl": 0.0, "cos": 0.0, "nce": 0.0, "cap_ce": 0.0}
        n_batches = 0

        pbar = tqdm(
            train_loader,
            desc=f"[Step 3/4] VAE Ep {epoch:02d}/{cfg.vae.epochs:02d}",
            file=sys.stdout,
            dynamic_ncols=True,
            leave=False,
            disable=not sys.stdout.isatty(),
        )
        for x_img, e_bert_unit, toks, _ in pbar:
            x_img = x_img.to(device, non_blocking=True)
            e_bert_unit = e_bert_unit.to(device, non_blocking=True)  # [B, 5, 768]
            toks = toks.to(device, non_blocking=True)                # [B, 5, L]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                out = vae(x_img, sample=True)
                y_hat = out["y_hat"]
                e_hat_unit = out["e_bert_hat_unit"]  # [B, 5, 768]

                if cfg.model.set_matching:
                    target_bert, best_order = match_caption_set(
                        e_hat_unit, e_bert_unit, return_order=True
                    )
                    B, K, L = toks.shape
                    matched_toks = torch.gather(
                        toks, dim=1, index=best_order.unsqueeze(-1).expand(B, K, L)
                    )
                else:
                    target_bert = e_bert_unit
                    matched_toks = toks

                e_img_gt = vae.embed_to_image(target_bert)
                y_target = vae.combine(x_img, e_img_gt)

                recon_loss = F.mse_loss(y_hat, y_target)
                cos_val = F.cosine_similarity(e_hat_unit, target_bert, dim=-1).mean()
                cos_loss = 1.0 - cos_val
                kl_loss = out["kl_loss"]

                nce_loss = (
                    infonce_loss(e_hat_unit, target_bert, temp=cfg.vae.contrastive_temp)
                    if cfg.vae.contrastive_weight > 0.0
                    else torch.tensor(0.0, device=device)
                )

                # End-to-end word-level caption CE loss directly from recovered (Ŷ-X)/α!
                # Disable cuDNN RNN for this frozen-eval forward pass so PyTorch allows backward
                # into e_hat_unit while keeping decoder dropout disabled (eval mode).
                cap_ce = torch.tensor(0.0, device=device)
                if cfg.vae.caption_ce_weight > 0.0:
                    B, K, L = matched_toks.shape
                    flat_emb = e_hat_unit.reshape(B * K, -1).float()
                    flat_tok = matched_toks.reshape(B * K, L)
                    with torch.amp.autocast("cuda", enabled=False):
                        with torch.backends.cudnn.flags(enabled=False):
                            logits = decoder(flat_emb, flat_tok[:, :-1], emb_noise_std=0.0)
                            cap_ce = ce_crit(
                                logits.reshape(-1, logits.size(-1)), flat_tok[:, 1:].reshape(-1)
                            )

                total_loss = (
                    cfg.vae.recon_weight * recon_loss
                    + cfg.vae.cosine_weight * cos_loss
                    + cfg.vae.contrastive_weight * nce_loss
                    + cfg.vae.caption_ce_weight * cap_ce
                    + kl_scale * kl_loss
                )

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            sums["total"] += total_loss.item()
            sums["recon"] += recon_loss.item()
            sums["kl"] += (kl_scale * kl_loss).item()
            sums["cos"] += cos_loss.item()
            sums["nce"] += nce_loss.item()
            sums["cap_ce"] += cap_ce.item()
            n_batches += 1

        scheduler.step()
        for k in sums:
            history[f"train_{k}"].append(sums[k] / max(n_batches, 1))

        # Fast greedy validation during training; beam search runs on Oracle & final Test!
        val_metrics = evaluate_vae(
            vae,
            decoder,
            val_loader,
            val_map,
            tokenizer,
            device,
            cfg.vae.use_amp,
            cfg.model.set_matching,
            beam_size=1,
            desc=f"[Step 3/4] Val Ep {epoch:02d}/{cfg.vae.epochs:02d}",
        )
        for k, v in val_metrics.items():
            history[k].append(v)

        # Select best checkpoint prioritizing CIDEr + BLEU-4 + recovery cosine
        selection_score = (
            0.4 * val_metrics["val_cider"]
            + 0.4 * (val_metrics["val_bleu4"] * 3.0)
            + 0.2 * val_metrics["val_txt_cosine"]
        )
        if selection_score > best_score:
            best_score = selection_score
            best_metrics = dict(val_metrics)
            best_state = {k: v.cpu().clone() for k, v in vae.state_dict().items()}

        print(
            f"  [VAE] Epoch {epoch:02d}/{cfg.vae.epochs:02d} | "
            f"mse={history['train_recon'][-1]:.4f} | nce={history['train_nce'][-1]:.3f} | "
            f"ce={history['train_cap_ce'][-1]:.3f} | "
            f"cos(ê,e)={val_metrics['val_txt_cosine']:.4f} | "
            f"BLEU-1={val_metrics['val_bleu1']:.4f} | BLEU-4={val_metrics['val_bleu4']:.4f} | "
            f"CIDEr={val_metrics['val_cider']:.4f} ({val_metrics['val_cider_100']:.1f}) | "
            f"Div-1={val_metrics['div_1']:.3f}",
            flush=True,
        )

    if best_state is not None:
        vae.load_state_dict(best_state)
    return history, best_metrics


def main() -> None:
    start_time = time.time()
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)

    set_seed(cfg.runtime.seed)
    device = get_device(cfg.runtime.device)
    out_dir = ensure_dir(cfg.runtime.output_dir)

    print(
        f"[Run] Device: {device} | Arch: {cfg.model.arch} ({cfg.model.backbone}) | "
        f"Image: 3x{cfg.dataset.image_height}x{cfg.dataset.image_width} | "
        f"BERT: {cfg.text_encoder.model_name} (center={cfg.text_encoder.center_embeddings}) | "
        f"Packed: {cfg.dataset.num_captions}x{cfg.text_encoder.embed_dim}x{cfg.text_encoder.repeat_count} | "
        f"beam={cfg.runtime.beam_size}",
        flush=True,
    )

    grouped, resolved_dataset = load_grouped_dataset(
        dataset_name=cfg.dataset.name,
        data_dir=cfg.dataset.data_dir,
        auto_download=cfg.dataset.auto_download,
        max_samples=cfg.dataset.max_samples,
        demo_num_images=cfg.dataset.demo_num_images,
        image_height=cfg.dataset.image_height,
        image_width=cfg.dataset.image_width,
        num_captions=cfg.dataset.num_captions,
        seed=cfg.runtime.seed,
    )
    train_items, val_items, test_items = split_grouped_dataset(
        grouped,
        val_ratio=cfg.dataset.val_ratio,
        test_ratio=cfg.dataset.test_ratio,
        seed=cfg.runtime.seed,
    )
    print(
        f"[Dataset] {resolved_dataset}: "
        f"train={len(train_items)} imgs, val={len(val_items)} imgs, test={len(test_items)} imgs",
        flush=True,
    )

    train_caps = [c for item in train_items for c in item["captions"]]
    tokenizer = CaptionTokenizer.fit(
        train_caps, min_freq=cfg.dataset.min_word_freq, max_len=cfg.dataset.max_caption_len
    )
    tokenizer.save(out_dir / "tokenizer.json")
    print(f"[Tokenizer] Vocab size: {tokenizer.vocab_size} (max_len={tokenizer.max_len})", flush=True)

    # Step 1: Extract & cache raw BERT embeddings, then optionally center to remove anisotropy
    raw_bert_embs = extract_and_cache_bert_embeddings(
        grouped_images=grouped,
        model_name=cfg.text_encoder.model_name,
        max_length=cfg.text_encoder.max_length,
        batch_size=cfg.text_encoder.batch_size,
        cache_dir=cfg.dataset.cache_dir,
        dataset_name=resolved_dataset,
        device=device,
    )
    sample_emb = next(iter(raw_bert_embs.values()))
    cfg.text_encoder.embed_dim = int(sample_emb.shape[-1])

    if cfg.text_encoder.center_embeddings:
        bert_embs, bert_mean = center_bert_embeddings(raw_bert_embs, train_items)
    else:
        bert_embs = raw_bert_embs
        bert_mean = torch.zeros(cfg.text_encoder.embed_dim)

    # Step 2: Train upgraded BERT -> Text Decoder (auto-cached so Stage 2 reruns skip it!)
    decoder = BertTextDecoder(
        vocab_size=tokenizer.vocab_size,
        embed_dim=cfg.text_encoder.embed_dim,
        word_embed_dim=cfg.model.word_embed_dim,
        hidden_dim=cfg.model.text_hidden_dim,
        num_layers=cfg.model.text_num_layers,
        pad_id=tokenizer.pad_id,
        dropout=cfg.model.dropout,
    )
    import hashlib

    dec_key = (
        f"{resolved_dataset}|{tokenizer.vocab_size}|{cfg.text_encoder.model_name}|"
        f"{cfg.text_encoder.center_embeddings}|{cfg.model.word_embed_dim}|"
        f"{cfg.model.text_hidden_dim}|{cfg.model.text_num_layers}|"
        f"{cfg.text_decoder.epochs}|{cfg.text_decoder.label_smoothing}|{cfg.runtime.seed}"
    )
    dec_hash = hashlib.md5(dec_key.encode("utf-8")).hexdigest()[:12]
    dec_cache_path = ensure_dir(cfg.dataset.cache_dir) / f"text_dec_{resolved_dataset}_{dec_hash}.pt"

    if dec_cache_path.exists():
        print(f"[Cache] Loading cached Stage-1 TextDecoder from {dec_cache_path} (skipping Stage 1!)", flush=True)
        cached_dec = torch.load(dec_cache_path, map_location="cpu", weights_only=False)
        decoder.load_state_dict(cached_dec["state_dict"])
        decoder = decoder.to(device)
        dec_history = cached_dec["history"]
        oracle_metrics = cached_dec["oracle_metrics"]
        print(
            f"  [Cached Oracle Ceiling] BLEU-1={oracle_metrics['bleu_1']:.4f} | "
            f"BLEU-4={oracle_metrics['bleu_4']:.4f} | "
            f"CIDEr={oracle_metrics['cider']:.4f} ({oracle_metrics['cider_100']:.1f})",
            flush=True,
        )
    else:
        dec_train_loader = DataLoader(
            BertCaptionDataset(train_items, bert_embs, tokenizer),
            batch_size=cfg.text_decoder.batch_size,
            shuffle=True,
        )
        dec_val_loader = DataLoader(
            BertCaptionDataset(val_items, bert_embs, tokenizer),
            batch_size=cfg.text_decoder.batch_size,
            shuffle=False,
        )
        dec_history = train_text_decoder(decoder, dec_train_loader, dec_val_loader, tokenizer, cfg, device)
        oracle_metrics = evaluate_oracle_bert(
            decoder, val_items, bert_embs, tokenizer, device, beam_size=cfg.runtime.beam_size
        )
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in decoder.state_dict().items()},
                "history": dec_history,
                "oracle_metrics": oracle_metrics,
            },
            dec_cache_path,
        )
        print(f"[Cache] Saved Stage-1 TextDecoder to {dec_cache_path} (future reruns skip Stage 1!)", flush=True)

    # Step 3: Train Additive/Subtractive VAE with end-to-end Caption CE + InfoNCE + Set Matching
    vae = FullResAdditiveConvVAE(
        image_height=cfg.dataset.image_height,
        image_width=cfg.dataset.image_width,
        num_captions=cfg.dataset.num_captions,
        embed_dim=cfg.text_encoder.embed_dim,
        repeat_count=cfg.text_encoder.repeat_count,
        embed_scale=cfg.model.embed_scale,
        residual_alpha=cfg.model.residual_alpha,
        latent_dim=cfg.model.latent_dim,
        base_channels=cfg.model.base_channels,
        arch=cfg.model.arch,
        backbone=cfg.model.backbone,
        pretrained_encoder=cfg.model.pretrained_encoder,
        use_skip_connection=cfg.model.use_skip_connection,
        dropout=cfg.model.dropout,
    )

    with torch.no_grad():
        dummy_e = F.normalize(
            torch.randn(2, cfg.dataset.num_captions, cfg.text_encoder.embed_dim), p=2, dim=-1
        )
        dummy_x = torch.randn(2, 3, cfg.dataset.image_height, cfg.dataset.image_width)
        dummy_y = vae.combine(dummy_x, vae.embed_to_image(dummy_e))
        rt_e = vae.image_to_embed(vae.subtract_image(dummy_y, dummy_x))
        rt_err = (rt_e - dummy_e).abs().max().item()
        print(
            f"[Check] Exact {cfg.text_encoder.repeat_count}x roundtrip error "
            f"|(X + αE - X)/α -> mean - E|_max = {rt_err:.2e}",
            flush=True,
        )

    num_workers = cfg.runtime.num_workers if device.type == "cuda" else 0
    vae_train_loader = DataLoader(
        FullImageBertVAEDataset(
            train_items, bert_embs, tokenizer, cfg.dataset.image_height, cfg.dataset.image_width
        ),
        batch_size=cfg.vae.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    vae_val_loader = DataLoader(
        FullImageBertVAEDataset(
            val_items, bert_embs, tokenizer, cfg.dataset.image_height, cfg.dataset.image_width
        ),
        batch_size=cfg.vae.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_map = {item["image_id"]: item["captions"] for item in val_items}
    vae_history, best_val_metrics = train_vae(
        vae, decoder, vae_train_loader, vae_val_loader, val_map, tokenizer, cfg, device
    )

    # Step 4: Final Test Evaluation (with Beam Search!)
    vae_test_loader = DataLoader(
        FullImageBertVAEDataset(
            test_items, bert_embs, tokenizer, cfg.dataset.image_height, cfg.dataset.image_width
        ),
        batch_size=cfg.vae.batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_map = {item["image_id"]: item["captions"] for item in test_items}
    test_greedy = evaluate_vae(
        vae,
        decoder,
        vae_test_loader,
        test_map,
        tokenizer,
        device,
        cfg.vae.use_amp,
        cfg.model.set_matching,
        beam_size=1,
        desc="[Step 4/4] Test eval (greedy)",
    )
    test_beam = evaluate_vae(
        vae,
        decoder,
        vae_test_loader,
        test_map,
        tokenizer,
        device,
        cfg.vae.use_amp,
        cfg.model.set_matching,
        beam_size=cfg.runtime.beam_size,
        desc=f"[Step 4/4] Test eval (beam={cfg.runtime.beam_size})",
    )
    print(
        f"\n=== Final Test Set Results (X[3x378x500] -> VAE -> Ŷ -> (Ŷ-X)/α -> avgR -> 5x768 -> Text) ===\n"
        f"  Oracle BERT Ceiling (beam={cfg.runtime.beam_size}) : "
        f"BLEU-1={oracle_metrics['bleu_1']:.4f} | BLEU-4={oracle_metrics['bleu_4']:.4f} | "
        f"CIDEr={oracle_metrics['cider']:.4f} ({oracle_metrics['cider_100']:.1f})\n"
        f"  cos(Ŷ, X + αE)                 : {test_beam['val_comb_cosine']:.4f}\n"
        f"  cos(ê, e_bert)                 : {test_beam['val_txt_cosine']:.4f}  (after subtracting X!)\n"
        f"  [Greedy]   BLEU-1={test_greedy['val_bleu1']:.4f} | BLEU-4={test_greedy['val_bleu4']:.4f} | "
        f"CIDEr={test_greedy['val_cider']:.4f} ({test_greedy['val_cider_100']:.1f})\n"
        f"  [Beam={cfg.runtime.beam_size}]   BLEU-1={test_beam['val_bleu1']:.4f} | BLEU-4={test_beam['val_bleu4']:.4f} | "
        f"CIDEr={test_beam['val_cider']:.4f} ({test_beam['val_cider_100']:.1f})\n"
        f"  Diversity (5 slots)            : Div-1={test_beam['div_1']:.4f} | Div-2={test_beam['div_2']:.4f}",
        flush=True,
    )

    seen = set()
    bank_caps: List[str] = []
    bank_embs: List[torch.Tensor] = []
    for item in train_items:
        for cap, emb in zip(item["captions"], bert_embs[item["image_id"]]):
            if cap not in seen:
                seen.add(cap)
                bank_caps.append(cap)
                bank_embs.append(emb)
    bank_tensor = torch.stack(bank_embs, dim=0) if bank_embs else torch.empty(0, cfg.text_encoder.embed_dim)

    ckpt_path = out_dir / "bert_pixel_vae.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "dataset_name": resolved_dataset,
            "vocab_size": tokenizer.vocab_size,
            "bert_mean": bert_mean,
            "decoder_state": decoder.state_dict(),
            "vae_state": vae.state_dict(),
            "retrieval_bank_embs": bank_tensor,
            "retrieval_bank_caps": bank_caps,
        },
        ckpt_path,
    )
    save_json({"dataset": resolved_dataset, "test_items": test_items}, out_dir / "splits.json")
    save_json(
        {
            "dataset": resolved_dataset,
            "arch": cfg.model.arch,
            "backbone": cfg.model.backbone,
            "center_embeddings": cfg.text_encoder.center_embeddings,
            "set_matching": cfg.model.set_matching,
            "beam_size": cfg.runtime.beam_size,
            "image_shape": [3, cfg.dataset.image_height, cfg.dataset.image_width],
            "repeat_count": cfg.text_encoder.repeat_count,
            "roundtrip_max_error": rt_err,
            "oracle_bert_val": oracle_metrics,
            "best_val_greedy": best_val_metrics,
            "test_greedy": test_greedy,
            "test_beam": test_beam,
            "elapsed_seconds": round(time.time() - start_time, 2),
        },
        out_dir / "metrics.json",
    )
    plot_training_curves(dec_history, vae_history, out_dir / "training_curves.png")
    print(f"[Saved] Checkpoint : {ckpt_path}", flush=True)
    print(f"[Saved] Curves     : {out_dir / 'training_curves.png'}", flush=True)
    print(f"[Saved] Metrics    : {out_dir / 'metrics.json'}", flush=True)

    if not args.no_infer:
        from src.infer import run_test_visualization

        run_test_visualization(
            checkpoint_path=ckpt_path,
            tokenizer_path=out_dir / "tokenizer.json",
            splits_path=out_dir / "splits.json",
            output_path=out_dir / "sample_predictions.png",
            decomp_path=out_dir / "pixel_decomposition.png",
            num_samples=cfg.runtime.num_vis_samples,
            device=device,
        )

    print(f"\n[Done] Finished in {time.time() - start_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
