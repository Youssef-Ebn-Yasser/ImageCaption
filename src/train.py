"""Three-stage training for 3x378x500 Element-Wise Additive/Subtractive VAE + HuggingFace BERT (v3).

Hard constraints preserved:
  - Input to the model is ONLY the normal image X [3, 378, 500].
  - Target stays Y_target = X + alpha * E_img (5x768 BERT repeated R times packed into [3, 378, 500]).
  - Reverse process: E_hat = (Y_hat - X) / alpha -> average R repeats -> [5, 768] -> TextDecoder.
  - Centered BERT targets + exact 120-permutation set matching preserved.
  - Every enhancement is a config/CLI flag for clean ablation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bert_encoder import HuggingFaceBERTEncoder, extract_and_cache_bert_embeddings
from src.config import ProjectConfig, load_config
from src.dataset import (
    BertCaptionDataset,
    FullImageBertVAEDataset,
    load_dataset_splits,
)
from src.models import (
    BertTextDecoder,
    EmbeddingMemoryQueue,
    FullResAdditiveConvVAE,
    ModelEMA,
    match_caption_set,
)
from src.tokenizer import CaptionTokenizer, clean_and_tokenize
from src.utils import (
    compute_cider_d,
    compute_corpus_bleu,
    compute_diversity_metrics,
    compute_pycocoevalcap_metrics,
    ensure_dir,
    get_device,
    plot_noise_robustness,
    plot_training_curves,
    save_json,
    select_mbr_consensus_caption,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 3x378x500 Additive/Subtractive VAE (v3)")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--dataset", type=str, default=None, choices=["auto", "flickr8k", "flickr30k", "coco", "demo"])
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--split-mode", type=str, default=None, choices=["karpathy", "random"])
    p.add_argument("--karpathy-json", type=str, default=None)
    p.add_argument("--bert-model", type=str, default=None)
    p.add_argument("--decoder-mode", type=str, default=None, choices=["retrieval", "gru"])
    p.add_argument("--arch", type=str, default=None, choices=["residual", "direct", "pixel_conv"])
    p.add_argument("--backbone", type=str, default=None, choices=["clip_vit_l14", "dinov2_b", "resnet50", "resnet18"])
    p.add_argument("--no-slot-decoder", action="store_true")
    p.add_argument("--image-height", type=int, default=None)
    p.add_argument("--image-width", type=int, default=None)
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--text-epochs", type=int, default=None)
    p.add_argument("--vae-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--beam-size", type=int, default=None)
    p.add_argument("--caption-ce-weight", type=float, default=None)
    p.add_argument("--cosine-weight", type=float, default=None)
    p.add_argument("--contrastive-weight", type=float, default=None)
    p.add_argument("--recon-weight", type=float, default=None)
    p.add_argument("--noise-aug-std", type=float, default=None)
    p.add_argument("--freeze-epochs", type=int, default=None)
    p.add_argument("--stage3-epochs", type=int, default=None)
    p.add_argument("--stage3-joint-epochs", type=int, default=None)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--use-skip", action="store_true")
    p.add_argument("--no-set-matching", action="store_true")
    p.add_argument("--no-centering", action="store_true")
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--no-queue", action="store_true")
    p.add_argument("--no-stage3", action="store_true")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--no-mbr", action="store_true")
    p.add_argument("--no-pycocoevalcap", action="store_true")
    p.add_argument("--no-tune-lp", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-infer", action="store_true")
    p.add_argument("--run-noise-exp", action="store_true", help="Run repeat-averaging noise robustness study")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", type=str, default="", help="Comma-separated seeds e.g. 42,123,2024")
    return p.parse_args()


def apply_overrides(cfg: ProjectConfig, args: argparse.Namespace) -> ProjectConfig:
    if args.dataset is not None: cfg.dataset.name = args.dataset
    if args.data_dir is not None: cfg.dataset.data_dir = args.data_dir
    if args.split_mode is not None: cfg.dataset.split_mode = args.split_mode
    if args.karpathy_json is not None: cfg.dataset.karpathy_json = args.karpathy_json
    if args.bert_model is not None: cfg.text_encoder.model_name = args.bert_model
    if args.decoder_mode is not None: cfg.model.decoder_mode = args.decoder_mode
    if args.arch is not None: cfg.model.arch = args.arch
    if args.backbone is not None: cfg.model.backbone = args.backbone
    if args.no_slot_decoder: cfg.model.use_slot_decoder = False
    if args.image_height is not None: cfg.dataset.image_height = args.image_height
    if args.image_width is not None: cfg.dataset.image_width = args.image_width
    if args.repeats is not None: cfg.text_encoder.repeat_count = args.repeats
    if args.alpha is not None: cfg.model.residual_alpha = args.alpha
    if args.text_epochs is not None: cfg.text_decoder.epochs = args.text_epochs
    if args.vae_epochs is not None: cfg.vae.epochs = args.vae_epochs
    if args.batch_size is not None: cfg.vae.batch_size = args.batch_size
    if args.grad_accum is not None: cfg.vae.grad_accum_steps = args.grad_accum
    if args.beam_size is not None: cfg.runtime.beam_size = args.beam_size
    if args.caption_ce_weight is not None: cfg.vae.caption_ce_weight = args.caption_ce_weight
    if args.cosine_weight is not None: cfg.vae.cosine_weight = args.cosine_weight
    if args.contrastive_weight is not None: cfg.vae.contrastive_weight = args.contrastive_weight
    if args.recon_weight is not None: cfg.vae.recon_weight = args.recon_weight
    if args.noise_aug_std is not None: cfg.vae.noise_aug_std = args.noise_aug_std
    if args.freeze_epochs is not None: cfg.vae.freeze_backbone_epochs = args.freeze_epochs
    if args.stage3_epochs is not None: cfg.stage3.epochs = args.stage3_epochs
    if args.stage3_joint_epochs is not None: cfg.stage3.joint_epochs = args.stage3_joint_epochs
    if args.max_samples is not None: cfg.dataset.max_samples = args.max_samples
    if args.use_skip: cfg.model.use_skip_connection = True
    if args.no_set_matching: cfg.model.set_matching = False
    if args.no_centering: cfg.text_encoder.center_embeddings = False
    if args.no_aug: cfg.vae.use_augmentation = False
    if args.no_ema: cfg.vae.use_ema = False
    if args.no_queue: cfg.vae.use_memory_queue = False
    if args.no_stage3: cfg.stage3.enabled = False
    if args.no_rerank: cfg.runtime.use_reranking = False
    if args.no_mbr: cfg.runtime.use_mbr = False
    if args.no_pycocoevalcap: cfg.runtime.use_pycocoevalcap = False
    if args.no_tune_lp: cfg.runtime.tune_length_penalty = False
    if args.no_pretrained: cfg.model.pretrained_encoder = False
    if args.no_amp: cfg.vae.use_amp = False
    if args.output_dir is not None: cfg.runtime.output_dir = args.output_dir
    if args.device is not None: cfg.runtime.device = args.device
    if args.seed is not None: cfg.runtime.seed = args.seed

    total = 3 * cfg.dataset.image_height * cfg.dataset.image_width
    packed = cfg.dataset.num_captions * cfg.text_encoder.embed_dim * cfg.text_encoder.repeat_count
    if packed > total:
        raise ValueError(f"Packed BERT tensor ({packed}) exceeds image elements ({total})!")
    return cfg


def center_bert_embeddings(
    bert_embs: Dict[str, torch.Tensor],
    train_items: List[Dict],
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    train_stack = torch.cat([bert_embs[it["image_id"]] for it in train_items], dim=0)
    bert_mean = train_stack.mean(dim=0, keepdim=True)
    centered = {k: F.normalize(v - bert_mean, p=2, dim=-1).contiguous() for k, v in bert_embs.items()}
    sample = train_stack[: min(512, len(train_stack))]
    if len(sample) > 1:
        raw_cos = (sample @ sample.T).fill_diagonal_(0.0).sum().item() / (len(sample) * (len(sample) - 1))
        cs = F.normalize(sample - bert_mean, p=2, dim=-1)
        ctr_cos = (cs @ cs.T).fill_diagonal_(0.0).sum().item() / (len(sample) * (len(sample) - 1))
        print(f"[BERT Centering] Random-pair avg cosine: {raw_cos:.3f} -> {ctr_cos:.3f}", flush=True)
    return centered, bert_mean.squeeze(0).contiguous()


def infonce_loss(
    e_hat_unit: torch.Tensor,
    e_gt_unit: torch.Tensor,
    temp: float = 0.07,
    queue: Optional[EmbeddingMemoryQueue] = None,
) -> torch.Tensor:
    """InfoNCE with optional FIFO negative memory queue (prevents saturation at 0.03)."""
    B = e_hat_unit.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=e_hat_unit.device)
    q = F.normalize(e_hat_unit.mean(dim=1).float(), p=2, dim=-1)  # [B, D]
    k = F.normalize(e_gt_unit.mean(dim=1).float(), p=2, dim=-1)   # [B, D]
    labels = torch.arange(B, device=e_hat_unit.device)
    logits_inbatch = (q @ k.T) / max(temp, 1e-3)

    if queue is not None and queue.get().shape[0] > 0:
        neg = queue.get().to(q.device)  # [Q, D]
        logits_neg = (q @ neg.T) / max(temp, 1e-3)
        logits_q2k = torch.cat([logits_inbatch, logits_neg], dim=1)
        loss = 0.5 * (F.cross_entropy(logits_q2k, labels) + F.cross_entropy(logits_inbatch.T, labels))
    else:
        loss = 0.5 * (F.cross_entropy(logits_inbatch, labels) + F.cross_entropy(logits_inbatch.T, labels))
    return loss


def train_text_decoder(
    decoder: BertTextDecoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    tokenizer: CaptionTokenizer,
    cfg: ProjectConfig,
    device: torch.device,
) -> Dict[str, List[float]]:
    print(
        f"\n=== Stage 1: Training BERT -> Text Decoder ({cfg.model.text_num_layers}-layer GRU, "
        f"hidden={cfg.model.text_hidden_dim}, epochs={cfg.text_decoder.epochs}) ===",
        flush=True,
    )
    decoder = decoder.to(device)
    opt = torch.optim.AdamW(decoder.parameters(), lr=cfg.text_decoder.lr, weight_decay=cfg.text_decoder.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.text_decoder.epochs, 1))
    train_crit = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id, label_smoothing=cfg.text_decoder.label_smoothing)
    val_crit = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None

    for epoch in range(1, cfg.text_decoder.epochs + 1):
        decoder.train()
        tot = 0.0
        nb = 0
        for e_bert, tokens in tqdm(
            train_loader, desc=f"[Stage 1] Ep {epoch:02d}/{cfg.text_decoder.epochs:02d}",
            file=sys.stdout, dynamic_ncols=True, leave=False, disable=not sys.stdout.isatty(),
        ):
            e_bert = e_bert.to(device, non_blocking=True)
            tokens = tokens.to(device, non_blocking=True)
            logits = decoder(e_bert, tokens[:, :-1], emb_noise_std=0.06)
            loss = train_crit(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 2.0)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        tr_loss = tot / max(nb, 1)

        decoder.eval()
        vt = 0.0
        vb = 0
        with torch.no_grad():
            for e_bert, tokens in val_loader:
                e_bert = e_bert.to(device, non_blocking=True)
                tokens = tokens.to(device, non_blocking=True)
                logits = decoder(e_bert, tokens[:, :-1], emb_noise_std=0.0)
                vt += val_crit(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1)).item()
                vb += 1
        val_loss = vt / max(vb, 1)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in decoder.state_dict().items()}
        print(
            f"  [TextDec] Epoch {epoch:02d}/{cfg.text_decoder.epochs:02d} | "
            f"train_ce={tr_loss:.4f} | val_ce={val_loss:.4f} | best_val={best_val:.4f}",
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
    beam_size: int = 5,
    length_penalty: float = 0.7,
    use_pycocoevalcap: bool = True,
) -> Dict[str, float]:
    decoder.eval()
    hyps_str: List[str] = []
    refs_str: List[List[str]] = []
    for start in range(0, len(val_items), 64):
        chunk = val_items[start : start + 64]
        e_batch = torch.stack([bert_embs[it["image_id"]][0] for it in chunk], dim=0).to(device)
        gen = decoder.generate_beam(
            e_batch, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id,
            max_len=tokenizer.max_len, beam_size=beam_size, length_penalty=length_penalty,
        )
        for row, it in zip(gen.cpu().tolist(), chunk):
            hyps_str.append(tokenizer.decode(row))
            refs_str.append(it["captions"])

    if use_pycocoevalcap:
        metrics = compute_pycocoevalcap_metrics(refs_str, hyps_str)
    else:
        ref_t = [[clean_and_tokenize(c) for c in r] for r in refs_str]
        hyp_t = [clean_and_tokenize(h) for h in hyps_str]
        b = compute_corpus_bleu(ref_t, hyp_t, max_n=4)
        c = compute_cider_d(ref_t, hyp_t)
        metrics = {**b, "cider": c, "cider_100": c * 100.0, "evaluator": "builtin"}
    print(
        f"  [Oracle BERT Ceiling] (cos=1.000, beam={beam_size}) | "
        f"B-1={metrics['bleu_1']:.4f} | B-4={metrics['bleu_4']:.4f} | "
        f"CIDEr={metrics['cider']:.4f} ({metrics['cider_100']:.1f}) [{metrics['evaluator']}]",
        flush=True,
    )
    return metrics


@torch.no_grad()
def evaluate_oracle_retrieval(
    val_items: List[Dict],
    bert_embs: Dict[str, torch.Tensor],
    bank_embs: torch.Tensor,
    bank_caps: List[str],
    device: torch.device,
    use_pycocoevalcap: bool = True,
) -> Dict[str, float]:
    """Upper-bound check for the training-only Nearest-Neighbor BERT Retrieval Bank."""
    bank_dev = bank_embs.to(device).float()
    hyps_str: List[str] = []
    refs_str: List[List[str]] = []
    for start in range(0, len(val_items), 256):
        chunk = val_items[start : start + 256]
        q = torch.stack([bert_embs[it["image_id"]][0] for it in chunk], dim=0).to(device).float()
        best_idx = (q @ bank_dev.T).argmax(dim=-1).cpu().tolist()
        for bi, it in zip(best_idx, chunk):
            hyps_str.append(bank_caps[bi])
            refs_str.append(it["captions"])

    if use_pycocoevalcap:
        metrics = compute_pycocoevalcap_metrics(refs_str, hyps_str)
    else:
        ref_t = [[clean_and_tokenize(c) for c in r] for r in refs_str]
        hyp_t = [clean_and_tokenize(h) for h in hyps_str]
        b = compute_corpus_bleu(ref_t, hyp_t, max_n=4)
        c = compute_cider_d(ref_t, hyp_t)
        metrics = {**b, "cider": c, "cider_100": c * 100.0, "evaluator": "builtin"}
    print(
        f"  [Oracle Retrieval Ceiling] (cos=1.000, bank={len(bank_caps)}) | "
        f"B-1={metrics['bleu_1']:.4f} | B-4={metrics['bleu_4']:.4f} | "
        f"CIDEr={metrics['cider']:.4f} ({metrics['cider_100']:.1f}) [{metrics['evaluator']}]",
        flush=True,
    )
    return metrics


@torch.no_grad()
def evaluate_vae(
    vae: FullResAdditiveConvVAE,
    decoder: Optional[BertTextDecoder],
    loader: DataLoader,
    grouped_map: Dict[str, List[str]],
    tokenizer: CaptionTokenizer,
    device: torch.device,
    use_amp: bool,
    set_matching: bool,
    beam_size: int = 1,
    length_penalty: float = 0.7,
    use_reranking: bool = False,
    rerank_top_n: int = 5,
    use_mbr: bool = False,
    bert_encoder: Optional[HuggingFaceBERTEncoder] = None,
    bert_mean: Optional[torch.Tensor] = None,
    center_embeddings: bool = True,
    use_pycocoevalcap: bool = False,
    noise_std: float = 0.0,
    bank_embs: Optional[torch.Tensor] = None,
    bank_caps: Optional[List[str]] = None,
    desc: str = "Evaluating",
) -> Dict[str, float]:
    vae.eval()
    if decoder is not None:
        decoder.eval()
    use_retrieval = (decoder is None) and (bank_embs is not None) and (bank_caps is not None) and (bank_embs.numel() > 0)
    bank_dev = bank_embs.to(device).float() if use_retrieval else None

    total_recon = 0.0
    total_res_mse = 0.0
    total_txt_cos = 0.0
    total_comb_cos = 0.0
    n_batches = 0

    slot0_hyps: List[str] = []
    mbr_hyps: List[str] = []
    all5_hyps: List[str] = []
    all5_refs: List[List[str]] = []
    refs_str_list: List[List[str]] = []
    div_sets: List[List[List[str]]] = []

    amp_enabled = use_amp and (device.type == "cuda")
    for x_img, e_bert_unit, _, img_ids in tqdm(
        loader, desc=desc, file=sys.stdout, dynamic_ncols=True, leave=False, disable=not sys.stdout.isatty()
    ):
        x_img = x_img.to(device, non_blocking=True)
        e_bert_unit = e_bert_unit.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            out = vae(x_img, sample=False, noise_std=noise_std)
            y_hat = out["y_hat"]
            e_hat_unit = out["e_bert_hat_unit"]
            target_bert = match_caption_set(e_hat_unit, e_bert_unit) if set_matching else e_bert_unit
            e_img_gt = vae.embed_to_image(target_bert)
            y_target = vae.combine(x_img, e_img_gt)

            total_recon += F.mse_loss(y_hat, y_target).item()
            total_res_mse += F.mse_loss(out["e_img_hat"], e_img_gt).item()
            total_txt_cos += F.cosine_similarity(e_hat_unit, target_bert, dim=-1).mean().item()
            total_comb_cos += F.cosine_similarity(y_hat.flatten(1), y_target.flatten(1), dim=-1).mean().item()
            n_batches += 1

        B, K, D = e_hat_unit.shape
        e_flat = e_hat_unit.reshape(B * K, D).float()

        # Generate slot captions via Nearest-Neighbor Retrieval Bank OR GRU Decoder
        if use_retrieval:
            sims = e_flat @ bank_dev.T  # [B*K, M]
            best_idx = sims.argmax(dim=-1).cpu().tolist()
            slots_str = [[bank_caps[best_idx[b * K + k]] for k in range(K)] for b in range(B)]
        elif beam_size > 1 and (use_reranking and bert_encoder is not None):
            cands = decoder.generate_beam_with_candidates(
                e_flat, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id,
                max_len=tokenizer.max_len, beam_size=beam_size,
                length_penalty=length_penalty, top_n=rerank_top_n,
            )
            flat_texts: List[str] = []
            counts: List[int] = []
            for item_cands in cands:
                decoded = [tokenizer.decode(seq) or "a" for seq in item_cands]
                flat_texts.extend(decoded)
                counts.append(len(decoded))
            cand_embs = bert_encoder.encode_texts(flat_texts, batch_size=256).to(device)
            if center_embeddings and bert_mean is not None:
                cand_embs = F.normalize(cand_embs - bert_mean.to(device).unsqueeze(0), p=2, dim=-1)
            chosen_caps: List[str] = []
            cursor = 0
            for idx_slot, cnt in enumerate(counts):
                sl_embs = cand_embs[cursor : cursor + cnt]
                sl_txts = flat_texts[cursor : cursor + cnt]
                sims = (sl_embs @ e_flat[idx_slot : idx_slot + 1].T).squeeze(-1)
                best_c = int(sims.argmax().item())
                chosen_caps.append(sl_txts[best_c])
                cursor += cnt
            slots_str = [chosen_caps[b * K : (b + 1) * K] for b in range(B)]
        elif beam_size > 1:
            # Beam for slot 0 + MBR slots if enabled
            gen_beam = decoder.generate_beam(
                e_flat if use_mbr else e_hat_unit[:, 0, :].float(),
                bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id,
                max_len=tokenizer.max_len, beam_size=beam_size, length_penalty=length_penalty,
            ).cpu().tolist()
            if use_mbr:
                slots_str = [[tokenizer.decode(gen_beam[b * K + k]) for k in range(K)] for b in range(B)]
            else:
                rest = decoder.generate(
                    e_hat_unit[:, 1:, :].reshape(B * (K - 1), D).float(),
                    bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id, max_len=tokenizer.max_len,
                ).view(B, K - 1, -1).cpu().tolist()
                slots_str = [[tokenizer.decode(gen_beam[b])] + [tokenizer.decode(r) for r in rest[b]] for b in range(B)]
        else:
            gen = decoder.generate(
                e_flat, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id, max_len=tokenizer.max_len
            ).view(B, K, -1).cpu().tolist()
            slots_str = [[tokenizer.decode(r) for r in gen[b]] for b in range(B)]

        for slot_caps, iid in zip(slots_str, img_ids):
            refs = grouped_map[iid]
            slot0_hyps.append(slot_caps[0])
            refs_str_list.append(refs)
            if use_mbr:
                _, best_cap = select_mbr_consensus_caption(slot_caps)
                mbr_hyps.append(best_cap)
            else:
                mbr_hyps.append(slot_caps[0])
            for c_str in slot_caps:
                all5_hyps.append(c_str)
                all5_refs.append(refs)
            div_sets.append([clean_and_tokenize(c) for c in slot_caps])

    # Built-in fast BLEU & CIDEr-D (always computed as sanity check)
    ref_toks = [[clean_and_tokenize(c) for c in r] for r in refs_str_list]
    s0_toks = [clean_and_tokenize(h) for h in slot0_hyps]
    b_s0 = compute_corpus_bleu(ref_toks, s0_toks, max_n=4)
    c_s0 = compute_cider_d(ref_toks, s0_toks)
    div = compute_diversity_metrics(div_sets)

    metrics: Dict[str, float] = {
        "val_recon": total_recon / max(n_batches, 1),
        "val_residual_mse": total_res_mse / max(n_batches, 1),
        "val_txt_cosine": total_txt_cos / max(n_batches, 1),
        "val_comb_cosine": total_comb_cos / max(n_batches, 1),
        "val_bleu1": b_s0["bleu_1"],
        "val_bleu2": b_s0["bleu_2"],
        "val_bleu3": b_s0["bleu_3"],
        "val_bleu4": b_s0["bleu_4"],
        "val_cider": c_s0,
        "val_cider_100": c_s0 * 100.0,
        "div_1": div["div_1"],
        "div_2": div["div_2"],
    }

    if use_mbr:
        mbr_toks = [clean_and_tokenize(h) for h in mbr_hyps]
        b_mbr = compute_corpus_bleu(ref_toks, mbr_toks, max_n=4)
        c_mbr = compute_cider_d(ref_toks, mbr_toks)
        metrics["mbr_bleu_1"] = b_mbr["bleu_1"]
        metrics["mbr_bleu_4"] = b_mbr["bleu_4"]
        metrics["mbr_cider"] = c_mbr
        metrics["mbr_cider_100"] = c_mbr * 100.0

    # Official pycocoevalcap scores when requested (test / final eval)
    if use_pycocoevalcap:
        coco_s0 = compute_pycocoevalcap_metrics(refs_str_list, slot0_hyps)
        metrics["pycoco_slot0"] = coco_s0
        if use_mbr:
            coco_mbr = compute_pycocoevalcap_metrics(refs_str_list, mbr_hyps)
            metrics["pycoco_mbr"] = coco_mbr
        # "all 5 slots vs 5 refs" protocol
        coco_all5 = compute_pycocoevalcap_metrics(all5_refs, all5_hyps)
        metrics["pycoco_all5"] = coco_all5
        # Promote primary metrics from pycocoevalcap (MBR if enabled, else slot0)
        primary = coco_mbr if use_mbr else coco_s0
        for key in ("bleu_1", "bleu_2", "bleu_3", "bleu_4", "meteor", "rouge_l", "cider", "cider_100", "spice", "evaluator"):
            if key in primary:
                metrics[key] = primary[key]
    else:
        metrics["bleu_1"] = metrics["mbr_bleu_1"] if use_mbr else metrics["val_bleu1"]
        metrics["bleu_4"] = metrics["mbr_bleu_4"] if use_mbr else metrics["val_bleu4"]
        metrics["cider"] = metrics["mbr_cider"] if use_mbr else metrics["val_cider"]
        metrics["cider_100"] = metrics["cider"] * 100.0
    return metrics


def train_vae_stage2(
    vae: FullResAdditiveConvVAE,
    decoder: Optional[BertTextDecoder],
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_map: Dict[str, List[str]],
    tokenizer: CaptionTokenizer,
    cfg: ProjectConfig,
    device: torch.device,
    bank_embs: Optional[torch.Tensor] = None,
    bank_caps: Optional[List[str]] = None,
) -> Tuple[Dict[str, List[float]], Dict[str, float], Optional[ModelEMA]]:
    print(
        f"\n=== Stage 2: Training {cfg.model.arch} VAE (decoder={cfg.model.decoder_mode}, "
        f"backbone={cfg.model.backbone}, slots={cfg.model.use_slot_decoder}, "
        f"aug={cfg.vae.use_augmentation}, ema={cfg.vae.use_ema}, queue={cfg.vae.use_memory_queue}, "
        f"epochs={cfg.vae.epochs}) ===",
        flush=True,
    )
    vae = vae.to(device)
    if decoder is not None:
        decoder = decoder.to(device)
        for p in decoder.parameters():
            p.requires_grad_(False)
        decoder.eval()

    # Freeze backbone for first N epochs, then unfreeze cleanly with layer-wise LR decay
    freeze_ep = cfg.vae.freeze_backbone_epochs if cfg.model.arch in ("residual", "direct") else 0
    if freeze_ep > 0:
        vae.set_backbone_trainable(False)
        print(f"  [Schedule] Backbone frozen for epochs 1..{freeze_ep}, then unfrozen at lr={cfg.vae.backbone_lr}", flush=True)

    def _build_optimizer():
        groups = vae.get_optimizer_param_groups(
            head_lr=cfg.vae.lr,
            backbone_lr=cfg.vae.backbone_lr,
            layer_lr_decay=cfg.vae.layer_lr_decay,
            head_weight_decay=cfg.vae.weight_decay,
        )
        return torch.optim.AdamW(groups)

    optimizer = _build_optimizer()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.vae.epochs, 1))
    ce_crit = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    amp_enabled = cfg.vae.use_amp and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    ema = ModelEMA(vae, decay=cfg.vae.ema_decay) if cfg.vae.use_ema else None
    queue = (
        EmbeddingMemoryQueue(dim=cfg.text_encoder.embed_dim, queue_size=cfg.vae.queue_size, device=device)
        if cfg.vae.use_memory_queue
        else None
    )

    history: Dict[str, List[float]] = {
        "train_total": [], "train_recon": [], "train_kl": [], "train_cos": [],
        "train_nce": [], "train_cap_ce": [],
        "val_recon": [], "val_residual_mse": [], "val_txt_cosine": [], "val_comb_cosine": [],
        "val_bleu1": [], "val_bleu4": [], "val_cider": [], "val_cider_100": [],
        "div_1": [], "div_2": [],
    }
    best_cider = -1.0
    best_state = None
    best_metrics: Dict[str, float] = {}
    accum = max(1, cfg.vae.grad_accum_steps)

    for epoch in range(1, cfg.vae.epochs + 1):
        # Unfreeze backbone cleanly after freeze window (free old optimizer states first!)
        if freeze_ep > 0 and epoch == freeze_ep + 1:
            del optimizer, scheduler
            if device.type == "cuda":
                torch.cuda.empty_cache()
            vae.set_backbone_trainable(True)
            optimizer = _build_optimizer()
            remaining = max(cfg.vae.epochs - freeze_ep, 1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining)
            print(f"  [Schedule] Epoch {epoch}: Backbone UNFROZEN (lr={cfg.vae.backbone_lr}, decay={cfg.vae.layer_lr_decay})", flush=True)

        vae.train()
        warmup = max(cfg.vae.kl_warmup_epochs, 1)
        kl_scale = cfg.vae.kl_weight * min(1.0, epoch / warmup)

        sums = {"total": 0.0, "recon": 0.0, "kl": 0.0, "cos": 0.0, "nce": 0.0, "cap_ce": 0.0}
        nb = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(
            train_loader, desc=f"[Stage 2] Ep {epoch:02d}/{cfg.vae.epochs:02d}",
            file=sys.stdout, dynamic_ncols=True, leave=False, disable=not sys.stdout.isatty(),
        )
        for step, (x_img, e_bert_unit, toks, _) in enumerate(pbar, start=1):
            x_img = x_img.to(device, non_blocking=True)
            e_bert_unit = e_bert_unit.to(device, non_blocking=True)
            toks = toks.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                out = vae(x_img, sample=True, noise_std=cfg.vae.noise_aug_std)
                y_hat = out["y_hat"]
                e_hat_unit = out["e_bert_hat_unit"]

                if cfg.model.set_matching:
                    target_bert, best_order = match_caption_set(e_hat_unit, e_bert_unit, return_order=True)
                    B, K, L = toks.shape
                    matched_toks = torch.gather(toks, 1, best_order.unsqueeze(-1).expand(B, K, L))
                else:
                    target_bert = e_bert_unit
                    matched_toks = toks

                if cfg.model.arch == "direct":
                    recon_loss = F.mse_loss(e_hat_unit, target_bert)
                else:
                    e_img_gt = vae.embed_to_image(target_bert)
                    y_target = vae.combine(x_img, e_img_gt)
                    recon_loss = F.mse_loss(y_hat, y_target)

                cos_loss = (1.0 - F.cosine_similarity(e_hat_unit, target_bert, dim=-1)).mean()
                kl_loss = out["kl_loss"]
                nce_loss = (
                    infonce_loss(e_hat_unit, target_bert, temp=cfg.vae.contrastive_temp, queue=queue)
                    if cfg.vae.contrastive_weight > 0.0
                    else torch.tensor(0.0, device=device)
                )

                cap_ce = torch.tensor(0.0, device=device)
                if decoder is not None and cfg.vae.caption_ce_weight > 0.0:
                    B, K, L = matched_toks.shape
                    flat_emb = e_hat_unit.reshape(B * K, -1).float()
                    flat_tok = matched_toks.reshape(B * K, L)
                    with torch.amp.autocast("cuda", enabled=False):
                        with torch.backends.cudnn.flags(enabled=False):
                            logits = decoder(flat_emb, flat_tok[:, :-1], emb_noise_std=0.0)
                            cap_ce = ce_crit(logits.reshape(-1, logits.size(-1)), flat_tok[:, 1:].reshape(-1))

                total_loss = (
                    cfg.vae.recon_weight * recon_loss
                    + cfg.vae.cosine_weight * cos_loss
                    + cfg.vae.contrastive_weight * nce_loss
                    + cfg.vae.caption_ce_weight * cap_ce
                    + kl_scale * kl_loss
                ) / accum

            scaler.scale(total_loss).backward()
            if step % accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(vae.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(vae)

            if queue is not None and cfg.vae.contrastive_weight > 0.0:
                queue.enqueue(target_bert.mean(dim=1))

            sums["total"] += total_loss.item() * accum
            sums["recon"] += recon_loss.item()
            sums["kl"] += (kl_scale * kl_loss).item()
            sums["cos"] += cos_loss.item()
            sums["nce"] += nce_loss.item()
            sums["cap_ce"] += cap_ce.item()
            nb += 1

        scheduler.step()
        for k in sums:
            history[f"train_{k}"].append(sums[k] / max(nb, 1))

        # Evaluate using EMA weights when enabled (swap cleanly to avoid duplicating GPU VRAM)!
        if ema is not None:
            orig_state = {k: v.cpu().clone() for k, v in vae.state_dict().items()}
            vae.load_state_dict({k: v.to(device) for k, v in ema.state_dict().items()})
            eval_model = vae
        else:
            eval_model = vae
        val_metrics = evaluate_vae(
            eval_model, decoder, val_loader, val_map, tokenizer, device,
            use_amp=cfg.vae.use_amp, set_matching=cfg.model.set_matching,
            beam_size=1, use_mbr=False, use_pycocoevalcap=False,
            bank_embs=bank_embs, bank_caps=bank_caps,
            desc=f"[Stage 2] Val Ep {epoch:02d}/{cfg.vae.epochs:02d}",
        )
        for k in ("val_recon", "val_residual_mse", "val_txt_cosine", "val_comb_cosine",
                  "val_bleu1", "val_bleu4", "val_cider", "val_cider_100", "div_1", "div_2"):
            history[k].append(val_metrics[k])

        # Checkpoint selection STRICTLY by val CIDEr!
        if val_metrics["val_cider"] > best_cider:
            best_cider = val_metrics["val_cider"]
            best_metrics = dict(val_metrics)
            best_state = {k: v.cpu().clone() for k, v in eval_model.state_dict().items()}

        if ema is not None:
            vae.load_state_dict({k: v.to(device) for k, v in orig_state.items()})
            del orig_state

        print(
            f"  [VAE] Ep {epoch:02d}/{cfg.vae.epochs:02d} | mse={history['train_recon'][-1]:.4f} | "
            f"nce={history['train_nce'][-1]:.3f} | ce={history['train_cap_ce'][-1]:.3f} | "
            f"cos(ê,e)={val_metrics['val_txt_cosine']:.4f} | B-1={val_metrics['val_bleu1']:.4f} | "
            f"B-4={val_metrics['val_bleu4']:.4f} | CIDEr={val_metrics['val_cider']:.4f} "
            f"({val_metrics['val_cider_100']:.1f}) | bestC={best_cider:.4f} | Div-1={val_metrics['div_1']:.3f}",
            flush=True,
        )

    if best_state is not None:
        vae.load_state_dict(best_state)
        if ema is not None:
            ema.load_state_dict(best_state)
    return history, best_metrics, ema


def train_stage3_decoder_adaptation(
    vae: FullResAdditiveConvVAE,
    decoder: BertTextDecoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_map: Dict[str, List[str]],
    tokenizer: CaptionTokenizer,
    cfg: ProjectConfig,
    device: torch.device,
) -> Dict[str, float]:
    """Stage 3: Adapt GRU decoder on real recovered e_hat (50% e_hat + 50% clean GT), then optional joint FT."""
    print(
        f"\n=== Stage 3: Decoder Adaptation (epochs={cfg.stage3.epochs}, lr={cfg.stage3.lr}, "
        f"mix={cfg.stage3.mix_ratio}, joint_epochs={cfg.stage3.joint_epochs}) ===",
        flush=True,
    )
    vae = vae.to(device).eval()
    decoder = decoder.to(device)
    for p in vae.parameters():
        p.requires_grad_(False)
    for p in decoder.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(decoder.parameters(), lr=cfg.stage3.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.stage3.epochs, 1))
    crit = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id, label_smoothing=cfg.text_decoder.label_smoothing)
    amp_enabled = cfg.vae.use_amp and (device.type == "cuda")

    best_cider = -1.0
    best_dec_state = {k: v.cpu().clone() for k, v in decoder.state_dict().items()}
    best_vae_state = {k: v.cpu().clone() for k, v in vae.state_dict().items()}
    best_metrics: Dict[str, float] = {}

    for ep in range(1, cfg.stage3.epochs + 1):
        decoder.train()
        tot = 0.0
        nb = 0
        for x_img, e_bert_unit, toks, _ in tqdm(
            train_loader, desc=f"[Stage 3] Adapt Ep {ep:02d}/{cfg.stage3.epochs:02d}",
            file=sys.stdout, dynamic_ncols=True, leave=False, disable=not sys.stdout.isatty(),
        ):
            x_img = x_img.to(device, non_blocking=True)
            e_bert_unit = e_bert_unit.to(device, non_blocking=True)
            toks = toks.to(device, non_blocking=True)
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    out = vae(x_img, sample=True, noise_std=cfg.vae.noise_aug_std)
                    e_hat_unit = out["e_bert_hat_unit"]
                if cfg.model.set_matching:
                    target_bert, order = match_caption_set(e_hat_unit, e_bert_unit, return_order=True)
                    B, K, L = toks.shape
                    matched_toks = torch.gather(toks, 1, order.unsqueeze(-1).expand(B, K, L))
                else:
                    target_bert = e_bert_unit
                    matched_toks = toks

            # Mix 50% real recovered e_hat_unit + 50% clean GT embeddings!
            B, K, D = e_hat_unit.shape
            use_hat = (torch.rand(B, K, 1, device=device) < cfg.stage3.mix_ratio).to(e_hat_unit.dtype)
            mixed_emb = (use_hat * e_hat_unit.float() + (1.0 - use_hat) * target_bert.float())
            mixed_emb = F.normalize(mixed_emb, p=2, dim=-1).reshape(B * K, D)
            flat_toks = matched_toks.reshape(B * K, -1)

            logits = decoder(mixed_emb, flat_toks[:, :-1], emb_noise_std=0.02)
            loss = crit(logits.reshape(-1, logits.size(-1)), flat_toks[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 2.0)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()

        vm = evaluate_vae(
            vae, decoder, val_loader, val_map, tokenizer, device,
            use_amp=cfg.vae.use_amp, set_matching=cfg.model.set_matching, beam_size=1,
            desc=f"[Stage 3] Val Ep {ep:02d}",
        )
        if vm["val_cider"] > best_cider:
            best_cider = vm["val_cider"]
            best_metrics = dict(vm)
            best_dec_state = {k: v.cpu().clone() for k, v in decoder.state_dict().items()}
        print(
            f"  [Stage 3] Ep {ep:02d}/{cfg.stage3.epochs:02d} | ce={tot/max(nb,1):.4f} | "
            f"B-1={vm['val_bleu1']:.4f} | B-4={vm['val_bleu4']:.4f} | "
            f"CIDEr={vm['val_cider']:.4f} ({vm['val_cider_100']:.1f}) | bestC={best_cider:.4f}",
            flush=True,
        )

    decoder.load_state_dict(best_dec_state)

    # Optional tiny-LR joint fine-tuning
    if cfg.stage3.joint_epochs > 0:
        for p in vae.parameters():
            p.requires_grad_(True)
        j_opt = torch.optim.AdamW(
            list(vae.parameters()) + list(decoder.parameters()),
            lr=cfg.stage3.joint_lr, weight_decay=1e-4,
        )
        for ep in range(1, cfg.stage3.joint_epochs + 1):
            vae.train()
            decoder.train()
            tot = 0.0
            nb = 0
            for x_img, e_bert_unit, toks, _ in train_loader:
                x_img = x_img.to(device, non_blocking=True)
                e_bert_unit = e_bert_unit.to(device, non_blocking=True)
                toks = toks.to(device, non_blocking=True)
                out = vae(x_img, sample=True)
                e_hat_unit = out["e_bert_hat_unit"]
                if cfg.model.set_matching:
                    target_bert, order = match_caption_set(e_hat_unit, e_bert_unit, return_order=True)
                    B, K, L = toks.shape
                    matched_toks = torch.gather(toks, 1, order.unsqueeze(-1).expand(B, K, L))
                else:
                    target_bert = e_bert_unit
                    matched_toks = toks
                B, K, D = e_hat_unit.shape
                flat_toks = matched_toks.reshape(B * K, -1)
                logits = decoder(e_hat_unit.reshape(B * K, D).float(), flat_toks[:, :-1], emb_noise_std=0.0)
                ce = crit(logits.reshape(-1, logits.size(-1)), flat_toks[:, 1:].reshape(-1))
                cos_l = (1.0 - F.cosine_similarity(e_hat_unit, target_bert, dim=-1)).mean()
                loss = ce + 2.0 * cos_l
                j_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(vae.parameters()) + list(decoder.parameters()), 1.0)
                j_opt.step()
                tot += loss.item()
                nb += 1
            vm = evaluate_vae(
                vae, decoder, val_loader, val_map, tokenizer, device,
                use_amp=cfg.vae.use_amp, set_matching=cfg.model.set_matching, beam_size=1,
            )
            if vm["val_cider"] > best_cider:
                best_cider = vm["val_cider"]
                best_metrics = dict(vm)
                best_dec_state = {k: v.cpu().clone() for k, v in decoder.state_dict().items()}
                best_vae_state = {k: v.cpu().clone() for k, v in vae.state_dict().items()}
            print(
                f"  [Stage 3 Joint] Ep {ep:02d}/{cfg.stage3.joint_epochs:02d} | loss={tot/max(nb,1):.4f} | "
                f"B-4={vm['val_bleu4']:.4f} | CIDEr={vm['val_cider']:.4f} ({vm['val_cider_100']:.1f})",
                flush=True,
            )
        decoder.load_state_dict(best_dec_state)
        vae.load_state_dict(best_vae_state)
    return best_metrics


def run_noise_robustness_experiment(
    vae: FullResAdditiveConvVAE,
    decoder: Optional[BertTextDecoder],
    test_loader: DataLoader,
    test_map: Dict[str, List[str]],
    tokenizer: CaptionTokenizer,
    cfg: ProjectConfig,
    device: torch.device,
    out_dir: Path,
    bank_embs: Optional[torch.Tensor] = None,
    bank_caps: Optional[List[str]] = None,
) -> Dict:
    """Measure repeat-averaging noise cancellation: CIDEr vs R in {1,7,21,49,147} across noise std."""
    print("\n=== Noise Robustness Study (Repeat-Averaging Cancellation Proof) ===", flush=True)
    total_elems = vae.total_elements
    single = vae.single_block
    max_r = total_elems // single
    r_values = [r for r in (1, 7, 21, 49, 147) if r <= max_r]
    noise_stds = [0.0, 0.1, 0.3, 0.5]
    orig_r = vae.repeat_count
    orig_packed = vae.packed_elements

    curves: Dict[str, List[float]] = {}
    cos_curves: Dict[str, List[float]] = {}
    for std in noise_stds:
        ciders: List[float] = []
        cosines: List[float] = []
        for r in r_values:
            vae.repeat_count = r
            vae.packed_elements = r * single
            m = evaluate_vae(
                vae, decoder, test_loader, test_map, tokenizer, device,
                use_amp=cfg.vae.use_amp, set_matching=cfg.model.set_matching,
                beam_size=1, noise_std=std, use_pycocoevalcap=False,
                bank_embs=bank_embs, bank_caps=bank_caps,
                desc=f"Noise std={std} R={r}",
            )
            ciders.append(round(m["val_cider_100"], 2))
            cosines.append(round(m["val_txt_cosine"], 4))
        curves[str(std)] = ciders
        cos_curves[str(std)] = cosines
        print(f"  std={std:.1f} | R={r_values} | CIDEr(x100)={ciders} | cos={cosines}", flush=True)

    vae.repeat_count = orig_r
    vae.packed_elements = orig_packed

    payload = {"repeat_counts": r_values, "noise_stds": noise_stds, "curves": curves, "cosine_curves": cos_curves}
    save_json(payload, out_dir / "noise_robustness.json")
    plot_noise_robustness(payload, out_dir / "noise_robustness.png")
    print(f"[Saved] {out_dir / 'noise_robustness.json'} & {out_dir / 'noise_robustness.png'}", flush=True)
    return payload


def run_single_seed(cfg: ProjectConfig, run_noise_exp: bool = False, skip_infer: bool = False) -> Dict:
    start_time = time.time()
    set_seed(cfg.runtime.seed)
    device = get_device(cfg.runtime.device)
    out_dir = ensure_dir(cfg.runtime.output_dir)

    print(
        f"\n[Run] seed={cfg.runtime.seed} | device={device} | dataset={cfg.dataset.name} ({cfg.dataset.split_mode}) | "
        f"arch={cfg.model.arch} | backbone={cfg.model.backbone} | slots={cfg.model.use_slot_decoder} | "
        f"R={cfg.text_encoder.repeat_count} | alpha={cfg.model.residual_alpha}",
        flush=True,
    )

    train_items, val_items, test_items, resolved = load_dataset_splits(
        dataset_name=cfg.dataset.name, data_dir=cfg.dataset.data_dir,
        split_mode=cfg.dataset.split_mode, karpathy_json=cfg.dataset.karpathy_json,
        auto_download=cfg.dataset.auto_download, max_samples=cfg.dataset.max_samples,
        demo_num_images=cfg.dataset.demo_num_images,
        image_height=cfg.dataset.image_height, image_width=cfg.dataset.image_width,
        num_captions=cfg.dataset.num_captions, val_ratio=cfg.dataset.val_ratio,
        test_ratio=cfg.dataset.test_ratio, cache_dir=cfg.dataset.cache_dir,
        seed=cfg.runtime.seed,
    )
    all_items = train_items + val_items + test_items
    print(f"[Dataset] {resolved}: train={len(train_items)} | val={len(val_items)} | test={len(test_items)}", flush=True)

    train_caps = [c for it in train_items for c in it["captions"]]
    tokenizer = CaptionTokenizer.fit(train_caps, min_freq=cfg.dataset.min_word_freq, max_len=cfg.dataset.max_caption_len)
    tokenizer.save(out_dir / "tokenizer.json")

    raw_bert_embs = extract_and_cache_bert_embeddings(
        grouped_images=all_items, model_name=cfg.text_encoder.model_name,
        max_length=cfg.text_encoder.max_length, batch_size=cfg.text_encoder.batch_size,
        cache_dir=cfg.dataset.cache_dir, dataset_name=resolved, device=device,
    )
    cfg.text_encoder.embed_dim = int(next(iter(raw_bert_embs.values())).shape[-1])

    if cfg.text_encoder.center_embeddings:
        bert_embs, bert_mean = center_bert_embeddings(raw_bert_embs, train_items)
    else:
        bert_embs, bert_mean = raw_bert_embs, torch.zeros(cfg.text_encoder.embed_dim)

    # Build training-only BERT caption retrieval bank (zero val/test leakage!)
    seen = set()
    bank_caps: List[str] = []
    bank_embs_list: List[torch.Tensor] = []
    for it in train_items:
        for cap, emb in zip(it["captions"], bert_embs[it["image_id"]]):
            if cap not in seen:
                seen.add(cap)
                bank_caps.append(cap)
                bank_embs_list.append(emb)
    bank_tensor = torch.stack(bank_embs_list, dim=0) if bank_embs_list else torch.empty(0, cfg.text_encoder.embed_dim)
    print(f"[Retrieval Bank] {len(bank_caps):,} unique training captions ready (0 Stage-1 training!).", flush=True)

    use_retrieval = cfg.model.decoder_mode.lower() == "retrieval"
    dec_history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    if use_retrieval:
        decoder: Optional[BertTextDecoder] = None
        oracle_metrics = evaluate_oracle_retrieval(
            val_items, bert_embs, bank_tensor, bank_caps, device,
            use_pycocoevalcap=cfg.runtime.use_pycocoevalcap,
        )
    else:
        # Stage 1 (cached GRU decoder)
        decoder = BertTextDecoder(
            vocab_size=tokenizer.vocab_size, embed_dim=cfg.text_encoder.embed_dim,
            word_embed_dim=cfg.model.word_embed_dim, hidden_dim=cfg.model.text_hidden_dim,
            num_layers=cfg.model.text_num_layers, pad_id=tokenizer.pad_id, dropout=cfg.model.dropout,
        )
        dec_key = (
            f"{resolved}|{cfg.dataset.split_mode}|{tokenizer.vocab_size}|{cfg.text_encoder.model_name}|"
            f"{cfg.text_encoder.center_embeddings}|{cfg.model.word_embed_dim}|{cfg.model.text_hidden_dim}|"
            f"{cfg.model.text_num_layers}|{cfg.text_decoder.epochs}|{cfg.text_decoder.label_smoothing}|"
            f"{len(train_items)}|{cfg.runtime.seed}"
        )
        dec_cache = ensure_dir(cfg.dataset.cache_dir) / f"text_dec_{resolved}_{hashlib.md5(dec_key.encode()).hexdigest()[:12]}.pt"
        if dec_cache.exists():
            print(f"[Cache] Loading Stage-1 TextDecoder from {dec_cache}", flush=True)
            cd = torch.load(dec_cache, map_location="cpu", weights_only=False)
            decoder.load_state_dict(cd["state_dict"])
            decoder = decoder.to(device)
            dec_history, oracle_metrics = cd["history"], cd["oracle_metrics"]
        else:
            dl_tr = DataLoader(BertCaptionDataset(train_items, bert_embs, tokenizer), batch_size=cfg.text_decoder.batch_size, shuffle=True)
            dl_va = DataLoader(BertCaptionDataset(val_items, bert_embs, tokenizer), batch_size=cfg.text_decoder.batch_size, shuffle=False)
            dec_history = train_text_decoder(decoder, dl_tr, dl_va, tokenizer, cfg, device)
            oracle_metrics = evaluate_oracle_bert(
                decoder, val_items, bert_embs, tokenizer, device,
                beam_size=cfg.runtime.beam_size, length_penalty=cfg.runtime.length_penalty,
                use_pycocoevalcap=cfg.runtime.use_pycocoevalcap,
            )
            torch.save({"state_dict": {k: v.cpu() for k, v in decoder.state_dict().items()}, "history": dec_history, "oracle_metrics": oracle_metrics}, dec_cache)

    # Stage 2
    vae = FullResAdditiveConvVAE(
        image_height=cfg.dataset.image_height, image_width=cfg.dataset.image_width,
        num_captions=cfg.dataset.num_captions, embed_dim=cfg.text_encoder.embed_dim,
        repeat_count=cfg.text_encoder.repeat_count, embed_scale=cfg.model.embed_scale,
        residual_alpha=cfg.model.residual_alpha, latent_dim=cfg.model.latent_dim,
        base_channels=cfg.model.base_channels, arch=cfg.model.arch, backbone=cfg.model.backbone,
        pretrained_encoder=cfg.model.pretrained_encoder, use_slot_decoder=cfg.model.use_slot_decoder,
        slot_num_layers=cfg.model.slot_num_layers, slot_num_heads=cfg.model.slot_num_heads,
        slot_dim=cfg.model.slot_dim, use_skip_connection=cfg.model.use_skip_connection,
        dropout=cfg.model.dropout,
    )
    with torch.no_grad():
        de = F.normalize(torch.randn(2, cfg.dataset.num_captions, cfg.text_encoder.embed_dim), p=2, dim=-1)
        dx = torch.randn(2, 3, cfg.dataset.image_height, cfg.dataset.image_width)
        rt_err = (vae.image_to_embed(vae.subtract_image(vae.combine(dx, vae.embed_to_image(de)), dx)) - de).abs().max().item()
        print(f"[Check] Exact {cfg.text_encoder.repeat_count}x roundtrip error = {rt_err:.2e}", flush=True)

    nw = cfg.runtime.num_workers if device.type == "cuda" else 0
    vae_tr = DataLoader(
        FullImageBertVAEDataset(train_items, bert_embs, tokenizer, cfg.dataset.image_height, cfg.dataset.image_width, augment=cfg.vae.use_augmentation),
        batch_size=cfg.vae.batch_size, shuffle=True, num_workers=nw, pin_memory=(device.type == "cuda"),
    )
    vae_va = DataLoader(
        FullImageBertVAEDataset(val_items, bert_embs, tokenizer, cfg.dataset.image_height, cfg.dataset.image_width, augment=False),
        batch_size=cfg.vae.batch_size, shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"),
    )
    vae_te = DataLoader(
        FullImageBertVAEDataset(test_items, bert_embs, tokenizer, cfg.dataset.image_height, cfg.dataset.image_width, augment=False),
        batch_size=cfg.vae.batch_size, shuffle=False, num_workers=nw,
    )
    val_map = {it["image_id"]: it["captions"] for it in val_items}
    test_map = {it["image_id"]: it["captions"] for it in test_items}

    vae_history, best_val, _ = train_vae_stage2(
        vae, decoder, vae_tr, vae_va, val_map, tokenizer, cfg, device,
        bank_embs=bank_tensor, bank_caps=bank_caps,
    )

    # Stage 3: Decoder adaptation (GRU mode only; skipped automatically in retrieval mode!)
    stage3_val = None
    if (not use_retrieval) and cfg.stage3.enabled and decoder is not None:
        stage3_val = train_stage3_decoder_adaptation(vae, decoder, vae_tr, vae_va, val_map, tokenizer, cfg, device)

    # Tune length_penalty on val (GRU beam mode only)
    best_lp = cfg.runtime.length_penalty
    if (not use_retrieval) and cfg.runtime.tune_length_penalty and cfg.runtime.beam_size > 1:
        best_lp_cider = -1.0
        for lp in cfg.runtime.length_penalty_grid:
            m_lp = evaluate_vae(
                vae, decoder, vae_va, val_map, tokenizer, device,
                use_amp=cfg.vae.use_amp, set_matching=cfg.model.set_matching,
                beam_size=cfg.runtime.beam_size, length_penalty=lp, use_mbr=False, use_pycocoevalcap=False,
                desc=f"Tuning lp={lp}",
            )
            if m_lp["val_cider"] > best_lp_cider:
                best_lp_cider = m_lp["val_cider"]
                best_lp = lp
        print(f"[Tune] Best val length_penalty={best_lp} (val CIDEr={best_lp_cider*100:.2f})", flush=True)

    # Optional BERT encoder for cycle-consistency reranking on test (GRU mode only)
    rerank_bert = None
    if (not use_retrieval) and cfg.runtime.use_reranking and cfg.runtime.beam_size > 1 and resolved != "demo":
        try:
            rerank_bert = HuggingFaceBERTEncoder(
                model_name=cfg.text_encoder.model_name, max_length=cfg.text_encoder.max_length, device=device
            )
        except Exception as exc:
            print(f"[Rerank] Skipped BERT reload ({exc}).", flush=True)

    # Final Test Evaluation (all protocols + pycocoevalcap!)
    test_metrics = evaluate_vae(
        vae, decoder, vae_te, test_map, tokenizer, device,
        use_amp=cfg.vae.use_amp, set_matching=cfg.model.set_matching,
        beam_size=(1 if use_retrieval else cfg.runtime.beam_size), length_penalty=best_lp,
        use_reranking=(rerank_bert is not None), rerank_top_n=cfg.runtime.rerank_top_n,
        use_mbr=cfg.runtime.use_mbr, bert_encoder=rerank_bert,
        bert_mean=bert_mean, center_embeddings=cfg.text_encoder.center_embeddings,
        use_pycocoevalcap=cfg.runtime.use_pycocoevalcap,
        bank_embs=bank_tensor, bank_caps=bank_caps,
        desc="[Test] Final Evaluation",
    )
    if rerank_bert is not None:
        del rerank_bert.model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _fmt_opt(key: str) -> str:
        v = test_metrics.get(key)
        return f"{v:.4f}" if isinstance(v, (int, float)) else "--"

    print(
        f"\n=== Test Results ({resolved}, mode={cfg.model.decoder_mode}, seed={cfg.runtime.seed}) ===\n"
        f"  evaluator={test_metrics.get('evaluator', 'builtin')} | cos(ê,e)={test_metrics['val_txt_cosine']:.4f} | "
        f"B-1={_fmt_opt('bleu_1')} | B-4={_fmt_opt('bleu_4')} | M={_fmt_opt('meteor')} | "
        f"R-L={_fmt_opt('rouge_l')} | CIDEr={_fmt_opt('cider')} ({test_metrics.get('cider_100',0):.1f}) | "
        f"SPICE={_fmt_opt('spice')} | Div-1={test_metrics['div_1']:.3f} | Div-2={test_metrics['div_2']:.3f}",
        flush=True,
    )

    noise_results = None
    if run_noise_exp and cfg.model.arch != "direct":
        noise_results = run_noise_robustness_experiment(
            vae, decoder, vae_te, test_map, tokenizer, cfg, device, out_dir,
            bank_embs=bank_tensor, bank_caps=bank_caps,
        )

    ckpt_path = out_dir / "bert_pixel_vae.pt"
    torch.save({
        "config": cfg.to_dict(), "dataset_name": resolved, "vocab_size": tokenizer.vocab_size,
        "decoder_mode": cfg.model.decoder_mode,
        "bert_mean": bert_mean,
        "decoder_state": (decoder.state_dict() if decoder is not None else None),
        "vae_state": vae.state_dict(),
        "retrieval_bank_embs": bank_tensor, "retrieval_bank_caps": bank_caps,
    }, ckpt_path)
    save_json({"dataset": resolved, "test_items": test_items}, out_dir / "splits.json")
    result_payload = {
        "dataset": resolved, "seed": cfg.runtime.seed, "decoder_mode": cfg.model.decoder_mode,
        "arch": cfg.model.arch, "backbone": cfg.model.backbone,
        "use_slot_decoder": cfg.model.use_slot_decoder,
        "repeat_count": cfg.text_encoder.repeat_count, "alpha": cfg.model.residual_alpha,
        "best_length_penalty": best_lp, "roundtrip_max_error": rt_err,
        "oracle_bert_val": oracle_metrics, "best_val_stage2": best_val,
        "best_val_stage3": stage3_val, "test": test_metrics,
        "noise_robustness": noise_results, "elapsed_seconds": round(time.time() - start_time, 2),
    }
    save_json(result_payload, out_dir / "metrics.json")
    plot_training_curves(dec_history, vae_history, out_dir / "training_curves.png")

    if not skip_infer:
        from src.infer import run_test_visualization
        run_test_visualization(
            checkpoint_path=ckpt_path, tokenizer_path=out_dir / "tokenizer.json",
            splits_path=out_dir / "splits.json", output_path=out_dir / "sample_predictions.png",
            decomp_path=out_dir / "pixel_decomposition.png", num_samples=cfg.runtime.num_vis_samples,
            device=device,
        )
    return result_payload


def main() -> None:
    args = parse_args()
    base_cfg = apply_overrides(load_config(args.config), args)

    if args.seeds:
        seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        base_out = Path(base_cfg.runtime.output_dir)
        all_results = []
        for s in seed_list:
            cfg_s = copy.deepcopy(base_cfg)
            cfg_s.runtime.seed = s
            cfg_s.runtime.output_dir = str(base_out / f"seed_{s}")
            res = run_single_seed(cfg_s, run_noise_exp=args.run_noise_exp, skip_infer=args.no_infer)
            all_results.append(res)

        summary: Dict[str, Dict[str, float]] = {}
        for k in ("bleu_1", "bleu_4", "meteor", "rouge_l", "cider", "cider_100", "spice", "val_txt_cosine"):
            vals = [r["test"][k] for r in all_results if isinstance(r["test"].get(k), (int, float))]
            if vals:
                summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        save_json({"seeds": seed_list, "summary": summary, "runs": all_results}, base_out / "multiseed_metrics.json")
        print("\n=== Multi-Seed Summary (mean +/- std) ===", flush=True)
        for k, v in summary.items():
            print(f"  {k:16s}: {v['mean']:.4f} +/- {v['std']:.4f}", flush=True)
    else:
        run_single_seed(base_cfg, run_noise_exp=args.run_noise_exp, skip_infer=args.no_infer)


if __name__ == "__main__":
    main()
