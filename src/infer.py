"""Inference & reverse-process verification for 3x378x500 Additive/Subtractive VAE + BERT (v3)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bert_encoder import HuggingFaceBERTEncoder
from src.dataset import load_image_tensor
from src.models import BertTextDecoder, FullResAdditiveConvVAE, match_caption_set
from src.tokenizer import CaptionTokenizer
from src.utils import (
    get_device,
    plot_pixel_decomposition,
    plot_prediction_grid,
    save_json,
    select_mbr_consensus_caption,
)


def load_bundle(checkpoint_path: str | Path, tokenizer_path: str | Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    tokenizer = CaptionTokenizer.load(tokenizer_path)

    d, t, m = cfg["dataset"], cfg["text_encoder"], cfg["model"]
    decoder_mode = ckpt.get("decoder_mode", m.get("decoder_mode", "gru"))
    decoder = None
    if decoder_mode != "retrieval" and ckpt.get("decoder_state") is not None:
        decoder = BertTextDecoder(
            vocab_size=tokenizer.vocab_size,
            embed_dim=t["embed_dim"],
            word_embed_dim=m["word_embed_dim"],
            hidden_dim=m["text_hidden_dim"],
            num_layers=m.get("text_num_layers", 2),
            pad_id=tokenizer.pad_id,
            dropout=0.0,
        ).to(device)
        decoder.load_state_dict(ckpt["decoder_state"])
        decoder.eval()

    vae = FullResAdditiveConvVAE(
        image_height=d["image_height"],
        image_width=d["image_width"],
        num_captions=d["num_captions"],
        embed_dim=t["embed_dim"],
        repeat_count=t["repeat_count"],
        embed_scale=m["embed_scale"],
        residual_alpha=m["residual_alpha"],
        latent_dim=m["latent_dim"],
        base_channels=m["base_channels"],
        arch=m.get("arch", "residual"),
        backbone=m.get("backbone", "clip_vit_l14"),
        pretrained_encoder=False,
        use_slot_decoder=m.get("use_slot_decoder", True),
        slot_num_layers=m.get("slot_num_layers", 2),
        slot_num_heads=m.get("slot_num_heads", 8),
        slot_dim=m.get("slot_dim", 768),
        use_skip_connection=m.get("use_skip_connection", False),
        dropout=0.0,
    ).to(device)
    vae.load_state_dict(ckpt["vae_state"])
    vae.eval()

    bert_mean = ckpt.get("bert_mean", torch.zeros(t["embed_dim"])).to(device).float()
    bank_embs = ckpt.get("retrieval_bank_embs", torch.empty(0, t["embed_dim"])).cpu().float()
    bank_caps = ckpt.get("retrieval_bank_caps", [])
    return cfg, tokenizer, decoder, vae, bert_mean, bank_embs, bank_caps


@torch.no_grad()
def caption_image(
    image_path: str | Path,
    cfg: Dict,
    tokenizer: CaptionTokenizer,
    decoder: BertTextDecoder,
    vae: FullResAdditiveConvVAE,
    bert_mean: torch.Tensor,
    bank_embs: torch.Tensor,
    bank_caps: List[str],
    device: torch.device,
    gt_captions: List[str] | None = None,
    bert_encoder: HuggingFaceBERTEncoder | None = None,
) -> Tuple[Dict, Dict | None]:
    d, m, t = cfg["dataset"], cfg["model"], cfg["text_encoder"]
    rt = cfg.get("runtime", {})
    beam_size = int(rt.get("beam_size", 5))
    lp = float(rt.get("length_penalty", 0.7))
    use_rerank = bool(rt.get("use_reranking", True)) and bert_encoder is not None
    top_n = int(rt.get("rerank_top_n", 5))
    use_mbr = bool(rt.get("use_mbr", True))

    x_img = load_image_tensor(image_path, d["image_height"], d["image_width"]).unsqueeze(0).to(device)
    out = vae.predict(x_img, sample=False)
    e_hat_unit = out["e_bert_hat_unit"][0]  # [5, 768]

    if decoder is None:
        # Zero-training Nearest-Neighbor Retrieval Bank!
        query = e_hat_unit.detach().cpu().float()  # [5, 768]
        sims = query @ bank_embs.T                 # [5, M]
        best_indices = sims.argmax(dim=-1).tolist()
        predicted_captions = [bank_caps[i] for i in best_indices]
    elif beam_size > 1 and use_rerank:
        cands = decoder.generate_beam_with_candidates(
            e_hat_unit, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id,
            max_len=tokenizer.max_len, beam_size=beam_size, length_penalty=lp, top_n=top_n,
        )
        predicted_captions = []
        for idx, seqs in enumerate(cands):
            txts = [tokenizer.decode(s) or "a" for s in seqs]
            embs = bert_encoder.encode_texts(txts, batch_size=len(txts)).to(device)
            if t.get("center_embeddings", False):
                embs = F.normalize(embs - bert_mean.unsqueeze(0), p=2, dim=-1)
            sims = (embs @ e_hat_unit[idx : idx + 1].T).squeeze(-1)
            predicted_captions.append(txts[int(sims.argmax().item())])
    elif beam_size > 1:
        gen = decoder.generate_beam(
            e_hat_unit, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id,
            max_len=tokenizer.max_len, beam_size=beam_size, length_penalty=lp,
        )
        predicted_captions = [tokenizer.decode(r.cpu().tolist()) for r in gen]
    else:
        gen = decoder.generate(
            e_hat_unit, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id, max_len=tokenizer.max_len
        )
        predicted_captions = [tokenizer.decode(r.cpu().tolist()) for r in gen]

    mbr_idx, mbr_cap = select_mbr_consensus_caption(predicted_captions) if use_mbr else (0, predicted_captions[0])

    retrieved_caption, retrieved_sim = "", 0.0
    if bank_embs.numel() > 0:
        query = e_hat_unit[mbr_idx : mbr_idx + 1].detach().cpu().float()
        sims = (query @ bank_embs.T).squeeze(0)
        best_idx = int(sims.argmax().item())
        retrieved_caption = bank_caps[best_idx]
        retrieved_sim = float(sims[best_idx].item())

    result = {
        "image_path": str(image_path),
        "predicted": mbr_cap,
        "slot0": predicted_captions[0],
        "predicted_all_5": predicted_captions,
        "mbr_slot": mbr_idx,
        "retrieved": retrieved_caption,
        "retrieved_cosine": round(retrieved_sim, 4),
    }

    decomp_item = None
    if gt_captions:
        result["ground_truth"] = gt_captions[0]
        result["ground_truth_all_5"] = gt_captions
        if bert_encoder is not None:
            e_gt = bert_encoder.encode_texts(gt_captions, batch_size=len(gt_captions)).to(device)
            if t.get("center_embeddings", False):
                e_gt = F.normalize(e_gt - bert_mean.unsqueeze(0), p=2, dim=-1)
            if m.get("set_matching", True):
                e_gt_m = match_caption_set(e_hat_unit.unsqueeze(0), e_gt.unsqueeze(0))[0]
            else:
                e_gt_m = e_gt
            cos_per = F.cosine_similarity(e_hat_unit, e_gt_m, dim=-1)
            txt_cos = float(cos_per.mean().item())
            e_img_gt = vae.embed_to_image(e_gt_m.unsqueeze(0))
            y_target = vae.combine(x_img, e_img_gt)
            result["txt_cosine"] = round(txt_cos, 4)
            decomp_item = {
                "x_img": x_img[0].cpu(), "e_img_gt": e_img_gt[0].cpu(),
                "y_target": y_target[0].cpu(), "y_hat": out["y_hat"][0].cpu(),
                "e_img_hat": out["e_img_hat"][0].cpu(),
                "ground_truth": gt_captions[0], "predicted": mbr_cap, "txt_cosine": txt_cos,
            }
    return result, decomp_item


def run_test_visualization(
    checkpoint_path: str | Path = "outputs/bert_pixel_vae.pt",
    tokenizer_path: str | Path = "outputs/tokenizer.json",
    splits_path: str | Path = "outputs/splits.json",
    output_path: str | Path = "outputs/sample_predictions.png",
    decomp_path: str | Path = "outputs/pixel_decomposition.png",
    num_samples: int = 6,
    device: torch.device | None = None,
) -> List[Dict]:
    if device is None:
        device = get_device("auto")
    cfg, tokenizer, decoder, vae, bert_mean, bank_embs, bank_caps = load_bundle(
        checkpoint_path, tokenizer_path, device
    )
    with Path(splits_path).open("r", encoding="utf-8") as f:
        splits = json.load(f)

    selected = splits["test_items"][:num_samples]
    bert_encoder = None
    if splits.get("dataset") != "demo":
        try:
            bert_encoder = HuggingFaceBERTEncoder(
                model_name=cfg["text_encoder"]["model_name"],
                max_length=cfg["text_encoder"]["max_length"],
                device=device,
            )
        except Exception as exc:
            print(f"[Infer] BERT skipped ({exc}).", flush=True)

    results, decomp_items = [], []
    print(f"\n=== Sample Test Predictions ({len(selected)} images, MBR + reranking) ===", flush=True)
    for item in tqdm(selected, desc="[Infer] Plots", file=sys.stdout, leave=False, disable=not sys.stdout.isatty()):
        res, decomp = caption_image(
            image_path=item["image_path"], cfg=cfg, tokenizer=tokenizer, decoder=decoder,
            vae=vae, bert_mean=bert_mean, bank_embs=bank_embs, bank_caps=bank_caps,
            device=device, gt_captions=item["captions"], bert_encoder=bert_encoder,
        )
        results.append(res)
        if decomp is not None and len(decomp_items) < 4:
            decomp_items.append(decomp)
        print(
            f"\n[{item['image_id']}]\n  GT[0]   : {res['ground_truth']}\n"
            f"  MBR[{res['mbr_slot']}]  : {res['predicted']}\n"
            f"  Slot[0] : {res['slot0']}\n"
            f"  cos(ê,e): {res.get('txt_cosine', 0.0):.4f}",
            flush=True,
        )

    if bert_encoder is not None:
        del bert_encoder.model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    plot_prediction_grid(results, output_path, cols=2)
    if decomp_items:
        plot_pixel_decomposition(decomp_items, decomp_path)
    save_json({"samples": results}, Path(output_path).with_suffix(".json"))
    print(f"\n[Saved] {output_path}", flush=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="outputs/bert_pixel_vae.pt")
    p.add_argument("--tokenizer", type=str, default="outputs/tokenizer.json")
    p.add_argument("--splits", type=str, default="outputs/splits.json")
    p.add_argument("--image", type=str, default="")
    p.add_argument("--output", type=str, default="outputs/sample_predictions.png")
    p.add_argument("--decomp-output", type=str, default="outputs/pixel_decomposition.png")
    p.add_argument("--num-samples", type=int, default=6)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()
    device = get_device(args.device)
    if args.image:
        cfg, tok, dec, vae, bm, be, bc = load_bundle(args.checkpoint, args.tokenizer, device)
        res, _ = caption_image(args.image, cfg, tok, dec, vae, bm, be, bc, device)
        print(json.dumps(res, indent=2), flush=True)
    else:
        run_test_visualization(args.checkpoint, args.tokenizer, args.splits, args.output, args.decomp_output, args.num_samples, device)


if __name__ == "__main__":
    main()
