"""Inference & pixel-space element-wise subtraction visualization.

Pipeline for any input image X in [-1, 1]^{3 x H x W}:
    1. Y_hat     = ConvVAE(X)                 (ONLY image X goes in!)
    2. E_hat     = (Y_hat - X) / alpha        (LITERAL element-wise subtraction!)
    3. e_txt_hat = image_to_embed(E_hat)      (exact inverse block average!)
    4. caption   = TextDecoder(e_txt_hat)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import load_image_tensor
from src.models import PixelResidualCaptionVAE, TextAutoencoder
from src.tokenizer import CaptionTokenizer
from src.utils import get_device, plot_pixel_decomposition, plot_prediction_grid, save_json


def load_bundle(checkpoint_path: str | Path, tokenizer_path: str | Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    tokenizer = CaptionTokenizer.load(tokenizer_path)

    m = cfg["model"]
    d = cfg["dataset"]

    text_ae = TextAutoencoder(
        vocab_size=tokenizer.vocab_size,
        word_embed_dim=m["word_embed_dim"],
        hidden_dim=m["text_hidden_dim"],
        embed_dim=m["embed_dim"],
        pad_id=tokenizer.pad_id,
        unk_id=tokenizer.unk_id,
        dropout=m["dropout"],
        token_dropout=0.0,
    ).to(device)
    text_ae.load_state_dict(ckpt["text_ae_state"])
    text_ae.eval()

    vae = PixelResidualCaptionVAE(
        image_size=d["image_size"],
        grid_size=m["grid_size"],
        embed_scale=m["embed_scale"],
        residual_alpha=m["residual_alpha"],
        latent_dim=m["latent_dim"],
        base_channels=m["base_channels"],
        use_skip_connection=m["use_skip_connection"],
        dropout=0.0,
    ).to(device)
    vae.load_state_dict(ckpt["vae_state"])
    vae.eval()

    bank_embs = ckpt.get("retrieval_bank_embs", torch.empty(0, m["embed_dim"])).cpu().float()
    bank_caps = ckpt.get("retrieval_bank_caps", [])
    return cfg, tokenizer, text_ae, vae, bank_embs, bank_caps


@torch.no_grad()
def caption_image(
    image_path: str | Path,
    cfg: Dict,
    tokenizer: CaptionTokenizer,
    text_ae: TextAutoencoder,
    vae: PixelResidualCaptionVAE,
    bank_embs: torch.Tensor,
    bank_caps: List[str],
    device: torch.device,
    ground_truth: str | None = None,
    num_diverse: int = 3,
    temperature: float = 0.8,
) -> Tuple[Dict, Dict | None]:
    img_size = cfg["dataset"]["image_size"]
    x_img = load_image_tensor(image_path, image_size=img_size).unsqueeze(0).to(device)

    # Deterministic pass (mu) using ONLY image X -> subtract X element-wise -> decode
    out = vae.predict(x_img, sample=False)
    pred_ids = text_ae.decoder.generate(
        out["e_txt_hat_unit"],
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        max_len=tokenizer.max_len,
        temperature=0.0,
    )
    predicted_caption = tokenizer.decode(pred_ids[0].cpu().tolist())

    # Diverse captions by sampling latent z
    diverse_captions: List[str] = []
    for _ in range(max(num_diverse, 0)):
        out_s = vae.predict(x_img, sample=True)
        s_ids = text_ae.decoder.generate(
            out_s["e_txt_hat_unit"],
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            max_len=tokenizer.max_len,
            temperature=temperature,
            top_k=10,
        )
        diverse_captions.append(tokenizer.decode(s_ids[0].cpu().tolist()))

    # Nearest-neighbor caption retrieval on CPU
    retrieved_caption = ""
    retrieved_sim = 0.0
    if bank_embs.numel() > 0:
        query = out["e_txt_hat_unit"].detach().cpu().float()
        sims = (query @ bank_embs.T).squeeze(0)
        best_idx = int(sims.argmax().item())
        retrieved_caption = bank_caps[best_idx]
        retrieved_sim = float(sims[best_idx].item())

    result = {
        "image_path": str(image_path),
        "predicted": predicted_caption,
        "diverse": diverse_captions,
        "retrieved": retrieved_caption,
        "retrieved_cosine": round(retrieved_sim, 4),
        "x_range": [round(float(x_img.min()), 3), round(float(x_img.max()), 3)],
        "y_hat_range": [round(float(out["y_hat"].min()), 3), round(float(out["y_hat"].max()), 3)],
        "e_hat_std": round(float(out["e_img_hat"].std()), 4),
    }

    decomp_item = None
    if ground_truth is not None:
        gt_tokens = torch.tensor(
            [tokenizer.encode(ground_truth, add_special_tokens=True, pad=True)],
            dtype=torch.long,
            device=device,
        )
        e_gt_unit = text_ae.encoder(gt_tokens)
        e_img_gt = vae.embed_to_image(e_gt_unit)
        y_target = vae.combine(x_img, e_img_gt)
        txt_cos = float(F.cosine_similarity(out["e_txt_hat_unit"], e_gt_unit, dim=-1).item())

        result["ground_truth"] = ground_truth
        result["txt_cosine"] = round(txt_cos, 4)

        decomp_item = {
            "x_img": x_img[0].cpu(),
            "e_img_gt": e_img_gt[0].cpu(),
            "y_target": y_target[0].cpu(),
            "y_hat": out["y_hat"][0].cpu(),
            "e_img_hat": out["e_img_hat"][0].cpu(),
            "ground_truth": ground_truth,
            "predicted": predicted_caption,
            "txt_cosine": txt_cos,
        }

    return result, decomp_item


def run_test_visualization(
    checkpoint_path: str | Path = "outputs/pixel_residual_vae.pt",
    tokenizer_path: str | Path = "outputs/tokenizer.json",
    splits_path: str | Path = "outputs/splits.json",
    output_path: str | Path = "outputs/sample_predictions.png",
    decomp_path: str | Path = "outputs/pixel_decomposition.png",
    num_samples: int = 8,
    num_diverse: int = 3,
    temperature: float = 0.8,
    device: torch.device | None = None,
) -> List[Dict]:
    if device is None:
        device = get_device("auto")
    cfg, tokenizer, text_ae, vae, bank_embs, bank_caps = load_bundle(
        checkpoint_path, tokenizer_path, device
    )

    with Path(splits_path).open("r", encoding="utf-8") as f:
        splits = json.load(f)

    by_img: Dict[str, List[Dict]] = defaultdict(list)
    for item in splits["test_items"]:
        by_img[item["image_id"]].append(item)

    selected_ids = sorted(by_img.keys())[:num_samples]
    results: List[Dict] = []
    decomp_items: List[Dict] = []

    print(f"\n=== Sample Test Predictions ({len(selected_ids)} images) ===")
    for iid in selected_ids:
        item = by_img[iid][0]
        res, decomp = caption_image(
            image_path=item["image_path"],
            cfg=cfg,
            tokenizer=tokenizer,
            text_ae=text_ae,
            vae=vae,
            bank_embs=bank_embs,
            bank_caps=bank_caps,
            device=device,
            ground_truth=item["caption"],
            num_diverse=num_diverse,
            temperature=temperature,
        )
        results.append(res)
        if decomp is not None and len(decomp_items) < 4:
            decomp_items.append(decomp)
        print(
            f"\n[{iid}]\n"
            f"  GT              : {res['ground_truth']}\n"
            f"  Pred ((Ŷ-X)/α)  : {res['predicted']}\n"
            f"  Nearest GT      : {res['retrieved']} (cos={res['retrieved_cosine']:.3f})\n"
            f"  Sampled         : {res['diverse'][:2]}\n"
            f"  cos(ê, e_gt)    : {res['txt_cosine']:.4f}"
        )

    plot_prediction_grid(results, output_path, cols=2)
    plot_pixel_decomposition(decomp_items, decomp_path)
    save_json({"samples": results}, Path(output_path).with_suffix(".json"))
    print(f"\n[Saved] Predictions grid : {output_path}")
    print(f"[Saved] Pixel decomp     : {decomp_path}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer captions using Pixel-Space Conv-VAE")
    parser.add_argument("--checkpoint", type=str, default="outputs/pixel_residual_vae.pt")
    parser.add_argument("--tokenizer", type=str, default="outputs/tokenizer.json")
    parser.add_argument("--splits", type=str, default="outputs/splits.json")
    parser.add_argument("--image", type=str, default="", help="Optional single image path to caption")
    parser.add_argument("--output", type=str, default="outputs/sample_predictions.png")
    parser.add_argument("--decomp-output", type=str, default="outputs/pixel_decomposition.png")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--num-diverse", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)

    if args.image:
        cfg, tokenizer, text_ae, vae, bank_embs, bank_caps = load_bundle(
            args.checkpoint, args.tokenizer, device
        )
        res, _ = caption_image(
            image_path=args.image,
            cfg=cfg,
            tokenizer=tokenizer,
            text_ae=text_ae,
            vae=vae,
            bank_embs=bank_embs,
            bank_caps=bank_caps,
            device=device,
            num_diverse=args.num_diverse,
            temperature=args.temperature,
        )
        print(json.dumps(res, indent=2))
    else:
        run_test_visualization(
            checkpoint_path=args.checkpoint,
            tokenizer_path=args.tokenizer,
            splits_path=args.splits,
            output_path=args.output,
            decomp_path=args.decomp_output,
            num_samples=args.num_samples,
            num_diverse=args.num_diverse,
            temperature=args.temperature,
            device=device,
        )


if __name__ == "__main__":
    main()
