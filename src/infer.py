"""Inference & subtraction-recovery verification script.

Pipeline for any input image:
    1. Encode image -> v_img
    2. Pass through VAE -> y_hat  (predicted combined vector: v_img + alpha * e_txt)
    3. Subtract image   -> e_txt_hat = (y_hat - v_img) / alpha
    4. Decode e_txt_hat -> caption text via TextDecoder (+ optional diverse sampling)
    5. Optionally retrieve closest caption in training bank by cosine similarity.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from PIL import Image

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import build_image_transform
from src.models import ImageFeatureBackbone, ResidualCaptionVAE, TextAutoencoder
from src.tokenizer import CaptionTokenizer
from src.utils import get_device, plot_prediction_grid, save_json


def load_bundle(checkpoint_path: str | Path, tokenizer_path: str | Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    tokenizer = CaptionTokenizer.load(tokenizer_path)

    model_cfg = cfg["model"]
    backbone = ImageFeatureBackbone(
        name=model_cfg["backbone"],
        pretrained=model_cfg["pretrained_backbone"],
    ).to(device)
    backbone.eval()

    text_ae = TextAutoencoder(
        vocab_size=tokenizer.vocab_size,
        word_embed_dim=model_cfg["word_embed_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        embed_dim=model_cfg["embed_dim"],
        pad_id=tokenizer.pad_id,
        dropout=model_cfg["dropout"],
        token_dropout=0.0,
        normalize=model_cfg["normalize_embeddings"],
    ).to(device)
    text_ae.load_state_dict(ckpt["text_ae_state"])
    text_ae.eval()

    vae = ResidualCaptionVAE(
        raw_img_dim=ckpt["raw_img_dim"],
        embed_dim=model_cfg["embed_dim"],
        latent_dim=model_cfg["latent_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        mode=model_cfg["mode"],
        residual_alpha=model_cfg["residual_alpha"],
        normalize_embeddings=model_cfg["normalize_embeddings"],
        use_skip_connection=model_cfg["use_skip_connection"],
        dropout=model_cfg["dropout"],
    ).to(device)
    vae.load_state_dict(ckpt["vae_state"])
    vae.eval()

    bank_embs = ckpt.get("retrieval_bank_embs", torch.empty(0, model_cfg["embed_dim"])).cpu().float()
    bank_caps = ckpt.get("retrieval_bank_caps", [])
    return cfg, tokenizer, backbone, text_ae, vae, bank_embs, bank_caps


@torch.no_grad()
def caption_image(
    image_path: str | Path,
    cfg: Dict,
    tokenizer: CaptionTokenizer,
    backbone: ImageFeatureBackbone,
    text_ae: TextAutoencoder,
    vae: ResidualCaptionVAE,
    bank_embs: torch.Tensor,
    bank_caps: List[str],
    device: torch.device,
    ground_truth: str | None = None,
    num_diverse: int = 3,
    temperature: float = 0.8,
) -> Dict:
    img_size = cfg["dataset"]["image_size"]
    normalize_embs = cfg["model"]["normalize_embeddings"]
    transform = build_image_transform(img_size)

    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    raw_feat = backbone(x)

    # Deterministic pass (mu) -> subtract image -> decode
    e_hat, y_hat, v_img = vae.predict_text_embedding(raw_feat, sample=False)
    e_hat_dec = F.normalize(e_hat, p=2, dim=-1) if normalize_embs else e_hat

    pred_ids = text_ae.decoder.generate(
        e_hat_dec,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        max_len=tokenizer.max_len,
        temperature=0.0,
    )
    predicted_caption = tokenizer.decode(pred_ids[0].cpu().tolist())

    # Diverse captions by sampling latent z and decoding
    diverse_captions: List[str] = []
    for _ in range(max(num_diverse, 0)):
        e_s, _, _ = vae.predict_text_embedding(raw_feat, sample=True)
        e_s_dec = F.normalize(e_s, p=2, dim=-1) if normalize_embs else e_s
        s_ids = text_ae.decoder.generate(
            e_s_dec,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            max_len=tokenizer.max_len,
            temperature=temperature,
            top_k=10,
        )
        diverse_captions.append(tokenizer.decode(s_ids[0].cpu().tolist()))

    # Nearest-neighbor caption retrieval from training bank
    retrieved_caption = ""
    retrieved_sim = 0.0
    if bank_embs.numel() > 0:
        query = F.normalize(e_hat.detach().cpu().float(), p=2, dim=-1)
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
        "v_img_norm": round(float(v_img.norm().item()), 4),
        "y_hat_norm": round(float(y_hat.norm().item()), 4),
        "e_hat_norm": round(float(e_hat.norm().item()), 4),
    }

    if ground_truth is not None:
        gt_tokens = torch.tensor(
            [tokenizer.encode(ground_truth, add_special_tokens=True, pad=True)],
            dtype=torch.long,
            device=device,
        )
        e_gt = text_ae.encoder(gt_tokens)
        txt_cos = float(F.cosine_similarity(e_hat, e_gt, dim=-1).item())
        result["ground_truth"] = ground_truth
        result["txt_cosine"] = round(txt_cos, 4)

    return result


def run_test_visualization(
    checkpoint_path: str | Path = "outputs/residual_caption_vae.pt",
    tokenizer_path: str | Path = "outputs/tokenizer.json",
    splits_path: str | Path = "outputs/splits.json",
    output_path: str | Path = "outputs/sample_predictions.png",
    num_samples: int = 8,
    num_diverse: int = 3,
    temperature: float = 0.8,
    device: torch.device | None = None,
) -> List[Dict]:
    if device is None:
        device = get_device("auto")
    cfg, tokenizer, backbone, text_ae, vae, bank_embs, bank_caps = load_bundle(
        checkpoint_path, tokenizer_path, device
    )

    with Path(splits_path).open("r", encoding="utf-8") as f:
        splits = json.load(f)

    by_img: Dict[str, List[Dict]] = defaultdict(list)
    for item in splits["test_items"]:
        by_img[item["image_id"]].append(item)

    selected_ids = sorted(by_img.keys())[:num_samples]
    results: List[Dict] = []
    print(f"\n=== Sample Test Predictions ({len(selected_ids)} images) ===")
    for iid in selected_ids:
        item = by_img[iid][0]
        res = caption_image(
            image_path=item["image_path"],
            cfg=cfg,
            tokenizer=tokenizer,
            backbone=backbone,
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
        print(
            f"\n[{iid}]\n"
            f"  GT          : {res['ground_truth']}\n"
            f"  Pred (y-img): {res['predicted']}\n"
            f"  Nearest GT  : {res['retrieved']} (cos={res['retrieved_cosine']:.3f})\n"
            f"  Sampled     : {res['diverse'][:2]}\n"
            f"  cos(e^, e)  : {res['txt_cosine']:.4f}"
        )

    plot_prediction_grid(results, output_path, cols=2)
    save_json({"samples": results}, Path(output_path).with_suffix(".json"))
    print(f"\n[Saved] Predictions grid: {output_path}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer captions using Residual Additive VAE")
    parser.add_argument("--checkpoint", type=str, default="outputs/residual_caption_vae.pt")
    parser.add_argument("--tokenizer", type=str, default="outputs/tokenizer.json")
    parser.add_argument("--splits", type=str, default="outputs/splits.json")
    parser.add_argument("--image", type=str, default="", help="Optional single image path to caption")
    parser.add_argument("--output", type=str, default="outputs/sample_predictions.png")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--num-diverse", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)

    if args.image:
        cfg, tokenizer, backbone, text_ae, vae, bank_embs, bank_caps = load_bundle(
            args.checkpoint, args.tokenizer, device
        )
        res = caption_image(
            image_path=args.image,
            cfg=cfg,
            tokenizer=tokenizer,
            backbone=backbone,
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
            num_samples=args.num_samples,
            num_diverse=args.num_diverse,
            temperature=args.temperature,
            device=device,
        )


if __name__ == "__main__":
    main()
