"""Inference & reverse-process verification for 3x378x500 Conv-VAE + HuggingFace BERT.

Reverse process for any input image X [3, 378, 500]:
    1. Y_hat      = ConvVAE(X)
    2. E_hat      = (Y_hat - X) / alpha            (element-wise subtraction!)
    3. e_bert_hat = mean over 100 repeats -> [5, 768]
    4. captions   = BertTextDecoder(e_bert_hat[i]) for i in 0..4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bert_encoder import HuggingFaceBERTEncoder
from src.dataset import load_image_tensor
from src.models import BertTextDecoder, FullResAdditiveConvVAE
from src.tokenizer import CaptionTokenizer
from src.utils import get_device, plot_pixel_decomposition, plot_prediction_grid, save_json


def load_bundle(checkpoint_path: str | Path, tokenizer_path: str | Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    tokenizer = CaptionTokenizer.load(tokenizer_path)

    d = cfg["dataset"]
    t = cfg["text_encoder"]
    m = cfg["model"]

    decoder = BertTextDecoder(
        vocab_size=tokenizer.vocab_size,
        embed_dim=t["embed_dim"],
        word_embed_dim=m["word_embed_dim"],
        hidden_dim=m["text_hidden_dim"],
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
        use_skip_connection=m["use_skip_connection"],
        dropout=0.0,
    ).to(device)
    vae.load_state_dict(ckpt["vae_state"])
    vae.eval()

    bank_embs = ckpt.get("retrieval_bank_embs", torch.empty(0, t["embed_dim"])).cpu().float()
    bank_caps = ckpt.get("retrieval_bank_caps", [])
    return cfg, tokenizer, decoder, vae, bank_embs, bank_caps


@torch.no_grad()
def caption_image(
    image_path: str | Path,
    cfg: Dict,
    tokenizer: CaptionTokenizer,
    decoder: BertTextDecoder,
    vae: FullResAdditiveConvVAE,
    bank_embs: torch.Tensor,
    bank_caps: List[str],
    device: torch.device,
    gt_captions: List[str] | None = None,
    bert_encoder: HuggingFaceBERTEncoder | None = None,
) -> Tuple[Dict, Dict | None]:
    d = cfg["dataset"]
    x_img = load_image_tensor(
        image_path, image_height=d["image_height"], image_width=d["image_width"]
    ).unsqueeze(0).to(device)

    # Reverse process: ONLY image X -> Y_hat -> (Y_hat - X)/alpha -> average 100 repeats -> [5, 768]
    out = vae.predict(x_img, sample=False)
    e_hat_unit = out["e_bert_hat_unit"][0]  # [5, 768]

    gen_ids = decoder.generate(
        e_hat_unit,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        max_len=tokenizer.max_len,
        temperature=0.0,
    )
    predicted_captions = [tokenizer.decode(row.cpu().tolist()) for row in gen_ids]

    # Nearest-neighbor retrieval for slot 0 on CPU
    retrieved_caption = ""
    retrieved_sim = 0.0
    if bank_embs.numel() > 0:
        query = e_hat_unit[0:1].detach().cpu().float()
        sims = (query @ bank_embs.T).squeeze(0)
        best_idx = int(sims.argmax().item())
        retrieved_caption = bank_caps[best_idx]
        retrieved_sim = float(sims[best_idx].item())

    result = {
        "image_path": str(image_path),
        "predicted": predicted_captions[0],
        "predicted_all_5": predicted_captions,
        "retrieved": retrieved_caption,
        "retrieved_cosine": round(retrieved_sim, 4),
    }

    decomp_item = None
    if gt_captions:
        result["ground_truth"] = gt_captions[0]
        result["ground_truth_all_5"] = gt_captions
        if bert_encoder is not None:
            e_gt_unit = bert_encoder.encode_texts(gt_captions, batch_size=len(gt_captions)).to(device)
            cos_per_cap = F.cosine_similarity(e_hat_unit, e_gt_unit, dim=-1)
            txt_cos = float(cos_per_cap.mean().item())
            e_img_gt = vae.embed_to_image(e_gt_unit.unsqueeze(0))
            y_target = vae.combine(x_img, e_img_gt)
            result["txt_cosine"] = round(txt_cos, 4)
            result["txt_cosine_per_cap"] = [round(float(v), 4) for v in cos_per_cap.cpu()]

            decomp_item = {
                "x_img": x_img[0].cpu(),
                "e_img_gt": e_img_gt[0].cpu(),
                "y_target": y_target[0].cpu(),
                "y_hat": out["y_hat"][0].cpu(),
                "e_img_hat": out["e_img_hat"][0].cpu(),
                "ground_truth": gt_captions[0],
                "predicted": predicted_captions[0],
                "txt_cosine": txt_cos,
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
    cfg, tokenizer, decoder, vae, bank_embs, bank_caps = load_bundle(
        checkpoint_path, tokenizer_path, device
    )

    with Path(splits_path).open("r", encoding="utf-8") as f:
        splits = json.load(f)

    selected = splits["test_items"][:num_samples]
    bert_encoder = HuggingFaceBERTEncoder(
        model_name=cfg["text_encoder"]["model_name"],
        max_length=cfg["text_encoder"]["max_length"],
        device=device,
    )

    results: List[Dict] = []
    decomp_items: List[Dict] = []
    print(f"\n=== Sample Test Predictions ({len(selected)} images, 5 captions each) ===")
    for item in selected:
        res, decomp = caption_image(
            image_path=item["image_path"],
            cfg=cfg,
            tokenizer=tokenizer,
            decoder=decoder,
            vae=vae,
            bank_embs=bank_embs,
            bank_caps=bank_caps,
            device=device,
            gt_captions=item["captions"],
            bert_encoder=bert_encoder,
        )
        results.append(res)
        if decomp is not None and len(decomp_items) < 4:
            decomp_items.append(decomp)
        print(
            f"\n[{item['image_id']}]\n"
            f"  GT[0]            : {res['ground_truth']}\n"
            f"  Pred[0] ((Ŷ-X)/α): {res['predicted']}\n"
            f"  Nearest GT       : {res['retrieved']} (cos={res['retrieved_cosine']:.3f})\n"
            f"  Avg cos(ê, e_gt) : {res.get('txt_cosine', 0.0):.4f}"
        )

    del bert_encoder.model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    plot_prediction_grid(results, output_path, cols=2)
    plot_pixel_decomposition(decomp_items, decomp_path)
    save_json({"samples": results}, Path(output_path).with_suffix(".json"))
    print(f"\n[Saved] Predictions grid : {output_path}")
    print(f"[Saved] Pixel decomp     : {decomp_path}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer 5 captions from a 3x378x500 image via Conv-VAE")
    parser.add_argument("--checkpoint", type=str, default="outputs/bert_pixel_vae.pt")
    parser.add_argument("--tokenizer", type=str, default="outputs/tokenizer.json")
    parser.add_argument("--splits", type=str, default="outputs/splits.json")
    parser.add_argument("--image", type=str, default="", help="Optional single image path")
    parser.add_argument("--output", type=str, default="outputs/sample_predictions.png")
    parser.add_argument("--decomp-output", type=str, default="outputs/pixel_decomposition.png")
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    if args.image:
        cfg, tokenizer, decoder, vae, bank_embs, bank_caps = load_bundle(
            args.checkpoint, args.tokenizer, device
        )
        res, _ = caption_image(
            image_path=args.image,
            cfg=cfg,
            tokenizer=tokenizer,
            decoder=decoder,
            vae=vae,
            bank_embs=bank_embs,
            bank_caps=bank_caps,
            device=device,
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
            device=device,
        )


if __name__ == "__main__":
    main()
