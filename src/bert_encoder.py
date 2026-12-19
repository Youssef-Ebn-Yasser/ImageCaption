"""Direct HuggingFace BERT caption encoder and compact disk caching."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.utils import ensure_dir


class HuggingFaceBERTEncoder:
    """Encodes captions directly using a pretrained HuggingFace BERT model."""

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        max_length: int = 48,
        device: torch.device | None = None,
    ):
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.max_length = max_length
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[BERT] Loading HuggingFace model '{model_name}'...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.embed_dim = int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 128) -> torch.Tensor:
        """Return L2-normalized [N, 768] float32 BERT embeddings (mean-pooled last hidden state)."""
        chunks: List[torch.Tensor] = []
        batches = range(0, len(texts), batch_size)
        is_tty = sys.stdout.isatty()
        for start in tqdm(
            batches,
            desc="[Step 1/4] Extracting BERT embeddings",
            file=sys.stdout,
            dynamic_ncols=True,
            leave=False,
            disable=not is_tty,
        ):
            batch = list(texts[start : start + batch_size])
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc)
            hidden = out.last_hidden_state  # [B, L, 768]
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            normed = F.normalize(pooled, p=2, dim=-1)
            chunks.append(normed.cpu().float())
        return torch.cat(chunks, dim=0) if chunks else torch.empty(0, self.embed_dim)


def extract_and_cache_bert_embeddings(
    grouped_images: Sequence[Dict],
    model_name: str,
    max_length: int,
    batch_size: int,
    cache_dir: str | Path,
    dataset_name: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Extract and cache [5, 768] unit-norm BERT embeddings per unique image_id.

    Args:
        grouped_images: List of dicts with keys {"image_id", "image_path", "captions"} (length 5).
    Returns:
        Dict mapping image_id -> Tensor[5, 768] (float32, L2-normalized per caption).
    """
    ids = [item["image_id"] for item in grouped_images]
    key_str = f"{dataset_name}|{model_name}|{max_length}|" + ",".join(ids)
    cache_hash = hashlib.md5(key_str.encode("utf-8")).hexdigest()[:12]
    safe_name = model_name.replace("/", "_")
    cache_path = ensure_dir(cache_dir) / f"bert_{dataset_name}_{safe_name}_{cache_hash}.pt"

    if cache_path.exists():
        print(f"[Cache] Loading cached BERT embeddings from {cache_path}")
        raw = torch.load(cache_path, map_location="cpu", weights_only=True)
        return {k: v.float() for k, v in raw.items()}

    encoder = HuggingFaceBERTEncoder(model_name=model_name, max_length=max_length, device=device)

    all_texts: List[str] = []
    counts: List[int] = []
    for item in grouped_images:
        caps = item["captions"]
        all_texts.extend(caps)
        counts.append(len(caps))

    print(
        f"[BERT] Encoding {len(all_texts)} captions across {len(grouped_images)} images "
        f"(shape per image: [{counts[0]}, {encoder.embed_dim}])..."
    )
    all_embs = encoder.encode_texts(all_texts, batch_size=batch_size)

    # Free GPU memory occupied by BERT immediately after extraction
    del encoder.model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    emb_map: Dict[str, torch.Tensor] = {}
    cursor = 0
    for item, cnt in zip(grouped_images, counts):
        emb_map[item["image_id"]] = all_embs[cursor : cursor + cnt].contiguous()
        cursor += cnt

    # Save as float16 to cut disk size in half (~60 MB for all of Flickr8k!)
    torch.save({k: v.half() for k, v in emb_map.items()}, cache_path)
    print(f"[Cache] Saved BERT embeddings to {cache_path}")
    return emb_map
