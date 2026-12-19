"""Dataset loading, Flickr8k auto-discovery, 5-caption grouping, and lazy 3x378x500 loading."""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from src.tokenizer import CaptionTokenizer
from src.utils import ensure_dir


def load_image_tensor(
    image_path: str | Path,
    image_height: int = 378,
    image_width: int = 500,
) -> torch.Tensor:
    """Load an RGB image resized to exact [3, H, W] (default 3x378x500), scaled to [-1, 1]."""
    img = Image.open(image_path).convert("RGB").resize((image_width, image_height), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 3] in [0, 1]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, H, W]
    return tensor * 2.0 - 1.0  # [-1, 1]


def _find_flickr8k_in_root(root: Path) -> Tuple[Path | None, Path | None]:
    if not root.exists():
        return None, None
    caption_candidates = list(root.rglob("captions.txt")) + list(root.rglob("Flickr8k.token.txt"))
    if not caption_candidates:
        return None, None

    for cap_file in caption_candidates:
        parent = cap_file.parent
        for img_dir_name in ("Images", "images", "Flicker8k_Dataset", "Flickr8k_Dataset"):
            cand_dir = parent / img_dir_name
            if cand_dir.is_dir():
                return cap_file, cand_dir
        for cand_dir in parent.rglob("*"):
            if cand_dir.is_dir() and any(cand_dir.glob("*.jpg")):
                return cap_file, cand_dir
    return None, None


def _parse_flickr8k_grouped(
    cap_file: Path,
    img_dir: Path,
    num_captions: int = 5,
) -> List[Dict]:
    by_img: Dict[str, List[str]] = defaultdict(list)
    paths: Dict[str, str] = {}

    if cap_file.name.lower() == "captions.txt":
        with cap_file.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header and len(header) >= 2 and header[0].strip().lower() not in ("image", "img"):
                img_name, cap = header[0].strip(), header[1].strip()
                p = img_dir / img_name
                if p.exists() and cap:
                    paths[img_name] = str(p)
                    by_img[img_name].append(cap)
            for row in reader:
                if len(row) < 2:
                    continue
                img_name, cap = row[0].strip(), ",".join(row[1:]).strip()
                p = img_dir / img_name
                if p.exists() and cap:
                    paths[img_name] = str(p)
                    by_img[img_name].append(cap)
    else:
        with cap_file.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or "\t" not in line:
                    continue
                img_part, cap = line.split("\t", 1)
                img_name = img_part.split("#")[0].strip()
                cap = cap.strip()
                p = img_dir / img_name
                if p.exists() and cap:
                    paths[img_name] = str(p)
                    by_img[img_name].append(cap)

    grouped: List[Dict] = []
    for img_name in sorted(by_img.keys()):
        caps = _normalize_caption_count(by_img[img_name], num_captions)
        grouped.append({"image_id": img_name, "image_path": paths[img_name], "captions": caps})
    return grouped


def _normalize_caption_count(caps: List[str], num_captions: int) -> List[str]:
    if len(caps) >= num_captions:
        return caps[:num_captions]
    out = list(caps)
    while len(out) < num_captions:
        out.append(caps[len(out) % len(caps)])
    return out


def generate_demo_dataset(
    demo_dir: str | Path = "outputs/demo_data",
    num_images: int = 80,
    image_height: int = 378,
    image_width: int = 500,
    num_captions: int = 5,
    seed: int = 42,
) -> List[Dict]:
    """Generate a synthetic shape dataset with exactly `num_captions` captions per image."""
    rng = random.Random(seed)
    root = ensure_dir(demo_dir)
    img_dir = ensure_dir(root / "images")
    manifest = root / "captions.csv"

    colors = {
        "red": (220, 60, 60),
        "green": (50, 180, 90),
        "blue": (60, 110, 220),
        "yellow": (235, 200, 45),
        "purple": (150, 75, 195),
    }
    backgrounds = {
        "white": (245, 245, 245),
        "black": (28, 30, 36),
        "gray": (160, 165, 175),
    }
    shapes = ["circle", "square", "triangle"]
    positions = ["left", "center", "right"]

    grouped: List[Dict] = []
    color_names = list(colors.keys())
    bg_names = list(backgrounds.keys())

    for i in range(num_images):
        color = rng.choice(color_names)
        bg = rng.choice(bg_names)
        shape = rng.choice(shapes)
        pos = rng.choice(positions)
        size_label = rng.choice(["small", "large"])

        img_name = f"demo_{i:04d}.png"
        img_path = img_dir / img_name

        if not img_path.exists():
            img = Image.new("RGB", (image_width, image_height), backgrounds[bg])
            draw = ImageDraw.Draw(img)
            r = int(min(image_height, image_width) * (0.14 if size_label == "small" else 0.23))
            cx_map = {
                "left": int(image_width * 0.25),
                "center": int(image_width * 0.50),
                "right": int(image_width * 0.75),
            }
            cx, cy = cx_map[pos], int(image_height * 0.50)
            rgb = colors[color]
            if shape == "circle":
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb)
            elif shape == "square":
                draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb)
            else:
                draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=rgb)
            img.save(img_path)

        caps = [
            f"a {size_label} {color} {shape} on the {pos} of a {bg} background",
            f"a {color} {shape} placed on the {pos} side over {bg}",
            f"there is a {size_label} {color} {shape} on a {bg} canvas",
            f"a {bg} image showing a {color} {shape} at the {pos}",
            f"a {size_label} {shape} colored {color} on {bg}",
        ]
        grouped.append(
            {
                "image_id": img_name,
                "image_path": str(img_path),
                "captions": _normalize_caption_count(caps, num_captions),
            }
        )

    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "caption"])
        for item in grouped:
            for cap in item["captions"]:
                writer.writerow([item["image_id"], cap])
    return grouped


def load_grouped_dataset(
    dataset_name: str = "auto",
    data_dir: str = "",
    auto_download: bool = True,
    max_samples: int = 0,
    demo_num_images: int = 80,
    image_height: int = 378,
    image_width: int = 500,
    num_captions: int = 5,
    seed: int = 42,
) -> Tuple[List[Dict], str]:
    """Load Flickr8k (auto-detected / downloaded) or demo dataset grouped by image (5 caps each)."""
    name = dataset_name.lower()

    if name == "demo":
        grouped = generate_demo_dataset(
            demo_dir="outputs/demo_data",
            num_images=demo_num_images,
            image_height=image_height,
            image_width=image_width,
            num_captions=num_captions,
            seed=seed,
        )
        return _limit_images(grouped, max_samples, seed), "demo"

    search_roots: List[Path] = []
    if data_dir:
        search_roots.append(Path(data_dir))
    search_roots.extend([Path("/kaggle/input"), Path("data"), Path("datasets")])

    cap_file = img_dir = None
    for root in search_roots:
        cap_file, img_dir = _find_flickr8k_in_root(root)
        if cap_file is not None and img_dir is not None:
            break

    if (cap_file is None or img_dir is None) and auto_download and name in ("flickr8k", "auto"):
        should_try = (name == "flickr8k") or Path("/kaggle").exists()
        if should_try:
            try:
                import kagglehub

                print("[Dataset] Searching/downloading adityajn105/flickr8k via kagglehub...")
                dl_path = Path(kagglehub.dataset_download("adityajn105/flickr8k"))
                cap_file, img_dir = _find_flickr8k_in_root(dl_path)
            except Exception as exc:
                print(f"[Dataset] kagglehub download skipped/failed: {exc}")

    if cap_file is not None and img_dir is not None:
        print(f"[Dataset] Found Flickr8k captions: {cap_file} | images: {img_dir}")
        grouped = _parse_flickr8k_grouped(cap_file, img_dir, num_captions=num_captions)
        if not grouped:
            raise RuntimeError(f"Found {cap_file} but parsed 0 valid images.")
        return _limit_images(grouped, max_samples, seed), "flickr8k"

    if name == "flickr8k":
        raise FileNotFoundError(
            "Flickr8k dataset not found. Attach 'adityajn105/flickr8k' in Kaggle "
            "or pass --data-dir pointing to captions.txt and Images/."
        )

    print(
        "[Dataset] Flickr8k not found in /kaggle/input or ./data. "
        "Falling back to synthetic 'demo' dataset."
    )
    grouped = generate_demo_dataset(
        demo_dir="outputs/demo_data",
        num_images=demo_num_images,
        image_height=image_height,
        image_width=image_width,
        num_captions=num_captions,
        seed=seed,
    )
    return _limit_images(grouped, max_samples, seed), "demo"


def _limit_images(grouped: List[Dict], max_samples: int, seed: int) -> List[Dict]:
    if max_samples <= 0 or max_samples >= len(grouped):
        return grouped
    items = list(grouped)
    rng = random.Random(seed)
    rng.shuffle(items)
    return sorted(items[:max_samples], key=lambda x: x["image_id"])


def split_grouped_dataset(
    grouped: Sequence[Dict],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    items = list(grouped)
    rng = random.Random(seed)
    rng.shuffle(items)

    n = len(items)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    n_train = max(1, n - n_val - n_test)
    return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]


class BertCaptionDataset(Dataset):
    """Dataset of (bert_768_embedding, caption_token_ids) for Stage 1 Text Decoder."""

    def __init__(
        self,
        grouped: Sequence[Dict],
        bert_embs: Dict[str, torch.Tensor],
        tokenizer: CaptionTokenizer,
    ):
        self.embs: List[torch.Tensor] = []
        self.tokens: List[List[int]] = []
        for item in grouped:
            img_embs = bert_embs[item["image_id"]]  # [5, 768]
            for cap, emb in zip(item["captions"], img_embs):
                self.embs.append(emb)
                self.tokens.append(tokenizer.encode(cap, add_special_tokens=True, pad=True))
        self.emb_tensor = torch.stack(self.embs, dim=0)
        self.tok_tensor = torch.tensor(self.tokens, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.emb_tensor)

    def __getitem__(self, idx: int):
        return self.emb_tensor[idx], self.tok_tensor[idx]


class FullImageBertVAEDataset(Dataset):
    """Lazy-loading dataset returning (image X [3, 378, 500], bert_embs [5, 768], tokens [5, L], image_id)."""

    def __init__(
        self,
        grouped: Sequence[Dict],
        bert_embs: Dict[str, torch.Tensor],
        tokenizer: CaptionTokenizer | None = None,
        image_height: int = 378,
        image_width: int = 500,
    ):
        self.grouped = list(grouped)
        self.bert_embs = bert_embs
        self.tokenizer = tokenizer
        self.image_height = image_height
        self.image_width = image_width

        self.tok_map: Dict[str, torch.Tensor] = {}
        if tokenizer is not None:
            for item in self.grouped:
                self.tok_map[item["image_id"]] = torch.tensor(
                    [tokenizer.encode(c, add_special_tokens=True, pad=True) for c in item["captions"]],
                    dtype=torch.long,
                )

    def __len__(self) -> int:
        return len(self.grouped)

    def __getitem__(self, idx: int):
        item = self.grouped[idx]
        x_img = load_image_tensor(item["image_path"], self.image_height, self.image_width)
        e_bert = self.bert_embs[item["image_id"]]  # [5, 768] unit-norm per caption
        if self.tokenizer is not None:
            toks = self.tok_map[item["image_id"]]  # [5, L]
            return x_img, e_bert, toks, item["image_id"]
        return x_img, e_bert, item["image_id"]
