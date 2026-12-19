"""Dataset loading, Flickr8k auto-discovery, synthetic demo generation, and image caching."""

from __future__ import annotations

import csv
import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from tqdm import tqdm

from src.tokenizer import CaptionTokenizer
from src.utils import ensure_dir


@dataclass
class CaptionRecord:
    image_id: str
    image_path: str
    caption: str


def load_image_tensor(image_path: str | Path, image_size: int = 64) -> torch.Tensor:
    """Load an RGB image as a float tensor scaled strictly to [-1, 1], shape [3, H, W]."""
    img = Image.open(image_path).convert("RGB").resize((image_size, image_size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 3] in [0, 1]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, H, W]
    return tensor * 2.0 - 1.0  # [-1, 1]


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert a [-1, 1] tensor [3, H, W] to a displayable uint8 RGB array [H, W, 3]."""
    x = tensor.detach().cpu().float().clamp(-1.0, 1.0)
    x = (x + 1.0) * 0.5
    return (x.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)


def _find_flickr8k_in_root(root: Path) -> Tuple[Path | None, Path | None]:
    """Search a root directory for Flickr8k captions file and images directory."""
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


def _parse_flickr8k_captions(cap_file: Path, img_dir: Path) -> List[CaptionRecord]:
    records: List[CaptionRecord] = []
    if cap_file.name.lower() == "captions.txt":
        with cap_file.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header and len(header) >= 2 and header[0].strip().lower() not in ("image", "img"):
                img_name, cap = header[0].strip(), header[1].strip()
                p = img_dir / img_name
                if p.exists() and cap:
                    records.append(CaptionRecord(img_name, str(p), cap))
            for row in reader:
                if len(row) < 2:
                    continue
                img_name, cap = row[0].strip(), ",".join(row[1:]).strip()
                p = img_dir / img_name
                if p.exists() and cap:
                    records.append(CaptionRecord(img_name, str(p), cap))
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
                    records.append(CaptionRecord(img_name, str(p), cap))
    return records


def generate_demo_dataset(
    demo_dir: str | Path = "outputs/demo_data",
    num_images: int = 160,
    image_size: int = 64,
    seed: int = 42,
) -> List[CaptionRecord]:
    """Generate a clean synthetic shape-caption dataset for fast smoke tests."""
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

    # Draw at slightly higher resolution then resize nicely
    draw_size = max(image_size, 128)
    records: List[CaptionRecord] = []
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
            img = Image.new("RGB", (draw_size, draw_size), backgrounds[bg])
            draw = ImageDraw.Draw(img)
            r = int(draw_size * (0.14 if size_label == "small" else 0.23))
            cx_map = {
                "left": int(draw_size * 0.28),
                "center": int(draw_size * 0.50),
                "right": int(draw_size * 0.72),
            }
            cx = cx_map[pos]
            cy = int(draw_size * 0.50)
            rgb = colors[color]

            if shape == "circle":
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb)
            elif shape == "square":
                draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb)
            else:
                pts = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
                draw.polygon(pts, fill=rgb)
            img.save(img_path)

        caps = [
            f"a {size_label} {color} {shape} on the {pos} of a {bg} background",
            f"a {color} {shape} placed at the {pos} on {bg}",
        ]
        for cap in caps:
            records.append(CaptionRecord(img_name, str(img_path), cap))

    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "caption"])
        for rec in records:
            writer.writerow([rec.image_id, rec.caption])

    return records


def load_records(
    dataset_name: str = "auto",
    data_dir: str = "",
    auto_download: bool = True,
    max_samples: int = 0,
    demo_num_images: int = 160,
    image_size: int = 64,
    seed: int = 42,
) -> Tuple[List[CaptionRecord], str]:
    """Load Flickr8k (auto-detected / downloaded) or fallback synthetic demo dataset."""
    name = dataset_name.lower()

    if name == "demo":
        records = generate_demo_dataset(
            demo_dir="outputs/demo_data",
            num_images=demo_num_images,
            image_size=image_size,
            seed=seed,
        )
        return _limit_by_image(records, max_samples, seed), "demo"

    search_roots: List[Path] = []
    if data_dir:
        search_roots.append(Path(data_dir))
    search_roots.extend([Path("/kaggle/input"), Path("data"), Path("datasets")])

    cap_file = None
    img_dir = None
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
        records = _parse_flickr8k_captions(cap_file, img_dir)
        if not records:
            raise RuntimeError(f"Found {cap_file} but parsed 0 valid image-caption pairs.")
        return _limit_by_image(records, max_samples, seed), "flickr8k"

    if name == "flickr8k":
        raise FileNotFoundError(
            "Flickr8k dataset not found. Attach 'adityajn105/flickr8k' in Kaggle "
            "or pass --data-dir pointing to captions.txt and Images/."
        )

    print(
        "[Dataset] Flickr8k not found in /kaggle/input or ./data. "
        "Falling back to synthetic 'demo' dataset so you can run end-to-end immediately."
    )
    records = generate_demo_dataset(
        demo_dir="outputs/demo_data",
        num_images=demo_num_images,
        image_size=image_size,
        seed=seed,
    )
    return _limit_by_image(records, max_samples, seed), "demo"


def _limit_by_image(records: List[CaptionRecord], max_images: int, seed: int) -> List[CaptionRecord]:
    if max_images <= 0:
        return records
    by_img: Dict[str, List[CaptionRecord]] = defaultdict(list)
    for r in records:
        by_img[r.image_id].append(r)
    img_ids = sorted(by_img.keys())
    rng = random.Random(seed)
    rng.shuffle(img_ids)
    kept = set(img_ids[:max_images])
    return [r for r in records if r.image_id in kept]


def split_records_by_image(
    records: Sequence[CaptionRecord],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[CaptionRecord], List[CaptionRecord], List[CaptionRecord]]:
    """Split records strictly by image_id so no image leaks across splits."""
    by_img: Dict[str, List[CaptionRecord]] = defaultdict(list)
    for r in records:
        by_img[r.image_id].append(r)

    img_ids = sorted(by_img.keys())
    rng = random.Random(seed)
    rng.shuffle(img_ids)

    n = len(img_ids)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    n_train = max(1, n - n_val - n_test)

    train_ids = set(img_ids[:n_train])
    val_ids = set(img_ids[n_train : n_train + n_val])
    test_ids = set(img_ids[n_train + n_val :])

    return (
        [r for r in records if r.image_id in train_ids],
        [r for r in records if r.image_id in val_ids],
        [r for r in records if r.image_id in test_ids],
    )


def group_captions_by_image(records: Sequence[CaptionRecord]) -> Dict[str, List[CaptionRecord]]:
    grouped: Dict[str, List[CaptionRecord]] = defaultdict(list)
    for r in records:
        grouped[r.image_id].append(r)
    return dict(grouped)


def cache_resized_images(
    records: Sequence[CaptionRecord],
    cache_dir: str | Path,
    dataset_name: str,
    image_size: int,
) -> Dict[str, torch.Tensor]:
    """Cache resized RGB images as compact uint8 [3, H, W] tensors (~100 MB for all Flickr8k at 64x64)."""
    unique_items: Dict[str, str] = {r.image_id: r.image_path for r in records}
    items = sorted(unique_items.items(), key=lambda x: x[0])

    key_str = f"{dataset_name}|{image_size}|" + ",".join(k for k, _ in items)
    cache_hash = hashlib.md5(key_str.encode("utf-8")).hexdigest()[:12]
    cache_path = ensure_dir(cache_dir) / f"imgs_u8_{dataset_name}_{image_size}_{cache_hash}.pt"

    if cache_path.exists():
        print(f"[Cache] Loading cached images from {cache_path}")
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    print(f"[Cache] Loading & resizing {len(items)} unique images to {image_size}x{image_size}...")
    images: Dict[str, torch.Tensor] = {}
    for img_id, img_path in tqdm(items, desc="Caching images", leave=False):
        img = Image.open(img_path).convert("RGB").resize((image_size, image_size), Image.BICUBIC)
        arr = np.asarray(img, dtype=np.uint8)
        images[img_id] = torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()  # [3, H, W] uint8

    torch.save(images, cache_path)
    print(f"[Cache] Saved resized images to {cache_path}")
    return images


class CaptionDataset(Dataset):
    """Dataset returning tokenized captions (for Stage 1 Text Autoencoder)."""

    def __init__(self, records: Sequence[CaptionRecord], tokenizer: CaptionTokenizer):
        self.records = list(records)
        self.tokens = torch.tensor(
            [tokenizer.encode(r.caption, add_special_tokens=True, pad=True) for r in self.records],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.tokens[idx]


class PixelImageCaptionDataset(Dataset):
    """Dataset returning actual image tensors X in [-1, 1]^{3xHxW} and tokenized captions."""

    def __init__(
        self,
        records: Sequence[CaptionRecord],
        image_cache: Dict[str, torch.Tensor],
        tokenizer: CaptionTokenizer,
    ):
        self.records = list(records)
        self.image_cache = image_cache
        self.tokens = torch.tensor(
            [tokenizer.encode(r.caption, add_special_tokens=True, pad=True) for r in self.records],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_u8 = self.image_cache[rec.image_id]
        img = img_u8.float() / 255.0 * 2.0 - 1.0  # [-1, 1] float32 [3, H, W]
        return img, self.tokens[idx], rec.image_id, rec.caption
