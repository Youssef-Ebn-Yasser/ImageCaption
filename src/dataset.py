"""Dataset loading, Flickr8k auto-discovery, synthetic demo generation, and feature caching."""

from __future__ import annotations

import csv
import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from src.tokenizer import CaptionTokenizer
from src.utils import ensure_dir


@dataclass
class CaptionRecord:
    image_id: str
    image_path: str
    caption: str


def build_image_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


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
        # Search sibling or nested folders once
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
    image_size: int = 224,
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
            img = Image.new("RGB", (image_size, image_size), backgrounds[bg])
            draw = ImageDraw.Draw(img)
            r = int(image_size * (0.14 if size_label == "small" else 0.23))
            cx_map = {
                "left": int(image_size * 0.28),
                "center": int(image_size * 0.50),
                "right": int(image_size * 0.72),
            }
            cx = cx_map[pos]
            cy = int(image_size * 0.50)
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
    image_size: int = 224,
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
    search_roots.extend(
        [
            Path("/kaggle/input"),
            Path("data"),
            Path("datasets"),
        ]
    )

    cap_file = None
    img_dir = None
    for root in search_roots:
        cap_file, img_dir = _find_flickr8k_in_root(root)
        if cap_file is not None and img_dir is not None:
            break

    if (cap_file is None or img_dir is None) and auto_download and name in ("flickr8k", "auto"):
        # Attempt kagglehub download when running on Kaggle or when flickr8k is explicitly requested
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

    train_recs = [r for r in records if r.image_id in train_ids]
    val_recs = [r for r in records if r.image_id in val_ids]
    test_recs = [r for r in records if r.image_id in test_ids]
    return train_recs, val_recs, test_recs


def group_captions_by_image(records: Sequence[CaptionRecord]) -> Dict[str, List[CaptionRecord]]:
    grouped: Dict[str, List[CaptionRecord]] = defaultdict(list)
    for r in records:
        grouped[r.image_id].append(r)
    return dict(grouped)


class _UniqueImageDataset(Dataset):
    def __init__(self, items: List[Tuple[str, str]], transform: transforms.Compose):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img_id, img_path = self.items[idx]
        img = Image.open(img_path).convert("RGB")
        return img_id, self.transform(img)


def extract_and_cache_image_features(
    records: Sequence[CaptionRecord],
    backbone: torch.nn.Module,
    cache_dir: str | Path,
    backbone_name: str,
    dataset_name: str,
    image_size: int,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 2,
) -> Dict[str, torch.Tensor]:
    """Extract and cache frozen CNN features per unique image for ultra-fast VAE epochs."""
    unique_items: Dict[str, str] = {}
    for r in records:
        unique_items[r.image_id] = r.image_path
    items = sorted(unique_items.items(), key=lambda x: x[0])

    # Include hash of image IDs so cache invalidates if subset changes
    key_str = f"{dataset_name}|{backbone_name}|{image_size}|" + ",".join(k for k, _ in items)
    cache_hash = hashlib.md5(key_str.encode("utf-8")).hexdigest()[:12]
    cache_path = ensure_dir(cache_dir) / f"img_feats_{dataset_name}_{backbone_name}_{cache_hash}.pt"

    if cache_path.exists():
        print(f"[Cache] Loading cached image features from {cache_path}")
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    print(f"[Cache] Extracting features for {len(items)} unique images using {backbone_name}...")
    transform = build_image_transform(image_size)
    ds = _UniqueImageDataset(items, transform)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    )

    backbone = backbone.to(device)
    backbone.eval()
    features: Dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for img_ids, imgs in tqdm(loader, desc="Extracting image features", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            feats = backbone(imgs).cpu()
            for img_id, feat in zip(img_ids, feats):
                features[img_id] = feat

    torch.save(features, cache_path)
    print(f"[Cache] Saved image features to {cache_path}")
    return features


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


class ImageCaptionFeatureDataset(Dataset):
    """Dataset returning (raw_image_feature, caption_token_ids, image_id, caption_str)."""

    def __init__(
        self,
        records: Sequence[CaptionRecord],
        image_features: Dict[str, torch.Tensor],
        tokenizer: CaptionTokenizer,
    ):
        self.records = list(records)
        self.image_features = image_features
        self.tokens = torch.tensor(
            [tokenizer.encode(r.caption, add_special_tokens=True, pad=True) for r in self.records],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        return (
            self.image_features[rec.image_id],
            self.tokens[idx],
            rec.image_id,
            rec.caption,
        )
