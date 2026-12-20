"""Dataset loading with Karpathy splits (Flickr8k, Flickr30k, MS-COCO), demo fallback, and augmentation.

Train-time augmentation is applied to X BEFORE building Y_target = X + alpha * E_img so the
pair stays 100% consistent! Evaluation never applies augmentation.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision import transforms

from src.tokenizer import CaptionTokenizer
from src.utils import ensure_dir


def build_train_augmentation(image_height: int = 378, image_width: int = 500) -> transforms.Compose:
    """Consistent train-time augmentation applied to X before Y_target = X + alpha*E_img."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                size=(image_height, image_width),
                scale=(0.7, 1.0),
                ratio=(image_width / image_height * 0.85, image_width / image_height * 1.15),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.04),
        ]
    )


def load_image_tensor(
    image_path: str | Path,
    image_height: int = 378,
    image_width: int = 500,
    augment: Optional[transforms.Compose] = None,
) -> torch.Tensor:
    """Load an RGB image as [3, H, W] (default 3x378x500), scaled strictly to [-1, 1]."""
    img = Image.open(image_path).convert("RGB")
    if augment is not None:
        img = augment(img)
    else:
        img = img.resize((image_width, image_height), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor * 2.0 - 1.0


def _normalize_caption_count(caps: List[str], num_captions: int) -> List[str]:
    if not caps:
        return [""] * num_captions
    if len(caps) >= num_captions:
        return caps[:num_captions]
    out = list(caps)
    while len(out) < num_captions:
        out.append(caps[len(out) % len(caps)])
    return out


def _find_karpathy_json(dataset_name: str, search_roots: Sequence[Path], explicit: str = "") -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    names_map = {
        "flickr8k": ["dataset_flickr8k.json", "karpathy_flickr8k.json"],
        "flickr30k": ["dataset_flickr30k.json", "karpathy_flickr30k.json"],
        "coco": ["dataset_coco.json", "karpathy_coco.json", "caption_datasets.json"],
    }
    candidates = names_map.get(dataset_name, [])
    for root in search_roots:
        if not root.exists():
            continue
        for cname in candidates:
            matches = list(root.rglob(cname))
            if matches:
                return matches[0]
    return None


def _parse_karpathy_json(
    json_path: Path,
    search_roots: Sequence[Path],
    dataset_name: str,
    num_captions: int = 5,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Parse standard Karpathy JSON split (Flickr8k 6k/1k/1k, Flickr30k 29k/1k/1k, COCO 113k/5k/5k)."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    images = data.get("images", [])

    # Index image directories once for fast lookup
    img_dirs: List[Path] = []
    candidate_bases = [json_path.parent] + list(search_roots)
    sub_names = (
        "Images", "images", "Flicker8k_Dataset", "Flickr8k_Dataset",
        "flickr30k_images", "flickr30k-images", "train2014", "val2014", "",
    )
    seen_dirs = set()
    for base in candidate_bases:
        if not base.exists():
            continue
        for sub in sub_names:
            d = (base / sub) if sub else base
            if d.is_dir() and d.resolve() not in seen_dirs:
                seen_dirs.add(d.resolve())
                img_dirs.append(d)

    def _resolve_image(entry: Dict) -> Optional[Path]:
        filename = entry.get("filename", "")
        filepath = entry.get("filepath", "")
        # Try filepath/filename first (standard COCO Karpathy format)
        for base in candidate_bases:
            if not base.exists():
                continue
            if filepath:
                p = base / filepath / filename
                if p.exists():
                    return p
            p2 = base / filename
            if p2.exists():
                return p2
        for d in img_dirs:
            p = d / filename
            if p.exists():
                return p
        return None

    train_items: List[Dict] = []
    val_items: List[Dict] = []
    test_items: List[Dict] = []

    for entry in images:
        img_path = _resolve_image(entry)
        if img_path is None:
            continue
        sentences = [s["raw"].strip() for s in entry.get("sentences", []) if s.get("raw", "").strip()]
        if not sentences:
            continue
        item = {
            "image_id": str(entry.get("filename") or entry.get("cocoid") or entry.get("imgid")),
            "image_path": str(img_path),
            "captions": _normalize_caption_count(sentences, num_captions),
        }
        split = entry.get("split", "train").lower()
        # Standard Karpathy protocol merges 'restval' into 'train' for MS-COCO (113,287 train)
        if split in ("train", "restval"):
            train_items.append(item)
        elif split == "val":
            val_items.append(item)
        elif split == "test":
            test_items.append(item)

    print(
        f"[Karpathy] {dataset_name} loaded from {json_path}: "
        f"train={len(train_items)}, val={len(val_items)}, test={len(test_items)}",
        flush=True,
    )
    return train_items, val_items, test_items


def _find_flickr_captions(root: Path, dataset_name: str) -> Tuple[Optional[Path], Optional[Path]]:
    if not root.exists():
        return None, None
    if dataset_name == "flickr30k":
        cap_cands = list(root.rglob("results.csv")) + list(root.rglob("results_20130124.token")) + list(root.rglob("captions.txt"))
        dir_names = ("flickr30k_images", "flickr30k-images", "Images", "images")
    else:
        cap_cands = list(root.rglob("captions.txt")) + list(root.rglob("Flickr8k.token.txt"))
        dir_names = ("Images", "images", "Flicker8k_Dataset", "Flickr8k_Dataset")

    for cap_file in cap_cands:
        parent = cap_file.parent
        for img_dir_name in dir_names:
            cand_dir = parent / img_dir_name
            if cand_dir.is_dir():
                return cap_file, cand_dir
        for cand_dir in parent.rglob("*"):
            if cand_dir.is_dir() and any(cand_dir.glob("*.jpg")):
                return cap_file, cand_dir
    return None, None


def _parse_flickr_grouped(cap_file: Path, img_dir: Path, num_captions: int = 5) -> List[Dict]:
    by_img: Dict[str, List[str]] = defaultdict(list)
    paths: Dict[str, str] = {}

    if cap_file.name.lower() == "results.csv":
        with cap_file.open("r", encoding="utf-8", errors="ignore") as f:
            header = f.readline()
            for line in f:
                parts = line.strip().split("|")
                if len(parts) < 3:
                    continue
                img_name, cap = parts[0].strip(), "|".join(parts[2:]).strip()
                p = img_dir / img_name
                if p.exists() and cap:
                    paths[img_name] = str(p)
                    by_img[img_name].append(cap)
    elif cap_file.name.lower() == "captions.txt":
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

    return [
        {"image_id": k, "image_path": paths[k], "captions": _normalize_caption_count(by_img[k], num_captions)}
        for k in sorted(by_img.keys())
    ]


def _try_fetch_karpathy_json(dataset_name: str, cache_dir: Path) -> Optional[Path]:
    """Attempt to download official Karpathy split JSON from standard mirror if missing."""
    import urllib.request

    # Standard Karpathy split filenames inside cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip
    target_map = {
        "flickr8k": "dataset_flickr8k.json",
        "flickr30k": "dataset_flickr30k.json",
        "coco": "dataset_coco.json",
    }
    fname = target_map.get(dataset_name)
    if not fname:
        return None
    out_path = ensure_dir(cache_dir) / fname
    if out_path.exists():
        return out_path
    try:
        import io
        import zipfile

        url = "https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip"
        print(f"[Karpathy] Downloading standard Karpathy splits ({fname})...", flush=True)
        with urllib.request.urlopen(url, timeout=30) as resp:
            zbytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            for member in zf.namelist():
                if member.endswith(fname):
                    out_path.write_bytes(zf.read(member))
                    print(f"[Karpathy] Saved {out_path}", flush=True)
                    return out_path
    except Exception as exc:
        print(f"[Karpathy] Could not fetch Karpathy JSON ({exc}).", flush=True)
    return None


def _try_official_flickr8k_txt_splits(
    grouped: List[Dict], search_roots: Sequence[Path]
) -> Optional[Tuple[List[Dict], List[Dict], List[Dict]]]:
    """Support official Flickr_8k.trainImages.txt / devImages.txt / testImages.txt (6000/1000/1000)."""
    for root in search_roots:
        if not root.exists():
            continue
        tr_matches = list(root.rglob("Flickr_8k.trainImages.txt"))
        va_matches = list(root.rglob("Flickr_8k.devImages.txt"))
        te_matches = list(root.rglob("Flickr_8k.testImages.txt"))
        if tr_matches and va_matches and te_matches:
            def _read_set(p: Path):
                return {ln.strip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()}
            tr_ids, va_ids, te_ids = _read_set(tr_matches[0]), _read_set(va_matches[0]), _read_set(te_matches[0])
            tr = [x for x in grouped if x["image_id"] in tr_ids]
            va = [x for x in grouped if x["image_id"] in va_ids]
            te = [x for x in grouped if x["image_id"] in te_ids]
            if tr and va and te:
                print(
                    f"[Karpathy/Official] Flickr8k txt splits: train={len(tr)}, val={len(va)}, test={len(te)}",
                    flush=True,
                )
                return tr, va, te
    return None


def generate_demo_dataset(
    demo_dir: str | Path = "outputs/demo_data",
    num_images: int = 80,
    image_height: int = 378,
    image_width: int = 500,
    num_captions: int = 5,
    seed: int = 42,
) -> List[Dict]:
    rng = random.Random(seed)
    root = ensure_dir(demo_dir)
    img_dir = ensure_dir(root / "images")
    manifest = root / "captions.csv"

    colors = {"red": (220, 60, 60), "green": (50, 180, 90), "blue": (60, 110, 220), "yellow": (235, 200, 45), "purple": (150, 75, 195)}
    backgrounds = {"white": (245, 245, 245), "black": (28, 30, 36), "gray": (160, 165, 175)}
    shapes = ["circle", "square", "triangle"]
    positions = ["left", "center", "right"]

    grouped: List[Dict] = []
    for i in range(num_images):
        color = rng.choice(list(colors.keys()))
        bg = rng.choice(list(backgrounds.keys()))
        shape = rng.choice(shapes)
        pos = rng.choice(positions)
        size_label = rng.choice(["small", "large"])

        img_name = f"demo_{i:04d}.png"
        img_path = img_dir / img_name
        if not img_path.exists():
            img = Image.new("RGB", (image_width, image_height), backgrounds[bg])
            draw = ImageDraw.Draw(img)
            r = int(min(image_height, image_width) * (0.14 if size_label == "small" else 0.23))
            cx = {"left": int(image_width * 0.25), "center": int(image_width * 0.50), "right": int(image_width * 0.75)}[pos]
            cy = int(image_height * 0.50)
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
        grouped.append({"image_id": img_name, "image_path": str(img_path), "captions": _normalize_caption_count(caps, num_captions)})

    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "caption"])
        for item in grouped:
            for cap in item["captions"]:
                writer.writerow([item["image_id"], cap])
    return grouped


def _limit_split(items: List[Dict], max_samples: int, seed: int) -> List[Dict]:
    if max_samples <= 0 or max_samples >= len(items):
        return items
    copy_items = list(items)
    rng = random.Random(seed)
    rng.shuffle(copy_items)
    return sorted(copy_items[:max_samples], key=lambda x: x["image_id"])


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


def load_dataset_splits(
    dataset_name: str = "auto",
    data_dir: str = "",
    split_mode: str = "karpathy",
    karpathy_json: str = "",
    auto_download: bool = True,
    max_samples: int = 0,
    demo_num_images: int = 80,
    image_height: int = 378,
    image_width: int = 500,
    num_captions: int = 5,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    cache_dir: str = "outputs/cache",
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict], str]:
    """Load (train, val, test, resolved_name) with Karpathy splits for Flickr8k/Flickr30k/COCO."""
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
        grouped = _limit_split(grouped, max_samples, seed)
        tr, va, te = split_grouped_dataset(grouped, val_ratio, test_ratio, seed)
        return tr, va, te, "demo"

    search_roots: List[Path] = []
    if data_dir:
        search_roots.append(Path(data_dir))
    search_roots.extend([Path("/kaggle/input"), Path("data"), Path("datasets"), Path(cache_dir)])

    # Auto-detect dataset if name == "auto"
    if name == "auto":
        kaggle_in = Path("/kaggle/input")
        if _find_karpathy_json("coco", [p for p in search_roots if p != Path(cache_dir)], karpathy_json):
            name = "coco"
        elif kaggle_in.exists() and any("flickr30k" in str(p).lower() for p in kaggle_in.rglob("*.csv")):
            name = "flickr30k"
        elif kaggle_in.exists() and any("flickr30k" in str(p).lower() for p in kaggle_in.rglob("*.token")):
            name = "flickr30k"
        else:
            name = "flickr8k"

    # Try Karpathy JSON directly for flickr8k / flickr30k / coco
    if split_mode.lower() == "karpathy":
        k_json = _find_karpathy_json(name, search_roots, karpathy_json)
        if k_json is None and auto_download and name in ("flickr8k", "flickr30k", "coco"):
            k_json = _try_fetch_karpathy_json(name, Path(cache_dir))
        if k_json is not None:
            tr, va, te = _parse_karpathy_json(k_json, search_roots, name, num_captions=num_captions)
            if tr and va and te:
                if max_samples > 0:
                    tr = _limit_split(tr, max_samples, seed)
                    va = _limit_split(va, max(10, max_samples // 5), seed)
                    te = _limit_split(te, max(10, max_samples // 5), seed)
                return tr, va, te, name

    if name == "coco":
        raise FileNotFoundError(
            "MS-COCO Karpathy dataset not found. Provide dataset_coco.json and train2014/val2014 via --data-dir / --karpathy-json."
        )

    # Fallback caption+image parser for Flickr8k / Flickr30k
    cap_file = img_dir = None
    for root in search_roots:
        cap_file, img_dir = _find_flickr_captions(root, name)
        if cap_file is not None and img_dir is not None:
            break

    if (cap_file is None or img_dir is None) and auto_download and name == "flickr8k":
        if Path("/kaggle").exists() or dataset_name.lower() == "flickr8k":
            try:
                import kagglehub

                print("[Dataset] Downloading adityajn105/flickr8k via kagglehub...", flush=True)
                dl_path = Path(kagglehub.dataset_download("adityajn105/flickr8k"))
                cap_file, img_dir = _find_flickr_captions(dl_path, "flickr8k")
            except Exception as exc:
                print(f"[Dataset] kagglehub download skipped/failed: {exc}", flush=True)

    if cap_file is not None and img_dir is not None:
        print(f"[Dataset] Found {name} captions: {cap_file} | images: {img_dir}", flush=True)
        grouped = _parse_flickr_grouped(cap_file, img_dir, num_captions=num_captions)
        if name == "flickr8k" and split_mode.lower() == "karpathy":
            official = _try_official_flickr8k_txt_splits(grouped, search_roots)
            if official is not None:
                tr, va, te = official
                if max_samples > 0:
                    tr = _limit_split(tr, max_samples, seed)
                return tr, va, te, name
        # Deterministic 6000/1000/1000 size fallback for Flickr8k when no split file exists
        grouped = _limit_split(grouped, max_samples, seed)
        if name == "flickr8k" and split_mode.lower() == "karpathy" and len(grouped) >= 8000:
            items = list(grouped)
            random.Random(42).shuffle(items)
            print("[Dataset] Karpathy JSON unavailable; using fixed 6000/1000/1000 seed-42 split.", flush=True)
            return items[:6000], items[6000:7000], items[7000:8000], name
        tr, va, te = split_grouped_dataset(grouped, val_ratio, test_ratio, seed)
        return tr, va, te, name

    if dataset_name.lower() in ("flickr8k", "flickr30k"):
        raise FileNotFoundError(f"Dataset '{dataset_name}' not found. Attach it or pass --data-dir.")

    print("[Dataset] No benchmark dataset found; falling back to synthetic 'demo' dataset.", flush=True)
    grouped = generate_demo_dataset(
        demo_dir="outputs/demo_data",
        num_images=demo_num_images,
        image_height=image_height,
        image_width=image_width,
        num_captions=num_captions,
        seed=seed,
    )
    grouped = _limit_split(grouped, max_samples, seed)
    tr, va, te = split_grouped_dataset(grouped, val_ratio, test_ratio, seed)
    return tr, va, te, "demo"


class BertCaptionDataset(Dataset):
    """Dataset of (bert_768_embedding, caption_token_ids) for Stage 1 Text Decoder."""

    def __init__(self, grouped: Sequence[Dict], bert_embs: Dict[str, torch.Tensor], tokenizer: CaptionTokenizer):
        self.embs: List[torch.Tensor] = []
        self.tokens: List[List[int]] = []
        for item in grouped:
            img_embs = bert_embs[item["image_id"]]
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
    """Lazy dataset returning (augmented X [3, 378, 500], bert_embs [5, 768], tokens [5, L], image_id)."""

    def __init__(
        self,
        grouped: Sequence[Dict],
        bert_embs: Dict[str, torch.Tensor],
        tokenizer: Optional[CaptionTokenizer] = None,
        image_height: int = 378,
        image_width: int = 500,
        augment: bool = False,
    ):
        self.grouped = list(grouped)
        self.bert_embs = bert_embs
        self.tokenizer = tokenizer
        self.image_height = image_height
        self.image_width = image_width
        self.transform = build_train_augmentation(image_height, image_width) if augment else None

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
        x_img = load_image_tensor(item["image_path"], self.image_height, self.image_width, augment=self.transform)
        e_bert = self.bert_embs[item["image_id"]]
        if self.tokenizer is not None:
            return x_img, e_bert, self.tok_map[item["image_id"]], item["image_id"]
        return x_img, e_bert, item["image_id"]
