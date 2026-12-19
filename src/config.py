"""Configuration loading and validation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class DatasetConfig:
    name: str = "auto"
    data_dir: str = ""
    auto_download: bool = True
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    max_samples: int = 0
    demo_num_images: int = 160
    image_size: int = 64
    min_word_freq: int = 2
    max_caption_len: int = 30
    cache_dir: str = "outputs/cache"


@dataclass
class ModelConfig:
    grid_size: int = 16
    embed_scale: float = 0.5
    residual_alpha: float = 1.0
    latent_dim: int = 512
    base_channels: int = 64
    word_embed_dim: int = 256
    text_hidden_dim: int = 512
    use_skip_connection: bool = False
    dropout: float = 0.2
    text_token_dropout: float = 0.1

    @property
    def embed_dim(self) -> int:
        return 3 * self.grid_size * self.grid_size


@dataclass
class TextAEConfig:
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1.5e-3
    weight_decay: float = 1.0e-4


@dataclass
class VAEConfig:
    epochs: int = 40
    batch_size: int = 64
    lr: float = 5.0e-4
    weight_decay: float = 1.0e-4
    recon_weight: float = 10.0
    cosine_weight: float = 5.0
    kl_weight: float = 0.0002
    kl_warmup_epochs: int = 10
    caption_ce_weight: float = 0.5
    finetune_text_decoder: bool = True
    text_decoder_lr_scale: float = 0.2


@dataclass
class RuntimeConfig:
    seed: int = 42
    num_workers: int = 2
    device: str = "auto"
    output_dir: str = "outputs"
    num_vis_samples: int = 8
    num_diverse_samples: int = 3
    sample_temperature: float = 0.8


@dataclass
class ProjectConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    text_ae: TextAEConfig = field(default_factory=TextAEConfig)
    vae: VAEConfig = field(default_factory=VAEConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def to_dict(self) -> Dict[str, Any]:
        model_dict = vars(self.model).copy()
        model_dict["embed_dim"] = self.model.embed_dim
        return {
            "dataset": vars(self.dataset),
            "model": model_dict,
            "text_ae": vars(self.text_ae),
            "vae": vars(self.vae),
            "runtime": vars(self.runtime),
        }


def _update_dataclass(obj: Any, data: Dict[str, Any]) -> None:
    valid_fields = {f.name for f in fields(obj)}
    for key, value in data.items():
        if key not in valid_fields:
            raise ValueError(f"Unknown config key '{key}' in section '{type(obj).__name__}'")
        setattr(obj, key, value)


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """Load YAML configuration into a typed ProjectConfig object."""
    cfg = ProjectConfig()
    if path is None:
        return cfg

    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section_map = {
        "dataset": cfg.dataset,
        "model": cfg.model,
        "text_ae": cfg.text_ae,
        "vae": cfg.vae,
        "runtime": cfg.runtime,
    }
    for section_name, section_obj in section_map.items():
        if section_name in raw and isinstance(raw[section_name], dict):
            _update_dataclass(section_obj, raw[section_name])

    if cfg.dataset.image_size % cfg.model.grid_size != 0:
        raise ValueError(
            f"dataset.image_size ({cfg.dataset.image_size}) must be divisible by "
            f"model.grid_size ({cfg.model.grid_size})"
        )
    if cfg.dataset.image_size % 16 != 0:
        raise ValueError(
            f"dataset.image_size ({cfg.dataset.image_size}) must be divisible by 16 "
            "for the 4-stage Conv-VAE encoder/decoder."
        )

    return cfg
