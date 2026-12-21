"""Configuration loading and validation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List

import yaml


@dataclass
class DatasetConfig:
    name: str = "auto"
    data_dir: str = ""
    split_mode: str = "karpathy"
    karpathy_json: str = ""
    auto_download: bool = True
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    max_samples: int = 0
    demo_num_images: int = 80
    image_height: int = 378
    image_width: int = 500
    num_captions: int = 5
    min_word_freq: int = 2
    max_caption_len: int = 30
    cache_dir: str = "outputs/cache"


@dataclass
class TextEncoderConfig:
    model_name: str = "bert-base-uncased"
    embed_dim: int = 768
    repeat_count: int = 147
    center_embeddings: bool = True
    batch_size: int = 128
    max_length: int = 48


@dataclass
class ModelConfig:
    decoder_mode: str = "retrieval"
    arch: str = "residual"
    backbone: str = "clip_vit_l14"
    pretrained_encoder: bool = True
    use_slot_decoder: bool = True
    slot_num_layers: int = 2
    slot_num_heads: int = 8
    slot_dim: int = 768
    set_matching: bool = True
    embed_scale: float = 0.5
    residual_alpha: float = 1.0
    latent_dim: int = 512
    base_channels: int = 32
    word_embed_dim: int = 384
    text_hidden_dim: int = 768
    text_num_layers: int = 2
    use_skip_connection: bool = False
    dropout: float = 0.25


@dataclass
class TextDecoderConfig:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1.2e-3
    weight_decay: float = 1.0e-4
    label_smoothing: float = 0.05


@dataclass
class VAEConfig:
    epochs: int = 15
    batch_size: int = 32
    grad_accum_steps: int = 1
    lr: float = 3.0e-4
    backbone_lr: float = 1.0e-5
    layer_lr_decay: float = 0.85
    freeze_backbone_epochs: int = 3
    weight_decay: float = 0.05
    recon_weight: float = 1.5
    cosine_weight: float = 8.0
    contrastive_weight: float = 1.0
    contrastive_temp: float = 0.07
    use_memory_queue: bool = True
    queue_size: int = 4096
    caption_ce_weight: float = 0.8
    kl_weight: float = 0.0005
    kl_warmup_epochs: int = 5
    use_augmentation: bool = True
    use_ema: bool = True
    ema_decay: float = 0.999
    noise_aug_std: float = 0.0
    use_amp: bool = True


@dataclass
class Stage3Config:
    enabled: bool = True
    epochs: int = 6
    lr: float = 2.0e-4
    mix_ratio: float = 0.5
    joint_epochs: int = 2
    joint_lr: float = 1.0e-5


@dataclass
class RuntimeConfig:
    seed: int = 42
    num_workers: int = 2
    device: str = "auto"
    output_dir: str = "outputs"
    num_vis_samples: int = 6
    beam_size: int = 5
    length_penalty: float = 0.7
    tune_length_penalty: bool = True
    length_penalty_grid: List[float] = field(default_factory=lambda: [0.5, 0.7, 1.0, 1.2])
    use_reranking: bool = True
    rerank_top_n: int = 5
    use_mbr: bool = True
    use_pycocoevalcap: bool = True


@dataclass
class ProjectConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    text_encoder: TextEncoderConfig = field(default_factory=TextEncoderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    text_decoder: TextDecoderConfig = field(default_factory=TextDecoderConfig)
    vae: VAEConfig = field(default_factory=VAEConfig)
    stage3: Stage3Config = field(default_factory=Stage3Config)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": vars(self.dataset),
            "text_encoder": vars(self.text_encoder),
            "model": vars(self.model),
            "text_decoder": vars(self.text_decoder),
            "vae": vars(self.vae),
            "stage3": vars(self.stage3),
            "runtime": vars(self.runtime),
        }


def _update_dataclass(obj: Any, data: Dict[str, Any]) -> None:
    valid_fields = {f.name for f in fields(obj)}
    for key, value in data.items():
        if key not in valid_fields:
            raise ValueError(f"Unknown config key '{key}' in section '{type(obj).__name__}'")
        setattr(obj, key, value)


def load_config(path: str | Path | None = None) -> ProjectConfig:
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
        "text_encoder": cfg.text_encoder,
        "model": cfg.model,
        "text_decoder": cfg.text_decoder,
        "vae": cfg.vae,
        "stage3": cfg.stage3,
        "runtime": cfg.runtime,
    }
    for section_name, section_obj in section_map.items():
        if section_name in raw and isinstance(raw[section_name], dict):
            _update_dataclass(section_obj, raw[section_name])

    total_pixels = 3 * cfg.dataset.image_height * cfg.dataset.image_width
    packed_len = cfg.dataset.num_captions * cfg.text_encoder.embed_dim * cfg.text_encoder.repeat_count
    if packed_len > total_pixels:
        raise ValueError(
            f"Packed embedding size ({cfg.dataset.num_captions} * {cfg.text_encoder.embed_dim} * "
            f"{cfg.text_encoder.repeat_count} = {packed_len}) exceeds 3 * {cfg.dataset.image_height} * "
            f"{cfg.dataset.image_width} = {total_pixels} elements!"
        )
    return cfg
