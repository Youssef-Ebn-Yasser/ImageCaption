"""Models for 3x378x500 Element-Wise Additive/Subtractive VAE with HuggingFace BERT (v3).

Architectures (all keep exact X [3,378,500] input!):
  1. arch="residual" (default, novel method):
       - Encoder: "clip_vit_l14" (HF CLIPVisionModel, resizes internally to 336),
                  "dinov2_b"     (HF DINOv2-base, resizes internally to 224),
                  "resnet50" / "resnet18" (native 378x500 patch map).
       - Decoder: use_slot_decoder=True -> 5 learned slot queries + 2-layer nn.TransformerDecoder
                  cross-attending to patch tokens, conditioned on VAE latent z.
                  use_slot_decoder=False -> MLP residual head (ablation).
       - Packs 5x768 output R times into E_img [3,378,500] and emits Y_hat = X + alpha * E_img.
       - Reverse process: E_hat = (Y_hat - X) / alpha -> avg R repeats -> [5, 768] -> TextDecoder.
  2. arch="direct" (ablation 8c — no add/subtract):
       - Identical encoder + decoder, emits [5, 768] directly without packing/adding/subtracting.
  3. arch="pixel_conv" (ablation 8b — pure image-to-image Conv-VAE):
       - Conv2d encoder + Upsample/Conv2d decoder (optional U-Net skips via --use-skip).
"""

from __future__ import annotations

import copy
import itertools
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _build_all_permutations(k: int) -> torch.Tensor:
    return torch.tensor(list(itertools.permutations(range(k))), dtype=torch.long)


def match_caption_set(
    e_hat_unit: torch.Tensor,
    e_gt_unit: torch.Tensor,
    return_order: bool = False,
):
    """Exact optimal assignment (120 perms for K=5) over the K unordered caption slots."""
    B, K, D = e_hat_unit.shape
    if K <= 1 or K > 6:
        if return_order:
            default_order = torch.arange(K, device=e_hat_unit.device).unsqueeze(0).expand(B, K)
            return e_gt_unit, default_order
        return e_gt_unit
    with torch.no_grad():
        perms = _build_all_permutations(K).to(e_hat_unit.device)  # [P, K]
        sim = torch.bmm(e_hat_unit.float(), e_gt_unit.float().transpose(1, 2))
        slot_idx = torch.arange(K, device=e_hat_unit.device).unsqueeze(0).expand(perms.shape[0], K)
        perm_scores = sim[:, slot_idx, perms].sum(dim=-1)
        best_p = perm_scores.argmax(dim=-1)
        best_order = perms[best_p]
    gather_idx = best_order.unsqueeze(-1).expand(B, K, D)
    matched = torch.gather(e_gt_unit, dim=1, index=gather_idx)
    if return_order:
        return matched, best_order
    return matched


class ModelEMA:
    """Exponential Moving Average of model weights (stored on CPU to save GPU VRAM!)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.num_updates = 0
        self.ema = copy.deepcopy(model).cpu().eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach().cpu()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.to(v.dtype), alpha=1.0 - d)
            else:
                v.copy_(src)

    def state_dict(self) -> Dict:
        return self.ema.state_dict()

    def load_state_dict(self, state_dict: Dict) -> None:
        self.ema.load_state_dict({k: v.cpu() for k, v in state_dict.items()})


class EmbeddingMemoryQueue:
    """FIFO memory queue of past L2-normalized ground-truth embeddings for InfoNCE."""

    def __init__(self, dim: int = 768, queue_size: int = 4096, device: torch.device | str = "cpu"):
        self.dim = dim
        self.queue_size = queue_size
        self.queue = torch.empty(0, dim, device=device, dtype=torch.float32)

    @torch.no_grad()
    def enqueue(self, keys: torch.Tensor) -> None:
        keys = F.normalize(keys.detach().float(), p=2, dim=-1)
        if keys.device != self.queue.device:
            keys = keys.to(self.queue.device)
        combined = torch.cat([keys, self.queue], dim=0)
        self.queue = combined[: self.queue_size].contiguous()

    def get(self) -> torch.Tensor:
        return self.queue


class PatchTokenVisionEncoder(nn.Module):
    """Unified vision encoder returning (patch_tokens [B, N, C], pooled [B, C]).

    Always receives X in [-1, 1]^{B x 3 x 378 x 500}. Internally resizes & normalizes X
    ONLY inside the backbone so X itself stays untouched at 378x500 for add/subtract!
    """

    def __init__(self, backbone_name: str = "clip_vit_l14", pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.internal_size: Optional[int] = None
        self.num_layers = 1

        if self.backbone_name == "clip_vit_l14":
            from transformers import CLIPVisionConfig, CLIPVisionModel

            mean = [0.48145466, 0.4578275, 0.40821073]
            std = [0.26862954, 0.26130258, 0.27577711]
            self.internal_size = 336
            if pretrained:
                try:
                    self.backbone = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14-336")
                    self.internal_size = int(self.backbone.config.image_size)
                except Exception as exc:
                    print(f"[Encoder] 336px CLIP fallback ({exc}); trying 224px CLIP-ViT-L/14.", flush=True)
                    try:
                        self.backbone = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14")
                        self.internal_size = int(self.backbone.config.image_size)
                    except Exception as exc2:
                        print(f"[Encoder] Offline CLIP fallback ({exc2}); using tiny CLIP config.", flush=True)
                        cfg = CLIPVisionConfig(
                            hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                            num_attention_heads=4, image_size=224, patch_size=32,
                        )
                        self.backbone = CLIPVisionModel(cfg)
                        self.internal_size = 224
            else:
                cfg = CLIPVisionConfig(
                    hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                    num_attention_heads=4, image_size=224, patch_size=32,
                )
                self.backbone = CLIPVisionModel(cfg)
                self.internal_size = 224
            self.feat_dim = int(self.backbone.config.hidden_size)
            self.num_layers = int(self.backbone.config.num_hidden_layers)
            if hasattr(self.backbone, "gradient_checkpointing_enable"):
                self.backbone.gradient_checkpointing_enable()

        elif self.backbone_name == "dinov2_b":
            from transformers import AutoConfig, AutoModel, Dinov2Config, Dinov2Model

            mean = [0.485, 0.456, 0.406]
            std = [0.229, 0.224, 0.225]
            self.internal_size = 224
            if pretrained:
                try:
                    self.backbone = AutoModel.from_pretrained("facebook/dinov2-base")
                    self.internal_size = int(getattr(self.backbone.config, "image_size", 224))
                    # DINOv2-base supports 224 cleanly (14*16=224 -> 256 patches)
                    if self.internal_size > 224:
                        self.internal_size = 224
                except Exception as exc:
                    print(f"[Encoder] Offline DINOv2 fallback ({exc}); using tiny DINOv2 config.", flush=True)
                    cfg = Dinov2Config(
                        hidden_size=256, num_hidden_layers=2, num_attention_heads=4,
                        image_size=224, patch_size=14,
                    )
                    self.backbone = Dinov2Model(cfg)
                    self.internal_size = 224
            else:
                cfg = Dinov2Config(
                    hidden_size=256, num_hidden_layers=2, num_attention_heads=4,
                    image_size=224, patch_size=14,
                )
                self.backbone = Dinov2Model(cfg)
                self.internal_size = 224
            self.feat_dim = int(self.backbone.config.hidden_size)
            self.num_layers = int(self.backbone.config.num_hidden_layers)
            if hasattr(self.backbone, "gradient_checkpointing_enable"):
                self.backbone.gradient_checkpointing_enable()

        elif self.backbone_name in ("resnet50", "resnet18"):
            mean = [0.485, 0.456, 0.406]
            std = [0.229, 0.224, 0.225]
            self.internal_size = None  # Native 378x500!
            builder = models.resnet50 if self.backbone_name == "resnet50" else models.resnet18
            w_enum = models.ResNet50_Weights.DEFAULT if self.backbone_name == "resnet50" else models.ResNet18_Weights.DEFAULT
            try:
                net = builder(weights=(w_enum if pretrained else None))
            except Exception as exc:
                print(f"[Encoder] Pretrained {self.backbone_name} fallback ({exc}); random init.", flush=True)
                net = builder(weights=None)
            self.feat_dim = int(net.fc.in_features)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
            self.layer1 = net.layer1
            self.layer2 = net.layer2
            self.layer3 = net.layer3
            self.layer4 = net.layer4
            self.backbone = nn.ModuleList([self.stem, self.layer1, self.layer2, self.layer3, self.layer4])
            self.num_layers = 4
        else:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. "
                "Choose 'clip_vit_l14', 'dinov2_b', 'resnet50', or 'resnet18'."
            )

        self.register_buffer("norm_mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("norm_std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def _preprocess(self, x_img: torch.Tensor) -> torch.Tensor:
        # X is [-1, 1]; convert to [0, 1], resize internally if ViT, then normalize.
        x = (x_img + 1.0) * 0.5
        if self.internal_size is not None and (x.shape[-2] != self.internal_size or x.shape[-1] != self.internal_size):
            x = F.interpolate(
                x, size=(self.internal_size, self.internal_size), mode="bicubic", align_corners=False
            ).clamp(0.0, 1.0)
        return (x - self.norm_mean.to(x.dtype)) / self.norm_std.to(x.dtype)

    def forward(self, x_img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._preprocess(x_img)
        if self.backbone_name == "clip_vit_l14":
            out = self.backbone(pixel_values=x)
            hidden = out.last_hidden_state          # [B, 1+N, C]
            pooled = out.pooler_output              # [B, C]
            patches = hidden[:, 1:, :] if hidden.shape[1] > 1 else hidden
            return patches, pooled
        elif self.backbone_name == "dinov2_b":
            out = self.backbone(pixel_values=x)
            hidden = out.last_hidden_state          # [B, 1+N, C]
            cls_tok = hidden[:, 0, :]
            patches = hidden[:, 1:, :] if hidden.shape[1] > 1 else hidden
            # Concatenate/mean CLS + patch mean works well as pooled summary
            pooled = 0.5 * (cls_tok + patches.mean(dim=1))
            return patches, pooled
        else:
            h = self.stem(x)
            h = self.layer1(h)
            h = self.layer2(h)
            h = self.layer3(h)
            fmap = self.layer4(h)                   # [B, C, h', w']
            patches = fmap.flatten(2).transpose(1, 2).contiguous()  # [B, N, C]
            pooled = fmap.mean(dim=(-2, -1))        # [B, C]
            return patches, pooled

    def set_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(trainable)

    def get_param_groups(self, base_lr: float, layer_decay: float = 0.85, weight_decay: float = 0.01) -> List[Dict]:
        """Layer-wise learning rate decay across transformer/ResNet blocks."""
        groups: Dict[Tuple[int, bool], Dict] = {}
        num_layers = max(self.num_layers, 1)

        def _layer_id(name: str) -> int:
            if self.backbone_name in ("clip_vit_l14", "dinov2_b"):
                if "embeddings" in name:
                    return 0
                for marker in (".layers.", ".layer."):
                    if marker in name:
                        try:
                            idx = int(name.split(marker)[1].split(".")[0])
                            return min(idx + 1, num_layers)
                        except ValueError:
                            pass
                return num_layers
            else:
                if name.startswith("0.") or "stem" in name:
                    return 0
                for idx in (1, 2, 3, 4):
                    if name.startswith(f"{idx}.") or f"layer{idx}" in name:
                        return idx
                return num_layers

        for name, param in self.backbone.named_parameters():
            if not param.requires_grad:
                continue
            lid = _layer_id(name)
            no_decay = param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "embedding" in name.lower()
            key = (lid, no_decay)
            if key not in groups:
                scale = layer_decay ** (num_layers - lid)
                groups[key] = {
                    "params": [],
                    "lr": base_lr * scale,
                    "weight_decay": 0.0 if no_decay else weight_decay,
                }
            groups[key]["params"].append(param)
        return list(groups.values())


class SlotCrossAttentionDecoder(nn.Module):
    """5 learned slot queries cross-attending to visual patch tokens via a 2-layer TransformerDecoder."""

    def __init__(
        self,
        num_slots: int = 5,
        feat_dim: int = 1024,
        latent_dim: int = 512,
        slot_dim: int = 768,
        out_dim: int = 768,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim

        # Learned slot queries (one per caption slot)
        self.slot_queries = nn.Parameter(torch.randn(1, num_slots, slot_dim) * 0.02)

        # Project patch tokens into slot_dim
        self.mem_proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, slot_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Condition queries on VAE latent z (global + per-slot shift)
        self.z_global = nn.Sequential(
            nn.Linear(latent_dim, slot_dim),
            nn.LayerNorm(slot_dim),
            nn.GELU(),
        )
        self.z_slots = nn.Linear(latent_dim, num_slots * slot_dim)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=slot_dim,
            nhead=num_heads,
            dim_feedforward=slot_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(slot_dim)
        self.out_proj = nn.Linear(slot_dim, out_dim) if slot_dim != out_dim else nn.Identity()

    def forward(self, patch_tokens: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B = patch_tokens.shape[0]
        memory = self.mem_proj(patch_tokens)  # [B, N, D]
        z_g = self.z_global(z).unsqueeze(1)   # [B, 1, D]
        z_s = self.z_slots(z).view(B, self.num_slots, self.slot_dim)
        queries = self.slot_queries.expand(B, -1, -1) + z_g + 0.5 * z_s
        decoded = self.transformer_decoder(tgt=queries, memory=memory)
        out = self.out_proj(self.out_norm(decoded))
        return F.normalize(out, p=2, dim=-1)  # [B, K, 768]


class BertTextDecoder(nn.Module):
    """Autoregressive 2-layer GRU decoder mapping a unit-norm 768-d BERT embedding back to text."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 768,
        word_embed_dim: int = 384,
        hidden_dim: int = 768,
        num_layers: int = 2,
        pad_id: int = 0,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, word_embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.init_h = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim * num_layers),
            nn.Tanh(),
        )
        self.cond_proj = nn.Linear(embed_dim, word_embed_dim)
        self.gru = nn.GRU(
            word_embed_dim * 2,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=(dropout if num_layers > 1 else 0.0),
        )
        self.out_proj = nn.Linear(hidden_dim, vocab_size)

    def _init_hidden(self, e_bert_unit: torch.Tensor) -> torch.Tensor:
        B = e_bert_unit.shape[0]
        h0 = self.init_h(e_bert_unit).view(B, self.num_layers, self.hidden_dim)
        return h0.permute(1, 0, 2).contiguous()

    def forward(
        self,
        e_bert_unit: torch.Tensor,
        input_ids: torch.Tensor,
        emb_noise_std: float = 0.0,
    ) -> torch.Tensor:
        if self.training and emb_noise_std > 0.0:
            e_bert_unit = F.normalize(
                e_bert_unit + torch.randn_like(e_bert_unit) * emb_noise_std, p=2, dim=-1
            )
        B, L = input_ids.shape
        h0 = self._init_hidden(e_bert_unit)
        cond = self.cond_proj(e_bert_unit).unsqueeze(1).expand(B, L, -1)
        tok_emb = self.dropout(self.embedding(input_ids))
        out, _ = self.gru(torch.cat([tok_emb, cond], dim=-1), h0)
        return self.out_proj(self.dropout(out))

    @torch.no_grad()
    def generate(
        self,
        e_bert_unit: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 30,
        temperature: float = 0.0,
        top_k: int = 10,
    ) -> torch.Tensor:
        B = e_bert_unit.shape[0]
        device = e_bert_unit.device
        h = self._init_hidden(e_bert_unit)
        cond = self.cond_proj(e_bert_unit).unsqueeze(1)
        cur_tok = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        generated = []

        for _ in range(max_len - 1):
            tok_emb = self.embedding(cur_tok)
            out, h = self.gru(torch.cat([tok_emb, cond], dim=-1), h)
            logits = self.out_proj(out[:, -1, :])

            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1)
            else:
                scaled = logits / max(temperature, 1e-4)
                if 0 < top_k < scaled.shape[-1]:
                    vals, _ = torch.topk(scaled, top_k, dim=-1)
                    scaled = scaled.masked_fill(scaled < vals[:, -1:].expand_as(scaled), float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

            next_tok = torch.where(finished, torch.full_like(next_tok, eos_id), next_tok)
            generated.append(next_tok)
            finished = finished | (next_tok == eos_id)
            cur_tok = next_tok.unsqueeze(1)
            if finished.all():
                break

        return torch.stack(generated, dim=1) if generated else cur_tok

    @torch.no_grad()
    def generate_beam_with_candidates(
        self,
        e_bert_unit: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 30,
        beam_size: int = 5,
        length_penalty: float = 0.7,
        top_n: int = 1,
    ) -> List[List[List[int]]]:
        """Return top-N beam token sequences per input embedding (for cycle-consistency reranking)."""
        B = e_bert_unit.shape[0]
        device = e_bert_unit.device
        top_n = max(1, min(top_n, beam_size))

        if beam_size <= 1:
            greedy = self.generate(e_bert_unit, bos_id=bos_id, eos_id=eos_id, max_len=max_len, temperature=0.0)
            return [[row] for row in greedy.cpu().tolist()]

        all_candidates: List[List[List[int]]] = []
        for b in range(B):
            emb = e_bert_unit[b : b + 1]
            h = self._init_hidden(emb)
            cond = self.cond_proj(emb).unsqueeze(1)
            beams = [(0.0, [bos_id], h, False)]

            for _ in range(max_len - 1):
                if all(item[3] for item in beams):
                    break
                active_idx = [i for i, item in enumerate(beams) if not item[3]]
                if not active_idx:
                    break
                cur_toks = torch.tensor([[beams[i][1][-1]] for i in active_idx], dtype=torch.long, device=device)
                h_batch = torch.cat([beams[i][2] for i in active_idx], dim=1)
                cond_batch = cond.expand(len(active_idx), 1, -1)

                tok_emb = self.embedding(cur_toks)
                out, h_next = self.gru(torch.cat([tok_emb, cond_batch], dim=-1), h_batch)
                log_probs = F.log_softmax(self.out_proj(out[:, -1, :]), dim=-1)
                top_lp, top_ids = torch.topk(log_probs, k=beam_size, dim=-1)

                candidates = [beam for beam in beams if beam[3]]
                for pos, idx in enumerate(active_idx):
                    base_lp, seq, _, _ = beams[idx]
                    h_i = h_next[:, pos : pos + 1, :].contiguous()
                    for k in range(beam_size):
                        tok_id = int(top_ids[pos, k].item())
                        new_lp = base_lp + float(top_lp[pos, k].item())
                        candidates.append((new_lp, seq + [tok_id], h_i, tok_id == eos_id))

                candidates.sort(key=lambda c: c[0] / (max(len(c[1]) - 1, 1) ** length_penalty), reverse=True)
                beams = candidates[:beam_size]

            item_seqs: List[List[int]] = []
            for _, seq, _, _ in beams[:top_n]:
                s = seq[1:]  # drop <bos>
                if len(s) < max_len - 1:
                    s = s + [eos_id] * (max_len - 1 - len(s))
                item_seqs.append(s[: max_len - 1])
            all_candidates.append(item_seqs)
        return all_candidates

    @torch.no_grad()
    def generate_beam(
        self,
        e_bert_unit: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 30,
        beam_size: int = 5,
        length_penalty: float = 0.7,
    ) -> torch.Tensor:
        cands = self.generate_beam_with_candidates(
            e_bert_unit, bos_id=bos_id, eos_id=eos_id, max_len=max_len,
            beam_size=beam_size, length_penalty=length_penalty, top_n=1,
        )
        return torch.tensor([c[0] for c in cands], dtype=torch.long, device=e_bert_unit.device)


def _conv_block(in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0) -> nn.Sequential:
    groups = 8 if out_ch % 8 == 0 else 1
    layers = [
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(groups, out_ch),
        nn.GELU(),
    ]
    if dropout > 0.0:
        layers.append(nn.Dropout2d(dropout))
    return nn.Sequential(*layers)


class FullResAdditiveConvVAE(nn.Module):
    """3x378x500 Element-Wise Additive/Subtractive VAE with (5, 768) BERT repeated R times."""

    def __init__(
        self,
        image_height: int = 378,
        image_width: int = 500,
        num_captions: int = 5,
        embed_dim: int = 768,
        repeat_count: int = 147,
        embed_scale: float = 0.5,
        residual_alpha: float = 1.0,
        latent_dim: int = 512,
        base_channels: int = 32,
        arch: str = "residual",
        backbone: str = "clip_vit_l14",
        pretrained_encoder: bool = True,
        use_slot_decoder: bool = True,
        slot_num_layers: int = 2,
        slot_num_heads: int = 8,
        slot_dim: int = 768,
        use_skip_connection: bool = False,
        dropout: float = 0.25,
    ):
        super().__init__()
        arch = arch.lower()
        if arch not in ("residual", "direct", "pixel_conv"):
            raise ValueError(f"arch must be 'residual', 'direct', or 'pixel_conv', got '{arch}'")

        total_elements = 3 * image_height * image_width
        single_block = num_captions * embed_dim
        packed_elements = single_block * repeat_count
        if packed_elements > total_elements:
            raise ValueError(
                f"Cannot pack {repeat_count} x ({num_captions} x {embed_dim}) = {packed_elements} "
                f"into 3 x {image_height} x {image_width} = {total_elements}."
            )

        self.arch = arch
        self.image_height = image_height
        self.image_width = image_width
        self.total_elements = total_elements
        self.num_captions = num_captions
        self.embed_dim = embed_dim
        self.repeat_count = repeat_count
        self.single_block = single_block
        self.packed_elements = packed_elements
        self.embed_scale = embed_scale
        self.pixel_norm = embed_scale * math.sqrt(embed_dim)
        self.residual_alpha = residual_alpha
        self.latent_dim = latent_dim
        self.use_slot_decoder = use_slot_decoder
        self.use_skip_connection = use_skip_connection
        self.backbone_name = backbone.lower()

        if self.arch in ("residual", "direct"):
            self.encoder = PatchTokenVisionEncoder(
                backbone_name=self.backbone_name, pretrained=pretrained_encoder
            )
            # Keep .backbone attribute pointing to inner backbone for backwards compatibility
            self.backbone = self.encoder.backbone
            feat_dim = self.encoder.feat_dim

            self.fc_mu = nn.Linear(feat_dim, latent_dim)
            self.fc_logvar = nn.Linear(feat_dim, latent_dim)

            if self.use_slot_decoder:
                self.slot_decoder = SlotCrossAttentionDecoder(
                    num_slots=num_captions,
                    feat_dim=feat_dim,
                    latent_dim=latent_dim,
                    slot_dim=slot_dim,
                    out_dim=embed_dim,
                    num_layers=slot_num_layers,
                    num_heads=slot_num_heads,
                    dropout=dropout,
                )
            else:
                hidden = max(latent_dim * 2, 1024)
                self.res_decoder = nn.Sequential(
                    nn.Linear(latent_dim + feat_dim, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, single_block),
                )
        else:
            self.encoder = None
            c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
            self.pool_h, self.pool_w = 6, 8
            self.flat_dim = c4 * self.pool_h * self.pool_w

            self.enc1 = _conv_block(3, c1, stride=2)
            self.enc2 = _conv_block(c1, c2, stride=2)
            self.enc3 = _conv_block(c2, c3, stride=2)
            self.enc4 = _conv_block(c3, c4, stride=2, dropout=dropout * 0.5)
            self.pool = nn.AdaptiveAvgPool2d((self.pool_h, self.pool_w))

            self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
            self.fc_logvar = nn.Linear(self.flat_dim, latent_dim)
            self.fc_dec = nn.Linear(latent_dim, self.flat_dim)

            skip_c4 = c4 if use_skip_connection else 0
            skip_c3 = c3 if use_skip_connection else 0
            skip_c2 = c2 if use_skip_connection else 0
            skip_c1 = c1 if use_skip_connection else 0
            skip_x = 3 if use_skip_connection else 0

            self.dec4 = _conv_block(c4 + skip_c4, c3)
            self.dec3 = _conv_block(c3 + skip_c3, c2)
            self.dec2 = _conv_block(c2 + skip_c2, c1)
            self.dec1 = _conv_block(c1 + skip_c1, c1)
            self.out_conv = nn.Conv2d(c1 + skip_x, 3, kernel_size=3, stride=1, padding=1)

    def set_backbone_trainable(self, trainable: bool) -> None:
        if self.encoder is not None:
            self.encoder.set_trainable(trainable)

    def get_optimizer_param_groups(
        self,
        head_lr: float,
        backbone_lr: float,
        layer_lr_decay: float,
        head_weight_decay: float,
    ) -> List[Dict]:
        """Separate head params (high WD) and backbone params (layer-wise LR decay)."""
        if self.encoder is None:
            return [{"params": [p for p in self.parameters() if p.requires_grad], "lr": head_lr, "weight_decay": head_weight_decay}]

        bb_ids = {id(p) for p in self.encoder.backbone.parameters()}
        head_decay = []
        head_no_decay = []
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in bb_ids:
                continue
            if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "slot_queries" in name:
                head_no_decay.append(p)
            else:
                head_decay.append(p)

        groups: List[Dict] = []
        if head_decay:
            groups.append({"params": head_decay, "lr": head_lr, "weight_decay": head_weight_decay})
        if head_no_decay:
            groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0})
        groups.extend(
            self.encoder.get_param_groups(base_lr=backbone_lr, layer_decay=layer_lr_decay, weight_decay=0.01)
        )
        return groups

    def embed_to_image(self, e_bert_unit: torch.Tensor) -> torch.Tensor:
        """Pack [B, 5, 768] unit-norm BERT embeddings repeated R times into [B, 3, 378, 500]."""
        B = e_bert_unit.shape[0]
        scaled = e_bert_unit * self.pixel_norm
        flat = scaled.reshape(B, self.single_block)
        repeated = flat.repeat(1, self.repeat_count)
        if self.packed_elements < self.total_elements:
            pad_len = self.total_elements - self.packed_elements
            padding = torch.zeros(B, pad_len, device=e_bert_unit.device, dtype=e_bert_unit.dtype)
            packed = torch.cat([repeated, padding], dim=1)
        else:
            packed = repeated
        return packed.view(B, 3, self.image_height, self.image_width)

    def image_to_embed(self, e_img: torch.Tensor) -> torch.Tensor:
        """Exact inverse: average all R repeats from [B, 3, 378, 500] back to [B, 5, 768]."""
        B = e_img.shape[0]
        flat = e_img.reshape(B, self.total_elements)
        packed = flat[:, : self.packed_elements]
        repeats = packed.view(B, self.repeat_count, self.num_captions, self.embed_dim)
        return repeats.mean(dim=1) / self.pixel_norm

    def combine(self, x_img: torch.Tensor, e_img: torch.Tensor) -> torch.Tensor:
        """Element-wise addition across all 3 channels: Y_target = X + alpha * E_img."""
        return x_img + self.residual_alpha * e_img

    def subtract_image(self, y_hat: torch.Tensor, x_img: torch.Tensor) -> torch.Tensor:
        """Element-wise subtraction across all 3 channels: E_hat = (Y_hat - X) / alpha."""
        return (y_hat - x_img) / self.residual_alpha

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        logvar_c = torch.clamp(logvar, min=-10.0, max=6.0)
        std = torch.exp(0.5 * logvar_c)
        return mu + torch.randn_like(std) * std

    @staticmethod
    def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        logvar_c = torch.clamp(logvar, min=-10.0, max=6.0)
        return -0.5 * torch.sum(1.0 + logvar_c - mu.pow(2) - logvar_c.exp(), dim=-1).mean()

    def _encode_decode_slots(self, x_img: torch.Tensor, sample: bool):
        patches, pooled = self.encoder(x_img)
        mu = self.fc_mu(pooled)
        logvar = self.fc_logvar(pooled)
        z = self.reparameterize(mu, logvar) if sample else mu

        if self.use_slot_decoder:
            e_pred_unit = self.slot_decoder(patches, z)  # [B, 5, 768]
        else:
            raw_bert = self.res_decoder(torch.cat([z, pooled], dim=-1))
            e_pred_unit = F.normalize(
                raw_bert.view(x_img.shape[0], self.num_captions, self.embed_dim), p=2, dim=-1
            )
        return e_pred_unit, mu, logvar

    def _forward_pixel_conv(self, x_img: torch.Tensor, sample: bool):
        h1 = self.enc1(x_img)
        h2 = self.enc2(h1)
        h3 = self.enc3(h2)
        h4 = self.enc4(h3)
        pooled = self.pool(h4).flatten(1)
        mu = self.fc_mu(pooled)
        logvar = self.fc_logvar(pooled)
        z = self.reparameterize(mu, logvar) if sample else mu

        h = self.fc_dec(z).view(z.shape[0], -1, self.pool_h, self.pool_w)
        h = F.interpolate(h, size=h4.shape[-2:], mode="bilinear", align_corners=False)
        if self.use_skip_connection:
            h = torch.cat([h, h4], dim=1)
        h = self.dec4(h)

        h = F.interpolate(h, size=h3.shape[-2:], mode="bilinear", align_corners=False)
        if self.use_skip_connection:
            h = torch.cat([h, h3], dim=1)
        h = self.dec3(h)

        h = F.interpolate(h, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        if self.use_skip_connection:
            h = torch.cat([h, h2], dim=1)
        h = self.dec2(h)

        h = F.interpolate(h, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        if self.use_skip_connection:
            h = torch.cat([h, h1], dim=1)
        h = self.dec1(h)

        h = F.interpolate(h, size=(self.image_height, self.image_width), mode="bilinear", align_corners=False)
        if self.use_skip_connection:
            h = torch.cat([h, x_img], dim=1)
        y_hat = self.out_conv(h)
        return y_hat, mu, logvar

    def forward(
        self,
        x_img: torch.Tensor,
        sample: bool = True,
        noise_std: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass using ONLY the normal image X [B, 3, 378, 500].

        Args:
            noise_std: Optional Gaussian noise injected into Y_hat BEFORE subtracting X
                       (for training-time noise_aug_std and test-time repeat-averaging experiments!).
        """
        if self.arch == "direct":
            e_bert_hat_unit, mu, logvar = self._encode_decode_slots(x_img, sample=sample)
            if noise_std > 0.0:
                e_bert_hat_unit = F.normalize(
                    e_bert_hat_unit + torch.randn_like(e_bert_hat_unit) * noise_std, p=2, dim=-1
                )
            # Provide zero-residual placeholders only for interface compatibility
            e_img_hat = self.embed_to_image(e_bert_hat_unit)
            y_hat = self.combine(x_img, e_img_hat)
            return {
                "y_hat": y_hat,
                "e_img_hat": e_img_hat,
                "e_bert_hat": e_bert_hat_unit,
                "e_bert_hat_unit": e_bert_hat_unit,
                "kl_loss": self.kl_loss(mu, logvar),
                "mu": mu,
                "logvar": logvar,
            }

        if self.arch == "residual":
            e_pred_unit, mu, logvar = self._encode_decode_slots(x_img, sample=sample)
            e_img_pred = self.embed_to_image(e_pred_unit)
            y_hat = self.combine(x_img, e_img_pred)
        else:
            y_hat, mu, logvar = self._forward_pixel_conv(x_img, sample=sample)

        # Optional noise injection into Y_hat BEFORE subtraction (repeat-averaging robustness!)
        y_noisy = y_hat + torch.randn_like(y_hat) * noise_std if noise_std > 0.0 else y_hat

        # EXACT reverse process: subtract X element-wise, then average the R repeats -> [B, 5, 768]
        e_img_hat = self.subtract_image(y_noisy, x_img)
        e_bert_hat = self.image_to_embed(e_img_hat)
        e_bert_hat_unit = F.normalize(e_bert_hat, p=2, dim=-1)

        return {
            "y_hat": y_hat,
            "e_img_hat": e_img_hat,
            "e_bert_hat": e_bert_hat,
            "e_bert_hat_unit": e_bert_hat_unit,
            "kl_loss": self.kl_loss(mu, logvar),
            "mu": mu,
            "logvar": logvar,
        }

    @torch.no_grad()
    def predict(
        self,
        x_img: torch.Tensor,
        sample: bool = False,
        noise_std: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        return self.forward(x_img, sample=sample, noise_std=noise_std)
