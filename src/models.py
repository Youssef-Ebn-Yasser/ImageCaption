"""Models for 3x378x500 Element-Wise Additive/Subtractive VAE with HuggingFace BERT.

Supports two architectures (keeping the EXACT same X + alpha*E_img / (Y_hat - X)/alpha interface!):
  1. arch="residual" (default):
       - Encoder: Pretrained ResNet-18 (native 3x378x500 input -> pooled visual features -> mu, logvar -> z)
       - Decoder: Predicts the periodic (5, 768) BERT residual Δ_bert and packs it into [3, 378, 500]
                  using the exact repeat_count mapper, outputting:
                      Y_hat = X + alpha * embed_to_image(Δ_bert)
       - Eliminates image blur leak (X - X = 0!) and misaligned row-wrapping penalties!
  2. arch="pixel_conv":
       - Pure image-to-image Conv2d encoder + Upsample/Conv2d decoder (optional U-Net skips via --use-skip)
         for head-to-head paper ablation.

Reverse process (identical for BOTH architectures, ONLY input image X):
    1. Y_hat      = model(X)
    2. E_hat      = (Y_hat - X) / alpha                (element-wise subtraction!)
    3. e_bert_hat = mean over R repeats -> [5, 768]
    4. captions   = BertTextDecoder(e_bert_hat[i]) for i in 0..4
"""

from __future__ import annotations

import itertools
import math
from typing import Dict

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
    """Exact optimal assignment (Hungarian equivalent) over the K unordered caption slots.

    Args:
        e_hat_unit: [B, K, D] predicted unit-norm BERT embeddings
        e_gt_unit : [B, K, D] ground-truth unit-norm BERT embeddings
    Returns:
        e_gt_matched: [B, K, D] ground-truth vectors reordered to maximize total cosine similarity.
        best_order (optional): [B, K] permutation indices used to reorder tokens identically.
    """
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
        best_order = perms[best_p]  # [B, K]
    gather_idx = best_order.unsqueeze(-1).expand(B, K, D)
    matched = torch.gather(e_gt_unit, dim=1, index=gather_idx)
    if return_order:
        return matched, best_order
    return matched


class BertTextDecoder(nn.Module):
    """Autoregressive GRU decoder mapping a single unit-norm 768-d BERT embedding back to text."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 768,
        word_embed_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 2,
        pad_id: int = 0,
        dropout: float = 0.2,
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
        return h0.permute(1, 0, 2).contiguous()  # [num_layers, B, H]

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
    def generate_beam(
        self,
        e_bert_unit: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 30,
        beam_size: int = 3,
        length_penalty: float = 0.7,
    ) -> torch.Tensor:
        """Exact length-normalized beam search decoding (boosts BLEU-4 & CIDEr)."""
        if beam_size <= 1:
            return self.generate(e_bert_unit, bos_id=bos_id, eos_id=eos_id, max_len=max_len, temperature=0.0)

        B = e_bert_unit.shape[0]
        device = e_bert_unit.device
        results = []

        for b in range(B):
            emb = e_bert_unit[b : b + 1]  # [1, D]
            h = self._init_hidden(emb)    # [L, 1, H]
            cond = self.cond_proj(emb).unsqueeze(1)  # [1, 1, E]

            # Active beams: list of (log_prob, tokens_list, h_state, finished)
            beams = [(0.0, [bos_id], h, False)]

            for _ in range(max_len - 1):
                if all(item[3] for item in beams):
                    break
                candidates = []
                # Batch active beams together for fast GPU step
                active_idx = [i for i, item in enumerate(beams) if not item[3]]
                if not active_idx:
                    break
                cur_toks = torch.tensor([[beams[i][1][-1]] for i in active_idx], dtype=torch.long, device=device)
                h_batch = torch.cat([beams[i][2] for i in active_idx], dim=1)  # [L, A, H]
                cond_batch = cond.expand(len(active_idx), 1, -1)

                tok_emb = self.embedding(cur_toks)
                out, h_next = self.gru(torch.cat([tok_emb, cond_batch], dim=-1), h_batch)
                log_probs = F.log_softmax(self.out_proj(out[:, -1, :]), dim=-1)  # [A, V]
                top_lp, top_ids = torch.topk(log_probs, k=beam_size, dim=-1)

                for i, beam in enumerate(beams):
                    if beam[3]:
                        candidates.append(beam)

                for pos, idx in enumerate(active_idx):
                    base_lp, seq, _, _ = beams[idx]
                    h_i = h_next[:, pos : pos + 1, :].contiguous()
                    for k in range(beam_size):
                        tok_id = int(top_ids[pos, k].item())
                        new_lp = base_lp + float(top_lp[pos, k].item())
                        candidates.append((new_lp, seq + [tok_id], h_i, tok_id == eos_id))

                # Rank by length-normalized score
                def _score(cand):
                    lp, seq, _, _ = cand
                    length = max(len(seq) - 1, 1)
                    return lp / (length ** length_penalty)

                candidates.sort(key=_score, reverse=True)
                beams = candidates[:beam_size]

            best_seq = beams[0][1][1:]  # drop <bos>
            if len(best_seq) < max_len - 1:
                best_seq = best_seq + [eos_id] * (max_len - 1 - len(best_seq))
            results.append(best_seq[: max_len - 1])

        return torch.tensor(results, dtype=torch.long, device=device)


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
        backbone: str = "resnet50",
        pretrained_encoder: bool = True,
        use_skip_connection: bool = False,
        dropout: float = 0.25,
    ):
        super().__init__()
        arch = arch.lower()
        if arch not in ("residual", "pixel_conv"):
            raise ValueError(f"arch must be 'residual' or 'pixel_conv', got '{arch}'")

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
        self.use_skip_connection = use_skip_connection

        if self.arch == "residual":
            backbone_name = backbone.lower()
            self.backbone_name = backbone_name
            if backbone_name == "resnet50":
                weights = models.ResNet50_Weights.DEFAULT if pretrained_encoder else None
                try:
                    net = models.resnet50(weights=weights)
                except Exception as exc:
                    print(f"[VAE] Could not load pretrained resnet50 ({exc}); using random init.", flush=True)
                    net = models.resnet50(weights=None)
            elif backbone_name == "resnet18":
                weights = models.ResNet18_Weights.DEFAULT if pretrained_encoder else None
                try:
                    net = models.resnet18(weights=weights)
                except Exception as exc:
                    print(f"[VAE] Could not load pretrained resnet18 ({exc}); using random init.", flush=True)
                    net = models.resnet18(weights=None)
            else:
                raise ValueError(f"Unsupported backbone '{backbone_name}'; choose 'resnet50' or 'resnet18'.")

            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net

            self.fc_mu = nn.Linear(feat_dim, latent_dim)
            self.fc_logvar = nn.Linear(feat_dim, latent_dim)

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
            # Pure image-to-image Conv-VAE (for ablation comparison)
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

    def _forward_residual(self, x_img: torch.Tensor, sample: bool):
        feats = self.backbone(x_img)  # [B, 512]
        mu = self.fc_mu(feats)
        logvar = self.fc_logvar(feats)
        z = self.reparameterize(mu, logvar) if sample else mu

        raw_bert = self.res_decoder(torch.cat([z, feats], dim=-1))
        e_pred_unit = F.normalize(
            raw_bert.view(x_img.shape[0], self.num_captions, self.embed_dim), p=2, dim=-1
        )
        e_img_pred = self.embed_to_image(e_pred_unit)
        # LITERAL element-wise combined image output!
        y_hat = self.combine(x_img, e_img_pred)
        return y_hat, mu, logvar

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

    def forward(self, x_img: torch.Tensor, sample: bool = True) -> Dict[str, torch.Tensor]:
        """Forward pass using ONLY the normal image X [B, 3, 378, 500]."""
        if self.arch == "residual":
            y_hat, mu, logvar = self._forward_residual(x_img, sample=sample)
        else:
            y_hat, mu, logvar = self._forward_pixel_conv(x_img, sample=sample)

        # EXACT reverse process: subtract X element-wise, then average the R repeats -> [B, 5, 768]
        e_img_hat = self.subtract_image(y_hat, x_img)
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
    def predict(self, x_img: torch.Tensor, sample: bool = False) -> Dict[str, torch.Tensor]:
        return self.forward(x_img, sample=sample)
