"""Models for 3x378x500 Element-Wise Additive/Subtractive Conv-VAE with HuggingFace BERT.

Exact pipeline:
    Training:
        Input : ONLY the normal RGB image X in [-1, 1]^{3 x 378 x 500} (567,000 values)
        Text  : 5 captions -> HuggingFace BERT -> e_bert [5, 768] (unit-norm per caption)
        Pack  : Flatten [5, 768] -> 3,840 values, repeat 100 times -> 384,000 values,
                place into 3-channel tensor E_img [3, 378, 500] (remaining 183,000 = 0)
        Target: Y_target = X + alpha * E_img   (element-wise addition across 3 channels)
        Model : ConvVAE(X) -> Y_hat [3, 378, 500]

    Testing / Reverse Process (ONLY normal image X):
        1. Y_hat      = ConvVAE(X)
        2. E_hat      = (Y_hat - X) / alpha            (element-wise subtraction!)
        3. e_bert_hat = mean over 100 repeats -> [5, 768]
        4. captions   = BertTextDecoder(e_bert_hat[i]) for i in 0..4
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class BertTextDecoder(nn.Module):
    """Autoregressive GRU decoder mapping a single unit-norm 768-d BERT embedding back to text."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 768,
        word_embed_dim: int = 256,
        hidden_dim: int = 512,
        pad_id: int = 0,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, word_embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.init_h = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.Tanh())
        self.cond_proj = nn.Linear(embed_dim, word_embed_dim)
        self.gru = nn.GRU(word_embed_dim * 2, hidden_dim, num_layers=1, batch_first=True)
        self.out_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        e_bert_unit: torch.Tensor,
        input_ids: torch.Tensor,
        emb_noise_std: float = 0.0,
    ) -> torch.Tensor:
        if self.training and emb_noise_std > 0.0:
            # Small Gaussian denoising helps decode slightly noisy recovered BERT vectors
            e_bert_unit = F.normalize(e_bert_unit + torch.randn_like(e_bert_unit) * emb_noise_std, p=2, dim=-1)
        B, L = input_ids.shape
        h0 = self.init_h(e_bert_unit).unsqueeze(0)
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
        h = self.init_h(e_bert_unit).unsqueeze(0)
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
    """Pure image-to-image Conv-VAE for 3x378x500 with (5, 768) BERT embeddings repeated 100 times.

    Exact math:
        total_elements  = 3 * 378 * 500 = 567,000
        single_block    = 5 * 768       =   3,840
        packed_elements = 100 * 3,840   = 384,000  (<= 567,000; remaining 183,000 = 0)
    """

    def __init__(
        self,
        image_height: int = 378,
        image_width: int = 500,
        num_captions: int = 5,
        embed_dim: int = 768,
        repeat_count: int = 100,
        embed_scale: float = 0.5,
        residual_alpha: float = 1.0,
        latent_dim: int = 512,
        base_channels: int = 32,
        use_skip_connection: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()
        total_elements = 3 * image_height * image_width
        single_block = num_captions * embed_dim
        packed_elements = single_block * repeat_count
        if packed_elements > total_elements:
            raise ValueError(
                f"Cannot pack {repeat_count} x ({num_captions} x {embed_dim}) = {packed_elements} "
                f"into 3 x {image_height} x {image_width} = {total_elements}."
            )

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

        # Efficient Conv-VAE sized for 3x378x500 (~12M params, fits easily on Kaggle T4/P100)
        c1 = base_channels          # 32
        c2 = base_channels * 2      # 64
        c3 = base_channels * 4      # 128
        c4 = base_channels * 8      # 256
        self.pool_h, self.pool_w = 6, 8
        self.flat_dim = c4 * self.pool_h * self.pool_w

        self.enc1 = _conv_block(3, c1, stride=2)                   # -> [B, 32, 189, 250]
        self.enc2 = _conv_block(c1, c2, stride=2)                  # -> [B, 64, 95, 125]
        self.enc3 = _conv_block(c2, c3, stride=2)                  # -> [B, 128, 48, 63]
        self.enc4 = _conv_block(c3, c4, stride=2, dropout=dropout) # -> [B, 256, 24, 32]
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
        """Pack [B, 5, 768] unit-norm BERT embeddings repeated 100 times into [B, 3, 378, 500]."""
        B = e_bert_unit.shape[0]
        scaled = e_bert_unit * self.pixel_norm                       # [B, 5, 768]
        flat = scaled.reshape(B, self.single_block)                  # [B, 3840]
        repeated = flat.repeat(1, self.repeat_count)                 # [B, 384000]
        if self.packed_elements < self.total_elements:
            pad_len = self.total_elements - self.packed_elements
            padding = torch.zeros(B, pad_len, device=e_bert_unit.device, dtype=e_bert_unit.dtype)
            packed = torch.cat([repeated, padding], dim=1)           # [B, 567000]
        else:
            packed = repeated
        return packed.view(B, 3, self.image_height, self.image_width)

    def image_to_embed(self, e_img: torch.Tensor) -> torch.Tensor:
        """Exact inverse: extract [B, 5, 768] by averaging all 100 repeats from [B, 3, 378, 500]."""
        B = e_img.shape[0]
        flat = e_img.reshape(B, self.total_elements)
        packed = flat[:, : self.packed_elements]                     # [B, 384000]
        repeats = packed.view(B, self.repeat_count, self.num_captions, self.embed_dim)
        # Averaging 100 copies reduces pixel noise std by sqrt(100) = 10x!
        recovered = repeats.mean(dim=1) / self.pixel_norm            # [B, 5, 768]
        return recovered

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

    def encode(self, x_img: torch.Tensor):
        h1 = self.enc1(x_img)
        h2 = self.enc2(h1)
        h3 = self.enc3(h2)
        h4 = self.enc4(h3)
        pooled = self.pool(h4).flatten(1)
        return self.fc_mu(pooled), self.fc_logvar(pooled), (h1, h2, h3, h4)

    def decode(self, z: torch.Tensor, skips, x_img: torch.Tensor) -> torch.Tensor:
        h1, h2, h3, h4 = skips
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
        return self.out_conv(h)

    def forward(self, x_img: torch.Tensor, sample: bool = True) -> Dict[str, torch.Tensor]:
        """Forward pass using ONLY the normal image X [B, 3, 378, 500]."""
        mu, logvar, skips = self.encode(x_img)
        z = self.reparameterize(mu, logvar) if sample else mu
        y_hat = self.decode(z, skips, x_img)

        # Reverse process: subtract X element-wise, then average the 100 repeats -> [B, 5, 768]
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
