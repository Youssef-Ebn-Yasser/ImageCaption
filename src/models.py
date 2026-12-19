"""Models for Element-Wise Pixel-Space Additive/Subtractive Conv-VAE Image Captioning.

Exact pipeline requested:
    Training:
        Input : ONLY the raw image tensor X in [-1, 1]^{3 x H x W}
        Text  : caption -> TextEncoder -> e_txt (unit-norm D-dim vector, D = 3 * G * G)
        Map   : E_img = embed_to_image(e_txt) in R^{3 x H x W} (exact invertible block-tiling)
        Target: Y_target = X + alpha * E_img    (LITERAL element-wise addition!)
        Model : ConvVAE(X) -> Y_hat in R^{3 x H x W}

    Inference (ONLY image X):
        1. Y_hat     = ConvVAE(X)
        2. E_hat     = (Y_hat - X) / alpha       (LITERAL element-wise subtraction!)
        3. e_txt_hat = image_to_embed(E_hat)     (exact inverse block average!)
        4. caption   = TextDecoder(e_txt_hat)
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextEncoder(nn.Module):
    """Encodes tokenized caption into a unit-norm D-dimensional embedding e_txt."""

    def __init__(
        self,
        vocab_size: int,
        word_embed_dim: int = 256,
        hidden_dim: int = 512,
        embed_dim: int = 768,
        pad_id: int = 0,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, word_embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            word_embed_dim,
            hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        mask = (token_ids != self.pad_id).unsqueeze(-1).float()
        emb = self.dropout(self.embedding(token_ids))
        out, _ = self.gru(emb)
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(self.proj(pooled), p=2, dim=-1)


class TextDecoder(nn.Module):
    """Autoregressive GRU decoder conditioned on a unit-norm D-dim text embedding."""

    def __init__(
        self,
        vocab_size: int,
        word_embed_dim: int = 256,
        hidden_dim: int = 512,
        embed_dim: int = 768,
        pad_id: int = 0,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, word_embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.init_h = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
        )
        self.cond_proj = nn.Linear(embed_dim, word_embed_dim)
        self.gru = nn.GRU(
            word_embed_dim * 2,
            hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.out_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, e_txt_unit: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        h0 = self.init_h(e_txt_unit).unsqueeze(0)
        cond = self.cond_proj(e_txt_unit).unsqueeze(1).expand(B, L, -1)
        tok_emb = self.dropout(self.embedding(input_ids))
        out, _ = self.gru(torch.cat([tok_emb, cond], dim=-1), h0)
        return self.out_proj(self.dropout(out))

    @torch.no_grad()
    def generate(
        self,
        e_txt_unit: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 30,
        temperature: float = 0.0,
        top_k: int = 10,
    ) -> torch.Tensor:
        B = e_txt_unit.shape[0]
        device = e_txt_unit.device
        h = self.init_h(e_txt_unit).unsqueeze(0)
        cond = self.cond_proj(e_txt_unit).unsqueeze(1)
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


class TextAutoencoder(nn.Module):
    """Stage 1: Learns a smooth, decodable D-dim caption embedding space."""

    def __init__(
        self,
        vocab_size: int,
        word_embed_dim: int = 256,
        hidden_dim: int = 512,
        embed_dim: int = 768,
        pad_id: int = 0,
        unk_id: int = 3,
        dropout: float = 0.2,
        token_dropout: float = 0.1,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.unk_id = unk_id
        self.token_dropout = token_dropout
        self.encoder = TextEncoder(
            vocab_size=vocab_size,
            word_embed_dim=word_embed_dim,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            pad_id=pad_id,
            dropout=dropout,
        )
        self.decoder = TextDecoder(
            vocab_size=vocab_size,
            word_embed_dim=word_embed_dim,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            pad_id=pad_id,
            dropout=dropout,
        )

    def _apply_token_dropout(self, input_ids: torch.Tensor) -> torch.Tensor:
        if not self.training or self.token_dropout <= 0.0:
            return input_ids
        keep = (torch.rand_like(input_ids.float()) >= self.token_dropout) | (input_ids == self.pad_id)
        keep[:, 0] = True
        return torch.where(keep, input_ids, torch.full_like(input_ids, self.unk_id))

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        enc_in = self._apply_token_dropout(tokens)
        e_txt_unit = self.encoder(enc_in)
        logits = self.decoder(e_txt_unit, tokens[:, :-1])
        return logits, e_txt_unit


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


class PixelResidualCaptionVAE(nn.Module):
    """Image-to-Image Conv-VAE for element-wise image + text-embedding composition.

    - Input  (train & test): ONLY image tensor X in [-1, 1]^{3 x H x W}.
    - Text embedding map   : e_txt (unit-norm [B, 3*G*G]) <-> E_img ([B, 3, H, W])
                             via exact invertible spatial block-tiling / average-pooling.
    - Target (train)       : Y_target = X + alpha * E_img   (element-wise!)
    - Output               : Y_hat = ConvVAE(X)
    - Recovery (test)      : E_hat = (Y_hat - X) / alpha    (element-wise subtraction!)
                             e_txt_hat = image_to_embed(E_hat)
    """

    def __init__(
        self,
        image_size: int = 64,
        grid_size: int = 16,
        embed_scale: float = 0.5,
        residual_alpha: float = 1.0,
        latent_dim: int = 512,
        base_channels: int = 64,
        use_skip_connection: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError(f"image_size ({image_size}) must be divisible by 16.")
        if image_size % grid_size != 0:
            raise ValueError(f"image_size ({image_size}) must be divisible by grid_size ({grid_size}).")

        self.image_size = image_size
        self.grid_size = grid_size
        self.block_size = image_size // grid_size
        self.embed_dim = 3 * grid_size * grid_size
        self.embed_scale = embed_scale
        self.pixel_norm = embed_scale * math.sqrt(self.embed_dim)
        self.residual_alpha = residual_alpha
        self.latent_dim = latent_dim
        self.use_skip_connection = use_skip_connection

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        self.bottleneck_hw = image_size // 16
        self.bottleneck_flat = c4 * self.bottleneck_hw * self.bottleneck_hw

        # Encoder: takes ONLY input image X [B, 3, H, W]
        self.enc1 = nn.Sequential(_conv_block(3, c1, stride=2), _conv_block(c1, c1, stride=1))       # H/2
        self.enc2 = nn.Sequential(_conv_block(c1, c2, stride=2), _conv_block(c2, c2, stride=1))      # H/4
        self.enc3 = nn.Sequential(_conv_block(c2, c3, stride=2), _conv_block(c3, c3, stride=1))      # H/8
        self.enc4 = nn.Sequential(
            _conv_block(c3, c4, stride=2, dropout=dropout),
            _conv_block(c4, c4, stride=1),
        )  # H/16

        self.fc_mu = nn.Linear(self.bottleneck_flat, latent_dim)
        self.fc_logvar = nn.Linear(self.bottleneck_flat, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, self.bottleneck_flat)

        # Decoder: Upsample + Conv2d (artifact-free, no checkerboard patterns!)
        skip_c3 = c3 if use_skip_connection else 0
        skip_c2 = c2 if use_skip_connection else 0
        skip_c1 = c1 if use_skip_connection else 0
        skip_x = 3 if use_skip_connection else 0

        self.dec4 = nn.Sequential(_conv_block(c4, c3), _conv_block(c3, c3))                  # -> H/8
        self.dec3 = nn.Sequential(_conv_block(c3 + skip_c3, c2), _conv_block(c2, c2))        # -> H/4
        self.dec2 = nn.Sequential(_conv_block(c2 + skip_c2, c1), _conv_block(c1, c1))        # -> H/2
        self.dec1 = nn.Sequential(_conv_block(c1 + skip_c1, c1), _conv_block(c1, c1))        # -> H
        self.out_conv = nn.Conv2d(c1 + skip_x, 3, kernel_size=3, stride=1, padding=1)

    def embed_to_image(self, e_txt_unit: torch.Tensor) -> torch.Tensor:
        """Exact mapping: unit-norm [B, 3*G*G] -> spatial image tensor [B, 3, H, W].

        Multiplies by pixel_norm = embed_scale * sqrt(D) so coordinate std matches [-1, 1] images.
        """
        B = e_txt_unit.shape[0]
        scaled = e_txt_unit * self.pixel_norm
        grid = scaled.view(B, 3, self.grid_size, self.grid_size)
        if self.block_size == 1:
            return grid
        return grid.repeat_interleave(self.block_size, dim=-2).repeat_interleave(self.block_size, dim=-1)

    def image_to_embed(self, e_img: torch.Tensor) -> torch.Tensor:
        """Exact inverse mapping: [B, 3, H, W] -> [B, 3*G*G] in the scaled text embedding space."""
        if self.block_size > 1:
            grid = F.avg_pool2d(e_img, kernel_size=self.block_size, stride=self.block_size)
        else:
            grid = e_img
        return grid.reshape(e_img.shape[0], self.embed_dim) / self.pixel_norm

    def combine(self, x_img: torch.Tensor, e_img: torch.Tensor) -> torch.Tensor:
        """Element-wise addition: Y_target = X + alpha * E_img."""
        return x_img + self.residual_alpha * e_img

    def subtract_image(self, y_hat: torch.Tensor, x_img: torch.Tensor) -> torch.Tensor:
        """Element-wise subtraction: E_hat = (Y_hat - X) / alpha."""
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
        flat = h4.flatten(1)
        mu = self.fc_mu(flat)
        logvar = self.fc_logvar(flat)
        return mu, logvar, (h1, h2, h3)

    def decode(self, z: torch.Tensor, skips, x_img: torch.Tensor) -> torch.Tensor:
        h1, h2, h3 = skips
        h = self.fc_dec(z).view(z.shape[0], -1, self.bottleneck_hw, self.bottleneck_hw)

        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.dec4(h)

        if self.use_skip_connection:
            h = torch.cat([h, h3], dim=1)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.dec3(h)

        if self.use_skip_connection:
            h = torch.cat([h, h2], dim=1)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.dec2(h)

        if self.use_skip_connection:
            h = torch.cat([h, h1], dim=1)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.dec1(h)

        if self.use_skip_connection:
            h = torch.cat([h, x_img], dim=1)
        # Unbounded output: Y_target = X + alpha * E_img extends outside [-1, 1]
        return self.out_conv(h)

    def forward(
        self,
        x_img: torch.Tensor,
        sample: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass using ONLY the input image X (identical path in train and test!)."""
        mu, logvar, skips = self.encode(x_img)
        z = self.reparameterize(mu, logvar) if sample else mu
        y_hat = self.decode(z, skips, x_img)

        # Element-wise image subtraction -> inverse map back to text embedding space
        e_img_hat = self.subtract_image(y_hat, x_img)
        e_txt_hat = self.image_to_embed(e_img_hat)
        e_txt_hat_unit = F.normalize(e_txt_hat, p=2, dim=-1)

        return {
            "y_hat": y_hat,
            "e_img_hat": e_img_hat,
            "e_txt_hat": e_txt_hat,
            "e_txt_hat_unit": e_txt_hat_unit,
            "kl_loss": self.kl_loss(mu, logvar),
            "mu": mu,
            "logvar": logvar,
        }

    @torch.no_grad()
    def predict(
        self,
        x_img: torch.Tensor,
        sample: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Test-time inference from ONLY the input image X."""
        return self.forward(x_img, sample=sample)
