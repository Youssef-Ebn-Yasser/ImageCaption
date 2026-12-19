"""Models for the Residual Additive VAE Image Captioning architecture.

Core idea:
    1. Encode image  -> v_img  (D-dim vector)
    2. Encode text   -> e_txt  (D-dim vector, via Stage-1 Text Autoencoder)
    3. Training target (combine):
           y_target = v_img + alpha * e_txt
    4. VAE maps image (or image+text in CVAE posterior) -> latent z -> y_hat
    5. Testing recovery (subtract image):
           e_txt_hat = (y_hat - v_img) / alpha
    6. Decode caption words directly from e_txt_hat via TextDecoder.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class SimpleCNNBackbone(nn.Module):
    """Lightweight CNN fallback if pretrained torchvision weights are unavailable."""

    def __init__(self, out_dim: int = 512):
        super().__init__()
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ImageFeatureBackbone(nn.Module):
    """Frozen visual backbone producing pooled image feature vectors."""

    def __init__(self, name: str = "resnet18", pretrained: bool = True):
        super().__init__()
        name = name.lower()
        if name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            try:
                net = models.resnet18(weights=weights)
            except Exception as exc:
                print(f"[Backbone] Could not load pretrained resnet18 ({exc}); using random init.")
                net = models.resnet18(weights=None)
            self.out_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.encoder = net
        elif name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            try:
                net = models.resnet50(weights=weights)
            except Exception as exc:
                print(f"[Backbone] Could not load pretrained resnet50 ({exc}); using random init.")
                net = models.resnet50(weights=None)
            self.out_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.encoder = net
        elif name == "simple_cnn":
            net = SimpleCNNBackbone(out_dim=512)
            self.out_dim = net.out_dim
            self.encoder = net
        else:
            raise ValueError(f"Unsupported backbone: {name}")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)


class ImageProjection(nn.Module):
    """Projects raw visual backbone features into the shared embedding space D."""

    def __init__(
        self,
        in_dim: int,
        embed_dim: int = 512,
        dropout: float = 0.2,
        normalize: bool = True,
    ):
        super().__init__()
        self.normalize = normalize
        self.proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, raw_feats: torch.Tensor) -> torch.Tensor:
        v = self.proj(raw_feats)
        if self.normalize:
            v = F.normalize(v, p=2, dim=-1)
        return v


class TextEncoder(nn.Module):
    """Encodes a tokenized caption into a single D-dimensional embedding e_txt."""

    def __init__(
        self,
        vocab_size: int,
        word_embed_dim: int = 256,
        hidden_dim: int = 512,
        embed_dim: int = 512,
        pad_id: int = 0,
        dropout: float = 0.2,
        normalize: bool = True,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.normalize = normalize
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
        mask = (token_ids != self.pad_id).unsqueeze(-1).float()  # [B, L, 1]
        emb = self.dropout(self.embedding(token_ids))
        out, _ = self.gru(emb)  # [B, L, H]
        # Masked mean pooling captures the entire sentence cleanly
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        e_txt = self.proj(pooled)
        if self.normalize:
            e_txt = F.normalize(e_txt, p=2, dim=-1)
        return e_txt


class TextDecoder(nn.Module):
    """Autoregressive GRU decoder conditioned on a single D-dimensional text embedding."""

    def __init__(
        self,
        vocab_size: int,
        word_embed_dim: int = 256,
        hidden_dim: int = 512,
        embed_dim: int = 512,
        pad_id: int = 0,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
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

    def forward(self, e_txt: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Teacher-forced forward pass.

        Args:
            e_txt: [B, D] caption embedding
            input_ids: [B, L] input token ids (typically tokens[:, :-1])
        Returns:
            logits: [B, L, V]
        """
        B, L = input_ids.shape
        h0 = self.init_h(e_txt).unsqueeze(0)  # [1, B, H]
        cond = self.cond_proj(e_txt).unsqueeze(1).expand(B, L, -1)  # [B, L, E]
        tok_emb = self.dropout(self.embedding(input_ids))
        gru_in = torch.cat([tok_emb, cond], dim=-1)
        out, _ = self.gru(gru_in, h0)
        return self.out_proj(self.dropout(out))

    @torch.no_grad()
    def generate(
        self,
        e_txt: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 30,
        temperature: float = 0.0,
        top_k: int = 10,
    ) -> torch.Tensor:
        """Decode captions from text embeddings (greedy if temperature <= 0)."""
        B = e_txt.shape[0]
        device = e_txt.device
        h = self.init_h(e_txt).unsqueeze(0)  # [1, B, H]
        cond = self.cond_proj(e_txt).unsqueeze(1)  # [B, 1, E]
        cur_tok = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        generated = []

        for _ in range(max_len - 1):
            tok_emb = self.embedding(cur_tok)
            gru_in = torch.cat([tok_emb, cond], dim=-1)
            out, h = self.gru(gru_in, h)
            logits = self.out_proj(out[:, -1, :])  # [B, V]

            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1)
            else:
                scaled = logits / max(temperature, 1e-4)
                if top_k > 0 and top_k < scaled.shape[-1]:
                    vals, _ = torch.topk(scaled, top_k, dim=-1)
                    cutoff = vals[:, -1:].expand_as(scaled)
                    scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

            next_tok = torch.where(finished, torch.full_like(next_tok, eos_id), next_tok)
            generated.append(next_tok)
            finished = finished | (next_tok == eos_id)
            cur_tok = next_tok.unsqueeze(1)
            if finished.all():
                break

        if not generated:
            return cur_tok
        return torch.stack(generated, dim=1)


class TextAutoencoder(nn.Module):
    """Stage 1: Learns a smooth, decodable semantic embedding space for captions."""

    def __init__(
        self,
        vocab_size: int,
        word_embed_dim: int = 256,
        hidden_dim: int = 512,
        embed_dim: int = 512,
        pad_id: int = 0,
        unk_id: int = 3,
        dropout: float = 0.2,
        token_dropout: float = 0.1,
        normalize: bool = True,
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
            normalize=normalize,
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
        keep_mask = (torch.rand_like(input_ids.float()) >= self.token_dropout) | (
            input_ids == self.pad_id
        )
        # Keep the <bos> token at index 0
        keep_mask[:, 0] = True
        return torch.where(keep_mask, input_ids, torch.full_like(input_ids, self.unk_id))

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        enc_in = self._apply_token_dropout(tokens)
        e_txt = self.encoder(enc_in)
        dec_in = tokens[:, :-1]
        logits = self.decoder(e_txt, dec_in)
        return logits, e_txt


class ResidualCaptionVAE(nn.Module):
    """Residual Additive VAE for Image Captioning.

    In training:
        y_target = v_img + alpha * e_txt
        y_hat = Decoder(z)   (approximates v_img + alpha * e_txt)

    In testing:
        e_txt_hat = (y_hat - v_img) / alpha
    """

    def __init__(
        self,
        raw_img_dim: int,
        embed_dim: int = 512,
        latent_dim: int = 256,
        hidden_dim: int = 512,
        mode: str = "vae",
        residual_alpha: float = 1.0,
        normalize_embeddings: bool = True,
        use_skip_connection: bool = False,
        dropout: float = 0.2,
    ):
        super().__init__()
        mode = mode.lower()
        if mode not in ("vae", "cvae"):
            raise ValueError(f"mode must be 'vae' or 'cvae', got '{mode}'")

        self.mode = mode
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim
        self.residual_alpha = residual_alpha
        self.normalize_embeddings = normalize_embeddings
        self.use_skip_connection = use_skip_connection

        self.img_proj = ImageProjection(
            in_dim=raw_img_dim,
            embed_dim=embed_dim,
            dropout=dropout,
            normalize=normalize_embeddings,
        )

        # Standard VAE encoder (also acts as image-conditioned prior p(z | v_img) in CVAE mode)
        self.img_encoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.prior_mu = nn.Linear(hidden_dim, latent_dim)
        self.prior_logvar = nn.Linear(hidden_dim, latent_dim)

        # CVAE posterior q(z | v_img, e_txt) — only used during training in cvae mode
        if self.mode == "cvae":
            self.post_encoder = nn.Sequential(
                nn.Linear(embed_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.post_mu = nn.Linear(hidden_dim, latent_dim)
            self.post_logvar = nn.Linear(hidden_dim, latent_dim)

        dec_in_dim = latent_dim + (embed_dim if use_skip_connection else 0)
        self.decoder = nn.Sequential(
            nn.Linear(dec_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def combine(self, v_img: torch.Tensor, e_txt: torch.Tensor) -> torch.Tensor:
        """Combine image representation and text embedding into target output y."""
        return v_img + self.residual_alpha * e_txt

    def subtract_image(self, y_hat: torch.Tensor, v_img: torch.Tensor) -> torch.Tensor:
        """Recover text embedding by subtracting the image representation from y_hat."""
        e_hat = (y_hat - v_img) / self.residual_alpha
        return e_hat

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        logvar_clamped = torch.clamp(logvar, min=-10.0, max=6.0)
        std = torch.exp(0.5 * logvar_clamped)
        eps = torch.randn_like(std)
        return mu + eps * std

    @staticmethod
    def kl_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        logvar_clamped = torch.clamp(logvar, min=-10.0, max=6.0)
        return -0.5 * torch.sum(1.0 + logvar_clamped - mu.pow(2) - logvar_clamped.exp(), dim=-1).mean()

    @staticmethod
    def kl_between_gaussians(
        mu_q: torch.Tensor,
        logvar_q: torch.Tensor,
        mu_p: torch.Tensor,
        logvar_p: torch.Tensor,
    ) -> torch.Tensor:
        lv_q = torch.clamp(logvar_q, min=-10.0, max=6.0)
        lv_p = torch.clamp(logvar_p, min=-10.0, max=6.0)
        var_q = lv_q.exp()
        var_p = lv_p.exp()
        kl = 0.5 * (lv_p - lv_q + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0)
        return kl.sum(dim=-1).mean()

    def _decode_y(self, z: torch.Tensor, v_img: torch.Tensor) -> torch.Tensor:
        if self.use_skip_connection:
            dec_in = torch.cat([z, v_img], dim=-1)
        else:
            dec_in = z
        return self.decoder(dec_in)

    def forward(
        self,
        raw_img_feats: torch.Tensor,
        e_txt: torch.Tensor | None = None,
        sample: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        During training: pass (raw_img_feats, e_txt).
        During testing:  pass (raw_img_feats, e_txt=None) — uses image ONLY!
        """
        v_img = self.img_proj(raw_img_feats)
        h_img = self.img_encoder(v_img)
        p_mu = self.prior_mu(h_img)
        p_logvar = self.prior_logvar(h_img)

        if self.mode == "cvae" and e_txt is not None:
            h_post = self.post_encoder(torch.cat([v_img, e_txt], dim=-1))
            q_mu = self.post_mu(h_post)
            q_logvar = self.post_logvar(h_post)
            z = self.reparameterize(q_mu, q_logvar) if sample else q_mu
            kl_loss = self.kl_between_gaussians(q_mu, q_logvar, p_mu, p_logvar)
        else:
            z = self.reparameterize(p_mu, p_logvar) if sample else p_mu
            kl_loss = self.kl_standard_normal(p_mu, p_logvar)

        y_hat = self._decode_y(z, v_img)
        e_txt_hat = self.subtract_image(y_hat, v_img)

        out = {
            "v_img": v_img,
            "y_hat": y_hat,
            "e_txt_hat": e_txt_hat,
            "kl_loss": kl_loss,
            "mu": p_mu,
            "logvar": p_logvar,
        }
        if e_txt is not None:
            out["y_target"] = self.combine(v_img, e_txt)
        return out

    @torch.no_grad()
    def predict_text_embedding(
        self,
        raw_img_feats: torch.Tensor,
        sample: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Test-time pipeline: image -> VAE -> y_hat -> subtract image -> e_txt_hat."""
        out = self.forward(raw_img_feats, e_txt=None, sample=sample)
        return out["e_txt_hat"], out["y_hat"], out["v_img"]
