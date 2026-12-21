# CHANGELOG — v3 (Q1-Paper Upgrades)

All hard constraints are preserved unchanged:
- Model input is **only** `X [3, 378, 500]`.
- Training target is `Y_target = X + alpha * E_img` (`5x768` BERT repeated `R` times).
- Reverse extraction computes `E_hat = (Y_hat - X) / alpha`, averages `R` repeats to `5x768`, and decodes captions.
- Two-stage pipeline, centered BERT embeddings, exact 120-permutation set matching, and `arch=pixel_conv` are preserved.

## v3.1 — Zero-Stage-1 Nearest-Neighbor Retrieval Bank
- `model.decoder_mode` / `--decoder-mode`: defaults to `"retrieval"` (set `"gru"` for the previous Stage 1+3 GRU decoder).
  - Builds a training-only centered BERT caption retrieval bank (zero val/test leakage).
  - Completely skips **Stage 1** (`TextDecoder` training), **Stage 3** (decoder adaptation), and Caption CE loss in Stage 2.
  - Decodes all 5 recovered `(Ŷ − X)/α` vectors by 1-line cosine `argmax` lookup over the bank — keeping `R = 147×`, 100% fluent English sentences, and fast epoch evaluations!
  - Works seamlessly with MBR consensus, `pycocoevalcap`, noise-robustness (`--run-noise-exp`), and `src/infer.py`.

## New Config & CLI Flags

### 1. Stronger Vision Encoder (`src/models.py`, `configs/default.yaml`)
- `model.backbone` / `--backbone`: added `"clip_vit_l14"` (HF `CLIPVisionModel`, internal resize to 336) and `"dinov2_b"` (HF `Dinov2`, internal resize to 224), alongside `"resnet50"` and `"resnet18"`. `X` itself stays `[3, 378, 500]` for add/subtract.
- `model.use_slot_decoder` / `--no-slot-decoder`: `true` enables 5 learned slot queries + 2-layer `nn.TransformerDecoder` (`d=768`) cross-attending to patch tokens, conditioned on VAE latent `z`.
- `model.slot_num_layers` (`2`), `model.slot_num_heads` (`8`), `model.slot_dim` (`768`).
- `model.arch`: added `"direct"` (no add/subtract baseline regression head) alongside `"residual"` and `"pixel_conv"`.
- `vae.freeze_backbone_epochs` (`3`) / `--freeze-epochs`, `vae.backbone_lr` (`1e-5`), `vae.layer_lr_decay` (`0.85`).

### 2. Regularisation (`src/dataset.py`, `src/models.py`, `src/train.py`)
- `vae.use_augmentation` (`true`) / `--no-aug`: `RandomResizedCrop(0.7-1.0)`, horizontal flip, and light `ColorJitter` applied to `X` **before** constructing `Y_target`.
- `vae.use_ema` (`true`) / `--no-ema`, `vae.ema_decay` (`0.999`): `ModelEMA` used for validation and test.
- `vae.epochs` reduced from `25` to `15`; `vae.weight_decay` raised to `0.05` on head params.
- Checkpoint selection changed to **strictly `val CIDEr`**.

### 3. Stage 3 — Decoder Adaptation (`src/train.py`)
- `stage3.enabled` (`true`) / `--no-stage3`
- `stage3.epochs` (`6`) / `--stage3-epochs`: freezes VAE, fine-tunes GRU decoder (`stage3.lr: 2e-4`) on 50% recovered `e_hat` (`sample=True`) + 50% clean GT (`stage3.mix_ratio: 0.5`).
- `stage3.joint_epochs` (`2`) / `--stage3-joint-epochs`, `stage3.joint_lr` (`1e-5`): optional tiny-LR joint fine-tuning.

### 4. Autoencoder-Aware Inference (`src/models.py`, `src/utils.py`, `src/train.py`, `src/infer.py`)
- `runtime.use_reranking` (`true`) / `--no-rerank`, `runtime.rerank_top_n` (`5`): cycle-consistency BERT reranking over top-N beams.
- `runtime.use_mbr` (`true`) / `--no-mbr`: Minimum Bayes Risk consensus slot selection across the 5 slots; also reports `pycoco_all5` ("all 5 slots vs 5 refs") separately.
- `runtime.beam_size` (`5`), `runtime.tune_length_penalty` (`true`) / `--no-tune-lp`, `runtime.length_penalty_grid` (`[0.5, 0.7, 1.0, 1.2]`).

### 5. Loss Tweaks (`src/models.py`, `src/train.py`)
- `vae.use_memory_queue` (`true`) / `--no-queue`, `vae.queue_size` (`4096`): FIFO negative memory queue for InfoNCE.
- `vae.grad_accum_steps` (`1`) / `--grad-accum`.
- CLI overrides added for sweeps: `--caption-ce-weight`, `--cosine-weight`, `--contrastive-weight`, `--recon-weight`.

### 6. Data & Evaluation Protocol (`src/dataset.py`, `src/utils.py`, `src/train.py`)
- `dataset.split_mode` (`karpathy`) / `--split-mode`, `dataset.karpathy_json` / `--karpathy-json`: standard Karpathy loaders for **Flickr8k** (`6k/1k/1k`), **Flickr30k** (`29k/1k/1k`), and **MS-COCO** (`113k/5k/5k`).
- `runtime.use_pycocoevalcap` (`true`) / `--no-pycocoevalcap`: standard `PTBTokenizer` + BLEU-1..4, METEOR, ROUGE-L, CIDEr, SPICE with automatic per-metric fallback.
- `--seeds 42,123,2024`: multi-seed execution reporting `mean +/- std` in `outputs/multiseed_metrics.json`.

### 7. Repeat-Averaging Noise Robustness (`src/models.py`, `src/train.py`, `src/utils.py`)
- `vae.noise_aug_std` (`0.0`) / `--noise-aug-std`: injects Gaussian noise into `Y_hat` before subtracting `X` during training.
- `--run-noise-exp`: evaluates `std in {0, 0.1, 0.3, 0.5}` × `R in {1, 7, 21, 49, 147}` and saves `outputs/noise_robustness.json` + `outputs/noise_robustness.png`.

### 8. Ablations Suite (`src/ablations.py`)
- Runs ablations (a)–(f) plus optional `--include-sweep` (`caption_ce_weight in {0.8, 1.5}`, `cosine_weight in {4, 8}`).
- Saves `outputs/ablations.json` and `outputs/ablations_table.tex` and prints LaTeX booktabs tables.
