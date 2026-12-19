# ImageCaption — Residual Additive VAE

An experimental **PyTorch** image captioning architecture built around a **Variational Autoencoder (VAE)** with **additive embedding composition and subtractive recovery**.

> **Core Idea:** Instead of predicting caption words directly from image features, train a **VAE** to take an image representation $v_{\text{img}}$ as input and generate the **combined** image + text embedding $y = v_{\text{img}} + \alpha \cdot e_{\text{txt}}$. At test time, generate $\hat{y}$ from the image alone and **subtract the image** to recover the text embedding:
> $$\hat{e}_{\text{txt}} = \frac{\hat{y} - v_{\text{img}}}{\alpha}$$
> then decode $\hat{e}_{\text{txt}}$ back into a caption!

---

## How It Works

```text
STAGE 1 — Text Autoencoder (learns a smooth, decodable text embedding space)
  Caption tokens ──► BiGRU TextEncoder ──► e_txt (512-d, L2-normed) ──► GRU TextDecoder ──► Reconstructed caption

STAGE 2 — Residual Additive VAE (image -> image + text embedding)
  Training:
    Image ──► Frozen ResNet ──► Projection ──► v_img (512-d, L2-normed)
    Target output: y_target = v_img + α · e_txt
    VAE Encoder(v_img) ──► (μ, log σ²) ──► z ──► VAE Decoder ──► ŷ  ≈  v_img + α · e_txt
    (Optional CVAE mode: posterior q(z | v_img, e_txt), prior p(z | v_img))

  Testing (image ONLY):
    Image ──► v_img ──► VAE ──► ŷ
    Subtract image:  ê_txt = (ŷ - v_img) / α
    ê_txt ──► GRU TextDecoder ──► Predicted caption (+ diverse samples & nearest-neighbor check)
```

### Why Feature Space Instead of Raw Pixels?
Adding a small text embedding directly onto raw RGB pixels ($H \times W \times 3$) causes magnitude mismatch and forces the VAE to waste almost all capacity reconstructing background pixel textures rather than semantic caption meaning. Performing the addition and subtraction inside a shared, **L2-normalized 512-d embedding space** makes the exact algebraic identity `y_hat - v_img ≈ alpha * e_txt` well-conditioned, fast to train, and directly interpretable via cosine similarity.

### Key Features
- **Exact Add / Subtract Pipeline:** Literally computes `y_target = v_img + alpha * e_txt` during training and `e_txt_hat = (y_hat - v_img) / alpha` at test time.
- **Two Latent Modes:**
  - `vae` *(default)*: Standard image-only VAE matching the core idea 1-to-1.
  - `cvae`: Conditional VAE (`q(z | v_img, e_txt)` posterior, `p(z | v_img)` prior) to model Flickr8k's 5-captions-per-image diversity.
- **Fast Feature Caching:** Pre-extracts frozen ResNet-18/50 features once so every VAE epoch runs in ~1 second on a Kaggle GPU.
- **Rich Loss & Metrics:** Tracks combined MSE, KL divergence (with linear warmup), post-subtraction cosine similarity `cos(y_hat - v_img, e_txt)`, and corpus **BLEU-1 / BLEU-4** (zero NLTK downloads needed).
- **Kaggle Auto-Detection:** Automatically locates Flickr8k in `/kaggle/input` (both `captions.txt` and `Flickr8k.token.txt` formats), tries `kagglehub` if missing on Kaggle, and falls back to a built-in synthetic shape dataset (`demo`) for instant offline smoke tests.
- **Visual Diagnostics:** Automatically generates `training_curves.png` and `sample_predictions.png` comparing Ground Truth, Greedy Prediction from `y_hat - v_img`, Diverse Sampled Caption, and Nearest-Neighbor Retrieved Caption.

---

## Project Structure

```text
ImageCaption/
├── configs/
│   └── default.yaml       # Hyperparameters, dataset, and model settings
├── src/
│   ├── config.py          # Typed YAML config loader
│   ├── dataset.py         # Flickr8k loader, Kaggle auto-discovery, demo generator, feature cache
│   ├── models.py          # ImageFeatureBackbone, TextAutoencoder, ResidualCaptionVAE
│   ├── tokenizer.py       # Word tokenizer with vocab save/load
│   ├── train.py           # Two-stage training + BLEU & subtraction-recovery evaluation
│   ├── infer.py           # Single-image inference & test grid visualization
│   └── utils.py           # Seed, device, smoothed BLEU, plotting helpers
├── kaggle_run.py          # One-cell Kaggle clone/pull & run helper
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quick Start on Kaggle (One Cell)

1. Open a new Kaggle Notebook and turn on **GPU** (`Settings → Accelerator → GPU T4 x2` or `P100`).
2. *(Recommended)* Attach the **Flickr8k** dataset (`adityajn105/flickr8k`) via **Add Input**. *(If omitted, the script attempts `kagglehub` download or falls back to the built-in demo dataset.)*
3. Paste this into a **single cell** and run:

```python
import os, subprocess, sys
from IPython.display import Image, display

repo_url = "https://github.com/Youssef-Ebn-Yasser/ImageCaption.git"
repo_dir = "ImageCaption"
if not os.path.exists(os.path.join(repo_dir, ".git")):
    subprocess.run(["git", "clone", repo_url, repo_dir], check=True)
else:
    subprocess.run(["git", "-C", repo_dir, "pull", "--ff-only"], check=True)

subprocess.run(
    [sys.executable, "kaggle_run.py", "--skip-pull", "--dataset", "auto", "--mode", "vae"],
    cwd=repo_dir,
    check=True,
)

for plot in ("training_curves.png", "sample_predictions.png"):
    path = os.path.join(repo_dir, "outputs", plot)
    if os.path.exists(path):
        print(f"\n--- {plot} ---")
        display(Image(filename=path))
```

> Tip: Switch `--mode vae` to `--mode cvae` to compare Conditional VAE diverse caption generation, or add `--use-skip` to allow a residual skip connection in the VAE decoder.

---

## Local Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Fast offline smoke test using the built-in synthetic shape dataset
python src/train.py --dataset demo --backbone simple_cnn --no-pretrained --text-epochs 5 --vae-epochs 8

# Train on Flickr8k (standard VAE mode)
python src/train.py --dataset flickr8k --data-dir /path/to/flickr8k --mode vae

# Train on Flickr8k (Conditional VAE mode for diverse captions)
python src/train.py --dataset flickr8k --data-dir /path/to/flickr8k --mode cvae

# Caption any custom image
python src/infer.py --image path/to/photo.jpg --num-diverse 3
```

---

## Outputs Generated

After training finishes, the `outputs/` folder contains:
- `residual_caption_vae.pt` — Model weights + caption retrieval embedding bank
- `tokenizer.json` — Vocabulary learned on the training split only
- `metrics.json` — Best validation & held-out test metrics (`MSE`, `cos(y_hat, y)`, `cos(e_hat, e)`, `BLEU-1`, `BLEU-4`)
- `training_curves.png` — Stage 1 AE loss, Stage 2 VAE losses, recovery cosine similarity, and BLEU curves
- `sample_predictions.png` & `sample_predictions.json` — Visual test predictions with subtraction recovery scores

---

## License

MIT License — feel free to experiment, fork, and improve!
