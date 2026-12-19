# ImageCaption — Element-Wise Pixel-Space Conv-VAE

An experimental **PyTorch** image captioning architecture built around a pure image-to-image **Convolutional Variational Autoencoder (Conv-VAE)** using **literal element-wise image + text-embedding addition and subtraction**.

> **Core Idea:**
> - **Training:** Input **ONLY** the raw image $X \in [-1, 1]^{3 \times H \times W}$. Map the caption's text embedding $e_{\text{txt}} \in \mathbb{R}^{3 G^2}$ losslessly into an image-shaped tensor $E_{\text{img}} \in \mathbb{R}^{3 \times H \times W}$ and train the Conv-VAE to output the **element-wise sum**:
>   $$Y_{\text{target}} = X + \alpha \cdot E_{\text{img}}$$
> - **Inference:** Input **ONLY** the raw image $X$, generate $\hat{Y} = \text{ConvVAE}(X)$, **subtract the input image element-wise**:
>   $$\hat{E}_{\text{img}} = \frac{\hat{Y} - X}{\alpha}$$
>   invert $\hat{E}_{\text{img}}$ back to $\hat{e}_{\text{txt}}$, and decode the caption text!

---

## Architecture & Exact Invertible Mapping

```text
STAGE 1 — Text Autoencoder (learns a smooth, decodable 768-d caption embedding)
  Caption tokens ──► BiGRU TextEncoder ──► e_txt (768-d = 3×16×16, unit-norm) ──► GRU TextDecoder ──► Caption

STAGE 2 — Element-Wise Pixel-Space Conv-VAE
  Exact Invertible Mapping (zero learned parameters, roundtrip error ~1e-7):
    embed_to_image(e_txt):  reshape (3, G, G) ──► block-tile to (3, H, W)   [default: 16×16 → 64×64]
    image_to_embed(E_img):  avg-pool blocks   ──► flatten (3×G×G)

  Training (input = ONLY image X):
    X (3×H×W) ──► Conv2d Encoder ──► (μ, log σ²) ──► z ──► Upsample+Conv Decoder ──► Ŷ (3×H×W)
    Target (element-wise):  Y_target = X + α · E_img
    Loss = pixel MSE(Ŷ, Y_target) + cosine(unmap((Ŷ - X)/α), e_txt) + β·KL + caption CE

  Inference (input = ONLY image X):
    X ──► ConvVAE(X) ──► Ŷ ──► Ê = (Ŷ - X) / α ──► ê_txt = image_to_embed(Ê) ──► TextDecoder ──► Caption
```

### Key Features
- **True Image-to-Image Conv-VAE:** Only the image tensor `X` ever enters the network — in both training and inference.
- **Literal Element-Wise Sum & Subtraction:** Exact invertible block-tiling / average-pooling maps any `768`-dim text embedding to `(3, H, W)` and back with `~1e-7` max roundtrip error.
- **Visual Decomposition Output:** Automatically saves `pixel_decomposition.png` showing `Input X`, `Target E_img`, `Target X + α·E_img`, `Conv-VAE Output Ŷ`, and `Subtracted Residual (Ŷ - X)/α` side-by-side!
- **Artifact-Free Upsampling:** Uses `nearest Upsample + Conv2d` instead of raw transposed convolutions to prevent checkerboard artifacts in the subtracted residual.
- **Optional U-Net Skips (`--use-skip`):** Disabled by default (`false`) so the model is a pure bottleneck Conv-VAE; enable to test residual skip connections.
- **Kaggle Auto-Detection:** Auto-finds Flickr8k in `/kaggle/input` (`captions.txt` or `Flickr8k.token.txt`), downloads via `kagglehub` if missing on Kaggle, or falls back to the built-in synthetic `demo` dataset offline.

---

## Project Structure

```text
ImageCaption/
├── configs/
│   └── default.yaml       # Image size, grid size, alpha, Conv-VAE & training settings
├── src/
│   ├── config.py          # Typed YAML config loader
│   ├── dataset.py         # Flickr8k loader, compact uint8 image cache, demo generator
│   ├── models.py          # TextAutoencoder & PixelResidualCaptionVAE (pure Conv-VAE)
│   ├── tokenizer.py       # Word tokenizer with vocab save/load
│   ├── train.py           # Two-stage training + roundtrip check + BLEU evaluation
│   ├── infer.py           # Single-image inference + pixel decomposition & prediction grids
│   └── utils.py           # Seed, device, smoothed BLEU, Matplotlib visualizations
├── kaggle_run.py          # One-cell Kaggle clone/pull & run helper
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

---

## Quick Start on Kaggle (One Cell)

1. Open a new Kaggle Notebook with **GPU** enabled (`Settings → Accelerator → GPU T4 x2` or `P100`).
2. *(Recommended)* Attach the **Flickr8k** dataset (`adityajn105/flickr8k`) via **Add Input**.
3. Paste and run this **single cell**:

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
    [sys.executable, "kaggle_run.py", "--skip-pull", "--dataset", "auto", "--image-size", "64", "--grid-size", "16"],
    cwd=repo_dir,
    check=True,
)

for plot in ("training_curves.png", "pixel_decomposition.png", "sample_predictions.png"):
    path = os.path.join(repo_dir, "outputs", plot)
    if os.path.exists(path):
        print(f"\n--- {plot} ---")
        display(Image(filename=path))
```

---

## Local Usage

```bash
pip install -r requirements.txt

# Fast offline smoke test (built-in synthetic shape dataset)
python src/train.py --dataset demo --text-epochs 5 --vae-epochs 10 --max-samples 80

# Train on Flickr8k
python src/train.py --dataset flickr8k --data-dir /path/to/flickr8k --image-size 64 --grid-size 16 --alpha 1.0

# Optional: compare with U-Net skip connections inside the Conv-VAE
python src/train.py --dataset flickr8k --data-dir /path/to/flickr8k --use-skip

# Caption a single image
python src/infer.py --image path/to/photo.jpg --num-diverse 3
```

---

## Outputs Generated

- `pixel_residual_vae.pt` — Trained weights + caption retrieval bank
- `tokenizer.json` — Vocabulary learned on the training split only
- `metrics.json` — Roundtrip error, pixel MSE, residual MSE, `cos(Ŷ, X+αE)`, `cos(ê, e_gt)`, `BLEU-1`, `BLEU-4`
- `training_curves.png` — Stage 1 & Stage 2 loss curves, recovery cosine, and BLEU
- `pixel_decomposition.png` — Side-by-side panels: `X`, `E_img`, `X + α·E_img`, `Ŷ`, and `(Ŷ - X)/α`
- `sample_predictions.png` & `sample_predictions.json` — Held-out test captions & nearest-neighbor checks

---

## License

MIT License — see [LICENSE](LICENSE).
