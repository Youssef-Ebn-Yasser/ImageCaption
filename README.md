# ImageCaption — `3×378×500` Element-Wise Additive/Subtractive VAE + HuggingFace BERT (v3)

An experimental **PyTorch** image captioning framework built for **Q1-journal evaluation** that encodes all **5 captions** per image with **HuggingFace `bert-base-uncased`** (centered to eliminate anisotropy), repeats the **`5 × 768`** embedding tensor **`R`** times (up to `147×`) across a **`3 × 378 × 500`** image tensor, adds it **element-wise** onto the target image, and trains a **patch-token Transformer-slot VAE** whose input is **only the normal image `X`**.

At test time, we enter **only the normal image `X`**, subtract it element-wise from `Ŷ`, average the **`R`** repeats back to **`5 × 768`**, and decode all 5 captions with cycle-consistency BERT reranking and Minimum Bayes Risk (MBR) consensus selection.

See [CHANGELOG.md](CHANGELOG.md) for the complete list of v3 flags and features.

---

## Key Features (v3)

- **Hard Novelty Preserved:** Input is strictly `X [3, 378, 500]`; target is `Y = X + α·E_img`; reverse process is `Ê = (Ŷ - X)/α` → average `R` repeats → `5×768` → text decoder.
- **Stronger Patch-Token Encoders:** `--backbone clip_vit_l14` (internal 336px), `--backbone dinov2_b` (internal 224px), `resnet50`, `resnet18` — `X` itself stays `378×500` for add/subtract!
- **Slot Cross-Attention Decoder:** 5 learned slot queries + 2-layer `nn.TransformerDecoder` (`d=768`) conditioned on VAE latent `z` (`--no-slot-decoder` reverts to MLP).
- **Regularisation:** Train-time augmentation (`RandomResizedCrop(0.7-1.0)`, HFlip, `ColorJitter`) applied to `X` **before** building `Y_target`, `ModelEMA` (`decay=0.999`), backbone freeze/unfreeze + layer-wise LR decay, `weight_decay=0.05` on head, checkpoint selection strictly by **val CIDEr**.
- **Stage 3 Decoder Adaptation:** Freezes VAE, adapts GRU decoder on 50% recovered `ê` + 50% clean GT (`stage3.epochs=6`), then optional tiny-LR joint fine-tuning (`stage3.joint_epochs=2`).
- **Autoencoder-Aware Inference:** Cycle-consistency BERT reranking over top-5 beams + MBR consensus slot selection + separate `all 5 slots vs 5 refs` protocol + val-tuned `length_penalty`.
- **InfoNCE Memory Queue:** 4096-embedding FIFO negative queue prevents contrastive saturation.
- **Publication Protocol:** Karpathy splits for **Flickr8k** (`6k/1k/1k`), **Flickr30k** (`29k/1k/1k`), and **MS-COCO** (`113k/5k/5k`), `pycocoevalcap` (`BLEU-1..4, METEOR, ROUGE-L, CIDEr, SPICE`), and `--seeds 42,123,2024`.
- **Repeat-Averaging Robustness & Ablations:** `--run-noise-exp` tests `std ∈ {0, 0.1, 0.3, 0.5}` × `R ∈ {1, 7, 21, 49, 147}` and plots CIDEr vs `R`; `src/ablations.py` exports `outputs/ablations.json` and booktabs LaTeX tables (`outputs/ablations_table.tex`).

---

## Quick Start on Kaggle (One Cell)

1. Open a new Kaggle Notebook with **GPU** enabled (`Settings → Accelerator → GPU T4 x2` or `P100`).
2. Attach **Flickr8k** (`adityajn105/flickr8k`), **Flickr30k**, or **MS-COCO**.
3. Paste and run this cell:

```python
import os, subprocess, sys
from IPython.display import Image, display

repo_url = "https://github.com/Youssef-Ebn-Yasser/ImageCaption.git"
repo_dir = "ImageCaption"
if not os.path.exists(os.path.join(repo_dir, ".git")):
    subprocess.run(["git", "clone", repo_url, repo_dir], check=True)
else:
    subprocess.run(["git", "-C", repo_dir, "pull", "--ff-only"], check=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
proc = subprocess.Popen(
    [
        sys.executable, "-u", "kaggle_run.py",
        "--skip-pull",
        "--dataset", "auto",
        "--arch", "residual",
        "--backbone", "clip_vit_l14",
        "--repeats", "147",
        "--vae-epochs", "15",
        "--batch-size", "16",
        "--grad-accum", "2",
        "--beam-size", "5",
        "--run-noise-exp",
    ],
    cwd=repo_dir,
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise RuntimeError(f"kaggle_run.py exited with status {ret}")

for plot in ("training_curves.png", "noise_robustness.png", "pixel_decomposition.png", "sample_predictions.png"):
    path = os.path.join(repo_dir, "outputs", plot)
    if os.path.exists(path):
        print(f"\n--- {plot} ---")
        display(Image(filename=path))
```

*(Add `"--run-ablations"` to run the full ablation suite and print the LaTeX table, or `"--seeds", "42,123,2024"` for 3-seed mean ± std!)*

---

## Local CLI Examples

```bash
pip install -r requirements.txt

# Main method (CLIP-ViT-L/14 + 5 slot queries + EMA + Stage 3 + reranking + MBR)
python src/train.py --dataset flickr8k --backbone clip_vit_l14 --run-noise-exp

# 3-seed evaluation
python src/train.py --dataset flickr8k --seeds 42,123,2024

# Full ablation table + LaTeX export
python src/ablations.py --dataset flickr8k --include-sweep
```

## License

MIT License — see [LICENSE](LICENSE).
