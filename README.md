# ImageCaption — `3×378×500` Element-Wise Conv-VAE + HuggingFace BERT

An experimental **PyTorch** image captioning architecture that encodes all **5 captions** of each image using **HuggingFace `bert-base-uncased`**, repeats the **`5 × 768`** embedding tensor **`100` times** across a **`3 × 378 × 500`** image tensor, adds it **element-wise** onto the target image, and trains a **Convolutional VAE** whose input is **only the normal image**.

At test time, we enter **only the normal image**, subtract it element-wise from the output, average the **100 repeats** back to **`5 × 768`**, and decode all 5 captions back into text!

---

## Exact Dimensions & Math

```text
Normal Input Image X       :  [3, 378, 500]  =  567,000 values   (scaled to [-1, 1])
5 Captions -> HF BERT      :  [5, 768]       =    3,840 values   (unit-norm per caption)
Repeat 100 Times           :  100 × 3,840    =  384,000 values   (<= 567,000; rest padded with 0)
Text Image Map E_img       :  [3, 378, 500]  =  567,000 values   (all 3 channels!)

TRAINING (input = ONLY normal image X):
  Y_target = X + α · E_img           (literal element-wise addition across 3 channels)
  Ŷ        = ConvVAE(X)              (outputs [3, 378, 500])

TESTING / REVERSE PROCESS (input = ONLY normal image X):
  1. Ŷ          = ConvVAE(X)
  2. Ê          = (Ŷ - X) / α        (literal element-wise subtraction)
  3. ê_bert     = mean(100 repeats)  -> [5, 768]   (100x repeat averaging gives 10x noise reduction!)
  4. captions   = BertTextDecoder(ê_bert[0..4])    -> 5 captions
```

---

## Project Structure

```text
ImageCaption/
├── configs/
│   └── default.yaml        # 3x378x500 image size, BERT model, 100x repeats, alpha, AMP
├── src/
│   ├── bert_encoder.py     # Direct HuggingFace BERT extractor + compact fp16 caching
│   ├── config.py           # Typed YAML config loader + capacity check
│   ├── dataset.py          # Flickr8k loader (5 caps/image), lazy 3x378x500 images, demo fallback
│   ├── models.py           # BertTextDecoder & FullResAdditiveConvVAE
│   ├── tokenizer.py        # Word tokenizer with JSON save/load
│   ├── train.py            # Two-stage training + 100x roundtrip check + BLEU evaluation
│   ├── infer.py            # Reverse-process inference (5 captions) + visual decomposition
│   └── utils.py            # Seed, device, smoothed BLEU, plots
├── kaggle_run.py           # One-cell Kaggle clone/pull & run helper
├── requirements.txt
├── LICENSE                 # MIT License
├── .gitignore
└── README.md
```

---

## Quick Start on Kaggle (One Cell)

1. Open a new Kaggle Notebook with **GPU** enabled (`Settings → Accelerator → GPU T4 x2` or `P100`).
2. *(Recommended)* Attach **Flickr8k** (`adityajn105/flickr8k`) via **Add Input**.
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

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
proc = subprocess.Popen(
    [
        sys.executable, "-u", "kaggle_run.py",
        "--skip-pull",
        "--dataset", "auto",
        "--arch", "residual",
        "--backbone", "resnet50",
        "--image-height", "378",
        "--image-width", "500",
        "--repeats", "147",
        "--beam-size", "3",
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

for plot in ("training_curves.png", "pixel_decomposition.png", "sample_predictions.png"):
    path = os.path.join(repo_dir, "outputs", plot)
    if os.path.exists(path):
        print(f"\n--- {plot} ---")
        display(Image(filename=path))
```

*(Swap `"--arch", "residual"` to `"--arch", "pixel_conv", "--use-skip"` to run the full conv-decoder ablation.)*

---

## Local Usage

```bash
pip install -r requirements.txt

# Train on Flickr8k (3x378x500, HuggingFace bert-base-uncased, 5x768 repeated 100x)
python src/train.py --dataset flickr8k --data-dir /path/to/flickr8k

# Fast smoke test using built-in synthetic demo dataset
python src/train.py --dataset demo --text-epochs 4 --vae-epochs 4 --max-samples 32 --batch-size 8

# Reverse-process inference on a single image
python src/infer.py --image path/to/photo.jpg
```

---

## Generated Outputs

- `bert_pixel_vae.pt` — Trained Conv-VAE, BERT→Text decoder, and retrieval bank
- `tokenizer.json` — Vocabulary learned on training captions only
- `metrics.json` — 100× roundtrip error, pixel MSE, residual MSE, `cos(Ŷ, X+αE)`, `cos(ê, e_bert)`, `BLEU-1`, `BLEU-4`
- `training_curves.png` — Loss curves, BERT recovery cosine, and BLEU
- `pixel_decomposition.png` — Side-by-side panels: `X`, `E_img`, `X + α·E_img`, `Ŷ`, `(Ŷ - X)/α`
- `sample_predictions.png` & `sample_predictions.json` — Held-out test captions (all 5 decoded slots)

---

## License

MIT License — see [LICENSE](LICENSE).
