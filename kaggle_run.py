"""One-cell Kaggle runner: clone/pull the repo and train the 3x378x500 BERT Additive/Subtractive VAE."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/Youssef-Ebn-Yasser/ImageCaption.git"
REPO_DIR = Path("ImageCaption")


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def ensure_repo(repo_url: str, target_dir: Path) -> Path:
    if (Path.cwd() / "src" / "train.py").exists():
        print(f"[Repo] Running inside existing repo: {Path.cwd()}", flush=True)
        return Path.cwd()
    if (target_dir / ".git").exists():
        print(f"[Repo] Pulling latest updates in {target_dir}...", flush=True)
        run_cmd(["git", "pull", "--ff-only"], cwd=target_dir)
    else:
        print(f"[Repo] Cloning {repo_url}...", flush=True)
        run_cmd(["git", "clone", repo_url, str(target_dir)])
    return target_dir.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pull repo and run 3x378x500 Additive/Subtractive VAE + HuggingFace BERT on Kaggle"
    )
    parser.add_argument("--dataset", type=str, default="auto", choices=["auto", "flickr8k", "demo"])
    parser.add_argument("--arch", type=str, default="residual", choices=["residual", "pixel_conv"])
    parser.add_argument("--backbone", type=str, default="resnet50", choices=["resnet50", "resnet18"])
    parser.add_argument("--bert-model", type=str, default="bert-base-uncased")
    parser.add_argument("--image-height", type=int, default=378)
    parser.add_argument("--image-width", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=147)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--text-epochs", type=int, default=30)
    parser.add_argument("--vae-epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--use-skip", action="store_true")
    parser.add_argument("--no-set-matching", action="store_true")
    parser.add_argument("--no-centering", action="store_true")
    parser.add_argument("--skip-pull", action="store_true")
    args = parser.parse_args()

    work_dir = Path.cwd() if args.skip_pull else ensure_repo(REPO_URL, REPO_DIR)
    os.chdir(work_dir)

    try:
        import transformers  # noqa: F401
        import yaml  # noqa: F401
        import kagglehub  # noqa: F401
    except ImportError:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])

    cmd = [
        sys.executable,
        "-u",
        "src/train.py",
        "--config", "configs/default.yaml",
        "--dataset", args.dataset,
        "--arch", args.arch,
        "--backbone", args.backbone,
        "--bert-model", args.bert_model,
        "--image-height", str(args.image_height),
        "--image-width", str(args.image_width),
        "--repeats", str(args.repeats),
        "--alpha", str(args.alpha),
        "--text-epochs", str(args.text_epochs),
        "--vae-epochs", str(args.vae_epochs),
        "--batch-size", str(args.batch_size),
        "--beam-size", str(args.beam_size),
        "--max-samples", str(args.max_samples),
    ]
    if args.use_skip:
        cmd.append("--use-skip")
    if args.no_set_matching:
        cmd.append("--no-set-matching")
    if args.no_centering:
        cmd.append("--no-centering")

    run_cmd(cmd)

    try:
        from IPython.display import Image, display

        for img_name in ("training_curves.png", "pixel_decomposition.png", "sample_predictions.png"):
            img_path = Path("outputs") / img_name
            if img_path.exists():
                print(f"\n--- {img_name} ---", flush=True)
                display(Image(filename=str(img_path)))
    except Exception:
        pass


if __name__ == "__main__":
    main()
