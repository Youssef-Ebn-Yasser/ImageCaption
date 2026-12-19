"""One-cell Kaggle runner: clone/pull the GitHub repo and run training + visualization.

Paste this single block into a Kaggle Notebook cell (with GPU enabled):

    !git clone https://github.com/Youssef-Ebn-Yasser/ImageCaption.git 2>/dev/null || (cd ImageCaption && git pull)
    %cd ImageCaption
    !python kaggle_run.py --dataset auto --mode vae
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/Youssef-Ebn-Yasser/ImageCaption.git"
REPO_DIR = Path("ImageCaption")


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_repo(repo_url: str, target_dir: Path) -> Path:
    # Already inside the repo root?
    if (Path.cwd() / "src" / "train.py").exists():
        print(f"[Repo] Running inside existing repo: {Path.cwd()}")
        return Path.cwd()

    if (target_dir / ".git").exists():
        print(f"[Repo] Pulling latest updates in {target_dir}...")
        run_cmd(["git", "pull", "--ff-only"], cwd=target_dir)
    else:
        print(f"[Repo] Cloning {repo_url}...")
        run_cmd(["git", "clone", repo_url, str(target_dir)])
    return target_dir.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull repo and run Residual Additive VAE on Kaggle")
    parser.add_argument("--dataset", type=str, default="auto", choices=["auto", "flickr8k", "demo"])
    parser.add_argument("--mode", type=str, default="vae", choices=["vae", "cvae"])
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "resnet50", "simple_cnn"])
    parser.add_argument("--text-epochs", type=int, default=20)
    parser.add_argument("--vae-epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--use-skip", action="store_true")
    parser.add_argument("--skip-pull", action="store_true")
    args = parser.parse_args()

    work_dir = Path.cwd() if args.skip_pull else ensure_repo(REPO_URL, REPO_DIR)
    os.chdir(work_dir)

    # Install lightweight missing dependency (kagglehub / pyyaml) silently if needed
    try:
        import yaml  # noqa: F401
        import kagglehub  # noqa: F401
    except ImportError:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])

    cmd = [
        sys.executable,
        "src/train.py",
        "--config", "configs/default.yaml",
        "--dataset", args.dataset,
        "--mode", args.mode,
        "--backbone", args.backbone,
        "--text-epochs", str(args.text_epochs),
        "--vae-epochs", str(args.vae_epochs),
        "--batch-size", str(args.batch_size),
        "--alpha", str(args.alpha),
        "--max-samples", str(args.max_samples),
    ]
    if args.use_skip:
        cmd.append("--use-skip")

    run_cmd(cmd)

    # Display plots automatically when executed inside a Jupyter/Kaggle notebook
    try:
        from IPython.display import Image, display

        for img_name in ("training_curves.png", "sample_predictions.png"):
            img_path = Path("outputs") / img_name
            if img_path.exists():
                print(f"\n--- {img_name} ---")
                display(Image(filename=str(img_path)))
    except Exception:
        pass


if __name__ == "__main__":
    main()
