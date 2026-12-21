"""One-cell Kaggle runner: clone/pull repo and run v3 training, noise study, or full ablations."""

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
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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
    p = argparse.ArgumentParser(description="Kaggle runner for v3 Additive/Subtractive VAE")
    p.add_argument("--dataset", type=str, default="auto", choices=["auto", "flickr8k", "flickr30k", "coco", "demo"])
    p.add_argument("--decoder-mode", type=str, default="retrieval", choices=["retrieval", "gru"])
    p.add_argument("--arch", type=str, default="residual", choices=["residual", "direct", "pixel_conv"])
    p.add_argument("--backbone", type=str, default="clip_vit_l14", choices=["clip_vit_l14", "dinov2_b", "resnet50", "resnet18"])
    p.add_argument("--repeats", type=int, default=147)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--vae-epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--seeds", type=str, default="")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--run-noise-exp", action="store_true")
    p.add_argument("--run-ablations", action="store_true")
    p.add_argument("--include-sweep", action="store_true")
    p.add_argument("--skip-pull", action="store_true")
    args = p.parse_args()

    work_dir = Path.cwd() if args.skip_pull else ensure_repo(REPO_URL, REPO_DIR)
    os.chdir(work_dir)

    # Ensure required packages (including pycocoevalcap) are installed
    try:
        import transformers, yaml, kagglehub, pycocoevalcap  # noqa: F401
    except ImportError:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])

    if args.run_ablations:
        cmd = [
            sys.executable, "-u", "src/ablations.py",
            "--config", "configs/default.yaml",
            "--dataset", args.dataset,
            "--backbone", args.backbone,
            "--vae-epochs", str(args.vae_epochs),
            "--batch-size", str(args.batch_size),
            "--max-samples", str(args.max_samples),
        ]
        if args.include_sweep:
            cmd.append("--include-sweep")
    else:
        cmd = [
            sys.executable, "-u", "src/train.py",
            "--config", "configs/default.yaml",
            "--dataset", args.dataset,
            "--decoder-mode", args.decoder_mode,
            "--arch", args.arch,
            "--backbone", args.backbone,
            "--repeats", str(args.repeats),
            "--alpha", str(args.alpha),
            "--vae-epochs", str(args.vae_epochs),
            "--batch-size", str(args.batch_size),
            "--grad-accum", str(args.grad_accum),
            "--beam-size", str(args.beam_size),
            "--max-samples", str(args.max_samples),
        ]
        if args.seeds:
            cmd.extend(["--seeds", args.seeds])
        if args.run_noise_exp:
            cmd.append("--run-noise-exp")

    run_cmd(cmd)

    try:
        from IPython.display import Image, display

        for name in ("training_curves.png", "noise_robustness.png", "pixel_decomposition.png", "sample_predictions.png"):
            path = Path("outputs") / name
            if path.exists():
                print(f"\n--- {name} ---", flush=True)
                display(Image(filename=str(path)))
    except Exception:
        pass


if __name__ == "__main__":
    main()
