"""Automated ablation suite runner for Q1-journal tables (item 8a-8f).

Runs:
  a) full method
  b) arch=pixel_conv (pure image-to-image autoencoder)
  c) arch=direct (no add/subtract, direct 5x768 regression head)
  d) alpha in {0.5, 1.0, 2.0}
  e) R in {1, 21, 147}
  f) leave-one-out: w/o centering, w/o set_matching, w/o caption_ce, w/o InfoNCE,
                    w/o EMA, w/o augmentation, w/o Stage 3, w/o reranking
  + optional loss sweep: caption_ce_weight in {0.8, 1.5}, cosine_weight in {4.0, 8.0}

Saves outputs/ablations.json and outputs/ablations_table.tex and prints LaTeX tables.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ProjectConfig, load_config
from src.train import run_single_seed
from src.utils import ensure_dir, format_ablation_latex, save_json


def _make_ablation_specs() -> List[Tuple[str, Callable[[ProjectConfig], None]]]:
    def _set_arch(arch: str, use_skip: bool = False):
        def fn(c: ProjectConfig):
            c.model.arch = arch
            c.model.use_skip_connection = use_skip
        return fn

    def _set_alpha(a: float):
        def fn(c: ProjectConfig): c.model.residual_alpha = a
        return fn

    def _set_r(r: int):
        def fn(c: ProjectConfig): c.text_encoder.repeat_count = r
        return fn

    def _flag(setter: Callable[[ProjectConfig], None]):
        return setter

    return [
        ("full_method", lambda c: None),
        ("pixel_conv_noskip", _set_arch("pixel_conv", False)),
        ("pixel_conv_skip", _set_arch("pixel_conv", True)),
        ("direct_no_add_sub", _set_arch("direct", False)),
        ("alpha_0.5", _set_alpha(0.5)),
        ("alpha_2.0", _set_alpha(2.0)),
        ("repeat_1", _set_r(1)),
        ("repeat_21", _set_r(21)),
        ("wo_centering", _flag(lambda c: setattr(c.text_encoder, "center_embeddings", False))),
        ("wo_set_matching", _flag(lambda c: setattr(c.model, "set_matching", False))),
        ("wo_caption_ce", _flag(lambda c: setattr(c.vae, "caption_ce_weight", 0.0))),
        ("wo_infonce", _flag(lambda c: setattr(c.vae, "contrastive_weight", 0.0))),
        ("wo_ema", _flag(lambda c: setattr(c.vae, "use_ema", False))),
        ("wo_augmentation", _flag(lambda c: setattr(c.vae, "use_augmentation", False))),
        ("wo_stage3", _flag(lambda c: setattr(c.stage3, "enabled", False))),
        ("wo_reranking", _flag(lambda c: setattr(c.runtime, "use_reranking", False))),
    ]


def _make_sweep_specs() -> List[Tuple[str, Callable[[ProjectConfig], None]]]:
    specs = []
    for ce in (0.8, 1.5):
        for cos_w in (4.0, 8.0):
            def fn(c: ProjectConfig, ce_=ce, cw_=cos_w):
                c.vae.caption_ce_weight = ce_
                c.vae.cosine_weight = cw_
            specs.append((f"sweep_ce{ce}_cos{int(cos_w)}", fn))
    return specs


def main() -> None:
    p = argparse.ArgumentParser(description="Run full ablation suite & export LaTeX tables")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--dataset", type=str, default="flickr8k")
    p.add_argument("--data-dir", type=str, default="")
    p.add_argument("--backbone", type=str, default=None)
    p.add_argument("--vae-epochs", type=int, default=None)
    p.add_argument("--text-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only", type=str, default="", help="Comma-separated ablation names to run")
    p.add_argument("--include-sweep", action="store_true")
    p.add_argument("--output-dir", type=str, default="outputs")
    args = p.parse_args()

    base_cfg = load_config(args.config)
    base_cfg.dataset.name = args.dataset
    if args.data_dir: base_cfg.dataset.data_dir = args.data_dir
    if args.backbone: base_cfg.model.backbone = args.backbone
    if args.vae_epochs is not None: base_cfg.vae.epochs = args.vae_epochs
    if args.text_epochs is not None: base_cfg.text_decoder.epochs = args.text_epochs
    if args.batch_size is not None: base_cfg.vae.batch_size = args.batch_size
    if args.max_samples: base_cfg.dataset.max_samples = args.max_samples
    base_cfg.runtime.seed = args.seed

    out_root = ensure_dir(args.output_dir)
    specs = _make_ablation_specs()
    if args.include_sweep:
        specs.extend(_make_sweep_specs())
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        specs = [(n, fn) for n, fn in specs if n in wanted]

    rows: List[Dict] = []
    raw_runs: Dict[str, Dict] = {}
    for idx, (name, mutator) in enumerate(specs, start=1):
        print(f"\n================ [{idx}/{len(specs)}] ABLATION: {name} ================", flush=True)
        cfg = copy.deepcopy(base_cfg)
        mutator(cfg)
        cfg.runtime.output_dir = str(out_root / "ablations" / name)
        res = run_single_seed(cfg, run_noise_exp=(name == "full_method"), skip_infer=True)
        t = res["test"]
        row = {
            "name": name,
            "bleu_1": t.get("bleu_1"),
            "bleu_4": t.get("bleu_4"),
            "meteor": t.get("meteor"),
            "rouge_l": t.get("rouge_l"),
            "cider": t.get("cider"),
            "cider_100": t.get("cider_100"),
            "spice": t.get("spice"),
            "txt_cosine": t.get("val_txt_cosine"),
            "div_1": t.get("div_1"),
            "div_2": t.get("div_2"),
            "evaluator": t.get("evaluator"),
        }
        rows.append(row)
        raw_runs[name] = res
        # Incremental save after every ablation so partial runs are never lost
        save_json({"dataset": args.dataset, "rows": rows, "runs": raw_runs}, out_root / "ablations.json")

    latex = format_ablation_latex(rows, caption=f"Ablation study on {args.dataset} (Karpathy test split).")
    (out_root / "ablations_table.tex").write_text(latex, encoding="utf-8")
    print("\n================ LATEX ABLATION TABLE ================\n", flush=True)
    print(latex, flush=True)
    print(f"\n[Saved] {out_root / 'ablations.json'} & {out_root / 'ablations_table.tex'}", flush=True)


if __name__ == "__main__":
    main()
