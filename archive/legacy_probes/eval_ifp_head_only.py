"""Evaluate frozen SAM2 with an EXISTING IFP alignment head (no retraining).

Thin wrapper around run_ifp_direct_sam2_ablation.py that monkeypatches
train_ifp_head to install the given checkpoint instead of training a new one.

Usage:
  python eval_ifp_head_only.py --head-path <ckpt> --dataset {isic,polyp} \
      --gpu 0 --labeled-count N --budget-tag TAG --output-dir DIR \
      --seed 1337 --batch-size 16 \
      [--labeled-indices-file F] [--support-indices-file F]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ifp_alignment"))

import run_ifp_direct_sam2_ablation as R  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--head-path", required=True, type=Path)
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    R_args = R.parse_args()

    # Replicate run_ifp_direct_sam2_ablation.__main__ derived state.
    import json
    import os
    R_args.labeled_indices = (
        json.loads(R_args.labeled_indices_file.read_text(encoding="utf-8"))
        if R_args.labeled_indices_file else None
    )
    R_args.support_indices = (
        json.loads(R_args.support_indices_file.read_text(encoding="utf-8"))
        if R_args.support_indices_file else None
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = str(R_args.gpu)
    R_args.output_dir.mkdir(parents=True, exist_ok=True)

    head_source = args.head_path.resolve()
    if not head_source.is_file():
        raise FileNotFoundError(head_source)

    def reuse_head(output_dir: Path, support: Path, prompts, ns) -> Path:
        head_dir = output_dir / "ifp_alignment"
        head_dir.mkdir(parents=True, exist_ok=True)
        dst = head_dir / "ifp_medical_foreground_best.pt"
        shutil.copyfile(head_source, dst)
        print(f"[reuse-alignment] installed {head_source} -> {dst}", flush=True)
        return dst

    R.train_ifp_head = reuse_head

    R_args.output_dir.mkdir(parents=True, exist_ok=True)
    if R_args.dataset in {"isic", "both"}:
        R.run_isic(R_args)
    if R_args.dataset in {"polyp", "both"}:
        R.run_polyp(R_args)


if __name__ == "__main__":
    main()
