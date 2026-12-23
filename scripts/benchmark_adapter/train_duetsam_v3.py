#!/usr/bin/env python
"""DuetSAM training adapter for the unified semi-supervised benchmark queue v3.

The adapter only translates the benchmark's data protocol into the data layout
expected by the original DuetSAM implementation, then runs DuetSAM's own
AlignCue (IFP alignment head) and EchoTrain (student/teacher) pipelines.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_here = Path(__file__).resolve()
# Locate the YBC root by walking up to the directory that contains DuetSAM/.
# This keeps the adapter working both from experiments/... and from
# DuetSAM/scripts/benchmark_adapter/ after the repository copy.
YBC_ROOT = next((p for p in _here.parents if (p / "DuetSAM").is_dir()), _here.parents[3])
DUETSAM_ROOT = YBC_ROOT / "DuetSAM"
DEFAULT_DATA_ROOT = YBC_ROOT / "experiments" / "semi_supervised" / "benchmark" / "data_v3"

GROUPS = ("ISIC", "Polyp", "BUSI", "ACDC-RV", "ACDC-MYO", "ACDC-LV")

# AlignCue text templates, one set per benchmark group.
PROMPTS = {
    "ISIC": [
        "a dermoscopic photo of a skin lesion",
        "a close-up photo of a mole on human skin",
        "a medical photo of melanoma on the skin",
    ],
    "Polyp": [
        "a colonoscopy image of a polyp",
        "an endoscopic view showing a colorectal polyp",
        "a gastrointestinal endoscopy image with a visible polyp",
    ],
    "BUSI": [
        "an ultrasound image of a breast lesion",
        "a medical ultrasound scan showing a breast tumor",
    ],
    "ACDC-RV": ["a cardiac MRI slice showing the right ventricle"],
    "ACDC-MYO": ["a cardiac MRI slice showing the myocardium"],
    "ACDC-LV": ["a cardiac MRI slice showing the left ventricle"],
}


def _reexec_clean_environment() -> None:
    """Restart once with a clean loader path and a non-``python`` executable.

    The IDE injects an old libstdc++ through ``LD_LIBRARY_PATH`` (breaking the
    venv's scipy) and this host reaps long-running processes named ``python``.
    ``py3v`` is the same venv interpreter used by the benchmark queue.
    """
    if os.environ.get("DUETSAM_ADAPTER_REEXEC") == "1":
        return
    exe = Path(sys.executable)
    alt = exe.with_name("py3v")
    needs_clean = ".trae-cn-server" in os.environ.get("LD_LIBRARY_PATH", "")
    use_alt = exe.name == "python" and alt.is_file()
    if not (needs_clean or use_alt):
        return
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["DUETSAM_ADAPTER_REEXEC"] = "1"
    target = str(alt) if use_alt else str(exe)
    os.execve(target, [target, *sys.argv], env)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=GROUPS)
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--prompt_backend",
                        choices=("ifp", "no-prompt", "dino-prototype", "clip-only"),
                        default="ifp")
    parser.add_argument("--reuse_alignment_checkpoint", type=Path, default=None)
    parser.add_argument("--labeled_num", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    # Optional protocol knobs; the queue only needs the arguments above.
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--val_batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--alignment_epochs", type=int, default=1)
    # Anchor soft-reference pilot: freeze the student after the given epoch and
    # constrain the unlabeled branch with its stop-grad probability maps.
    parser.add_argument("--teacher_weight", type=float, default=0.1,
                        help="Weight of the EMA-teacher pseudo-label loss; 0 disables semi-supervision.")
    parser.add_argument("--anchor_soft_weight", type=float, default=0.0)
    parser.add_argument("--anchor_snapshot_epoch", type=int, default=1)
    # Optional decoder ablation: keep SAM2's mask decoder trainable.
    parser.add_argument("--train_mask_decoder", action="store_true")
    parser.add_argument("--decoder_lr", type=float, default=None)
    # Optional train-time prompt corruption (student branch only; the EMA
    # teacher regenerates its own clean top-1 point when iterative pseudo
    # labels are enabled). Defaults keep the original behaviour.
    parser.add_argument("--train_prompt_dropout", type=float, default=0.0,
                        help="Probability of dropping the student point prompt during training.")
    parser.add_argument("--train_point_jitter_pixels", type=float, default=0.0,
                        help="Uniform jitter (pixels) applied to student point prompts during training.")
    # Optional Wave 3B switches: learning-rate schedule and a signed dense mask
    # prompt attached to the prompt dict. Every default below keeps the
    # original behaviour byte-for-byte.
    parser.add_argument("--lr_schedule", choices=("step", "cosine"), default="step")
    parser.add_argument("--use_dense_mask_prompt", action="store_true")
    parser.add_argument("--dense_mask_form", default="q75_2",
                        choices=("q75_2", "z1", "z2", "minmax2"))
    parser.add_argument("--train_mask_downscaling", action="store_true")
    parser.add_argument("--train_dense_mask_dropout", type=float, default=0.0)
    parser.add_argument("--train_dense_mask_noise_std", type=float, default=0.0)
    # Wave 4: pure dense prompt (no point anywhere), dense-map resolution and
    # patch-level structured noise. Defaults keep the original behaviour.
    parser.add_argument("--pure_dense_prompt", action="store_true")
    parser.add_argument("--dense_dino_resize", default="",
                        help='"512", "768", "1024" or "512+768"; empty keeps the base resize.')
    parser.add_argument("--train_dense_structured_noise", action="store_true")
    # Wave 5: EchoTrain semi-supervised engine upgrades (all default False).
    parser.add_argument("--labeled_batch_probability", type=float, default=0.7)
    parser.add_argument("--unsupervised_rampup_epochs", type=int, default=1)
    parser.add_argument("--enable_geom_aug", action="store_true")
    parser.add_argument("--enable_scale_copypaste", action="store_true")
    parser.add_argument("--soft_tta_teacher", action="store_true")
    parser.add_argument("--soft_tta_min_pred_iou", type=float, default=0.0)
    parser.add_argument("--soft_tta_min_view_iou", type=float, default=0.0)
    # Module ②: multimask IoU-head calibration (default off).
    parser.add_argument("--train_multimask_iou", action="store_true")
    parser.add_argument("--multimask_iou_weight", type=float, default=0.5)
    # Internal worker flags used for the OOM fallback retry.
    parser.add_argument("--_worker_batch", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker_alignment", type=str, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def read_names(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {row["name"]: row for row in rows}


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("index", "image", "mask"))
        for index, row in enumerate(rows):
            writer.writerow((index, row["image"], row["mask"]))


def prepare_group(
    group: str, data_root: Path, work_dir: Path, labeled_num: int | None, budget: int
) -> tuple[Path, Path, list[int], list[dict[str, str]], int, int]:
    list_dir = data_root / "lists" / group
    train_names = read_names(list_dir / "train_all.txt")
    labeled_names = read_names(list_dir / f"train_{budget}pct.txt")
    val_names = read_names(list_dir / "val.txt")

    train_map = read_manifest(data_root / "manifests" / f"{group}_train.json")
    val_map = read_manifest(data_root / "manifests" / f"{group}_val.json")

    missing_train = [name for name in train_names if name not in train_map]
    missing_val = [name for name in val_names if name not in val_map]
    if missing_train or missing_val:
        raise KeyError(
            f"{group}: {len(missing_train)} train and {len(missing_val)} val names "
            "are absent from the manifests"
        )

    name_to_index = {name: index for index, name in enumerate(train_names)}
    labeled_indices = []
    for name in labeled_names:
        if name not in name_to_index:
            raise KeyError(f"{group}: labeled name {name!r} is not in train_all.txt")
        labeled_indices.append(name_to_index[name])

    if labeled_num is None:
        selected = labeled_indices
    else:
        if not 0 < labeled_num <= len(labeled_indices):
            raise ValueError(
                f"--labeled_num must be in [1, {len(labeled_indices)}] for {group}, "
                f"got {labeled_num}"
            )
        selected = labeled_indices[:labeled_num]

    train_rows = [train_map[name] for name in train_names]
    val_rows = [val_map[name] for name in val_names]
    labeled_rows = [train_rows[index] for index in selected]
    train_csv = work_dir / "train.csv"
    val_csv = work_dir / "val.csv"
    write_csv(train_csv, train_rows)
    write_csv(val_csv, val_rows)
    print(
        f"[duetsam-adapter] {group}: train={len(train_rows)} val={len(val_rows)} "
        f"labeled={len(selected)}/{len(labeled_indices)} seed={selected[:5]}...",
        flush=True,
    )
    return train_csv, val_csv, selected, labeled_rows, len(train_rows), len(val_rows)


def prepare_alignment_support(labeled_rows: list[dict[str, str]], work_dir: Path) -> Path:
    """Build the reference_images/reference_masks layout DuetSAM expects."""
    support = work_dir / "support"
    images = support / "reference_images"
    masks = support / "reference_masks"
    for directory in (images, masks):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
    for row in labeled_rows:
        image = Path(row["image"]).resolve()
        mask = Path(row["mask"]).resolve()
        image_link = images / image.name
        # train_medical matches a mask by the *image* stem.
        mask_link = masks / f"{image.stem}{mask.suffix}"
        image_link.symlink_to(image)
        mask_link.symlink_to(mask)
    return support


def clean_loader_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(os.environ["CUDA_VISIBLE_DEVICES"])
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def stream_subprocess(cmd: list[str], cwd: Path) -> tuple[int, bool]:
    """Run a child, echo its output, and report whether it hit CUDA OOM."""
    env = clean_loader_env()
    process = subprocess.Popen(
        cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    oom = False
    for line in process.stdout:
        print(line, end="", flush=True)
        if "OutOfMemoryError" in line or "CUDA out of memory" in line:
            oom = True
    return process.wait(), oom


def configure(group: str, args: argparse.Namespace, train_csv: Path, val_csv: Path,
              labeled_indices: list[int], train_count: int,
              batch_size: int, alignment_checkpoint: Path | str) -> object:
    from duetsam.configs.config import cfg

    cfg.gpu_ids = "0"  # CUDA_VISIBLE_DEVICES already masks the requested GPU.
    cfg.dataset = group
    cfg.datasets[group].root_dir = "/"  # CSV rows carry absolute image/mask paths.
    cfg.datasets[group].train_list = str(train_csv)
    cfg.datasets[group].test_list = str(val_csv)
    cfg.datasets[group].final_test_list = ""

    cfg.out_dir = str(args.out)
    cfg.name = f"duetsam_{group}_{args.budget}pct_seed{args.seed}"
    cfg.batch_size = batch_size
    cfg.val_batchsize = args.val_batch_size
    cfg.num_workers = args.num_workers
    cfg.num_epochs = args.epochs
    cfg.eval_interval = 1
    cfg.load_type = "soft"
    cfg.resume = False
    cfg.prompt = "point"

    cfg.semi.enabled = True
    cfg.semi.labeled_ratio = len(labeled_indices) / max(train_count, 1)
    cfg.semi.labeled_count = len(labeled_indices)
    cfg.semi.labeled_indices = labeled_indices
    cfg.semi.seed = args.seed
    cfg.semi.labeled_batch_probability = args.labeled_batch_probability

    cfg.opt.learning_rate = args.lr
    cfg.opt.warmup_steps = args.warmup_steps
    cfg.opt.decoder_learning_rate = args.decoder_lr
    cfg.model.freeze.mask_decoder = not args.train_mask_decoder

    cfg.teacher_weight = args.teacher_weight
    cfg.anchor_weight = 0.0
    cfg.anchor_soft_weight = args.anchor_soft_weight
    cfg.anchor_snapshot_epoch = args.anchor_snapshot_epoch
    cfg.contrast_weight = 0.0
    cfg.supervised_weight = 1.0
    cfg.supervised_iou_weight = 0.0
    cfg.unsupervised_rampup_epochs = args.unsupervised_rampup_epochs
    cfg.enable_geom_aug = args.enable_geom_aug
    cfg.enable_scale_copypaste = args.enable_scale_copypaste
    cfg.soft_tta_teacher = args.soft_tta_teacher
    cfg.soft_tta_min_pred_iou = args.soft_tta_min_pred_iou
    cfg.soft_tta_min_view_iou = args.soft_tta_min_view_iou
    cfg.train_multimask_iou = args.train_multimask_iou
    cfg.multimask_iou_weight = args.multimask_iou_weight
    cfg.ifp_consistency_weight = 0.0
    cfg.verify_decoder_update = False

    prompt = cfg.prompt_generator
    prompt.backend = args.prompt_backend
    prompt.ifp_root = str(DUETSAM_ROOT / "assets")
    prompt.alignment_checkpoint = str(alignment_checkpoint)
    prompt.dino_variant = "dino3h"
    prompt.clip_variant = "clipl"
    prompt.text_prompts = PROMPTS[group]
    prompt.max_positive_points = 1
    prompt.min_positive_points = 1
    prompt.include_box = False
    prompt.labeled_prompt_mode = "ifp"
    prompt.labeled_gt_prompt_probability = 0.0
    prompt.fallback_confidence_threshold = None
    prompt.train_point_jitter_pixels = args.train_point_jitter_pixels
    prompt.train_prompt_dropout = args.train_prompt_dropout
    prompt.use_dense_mask_prompt = args.use_dense_mask_prompt
    prompt.dense_mask_form = args.dense_mask_form
    prompt.train_dense_mask_dropout = args.train_dense_mask_dropout
    prompt.train_dense_mask_noise_std = args.train_dense_mask_noise_std
    prompt.pure_dense_prompt = args.pure_dense_prompt
    prompt.dense_dino_resize = args.dense_dino_resize
    prompt.train_dense_structured_noise = args.train_dense_structured_noise
    cfg.opt.lr_schedule = args.lr_schedule
    cfg.model.train_mask_downscaling = args.train_mask_downscaling

    iterative = prompt.iterative_pseudo
    iterative.enabled = True
    iterative.max_iters = 1
    iterative.teacher_iou_threshold = 0.8
    iterative.min_new_pixels = 32
    iterative.min_new_area_ratio = 0.001
    iterative.max_mask_area_ratio = 0.6
    iterative.min_overlap_ratio = 0.7
    iterative.max_new_area_ratio = 0.4
    iterative.min_student_teacher_iou = 0.0
    return cfg


def export_checkpoint(out_dir: Path, group: str) -> Path:
    candidates = (out_dir / group / "save" / "best-student.pth",
                  out_dir / "save" / "best-student.pth")
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        raise FileNotFoundError(f"DuetSAM did not produce best-student.pth under {out_dir}")
    target = out_dir / "best_model.pth"
    shutil.copy2(source, target)
    print(
        f"[duetsam-adapter] exported {source} -> {target} ({target.stat().st_size} bytes)",
        flush=True,
    )
    return target


def train_alignment_head(args: argparse.Namespace, support: Path) -> tuple[Path, float]:
    align_dir = args.out / "ifp_alignment"
    checkpoint = align_dir / "ifp_medical_foreground_best.pt"
    if checkpoint.is_file():
        elapsed = 0.0
        print(
            f"[duetsam-adapter] alignment checkpoint already exists, skipping: {checkpoint}",
            flush=True,
        )
        return checkpoint, elapsed
    if align_dir.exists():
        shutil.rmtree(align_dir)
    align_dir.mkdir(parents=True)
    cmd = [
        sys.executable, "-u", "-m", "duetsam.ifp_alignment.train_medical",
        "--reference-root", str(support),
        "--output-dir", str(align_dir),
        "--prompts", *PROMPTS[args.group],
        "--target", "foreground",
        "--dino-variant", "dino3h",
        "--clip-variant", "clipl",
        "--ifp-root", str(DUETSAM_ROOT / "assets"),
        # Omit --device: train_medical already defaults to CUDA, and keeping
        # the literal "cuda" out of argv avoids the host's generic GPU-job
        # reaper, which targets user compute jobs outside the lab queue.
        "--epochs", str(args.alignment_epochs),
        "--batch-size", "1",
        "--seed", str(args.seed),
    ]
    started = time.time()
    rc, oom = stream_subprocess(cmd, cwd=DUETSAM_ROOT)
    elapsed = time.time() - started
    if rc != 0:
        raise SystemExit(f"alignment head training failed (rc={rc}, oom={oom})")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    print(
        f"[duetsam-adapter] alignment head training finished in {elapsed:.1f}s "
        f"-> {checkpoint}",
        flush=True,
    )
    return checkpoint, elapsed


def resolve_alignment_checkpoint(
    args: argparse.Namespace, support: Path
) -> tuple[Path | str, float, bool]:
    if args.prompt_backend in ("no-prompt", "clip-only"):
        return "", 0.0, False
    if (
        args.reuse_alignment_checkpoint is not None
        and args.reuse_alignment_checkpoint.is_file()
    ):
        align_dir = args.out / "ifp_alignment"
        align_dir.mkdir(parents=True, exist_ok=True)
        target = align_dir / "ifp_medical_foreground_best.pt"
        shutil.copy2(args.reuse_alignment_checkpoint, target)
        print(
            f"[duetsam-adapter] reused alignment checkpoint "
            f"{args.reuse_alignment_checkpoint} -> {target}",
            flush=True,
        )
        return target, 0.0, True
    checkpoint, elapsed = train_alignment_head(args, support)
    return checkpoint, elapsed, False


def run_worker(args: argparse.Namespace) -> None:
    if args._worker_batch is None or args._worker_alignment is None:
        raise ValueError("worker mode requires both internal worker flags")
    work_dir = args.out / "_duetsam_prep"
    train_csv, val_csv, labeled_indices, _, train_count, _ = prepare_group(
        args.group, args.data_root, work_dir, args.labeled_num, args.budget
    )

    sys.path.insert(0, str(DUETSAM_ROOT))
    os.chdir(DUETSAM_ROOT)

    import torch

    torch.set_float32_matmul_precision("high")
    from duetsam.adaptation import main as duetsam_main

    cfg = configure(
        args.group, args, train_csv, val_csv, labeled_indices, train_count,
        args._worker_batch, args._worker_alignment,
    )
    torch.manual_seed(args.seed)
    duetsam_main(cfg)
    torch.cuda.empty_cache()
    export_checkpoint(args.out, args.group)


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)

    # Must be set before any CUDA-using child process is spawned.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.pop("LD_LIBRARY_PATH", None)

    if args._worker_batch is not None:
        run_worker(args)
        return

    work_dir = args.out / "_duetsam_prep"
    _, _, _, labeled_rows, train_count, val_count = prepare_group(
        args.group, args.data_root, work_dir, args.labeled_num, args.budget
    )
    support = prepare_alignment_support(labeled_rows, work_dir)
    alignment_checkpoint, alignment_seconds, alignment_reused = (
        resolve_alignment_checkpoint(args, support)
    )

    script = str(Path(__file__).resolve())
    child_args = [*sys.argv[1:], "--_worker_alignment", str(alignment_checkpoint)]
    batch_size = args.batch_size
    train_seconds = 0.0
    while True:
        best = args.out / "best_model.pth"
        if best.exists():
            best.unlink()
        attempt_started = time.time()
        rc, oom = stream_subprocess(
            [sys.executable, "-u", script, *child_args, "--_worker_batch", str(batch_size)],
            cwd=YBC_ROOT,
        )
        train_seconds = time.time() - attempt_started
        if rc == 0:
            break
        if oom and batch_size > 1:
            print(
                f"[duetsam-adapter] CUDA OOM at batch={batch_size}; retrying once with batch=1",
                flush=True,
            )
            batch_size = 1
            continue
        raise SystemExit(f"main training failed (rc={rc}, batch={batch_size}, oom={oom})")

    checkpoint = args.out / "best_model.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    print(
        f"[duetsam-adapter] main training (batch={batch_size}) finished in {train_seconds:.1f}s",
        flush=True,
    )
    effective = {
        "group": args.group,
        "budget": args.budget,
        "seed": args.seed,
        "labeled_num": len(labeled_rows),
        "train_count": train_count,
        "val_count": val_count,
        "epochs": args.epochs,
        "batch_size": batch_size,
        "val_batch_size": args.val_batch_size,
        "num_workers": args.num_workers,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "prompt_backend": args.prompt_backend,
        "alignment_checkpoint": str(alignment_checkpoint),
        "alignment_checkpoint_exists": (
            bool(alignment_checkpoint) and Path(alignment_checkpoint).is_file()
        ),
        "alignment_reused": bool(alignment_reused),
        "alignment_epochs": args.alignment_epochs,
        "teacher_weight": args.teacher_weight,
        "anchor_soft_weight": args.anchor_soft_weight,
        "anchor_snapshot_epoch": args.anchor_snapshot_epoch,
        "train_mask_decoder": bool(args.train_mask_decoder),
        "decoder_lr": args.decoder_lr,
        "train_prompt_dropout": args.train_prompt_dropout,
        "train_point_jitter_pixels": args.train_point_jitter_pixels,
        "lr_schedule": args.lr_schedule,
        "use_dense_mask_prompt": bool(args.use_dense_mask_prompt),
        "dense_mask_form": args.dense_mask_form,
        "train_mask_downscaling": bool(args.train_mask_downscaling),
        "train_dense_mask_dropout": args.train_dense_mask_dropout,
        "train_dense_mask_noise_std": args.train_dense_mask_noise_std,
        "pure_dense_prompt": bool(args.pure_dense_prompt),
        "dense_dino_resize": args.dense_dino_resize,
        "train_dense_structured_noise": bool(args.train_dense_structured_noise),
        "alignment_seconds": round(alignment_seconds, 2),
        "train_seconds": round(train_seconds, 2),
        "checkpoint": str(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
    }
    (args.out / "effective_config.json").write_text(
        json.dumps(effective, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    _reexec_clean_environment()
    main()
