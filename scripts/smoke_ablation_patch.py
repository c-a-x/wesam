#!/usr/bin/env python3
"""CPU-only smoke tests for the ablation compatibility patches."""
from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

torch.set_num_threads(1)

import duetsam.adaptation as A  # noqa: E402
from duetsam.ifp_alignment.ablation_prompt_generators import NoPromptGenerator  # noqa: E402


def load_adapter():
    path = ROOT / "scripts" / "benchmark_adapter" / "train_duetsam_v3.py"
    spec = importlib.util.spec_from_file_location("train_duetsam_v3_smoke", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class DummyFabric:
    device = torch.device("cpu")
    global_rank = 0

    def print(self, *args, **kwargs):
        pass

    def autocast(self):
        return contextlib.nullcontext()

    def backward(self, loss):
        loss.backward()

    def log_dict(self, *args, **kwargs):
        pass


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.tensor(0.0))
        self.image_embeddings = None
        self.vision_pos_enc = None
        self.high_res_feats = None
        self.calls = 0

    def encode(self, images):
        return torch.zeros(images.shape[0], 1)

    def forward(self, images, prompts):
        self.calls += 1
        b = images.shape[0]
        pred_masks = [self.param + torch.zeros(1, 32, 32) for _ in range(b)]
        ious = [torch.zeros(1, 1) for _ in range(b)]
        return None, pred_masks, ious, None


class DummyTeacher(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.fail = fail
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.image_embeddings = None
        self.vision_pos_enc = None
        self.high_res_feats = None
        self.calls = 0

    def forward(self, images, prompts):
        self.calls += 1
        if self.fail:
            raise AssertionError("teacher forward should have been skipped")
        b = images.shape[0]
        logits = torch.full((1, 32, 32), -4.0)
        logits[0, 4:12, 4:12] = 4.0
        return None, [logits.clone() for _ in range(b)], [torch.full((1, 1), 0.9) for _ in range(b)], None


class DummyPointPromptGenerator:
    requires_gt_masks = False

    def __call__(self, images, gt_masks=None):
        b = images.shape[0]
        return [
            {
                "in_points": (
                    torch.tensor([[[16.0, 16.0]]]),
                    torch.ones((1, 1), dtype=torch.int),
                ),
                "in_box": None,
            }
            for _ in range(b)
        ]


class DummyOptimizer:
    def __init__(self):
        self.param_groups = [{"lr": 1e-3}]
        self.steps = 0

    def step(self):
        self.steps += 1

    def zero_grad(self):
        pass


class DummyScheduler:
    def step(self):
        pass


def make_cfg(tmp: Path, *, prompt_backend="ifp", teacher_weight=0.25,
             copypaste=False, soft_tta=False):
    return SimpleNamespace(
        name="smoke",
        num_epochs=1,
        eval_interval=1,
        max_nums=10,
        verify_decoder_update=False,
        out_dir=str(tmp),
        ema_rate=0.99,
        teacher_weight=teacher_weight,
        anchor_weight=0.0,
        anchor_soft_weight=0.0,
        contrast_weight=0.0,
        supervised_weight=1.0,
        supervised_iou_weight=0.0,
        unsupervised_rampup_epochs=1,
        ifp_consistency_weight=0.0,
        train_multimask_iou=False,
        multimask_iou_weight=0.5,
        soft_tta_teacher=soft_tta,
        soft_tta_min_pred_iou=0.75 if soft_tta else 0.0,
        soft_tta_min_view_iou=0.70 if soft_tta else 0.0,
        enable_scale_copypaste=copypaste,
        copypaste_prob=1.0,
        model=SimpleNamespace(freeze=SimpleNamespace(mask_decoder=True)),
        prompt_generator=SimpleNamespace(
            backend=prompt_backend,
            labeled_prompt_mode="ifp",
            labeled_gt_prompt_probability=0.0,
            train_point_jitter_pixels=0.0,
            train_prompt_dropout=0.0,
            train_dense_mask_dropout=0.0,
            train_dense_mask_noise_std=0.0,
            train_dense_structured_noise=False,
            fallback_confidence_threshold=None,
            iterative_pseudo=SimpleNamespace(enabled=False, min_student_teacher_iou=0.0),
        ),
    )


def make_batch():
    images = torch.rand(2, 3, 32, 32)
    gt_labeled = torch.zeros(1, 32, 32)
    gt_labeled[0, 4:12, 4:12] = 1.0
    gt_unlabeled = torch.zeros(1, 32, 32)
    gt_masks = [gt_labeled, gt_unlabeled]
    has_gts = [True, False]
    bboxes = [None, None]
    return images, images.clone(), bboxes, gt_masks, has_gts


def run_train_smoke(cfg, prompt_generator, teacher_model, copypaste_patch=None):
    fabric = DummyFabric()
    model = DummyModel()
    optimizer = DummyOptimizer()
    scheduler = DummyScheduler()
    batch = make_batch()
    patches = [
        mock.patch.object(A, "validate", return_value=(0.5, 0.5)),
        mock.patch.object(A, "save_evaluated_checkpoint", return_value=None),
    ]
    if copypaste_patch is not None:
        patches.append(mock.patch.object(A, "_copypaste_sample", new=copypaste_patch))
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        A.train_sam(
            cfg, fabric, model, None, teacher_model, None,
            optimizer, scheduler, [batch], [],
            None, None, prompt_generator=prompt_generator,
            eval_prompt_generator=prompt_generator,
        )
    return model, teacher_model, optimizer


def main():
    # --- Adapter argument / alignment resolution / configure smoke ---
    adapter = load_adapter()
    with tempfile.TemporaryDirectory(prefix="duetsam-smoke-") as td:
        tmp = Path(td)
        argv = sys.argv
        try:
            sys.argv = ["train_duetsam_v3.py", "--group", "BUSI",
                        "--out", str(tmp / "out_default")]
            args = adapter.parse_args()
            assert args.prompt_backend == "ifp"
            assert args.reuse_alignment_checkpoint is None
            called = {"n": 0}

            def fake_train_head(a, support):
                called["n"] += 1
                p = tmp / "out_default" / "ifp_alignment" / "ifp_medical_foreground_best.pt"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"fake-ifp")
                return p, 1.25

            with mock.patch.object(adapter, "train_alignment_head", side_effect=fake_train_head):
                ckpt, sec, reused = adapter.resolve_alignment_checkpoint(args, tmp / "support")
            assert called["n"] == 1 and not reused and sec == 1.25 and Path(ckpt).is_file()
            cfg = adapter.configure("BUSI", args, tmp / "train.csv", tmp / "val.csv",
                                    [0], 10, 2, ckpt)
            assert cfg.prompt_generator.backend == "ifp"
            assert str(cfg.prompt_generator.alignment_checkpoint) == str(ckpt)
            print("PASS from adapter default ifp path")

            # reuse alignment checkpoint
            existing = tmp / "existing.pt"
            existing.write_bytes(b"reuse-me")
            sys.argv = ["train_duetsam_v3.py", "--group", "BUSI",
                        "--out", str(tmp / "out_reuse"),
                        "--prompt_backend", "ifp",
                        "--reuse_alignment_checkpoint", str(existing)]
            args = adapter.parse_args()
            called["n"] = 0
            with mock.patch.object(adapter, "train_alignment_head", side_effect=fake_train_head):
                ckpt, sec, reused = adapter.resolve_alignment_checkpoint(args, tmp / "support")
            assert called["n"] == 0 and reused and sec == 0.0
            assert Path(ckpt).read_bytes() == b"reuse-me"
            print("PASS adapter reuse_alignment_checkpoint path")

            # no-prompt / clip-only paths
            for backend in ("no-prompt", "clip-only"):
                sys.argv = ["train_duetsam_v3.py", "--group", "BUSI",
                            "--out", str(tmp / f"out_{backend}"),
                            "--prompt_backend", backend]
                args = adapter.parse_args()
                assert args.prompt_backend == backend
                with mock.patch.object(adapter, "train_alignment_head",
                                       side_effect=AssertionError("should skip alignment")):
                    ckpt, sec, reused = adapter.resolve_alignment_checkpoint(args, tmp / "support")
                assert ckpt == "" and sec == 0.0 and not reused
                cfg = adapter.configure("BUSI", args, tmp / "train.csv", tmp / "val.csv",
                                        [0], 10, 2, ckpt)
                assert cfg.prompt_generator.backend == backend
                assert cfg.prompt_generator.alignment_checkpoint == ""
            print("PASS adapter no-prompt/clip-only skip-alignment paths")
        finally:
            sys.argv = argv

    # --- adaptation helpers / copypaste smoke ---
    zeros = SimpleNamespace(teacher_weight=0.0, anchor_weight=0.0,
                            anchor_soft_weight=0.0, contrast_weight=0.0)
    assert A._unsupervised_objective_enabled(zeros) is False
    assert A._unsupervised_objective_enabled(SimpleNamespace(teacher_weight=0.25)) is True
    assert A._unsupervised_objective_enabled(SimpleNamespace(anchor_soft_weight=0.1)) is True
    policy = SimpleNamespace(
        train_prompt_dropout=0.0, train_point_jitter_pixels=0.0,
        train_dense_mask_dropout=0.0, train_dense_mask_noise_std=0.0,
        train_dense_structured_noise=False, fallback_confidence_threshold=None,
    )
    weak = torch.rand(3, 32, 32)
    tp = torch.ones(1, 32, 32)
    tw = torch.ones(1, 32, 32)
    fake_single = lambda *a, **k: (weak, torch.ones(1, 32, 32), torch.ones(1, 32, 32), torch.ones(1, 32, 32))
    with mock.patch.object(A, "_scale_copypaste_single", side_effect=fake_single), \
         mock.patch.object(A, "_apply_strong_photometric", side_effect=lambda x: x):
        out = A._copypaste_sample(
            weak, tp, tw, None, lambda _: None, policy, (32, 32),
            dataset="Polyp", prob=1.0,
        )
    assert out is not None and out[2] is None
    assert NoPromptGenerator(torch.device("cpu"))(weak.unsqueeze(0)) is None
    assert A.apply_prompt_policy(None, policy, (32, 32), training=True) is None
    print("PASS adaptation no-prompt copypaste prompt=None guards")

    # --- full lightweight train_sam CPU integration scenarios ---
    with tempfile.TemporaryDirectory(prefix="duetsam-train-smoke-") as td:
        tmp = Path(td)
        # Scenario 1: default point-prompt path (ifp-like), full teacher path
        cfg = make_cfg(tmp / "ifp", prompt_backend="ifp", teacher_weight=0.25,
                       copypaste=False, soft_tta=False)
        model, teacher, opt = run_train_smoke(cfg, DummyPointPromptGenerator(), DummyTeacher())
        assert model.calls == 1 and teacher.calls == 1 and opt.steps == 1
        print("PASS train_sam default point-prompt path")

        # Scenario 2: no-prompt + copypaste + soft_tta path
        cfg = make_cfg(tmp / "noprompt", prompt_backend="no-prompt", teacher_weight=0.25,
                       copypaste=True, soft_tta=True)
        fake_cp = lambda image_weak, target_p, target_w, *a, **k: (
            image_weak, image_weak, None, target_p, target_w
        )
        model, teacher, opt = run_train_smoke(
            cfg, NoPromptGenerator(torch.device("cpu")), DummyTeacher(), copypaste_patch=fake_cp
        )
        assert model.calls == 1 and teacher.calls == 2 and opt.steps == 1
        print("PASS train_sam no-prompt + copypaste + soft_tta path")

        # Scenario 3: teacher_weight=0 must skip teacher forward entirely
        cfg = make_cfg(tmp / "suponly", prompt_backend="ifp", teacher_weight=0.0,
                       copypaste=False, soft_tta=False)
        model, teacher, opt = run_train_smoke(cfg, DummyPointPromptGenerator(), DummyTeacher(fail=True))
        assert model.calls == 1 and teacher.calls == 0 and opt.steps == 1
        print("PASS train_sam teacher_weight=0.0 skip-teacher path")

    print("ALL SMOKE TESTS PASS")


if __name__ == "__main__":
    main()
