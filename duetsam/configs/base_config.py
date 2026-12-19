base_config = {
    # Wave 5 EchoTrain semi-supervised engine upgrades (all default False).
    "soft_tta_teacher": False,
    # Wave 7 dual-quality TTA gate; 0.0 disables each criterion.
    "soft_tta_min_pred_iou": 0.0,
    "soft_tta_min_view_iou": 0.0,
    "enable_scale_copypaste": False,
    "enable_geom_aug": False,
    # Module ②: train only the SAM2 IoU-prediction head (iou_token +
    # iou_prediction_head, ~133K params) with 3-way multimask WTA + IoU MSE.
    "train_multimask_iou": False,
    "multimask_iou_weight": 0.5,
    "eval_interval": 1,
    "skip_initial_validation": False,
    "ema_rate": 0.999,
    "semi": {
        "enabled": True,
        "labeled_ratio": 0.1,
        "labeled_count": None,
        "seed": 1337,
        # With a small labeled subset, sample labeled examples more often so
        # supervised updates are not drowned out by pseudo-label updates.
        "labeled_batch_probability": 0.5,
    },
    "teacher_weight": 1.0,
    "anchor_weight": 1.0,
    "contrast_weight": 1.0,
    "supervised_weight": 1.0,   # GT 监督 loss 权重
    "supervised_iou_weight": 0.0,   # Plan A: GT-IoU 回归权重（0=关闭）
    "unsupervised_rampup_epochs": 3,
    "csv_keys": ["Dataset", "Name", "Prompt", "Mean IoU", "Mean F1", "epoch"],
    "prompt_generator": {
        "backend": "ifp",
        "ifp_root": "./assets",
        "alignment_checkpoint": "",
        "background_alignment_checkpoint": "",
        "dino_variant": "dino3h",
        "clip_variant": "clipl",
        "text_prompts": [],
        "background_text_prompts": [],
        "resize": 0,
        "score_threshold": None,
        "max_positive_points": 1,
        "min_positive_points": 1,
        "include_box": False,
        "labeled_prompt_mode": "gt",
        "labeled_gt_prompt_probability": 1.0,
        "fallback_confidence_threshold": None,
        "train_point_jitter_pixels": 0.0,
        "train_prompt_dropout": 0.0,
        # 可选的带正负号密集 mask 提示（256x256，来自 AlignCue 图）。
        "use_dense_mask_prompt": False,
        "dense_mask_form": "q75_2",
        "train_dense_mask_dropout": 0.0,
        "train_dense_mask_noise_std": 0.0,
        # Wave 4：彻底去掉离散点、密集图分辨率、patch 级结构化噪声。
        "pure_dense_prompt": False,
        "dense_dino_resize": "",
        "train_dense_structured_noise": False,
        "iterative_pseudo": {
            "enabled": False,
            "max_iters": 3,
            "teacher_iou_threshold": 0.5,
            "min_new_pixels": 32,
            "min_new_area_ratio": 0.001,
            "max_mask_area_ratio": 0.8,
            "min_overlap_ratio": 0.5,
            "max_new_area_ratio": 0.4,
            # Gate pseudo supervision on student/teacher mask agreement.
            # 0.0 disables the gate (historic behaviour).
            "min_student_teacher_iou": 0.0,
        },
    },
    "opt": {
        "learning_rate": 1e-4,
        "decoder_learning_rate": None,
        "weight_decay": 1e-4,
        "decay_factor": 10,
        "steps": [60000, 86666],
        "warmup_steps": 250,
        # "step" 保持历史行为；"cosine" 在 warmup 后余弦退火到 cosine_floor*lr。
        "lr_schedule": "step",
        "cosine_floor": 0.05,
    },
    "model": {
        "type": "sam2.1_hiera_l",
        # Historical fair-protocol WeSAM uses single-mask SAM2 decoding.
        # Kept for compatibility; model.py intentionally ignores this switch.
        "multimask_output": False,
        "sam2_config": "third_party/sam2/configs/sam2.1/sam2.1_hiera_l.yaml",
        "ckpt": "./checkpoints/sam2.1_hiera_large.pt",
        # 可选：解冻 sam_prompt_encoder 的 mask_downscaling / no_mask_embed。
        "train_mask_downscaling": False,
        "freeze": {
            "image_encoder": True,
            "prompt_encoder": True,
            "mask_decoder": True,
        },
    },
    "datasets": {
        "ISIC": {
            "root_dir": "./data/ISIC2018",
            "train_list": "./data/ISIC2018/manifests/train.csv",
            "test_list": "./data/ISIC2018/manifests/validation.csv",
        },
        "Kvasir": {
            "root_dir": "./data/kvasir-seg/organized/Kvasir",
            "train_list": "./data/kvasir-seg/organized/Kvasir/train.csv",
            "test_list": "./data/kvasir-seg/organized/Kvasir/validation.csv",
        },
        "Polyp": {
            "root_dir": "./data/kvasir-seg/organized",
            "train_list": "",
            "test_list": "",
        },
        # Medical datasets added for the CPAC-SAM comparison (same fair protocol).
        # Layout mirrors ISIC2018: manifests/{train,validation,test}.csv plus
        # {train,validation,test}/{images,masks}/. Paths are overwritten by the
        # manifest launcher at runtime.
        "ACDC": {
            "root_dir": "./data/ACDC",
            "train_list": "./data/ACDC/manifests/train.csv",
            "test_list": "./data/ACDC/manifests/validation.csv",
        },
        "JSRT": {
            "root_dir": "./data/JSRT",
            "train_list": "./data/JSRT/manifests/train.csv",
            "test_list": "./data/JSRT/manifests/validation.csv",
        },
        "BUSI": {
            "root_dir": "./data/BUSI",
            "train_list": "./data/BUSI/manifests/train.csv",
            "test_list": "./data/BUSI/manifests/validation.csv",
        },
        # ACDC one-vs-rest variants for per-class evaluation
        "ACDC-RV": {
            "root_dir": "./data/ACDC-RV",
            "train_list": "./data/ACDC-RV/manifests/train.csv",
            "test_list": "./data/ACDC-RV/manifests/validation.csv",
        },
        "ACDC-MYO": {
            "root_dir": "./data/ACDC-MYO",
            "train_list": "./data/ACDC-MYO/manifests/train.csv",
            "test_list": "./data/ACDC-MYO/manifests/validation.csv",
        },
        "ACDC-LV": {
            "root_dir": "./data/ACDC-LV",
            "train_list": "./data/ACDC-LV/manifests/train.csv",
            "test_list": "./data/ACDC-LV/manifests/validation.csv",
        },
    },
}
