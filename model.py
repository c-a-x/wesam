import os
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.build_sam import build_sam2
from sam_lora import LoRA_Sam2
from configs.config import cfg


class Model(nn.Module):
    mask_threshold: float = 0.0

    def __new__(cls, cfg=None):
        # ``copy.deepcopy`` rebuilds instances through ``cls.__new__(cls)``
        # without arguments, so tolerate a missing cfg and skip the dispatch.
        if cfg is None:
            return super().__new__(cls)

        # Evaluation scripts do not expose SAM-backbone flags.  Allow a
        # process-level override so the same scripts can load SAM1 runs.
        if os.environ.get("WESAM_SAM_BACKBONE", "").lower() == "sam1":
            cfg.model.type = "sam1_vit_b"
            cfg.model.ckpt = os.environ.get(
                "WESAM_SAM1_CKPT",
                str(Path(__file__).resolve().parent.parent / "CPAC-SAM"
                    / "checkpoints" / "sam_vit_b_01ec64.pth"),
            )
            cfg.model.image_size = int(os.environ.get("WESAM_SAM1_IMAGE_SIZE", "224"))
            cfg.model.lora_rank = int(os.environ.get("WESAM_SAM1_LORA_RANK", "4"))

        # Dispatch to the SAM1 ViT-B implementation while keeping every
        # existing ``Model(cfg)`` call site unchanged.
        backbone = str(getattr(cfg.model, "type", "")).lower()
        if backbone.startswith("sam1"):
            from sam1_model import SAM1Model
            return SAM1Model(cfg)
        return super().__new__(cls)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.image_embeddings = None
        self.vision_pos_enc = None
        self.high_res_feats = None

    def setup(self):
        self.model = build_sam2(
            config_file=self.cfg.model.sam2_config,
            ckpt_path=self.cfg.model.ckpt,
            device="cpu",  # fabric will move to correct device
            mode="train",
        )

        self.model.train()
        if self.cfg.model.freeze.image_encoder:
            for param in self.model.image_encoder.parameters():
                param.requires_grad = False
        if self.cfg.model.freeze.prompt_encoder:
            for param in self.model.sam_prompt_encoder.parameters():
                param.requires_grad = False
        if self.cfg.model.freeze.mask_decoder:
            for param in self.model.sam_mask_decoder.parameters():
                param.requires_grad = False

        self.finetune()
        # LoRA 初始化会冻结解码器，在其后落实本次实验的冻结设置。
        self.model.sam_mask_decoder.requires_grad_(not self.cfg.model.freeze.mask_decoder)
        # 可选：解冻 SAM2 提示编码器里负责嵌入密集 mask 提示的两个小模块。
        # 二者合计约 4.9K 参数，momentum_update 会按 requires_grad 自动做 EMA。
        if bool(getattr(self.cfg.model, "train_mask_downscaling", False)):
            for module in (self.model.sam_prompt_encoder.mask_downscaling,
                           self.model.sam_prompt_encoder.no_mask_embed):
                module.requires_grad_(True)
            prompt_trainable = sum(
                param.numel() for param in self.model.sam_prompt_encoder.parameters()
                if param.requires_grad
            )
            print(
                "[model] trainable prompt-encoder parameters "
                f"(mask_downscaling + no_mask_embed): {prompt_trainable:,}",
                flush=True,
            )

        if bool(getattr(self.cfg, "train_multimask_iou", False)):
            decoder = self.model.sam_mask_decoder
            decoder.iou_token.requires_grad_(True)
            decoder.iou_prediction_head.requires_grad_(True)
            iou_params = (
                sum(p.numel() for p in decoder.iou_token.parameters())
                + sum(p.numel() for p in decoder.iou_prediction_head.parameters())
            )
            decoder_params = sum(p.numel() for p in decoder.parameters())
            trainable_decoder = sum(
                p.numel() for p in decoder.parameters() if p.requires_grad
            )
            print(
                "[model] train_multimask_iou: trainable IoU head "
                f"{iou_params:,} params; decoder total {decoder_params:,}, "
                f"trainable {trainable_decoder:,}",
                flush=True,
            )

    def finetune(self):
        LoRA_Sam2(self.model, 4)

    def reset_parameters(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if "linear_a" in name:
                    nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                if "linear_b" in name:
                    nn.init.zeros_(param)

    @property
    def image_size(self):
        return self.model.image_size

    def forward(self, images, prompts=None, prompt_mode=None):
        _, _, H, W = images.shape
        image_embeddings = self.encode(images)
        pred_masks, ious, res_masks = self.decode((H, W), prompts, prompt_mode=prompt_mode)
        return image_embeddings, pred_masks, ious, res_masks

    def encode(self, images):
        """Encode images through SAM2 backbone + FPN neck.

        Returns:
            image_embeddings: (B, 256, H/16, W/16) vision features
        """
        backbone_out = self.model.forward_image(images)

        # Extract high-res features for mask decoder
        if self.model.use_high_res_features_in_sam:
            # forward_image already applies conv_s0/conv_s1
            pass

        # Prepare backbone features
        _, vision_feats, vision_pos_embeds, feat_sizes = \
            self.model._prepare_backbone_features(backbone_out)

        # Reshape flattened feats back to spatial format
        # vision_feats[-1] is (HW, B, C) → (B, C, H, W)
        feats = [
            feat.permute(1, 2, 0).view(feat.shape[1], -1, *fsize)
            for feat, fsize in zip(vision_feats[::-1], feat_sizes[::-1])
        ][::-1]

        self.image_embeddings = feats[-1]  # main embedding
        self.vision_pos_enc = backbone_out["vision_pos_enc"]
        self.high_res_feats = feats[:-1]  # high-res features for decoder

        return self.image_embeddings

    def decode(self, image_shape, prompts=None, prompt_mode=None):
        """Decode masks from image embeddings and prompts.

        Args:
            image_shape: (H, W) original image size
            prompts: optional list of dicts with 'in_points' and/or 'in_box'.
                When None, SAM2 receives no point, box, or mask prompt.
            prompt_mode: optional explicit mode (``point``, ``box``, or
                ``none``). The global ``cfg.prompt`` is used when omitted.
                This is required by the hybrid path, which keeps the main
                no-prompt branch unchanged while decoding a second times with
                IFP points.

        Returns:
            pred_masks, ious, res_masks
        """
        if self.image_embeddings is None:
            raise RuntimeError("No image embeddings. Call encode() first.")
        if prompts is None:
            prompts = [None] * len(self.image_embeddings)
        if len(prompts) != len(self.image_embeddings):
            raise ValueError("Prompt count must match the encoded image batch size.")

        mode = cfg.prompt if prompt_mode is None else prompt_mode
        # Module ②: when the IoU head is being calibrated we ask SAM2 for all
        # three candidate masks. Training returns the full set so the loss can
        # apply Winner-Takes-All; eval/Teacher keeps the single-best interface.
        multimask_enabled = bool(getattr(self.cfg, "train_multimask_iou", False))
        multimask_output = multimask_enabled

        pred_masks = []
        ious = []
        res_masks = []

        for i, (prompt, embedding) in enumerate(zip(prompts, self.image_embeddings)):
            if prompt is None:
                in_points = None
                input_box = None
                input_mask = None
            else:
                in_points = prompt.get("in_points", None)
                input_box = prompt.get("in_box", None)
                # 可选的 256x256 密集 mask 提示（带正负号的 logits）。
                input_mask = prompt.get("in_mask", None)

            # Move to model device
            if in_points is not None:
                in_points = (in_points[0].to(embedding.device),
                             in_points[1].to(embedding.device))
            if input_box is not None:
                input_box = input_box.to(embedding.device)
            if input_mask is not None:
                input_mask = input_mask.to(embedding.device)

            # Handle box prompts: SAM2 encodes boxes as point pairs
            if mode == "box" and input_box is not None:
                box_coords = input_box.reshape(-1, 2, 2)
                box_labels = torch.tensor([[2, 3]], dtype=torch.int,
                                          device=embedding.device)
                box_labels = box_labels.repeat(input_box.shape[0], 1)
                concat_points = (box_coords, box_labels)

            elif mode == "none":
                concat_points = None

            elif mode == "point":
                concat_points = in_points

            elif mode in ["point+box", "point+Box"]:
                if input_box is not None:
                    box_coords = input_box.reshape(-1, 2, 2)
                    box_labels = torch.tensor([[2, 3]], dtype=torch.int,
                                              device=embedding.device)
                    box_labels = box_labels.repeat(input_box.shape[0], 1)
                    if in_points is not None:
                        concat_coords = torch.cat([box_coords, in_points[0]], dim=1)
                        concat_labels = torch.cat([box_labels, in_points[1]], dim=1)
                        concat_points = (concat_coords, concat_labels)
                    else:
                        concat_points = (box_coords, box_labels)
                else:
                    concat_points = in_points
            else:
                raise ValueError(f"Unsupported prompt mode: {mode}")

            # Encode prompts
            sparse_embeddings, dense_embeddings = self.model.sam_prompt_encoder(
                points=concat_points,
                boxes=None,
                masks=input_mask,
            )

            # Prepare high-res features for this sample
            high_res_features = [
                feat_level[i].unsqueeze(0)
                for feat_level in self.high_res_feats
            ] if self.high_res_feats else None

            # Decode masks
            low_res_mask, iou_predictions, _, _ = self.model.sam_mask_decoder(
                image_embeddings=embedding.unsqueeze(0),
                image_pe=self.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
                repeat_image=False,
                high_res_features=high_res_features,
            )

            # Module ② training: keep all 3 candidates for WTA supervision.
            # Eval/Teacher: pick SAM's own best-scored candidate, exactly like
            # the original IFP SamPredictor(multimask_output=True) path.
            if multimask_output and low_res_mask.shape[1] > 1:
                if self.training:
                    masks = F.interpolate(
                        low_res_mask,
                        image_shape,
                        mode="bilinear",
                        align_corners=False,
                    )
                    pred_masks.append(masks[0])
                    ious.append(iou_predictions)
                    res_masks.append(low_res_mask)
                    continue
                best = int(torch.argmax(iou_predictions[0]).item())
                low_res_mask = low_res_mask[:, best:best + 1]
                iou_predictions = iou_predictions[:, best:best + 1]

            masks = F.interpolate(
                low_res_mask,
                image_shape,
                mode="bilinear",
                align_corners=False,
            )

            pred_masks.append(masks.squeeze(1))
            ious.append(iou_predictions)
            res_masks.append(low_res_mask)

        return pred_masks, ious, res_masks
