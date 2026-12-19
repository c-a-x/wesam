"""SAM1 ViT-B variant of the DuetSAM model.

The original ``model.py`` is tied to SAM2 (Hiera trunk, ``build_sam2``,
``forward_image`` and ``_prepare_backbone_features``).  This module keeps the
same public interface used by ``adaptation.py`` / evaluation scripts:

    model.setup()
    image_embeddings, pred_masks, ious, res_masks = model(images, prompts)

while replacing the segmentation backbone with SAM1 ViT-B.  AlignCue / IFP
prompt generation, the EMA teacher, the anchor branch and all losses are
unchanged.
"""

from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..paths import PROJECT_ROOT, THIRD_PARTY_DIR

_PROJECT_ROOT = PROJECT_ROOT
_SAMED_ROOT = _PROJECT_ROOT.parent / "SAMed_official"

# ``segment_anything`` must resolve to the vendored SAMed copy (it supports
# image_size / num_classes); ``icecream`` resolves to the bundled compatibility stub.
sys.path.insert(0, str(_SAMED_ROOT))
sys.path.insert(0, str(THIRD_PARTY_DIR / "compat"))

from segment_anything import sam_model_registry  # noqa: E402
from sam_lora_image_encoder import LoRA_Sam  # noqa: E402


class SAM1Model(nn.Module):
    """SAM1 ViT-B backbone with the DuetSAM model interface."""

    mask_threshold: float = 0.0

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.image_embeddings = None
        self.vision_pos_enc = None
        self.high_res_feats = []
        self.model = None

    def setup(self) -> None:
        ckpt = str(self.cfg.model.ckpt)
        image_size = int(getattr(self.cfg.model, "image_size", 224))
        rank = int(getattr(self.cfg.model, "lora_rank", 4))

        sam, _ = sam_model_registry["vit_b"](
            image_size=image_size,
            num_classes=1,
            checkpoint=ckpt,
            pixel_mean=[0, 0, 0],
            pixel_std=[1, 1, 1],
        )
        self.model = LoRA_Sam(sam, rank)

        # DuetSAM only adapts the image encoder; prompt/mask decoders stay
        # frozen, matching the SAM2 protocol.
        for param in self.model.sam.prompt_encoder.parameters():
            param.requires_grad = False
        for param in self.model.sam.mask_decoder.parameters():
            param.requires_grad = False
        self.model.train()

    def reset_parameters(self) -> None:
        self.model.reset_parameters()

    @property
    def image_size(self) -> int:
        return int(self.model.sam.image_encoder.img_size)

    def forward(self, images, prompts=None, prompt_mode=None):
        _, _, height, width = images.shape
        image_embeddings = self.encode(images)
        pred_masks, ious, res_masks = self.decode(
            (height, width), prompts, prompt_mode=prompt_mode
        )
        return image_embeddings, pred_masks, ious, res_masks

    def encode(self, images):
        feats = self.model.sam.image_encoder(images)
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        self.image_embeddings = feats
        self.vision_pos_enc = self.model.sam.prompt_encoder.get_dense_pe()
        self.high_res_feats = []
        return feats

    def decode(self, image_shape, prompts=None, prompt_mode=None):
        if self.image_embeddings is None:
            raise RuntimeError("No image embeddings. Call encode() first.")
        if prompts is None:
            prompts = [None] * len(self.image_embeddings)
        if len(prompts) != len(self.image_embeddings):
            raise ValueError("Prompt count must match the encoded image batch size.")

        mode = getattr(self.cfg, "prompt", "point") if prompt_mode is None else prompt_mode
        multimask_output = False

        pred_masks = []
        ious = []
        res_masks = []

        for prompt, embedding in zip(prompts, self.image_embeddings):
            points = None
            boxes = None

            if prompt is not None:
                in_points = prompt.get("in_points", None)
                input_box = prompt.get("in_box", None)
                if in_points is not None:
                    in_points = (
                        in_points[0].to(embedding.device),
                        in_points[1].to(embedding.device),
                    )
                if input_box is not None:
                    input_box = input_box.to(embedding.device)

                if mode == "point":
                    points = in_points
                elif mode == "box":
                    boxes = None if input_box is None else input_box.reshape(-1, 4)
                elif mode in ("point+box", "point+Box"):
                    points = in_points
                    boxes = None if input_box is None else input_box.reshape(-1, 4)
                elif mode == "none":
                    points = None
                    boxes = None
                else:
                    raise ValueError(f"Unsupported prompt mode: {mode}")

            sparse_embeddings, dense_embeddings = self.model.sam.prompt_encoder(
                points=points,
                boxes=boxes,
                masks=None,
            )

            low_res_mask, iou_predictions = self.model.sam.mask_decoder(
                image_embeddings=embedding.unsqueeze(0),
                image_pe=self.model.sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
            )

            # The vendored SAM1 decoder returns all mask tokens regardless of
            # ``multimask_output``.  Token 0 is the single-mask output.
            if low_res_mask.shape[1] > 1:
                if multimask_output:
                    best = int(torch.argmax(iou_predictions[0]).item())
                else:
                    best = 0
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
