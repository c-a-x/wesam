import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_talk2dino_hf import load_model, text_vec, FG_PROMPTS
from eval_talk2dino_zero import dice_iou

m = load_model()
img = Image.open('/datanas01/nas01/Student-home/2024U/YBC/DuetSAM/Data/kvasir-seg/organized/Kvasir/test/images/cju0u82z3cuma0835wlxrnrjv.png').convert('RGB')
W, H = img.size
tokens = m.encode_image([img]).float()
tn = F.normalize(tokens, dim=-1)
fg = text_vec(m, FG_PROMPTS['Kvasir'])
sim = (fg @ tn.transpose(1, 2)).squeeze(1).reshape(-1, 37, 37)
up = F.interpolate(sim[:, None], size=(H, W), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
gt = np.asarray(Image.open('/datanas01/nas01/Student-home/2024U/YBC/DuetSAM/Data/kvasir-seg/organized/Kvasir/test/masks/cju0u82z3cuma0835wlxrnrjv.png').convert('L')) > 127
d, i = dice_iou(up > 0.162, gt)  # threshold = per-image mean, arbitrary sanity value
print('SMOKE OK: sim', tuple(sim.shape), 'dice@mean-thr', round(d, 3), 'iou', round(i, 3), flush=True)
