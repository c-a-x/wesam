import sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
WESAM2 = Path('/datanas01/nas01/Student-home/2024U/YBC/DuetSAM')
sys.path.insert(0, str(WESAM2))
from ifp_alignment.common import load_dino_model
import clip
from eval_talk2dino_zero import load_projection, projected_text, patch_tokens, FG_PROMPTS, DEVICE
dino = load_dino_model('dino3b', DEVICE, ifp_root=str(WESAM2/'assets'))
clip_model, _ = clip.load(str(WESAM2/'assets/CLIP/openai/ViT-B-16.pt'), device=DEVICE)
clip_model = clip_model.float().eval()
proj = load_projection()
cases = [
    ('ISIC2018', WESAM2/'Data/ISIC2018/test/images/ISIC_0012169.jpg',
     WESAM2/'Data/ISIC2018/test/masks/ISIC_0012169_segmentation.png'),
    ('Kvasir', WESAM2/'Data/kvasir-seg/organized/Kvasir/test/images/cju0u82z3cuma0835wlxrnrjv.png',
     WESAM2/'Data/kvasir-seg/organized/Kvasir/test/masks/cju0u82z3cuma0835wlxrnrjv.png'),
]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for row, (ds, ip, mp) in enumerate(cases):
    img = Image.open(ip).convert('RGB'); W, H = img.size
    x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float().div(255.).unsqueeze(0).to(DEVICE)
    tokens, (gh, gw) = patch_tokens(dino, x)
    fg = projected_text(proj, clip_model, FG_PROMPTS[ds])
    sim = (fg @ tokens.T).reshape(gh, gw)
    up = F.interpolate(sim[None, None], size=(H, W), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
    gt = np.asarray(Image.open(mp).convert('L')) > 127
    axes[row, 0].imshow(img); axes[row, 0].set_title(f'{ds} image')
    axes[row, 1].imshow(img); axes[row, 1].imshow(up, cmap='magma', alpha=0.6); axes[row, 1].set_title('fg similarity (magma)')
    axes[row, 2].imshow(img); axes[row, 2].contour(gt, colors='lime', linewidths=2); axes[row, 2].set_title('GT contour (lime)')
    for a in axes[row]: a.axis('off')
plt.tight_layout()
plt.savefig('examples/similarity_sanity.png', dpi=110, bbox_inches='tight')
print('saved examples/similarity_sanity.png')
