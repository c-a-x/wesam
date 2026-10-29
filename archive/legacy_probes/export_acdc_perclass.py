"""Export ACDC as three one-vs-rest binary datasets (ACDC-RV / ACDC-MYO / ACDC-LV)
for per-class evaluation of DuetSAM, which is a binary-foreground method.

For each cardiac class c (1=RV, 2=Myo, 3=LV):
  * keep only slices that contain class c (the DuetSAM loaders require at least
    one foreground instance per image),
  * write the mask as a binary 0/255 image of class c,
  * produce manifests in the WeSAM layout (manifests/{train,validation,test}.csv).

Source: ../CPAC-SAM/data/ACDC/ (SSL4MIS-style h5; labels 1=RV, 2=Myo, 3=LV).
"""
import os
import csv
import h5py
import numpy as np
from PIL import Image

SRC_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'CPAC-SAM', 'data', 'ACDC')
DST_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Data')

CLASSES = {
    'ACDC-RV': 1,
    'ACDC-MYO': 2,
    'ACDC-LV': 3,
}
SPLITS = [('train', 'train_slices.list'), ('validation', 'val.list'), ('test', 'test.list')]


def iter_samples(split, list_name):
    """Yield (name, image, label) for a split; val/test lists hold 3D volumes."""
    with open(os.path.join(SRC_ROOT, list_name)) as f:
        cases = [l.strip() for l in f if l.strip()]
    for case in cases:
        slice_path = os.path.join(SRC_ROOT, 'data', 'slices', case + '.h5')
        if os.path.exists(slice_path):
            with h5py.File(slice_path, 'r') as hf:
                yield case, hf['image'][:], hf['label'][:]
        else:
            with h5py.File(os.path.join(SRC_ROOT, 'data', case + '.h5'), 'r') as hf:
                image, label = hf['image'][:], hf['label'][:]
            for k in range(image.shape[0]):
                yield f'{case}_slice{k}', image[k], label[k]


def export(ds, cls):
    src_cases = {split: list(iter_samples(split, list_name)) for split, list_name in SPLITS}
    dst = os.path.join(DST_ROOT, ds)
    os.makedirs(os.path.join(dst, 'manifests'), exist_ok=True)
    for split, _ in SPLITS:
        img_dir = os.path.join(dst, split, 'images')
        msk_dir = os.path.join(dst, split, 'masks')
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(msk_dir, exist_ok=True)
        rows = []
        for name, image, label in src_cases[split]:
            fg = (label == cls)
            if not bool(fg.any()):
                continue  # one-vs-rest: keep only slices containing this class
            img = np.clip(image * 255.0, 0, 255).astype(np.uint8)
            msk = (fg * 255).astype(np.uint8)
            Image.fromarray(img).save(os.path.join(img_dir, name + '.png'))
            Image.fromarray(msk).save(os.path.join(msk_dir, name + '.png'))
            rows.append((name, f'{split}/images/{name}.png', f'{split}/masks/{name}.png'))
        with open(os.path.join(dst, 'manifests', f'{split}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['index', 'image', 'mask'])
            for i, (name, ip, mp) in enumerate(rows):
                w.writerow([i, ip, mp])
        print(f'{ds} {split}: {len(rows)} cases (class {cls})')


if __name__ == '__main__':
    for ds, cls in CLASSES.items():
        export(ds, cls)
    print('done')
