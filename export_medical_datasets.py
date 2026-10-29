"""Export the CPAC-SAM preprocessed datasets (BUSI / JSRT / ACDC) into the
WeSAM data layout used by run_semisup_manifest.py:

    Data/<DS>/
        manifests/{train,validation,test}.csv   # index,image,mask (relative paths)
        train/images/<case>.png, train/masks/<case>.png
        validation/..., test/...

Source: ../CPAC-SAM/data/<DS>/ (SSL4MIS-style h5, 'image' float32 (H,W) in [0,1],
'label' int64 (H,W) with 0=background, 1..C=foreground).
Binary masks are written as 0/255; ACDC keeps per-class values 1/2/3 (RV/Myo/LV),
which the WeSAM loaders decode into per-instance masks and pool into one binary
foreground mask for training/evaluation.
"""
import os
import csv
import h5py
import numpy as np
from PIL import Image

SRC_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'CPAC-SAM', 'data')
DST_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Data')

DATASETS = {
    # name: (num_foreground_classes, binary_mask_as_255)
    'BUSI': (1, True),
    'JSRT': (1, True),
    # ACDC masks are written as pooled binary 0/255 (the DuetSAM protocol is
    # binary foreground; AlignCue binarizes reference masks with >127).
    'ACDC': (3, True),
}
SPLITS = [('train', 'train_slices.list'), ('validation', 'val.list'), ('test', 'test.list')]


def _read_slice(path):
    with h5py.File(path, 'r') as hf:
        return hf['image'][:], hf['label'][:]


def export(ds, num_classes, binary255):
    src = os.path.join(SRC_ROOT, ds)
    dst = os.path.join(DST_ROOT, ds)
    os.makedirs(os.path.join(dst, 'manifests'), exist_ok=True)
    for split, list_name in SPLITS:
        with open(os.path.join(src, list_name)) as f:
            cases = [l.strip() for l in f if l.strip()]
        img_dir = os.path.join(dst, split, 'images')
        msk_dir = os.path.join(dst, split, 'masks')
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(msk_dir, exist_ok=True)
        rows = []
        for case in cases:
            slice_path = os.path.join(src, 'data', 'slices', case + '.h5')
            volume_path = os.path.join(src, 'data', case + '.h5')
            if os.path.exists(slice_path):
                samples = [(case, ) + _read_slice(slice_path)]
            else:
                # ACDC val/test: 3D volumes [D, H, W] -> one 2D sample per slice
                with h5py.File(volume_path, 'r') as hf:
                    image, label = hf['image'][:], hf['label'][:]
                samples = [(f'{case}_slice{k}', image[k], label[k]) for k in range(image.shape[0])]
            for name, image, label in samples:
                # DuetSAM is a binary-foreground method whose loaders require at
                # least one foreground instance per image. ACDC contains many
                # slices outside the heart (empty masks); drop them so training
                # and evaluation only cover slices that contain cardiac
                # structures. BUSI/JSRT have no empty masks.
                if not bool((label > 0).any()):
                    continue
                img = np.clip(image * 255.0, 0, 255).astype(np.uint8)
                if binary255:
                    msk = ((label > 0) * 255).astype(np.uint8)
                else:
                    msk = label.astype(np.uint8)  # keep class values 1..C
                Image.fromarray(img).save(os.path.join(img_dir, name + '.png'))
                Image.fromarray(msk).save(os.path.join(msk_dir, name + '.png'))
                rows.append((name, f'{split}/images/{name}.png', f'{split}/masks/{name}.png'))
        with open(os.path.join(dst, 'manifests', f'{split}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['index', 'image', 'mask'])
            for i, (case, ip, mp) in enumerate(rows):
                w.writerow([i, ip, mp])
        print(f'{ds} {split}: {len(rows)} cases')


if __name__ == '__main__':
    for ds, (nc, b255) in DATASETS.items():
        export(ds, nc, b255)
    print('done')
