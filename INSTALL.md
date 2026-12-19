## Installation

### Requirements

- Linux with Python 3.10 or newer
- A CUDA-compatible PyTorch and torchvision installation
- An NVIDIA GPU for training and evaluation

Install PyTorch using the instructions for your CUDA version, then install DuetSAM in editable mode:

```bash
conda create -n duetsam python=3.10 -y
conda activate duetsam
pip install -e .
```

The pinned Python dependencies are listed in `requirements.txt` and are loaded by `pyproject.toml`.

### Local model assets

The following assets are required for the default IFP/AlignCue workflow but are not tracked in Git:

```text
assets/
├── CLIP/
│   ├── clip-vit-large-patch14/
│   └── openai/ViT-B-16.pt
└── DINO/
    └── dinov3/
        ├── dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth
        ├── dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
        └── dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

Place the SAM2.1 checkpoint at:

```text
checkpoints/sam2.1_hiera_large.pt
```

See [docs/PREPARE.md](docs/PREPARE.md) for dataset preparation.

### Verify the installation

```bash
python -c "import duetsam; print(duetsam.__version__)"
python scripts/train/run_semisup_manifest.py --help
```
