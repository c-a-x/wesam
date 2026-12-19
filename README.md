# DuetSAM

DuetSAM is a weakly supervised adaptation framework for segmentation foundation models. It combines **AlignCue** (image–text aligned point-prompt generation) with **EchoTrain** (student–teacher semi-supervised adaptation) and supports reproducible experiments on ISIC, Kvasir/Polyp, BUSI, ACDC, and JSRT.

## Repository layout

```text
.
├── duetsam/                 # Core Python package
│   ├── adaptation.py        # EchoTrain training engine
│   ├── model.py             # SAM model wrapper and backbone dispatch
│   ├── sam_lora.py          # LoRA adaptation
│   ├── losses.py            # Segmentation and adaptation losses
│   ├── configs/             # Default configuration
│   ├── datasets/            # Dataset loaders and augmentations
│   ├── ifp_alignment/       # AlignCue prompt generation and head training
│   ├── utils/               # Evaluation and training utilities
│   └── paths.py             # Repository path helpers
├── scripts/
│   ├── train/               # ISIC/Kvasir, medical, Polyp, and GT-oracle training
│   ├── evaluate/            # Prediction export and test-set evaluation
│   ├── ablate/              # Prompt, decoder, DSFA, and text ablations
│   ├── reproduce/           # Historical queues and operational helpers
│   ├── analysis/            # Sample selection, figures, curves, and LaTeX tables
│   ├── benchmark_adapter/   # External semi-supervised benchmark adapter
│   └── archive/             # Historical one-off scripts and probes
├── third_party/             # Vendored SAM2 and compatibility code
├── configs/                 # SAM2 Hydra configuration alias
├── paper/
│   ├── reports/             # Experiment and diagnostic reports
│   ├── results/             # Aggregated CSV, HTML, and LaTeX tables
│   ├── scripts/             # Result-table generation scripts
│   ├── comparison_examples_4/
│   ├── comparison_examples_8/
│   ├── patent/              # Patent drafts and source documents
│   └── patent_figures/      # Patent figures and document-generation scripts
├── docs/                    # Method, installation, and architecture documentation
├── assets/                  # Figures and local model assets
├── data/                    # Local datasets (not tracked)
├── checkpoints/             # Pretrained checkpoints (not tracked)
├── outputs/                 # New outputs and legacy experiment archives
├── tools/                   # Dataset preparation utilities
├── adaptation.py            # Backward-compatible training entry point
├── run_*_manifest.py        # Backward-compatible manifest entry points
└── export_test_predictions.py
```

The root-level `adaptation.py`, `run_*_manifest.py`, and `export_test_predictions.py` are thin compatibility wrappers. New code should use the package or the categorized scripts under `scripts/`.

## Installation

See [INSTALL.md](INSTALL.md). In short:

```bash
conda create -n duetsam python=3.10 -y
conda activate duetsam
# Install a CUDA-compatible PyTorch build first.
pip install -e .
```

## Data and checkpoints

See [docs/PREPARE.md](docs/PREPARE.md). The expected local layout is:

```text
data/
├── ISIC2018/
├── kvasir-seg/organized/
├── BUSI/
├── ACDC/
└── JSRT/
checkpoints/
└── sam2.1_hiera_large.pt
assets/
├── CLIP/
└── DINO/
```

Datasets, checkpoints, and large model assets are intentionally not tracked by Git.

## Training

Run commands from the repository root.

### ISIC / Kvasir semi-supervised training

```bash
python scripts/train/run_semisup_manifest.py \
  --dataset isic \
  --labeled-ratio 0.01 \
  --gpu 0 \
  --output-dir outputs/isic_1pct \
  --epochs 10 \
  --batch-size 4 \
  --val-batch-size 16 \
  --seed 1337
```

### Medical semi-supervised training

```bash
python scripts/train/run_medical_manifest.py \
  --dataset busi \
  --labeled-ratio 0.01 \
  --gpu 0 \
  --output-dir outputs/busi_1pct \
  --epochs 10 \
  --seed 1337
```

### Polyp training

```bash
python scripts/train/run_polyp_manifest.py \
  --labeled-ratio 0.01 \
  --gpu 0 \
  --output-dir outputs/polyp_1pct \
  --epochs 10 \
  --seed 1337
```

Use `--help` on any script to inspect all protocol options, including fixed labeled/support indices, prompt backbones, decoder fine-tuning, and preparation-only mode.

## Evaluation

Export masks and metrics from an existing experiment:

```bash
python scripts/evaluate/export_test_predictions.py \
  --dataset isic \
  --experiment-dir outputs/isic_1pct \
  --root-dir data/ISIC2018 \
  --test-list data/ISIC2018/manifests/test.csv \
  --result-dir outputs/isic_1pct/eval_original \
  --metrics-resolution original \
  --device cuda
```

## Reproduction assets

- `scripts/train/`, `scripts/evaluate/`, `scripts/ablate/`: current experiment entry points.
- `scripts/reproduce/`: historical GPU queues and operational helpers.
- `scripts/analysis/`: paper analysis and table-generation scripts.
- `scripts/archive/`: historical one-off scripts and probes kept for provenance.
- `paper/results/`: aggregated result tables.
- `paper/comparison_examples_8/`: paper-ready figures, tables, and visualization scripts.
- `paper/patent/` and `paper/patent_figures/`: patent documents and figure-generation scripts.

Historical archived scripts may assume older directory layouts. Prefer the current entry points above for new runs.

## Compatibility notes

- `Data -> data` and `output_current -> outputs/legacy` are local compatibility symlinks for historical manifests and experiment records.
- The default SAM2 configuration is resolved from `third_party/sam2/configs/sam2.1/`.
- The optional SAM1 backend requires the external `SAMed_official` checkout and is not part of the default SAM2 workflow.

## License

The DuetSAM project code is released under the [MIT License](LICENSE). Vendored SAM2 code retains its upstream license; see [third_party/README.md](third_party/README.md).
