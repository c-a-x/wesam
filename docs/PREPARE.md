## Data and checkpoint preparation

All paths below are relative to the repository root. Datasets and pretrained weights are not included in the repository.

### Datasets

The current release supports the following local layouts:

```text
data/
├── ISIC2018/
│   └── manifests/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
├── kvasir-seg/
│   └── organized/
│       ├── Kvasir/
│       │   ├── train.csv
│       │   ├── validation.csv
│       │   └── test.csv
│       ├── CVC-ClinicDB/
│       ├── CVC-ColonDB/
│       ├── CVC-300/
│       └── ETIS-LaribPolypDB/
├── BUSI/
│   └── manifests/
├── ACDC/
│   └── manifests/
└── JSRT/
    └── manifests/
```

Each manifest is a CSV with at least `image` and `mask` columns. Relative paths are resolved against the dataset root; absolute paths are also accepted by the benchmark adapter.

Dataset sources:

- ISIC-2018: <https://challenge.isic-archive.com/data/>
- Kvasir-SEG: <https://datasets.simula.no/kvasir-seg/>
- CVC-ClinicDB: <https://www.cvc.uab.es/>
- BUSI: <https://www.ultrasoundcases.info/>
- ACDC: <https://www.creatis.insa-lyon.fr/Challenge/acdc/>
- JSRT: <https://www.db.jst.go.jp/english/index.html>

Follow each dataset's original terms of use and citation requirements.

### Checkpoints

Place the SAM2.1 Hiera-L checkpoint at:

```text
checkpoints/sam2.1_hiera_large.pt
```

The vendored SAM2 configuration files are under `third_party/sam2/configs/sam2.1/`.

### Alignment assets

The default AlignCue workflow uses local CLIP and DINOv3 assets under `assets/`. See [INSTALL.md](../INSTALL.md) for the expected asset layout.

### Outputs

New runs should write to `outputs/` by default. Historical experiment outputs are stored under `outputs/legacy/`; the `output_current` symlink is retained only for old manifests and records.
