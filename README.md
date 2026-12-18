# AFDF-Det: Alignment-Free Dynamic Fusion Network for UAV-Based RGB-T Object Detection

Official PyTorch implementation of **AFDF-Det** (*AFDF-Det: Alignment-Free Dynamic Fusion Network for UAV-Based RGB-T Object Detection*).

## Overview

AFDF-Det is a single-stage dual-stream RGB-T object detector designed for unaligned UAV visible–thermal imagery, featuring:
- **MADF (Modality-Aware Dynamic Fusion)**: combines Thermal-Aware Spatial Attention (TASA), Dynamic Cross-Modal Fusion (DCMF), and Modality Complementary Enhancement (MCE) (`ultralytics/nn/modules/madf_module.py`).
- **LUS (Lightweight Upsampling)**: preserves fine-grained small-object structures during cross-scale feature recovery.
- **TARF (Target-Aware Reliability-Guided Feature Refinement)**: performs reliability-weighted, spatially gated refinement before detection heads (`ultralytics/nn/modules/tarf_module.py`).

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Preparation (DVTOD)

Update `path` in `ultralytics/cfg/datasets/DVTOD.yaml` to point to your local DVTOD dataset root:

```text
DVTODdataset/
├── vis1/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
└── ir1/
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
```

## Training

```bash
python train_RGBT_TARF.py
```

Model configuration: `ultralytics/cfg/models/13-RGBT/yolo13-RGBT-MADF-LUS-TARF-CBAM.yaml`.  
Ablation configurations are available under `ultralytics/cfg/models/13-RGBT/ablation/`.

## Validation & Inference

```bash
python val.py
```

Other utilities:
- `detect-multispectral.py`: multispectral inference
- `heatmap_RGBT.py`: feature activation heatmap visualization
- `get_FPS.py`: inference speed (FPS) benchmarking
