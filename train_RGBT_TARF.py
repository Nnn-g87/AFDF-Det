# -*- coding: utf-8 -*-
"""Train RGBT-YOLOv13 with TARF.

This script keeps the proven MADF + LUS + CBAM baseline and adds TARF as a
separate experiment branch. Existing best weights and configs are not modified.
"""

import gc
import os
import warnings

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.backends.cudnn as cudnn

from ultralytics import YOLO

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    project_name = "runs/RGBT-TARF"
    run_name = "DVTOD-yolo13-MADF-LUS-TARF-CBAM"
    last_pt = os.path.join(project_name, run_name, "weights", "last.pt")
    resume = os.path.exists(last_pt)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        props = torch.cuda.get_device_properties(0)
        print(f"[CUDA] GPU: {props.name}")
        print(f"[CUDA] Memory: {props.total_memory / 1024**3:.1f} GB")

    cudnn.enabled = True
    cudnn.benchmark = True
    cudnn.deterministic = False
    gc.collect()

    if resume:
        print(f"[Resume] {last_pt}")
        model = YOLO(last_pt)
        train_kwargs = {"resume": True}
    else:
        print("[New] TARF experiment from YAML")
        model = YOLO("ultralytics/cfg/models/13-RGBT/yolo13-RGBT-MADF-LUS-TARF-CBAM.yaml")
        train_kwargs = {}

    model.train(
        data="ultralytics/cfg/datasets/DVTOD.yaml",
        channels=4,
        use_simotm="RGBT",
        pairs_rgb_ir=["vis1", "ir1"],
        epochs=300,
        imgsz=800,
        batch=4,
        workers=0,
        device=0,
        project=project_name,
        name=run_name,
        exist_ok=True,
        save=True,
        save_period=20,
        val=True,
        conf=0.41,
        iou=0.42,
        box=7.5,
        cls=1.5,
        dfl=1.5,
        label_smoothing=0.05,
        optimizer="AdamW",
        lr0=0.0005,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        cos_lr=True,
        close_mosaic=15,
        amp=True,
        patience=120,
        mosaic=0.5,
        mixup=0.15,
        copy_paste=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        plots=True,
        tta=True,
        **train_kwargs,
    )


if __name__ == "__main__":
    main()
