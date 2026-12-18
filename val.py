import warnings
warnings.filterwarnings("ignore")
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"runs/RGBT-TARF/DVTOD-yolo13-MADF-LUS-TARF-CBAM/weights/best.pt")
    model.val(
        data=r"ultralytics/cfg/datasets/DVTOD.yaml",
        split="val",
        imgsz=800,
        batch=8,
        channels=4,
        use_simotm="RGBT",
        pairs_rgb_ir=["vis1", "ir1"],
        project="runs/val",
        name="AFDF-Det-DVTOD",
    )
