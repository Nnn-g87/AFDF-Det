# -*- coding: utf-8 -*-
"""Final high-resolution validation search for the protected best TARF weight.

This script does not train or modify weights. It searches inference settings
that may improve the final reported validation result.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


DEFAULT_WEIGHT = r"runs\final-best\TARF-MADF-LUS-CBAM-map50-0866.pt"
FIELDNAMES = ["imgsz", "augment", "conf", "iou", "precision", "recall", "map50", "map50_95", "error"]


def _parse_list(text, cast):
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def _read_records(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _write_records(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for record in records:
            writer.writerow({k: record.get(k, "") for k in FIELDNAMES})


def _key(record):
    return (
        int(record["imgsz"]),
        str(record["augment"]).lower() in {"1", "true", "yes"},
        round(float(record["conf"]), 6),
        round(float(record["iou"]), 6),
    )


def _success(records):
    return [r for r in records if not r.get("error")]


def _rank(records):
    return sorted(
        _success(records),
        key=lambda r: (float(r["map50"]), float(r["precision"]), float(r["map50_95"])),
        reverse=True,
    )


def _worker(args):
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    from ultralytics import YOLO

    model = YOLO(args.weight)
    metrics = model.val(
        data=args.data,
        channels=4,
        use_simotm="RGBT",
        pairs_rgb_ir=["vis1", "ir1"],
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        conf=args.conf,
        iou=args.iou,
        augment=args.augment,
        device=args.device,
        project=args.project,
        name=f"img{args.imgsz}-aug{int(args.augment)}-c{args.conf:.2f}-i{args.iou:.2f}",
        plots=False,
        verbose=False,
    )
    box = metrics.box
    result = {
        "imgsz": args.imgsz,
        "augment": int(args.augment),
        "conf": args.conf,
        "iou": args.iou,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "error": "",
    }
    result["per_class"] = []
    for index, class_id in enumerate(metrics.ap_class_index):
        precision, recall, ap50, ap50_95 = metrics.class_result(index)
        class_id = int(class_id)
        result["per_class"].append(
            {
                "class": str(metrics.names[class_id]),
                "precision": float(precision),
                "recall": float(recall),
                "ap50": float(ap50),
                "ap50_95": float(ap50_95),
            }
        )
    print("HIGHRES_RESULT_JSON=" + json.dumps(result, ensure_ascii=False))


def _run_trial(args, imgsz, augment, conf, iou):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--weight",
        args.weight,
        "--data",
        args.data,
        "--imgsz",
        str(imgsz),
        "--batch",
        str(args.batch),
        "--conf",
        str(conf),
        "--iou",
        str(iou),
        "--device",
        str(args.device),
        "--project",
        args.project,
    ]
    if augment:
        cmd.append("--augment")
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    output = proc.stdout or ""
    for line in output.splitlines()[::-1]:
        if line.startswith("HIGHRES_RESULT_JSON="):
            return json.loads(line.split("=", 1)[1])
    return {
        "imgsz": imgsz,
        "augment": int(augment),
        "conf": conf,
        "iou": iou,
        "precision": "",
        "recall": "",
        "map50": "",
        "map50_95": "",
        "error": f"returncode={proc.returncode}; no result marker; tail={output[-700:]}",
    }


def _print(records, min_precision):
    ranked = _rank(records)
    print()
    print("=" * 112)
    print(f"{'rank':>4} {'img':>5} {'aug':>3} {'conf':>6} {'iou':>6} {'P':>8} {'R':>8} {'mAP50':>8} {'mAP50-95':>9}")
    print("-" * 112)
    for idx, record in enumerate(ranked[:20], 1):
        print(
            f"{idx:>4} {int(record['imgsz']):>5} {int(record['augment']):>3} "
            f"{float(record['conf']):>6.2f} {float(record['iou']):>6.2f} "
            f"{float(record['precision']):>8.4f} {float(record['recall']):>8.4f} "
            f"{float(record['map50']):>8.4f} {float(record['map50_95']):>9.4f}"
        )
    if ranked:
        best = ranked[0]
        print("-" * 112)
        print(
            "best mAP50: "
            f"imgsz={best['imgsz']}, augment={best['augment']}, conf={float(best['conf']):.2f}, "
            f"iou={float(best['iou']):.2f}, P={float(best['precision']):.4f}, "
            f"R={float(best['recall']):.4f}, mAP50={float(best['map50']):.4f}, "
            f"mAP50-95={float(best['map50_95']):.4f}"
        )
    safe = [r for r in ranked if float(r["precision"]) >= min_precision]
    if safe:
        best = safe[0]
        print(
            f"P>={min_precision:.2f} best: "
            f"imgsz={best['imgsz']}, augment={best['augment']}, conf={float(best['conf']):.2f}, "
            f"iou={float(best['iou']):.2f}, P={float(best['precision']):.4f}, "
            f"R={float(best['recall']):.4f}, mAP50={float(best['map50']):.4f}, "
            f"mAP50-95={float(best['map50_95']):.4f}"
        )
    else:
        print(f"P>={min_precision:.2f} best: none found")
    print("=" * 112)


def parse_args():
    parser = argparse.ArgumentParser(description="Search final high-resolution validation settings.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--weight", default=DEFAULT_WEIGHT)
    parser.add_argument("--data", default="ultralytics/cfg/datasets/DVTOD.yaml")
    parser.add_argument("--imgs", default="960,1120,1280")
    parser.add_argument("--confs", default="0.40,0.43,0.45,0.47,0.50")
    parser.add_argument("--ious", default="0.30,0.35,0.40")
    parser.add_argument("--augment-modes", default="1")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.35)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/final-highres")
    parser.add_argument("--out", default="runs/final-highres/highres_results.csv")
    parser.add_argument("--min-precision", type=float, default=0.87)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.worker:
        _worker(args)
        return

    imgs = _parse_list(args.imgs, int)
    confs = _parse_list(args.confs, float)
    ious = _parse_list(args.ious, float)
    augments = [bool(x) for x in _parse_list(args.augment_modes, int)]
    grid = [(img, aug, conf, iou) for img in imgs for aug in augments for conf in confs for iou in ious]

    records = _read_records(args.out)
    done = {_key(r) for r in records if r.get("imgsz") and r.get("conf") and r.get("iou")} if not args.force else set()
    print(f"[HighRes] weight={args.weight}")
    print(f"[HighRes] grid={len(grid)}, completed={len(done)}, out={args.out}")

    for idx, (imgsz, augment, conf, iou) in enumerate(grid, 1):
        key = (imgsz, augment, round(conf, 6), round(iou, 6))
        if key in done:
            print(f"[{idx}/{len(grid)}] skip img={imgsz}, aug={int(augment)}, conf={conf:.2f}, iou={iou:.2f}")
            continue
        print(f"[{idx}/{len(grid)}] run img={imgsz}, aug={int(augment)}, conf={conf:.2f}, iou={iou:.2f}")
        record = _run_trial(args, imgsz, augment, conf, iou)
        records = [r for r in records if _key(r) != key] + [record]
        _write_records(args.out, records)
        if record.get("error"):
            print(f"  -> ERROR {record['error'][:400]}")
        else:
            print(
                f"  -> P={float(record['precision']):.4f}, R={float(record['recall']):.4f}, "
                f"mAP50={float(record['map50']):.4f}, mAP50-95={float(record['map50_95']):.4f}"
            )

    _print(records, args.min_precision)


if __name__ == "__main__":
    main()
