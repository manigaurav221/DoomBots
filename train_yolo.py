"""Train YOLOv11s/YOLOv8s obstacle detector on ML-H1_obstacles and export ONNX."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

CLASS_NAMES: tuple[str, ...] = (
    "power_line",
    "tower",
    "airplane",
    "helicopter",
    "drone",
    "bird",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ML-H1 obstacle detector.")
    parser.add_argument(
        "--data",
        type=str,
        default="Dataset/ML-H1_obstacles/data.yaml",
        help="Path to YOLO data.yaml",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolo11s.pt",
        help="Base checkpoint (e.g., yolo11s.pt or yolov8s.pt)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--epochs", type=int, default=40, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (-1 for auto)")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument(
        "--device",
        type=str,
        default="0" if torch.cuda.is_available() else "cpu",
        help="Training device ('0', 'cpu', etc.)",
    )
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--project", type=str, default="runs/detect", help="Output project dir")
    parser.add_argument("--name", type=str, default="mlh1_yolo11s", help="Run name")
    parser.add_argument(
        "--pt-out",
        type=str,
        default="models/yolo_mlh1.pt",
        help="Destination path for best .pt weights",
    )
    parser.add_argument(
        "--onnx-out",
        type=str,
        default="models/yolo_mlh1.onnx",
        help="Destination path for exported .onnx model",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Skip ONNX export after training",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from --weights checkpoint",
    )
    return parser.parse_args()


def load_model(weights: str) -> YOLO:
    """Load requested YOLO weights, falling back to yolov8s.pt if yolo11s fails."""
    try:
        return YOLO(weights)
    except Exception as exc:
        if weights == "yolo11s.pt":
            print(f"[warn] Failed to load {weights} ({exc}); falling back to yolov8s.pt")
            return YOLO("yolov8s.pt")
        raise


def print_metrics(metrics) -> None:
    """Print overall and per-class validation mAP metrics."""
    box = metrics.box
    print("\n=== Validation Metrics ===")
    print(f"Overall mAP@0.5:      {box.map50:.4f}")
    print(f"Overall mAP@0.5:0.95: {box.map:.4f}")
    print(f"Mean Precision:       {box.mp:.4f}")
    print(f"Mean Recall:          {box.mr:.4f}")
    print("\nPer-class mAP@0.5:")
    for idx, name in enumerate(CLASS_NAMES):
        ap50 = float(box.ap50[idx]) if idx < len(box.ap50) else 0.0
        print(f"  {idx} ({name:11s}): {ap50:.4f}")


def main() -> None:
    args = parse_args()
    data_path = Path(args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {data_path}")

    model = load_model(args.weights)
    results = model.train(
        data=str(data_path),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        amp=True,
        cos_lr=True,
        resume=args.resume,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"

    pt_dest = Path(args.pt_out)
    pt_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, pt_dest)
    print(f"\nSaved best checkpoint to: {pt_dest}")

    best_model = YOLO(str(pt_dest))
    val_metrics = best_model.val(
        data=str(data_path),
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
    )
    print_metrics(val_metrics)

    if not args.no_export:
        onnx_exported = Path(
            best_model.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True)
        )
        onnx_dest = Path(args.onnx_out)
        onnx_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(onnx_exported), str(onnx_dest))
        print(f"Exported ONNX model to: {onnx_dest}")


if __name__ == "__main__":
    main()
