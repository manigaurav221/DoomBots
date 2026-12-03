"""Exploratory Data Analysis for ML-H1_obstacles (YOLO format, no pandas/seaborn)."""

from collections import defaultdict
from pathlib import Path
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np

DATASET_DIR = Path("ML-H1_obstacles")
PLOTS_DIR = Path("eda/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = {
    0: "power_line",
    1: "tower",
    2: "airplane",
    3: "helicopter",
    4: "drone",
    5: "bird",
}
COLORS = {
    0: (0, 255, 255),   # yellow
    1: (255, 165, 0),   # orange
    2: (0, 255, 0),     # green
    3: (255, 0, 255),   # magenta
    4: (0, 0, 255),     # red
    5: (255, 255, 0),   # cyan
}


def load_annotations(split: str):
    img_dir = DATASET_DIR / "images" / split
    lbl_dir = DATASET_DIR / "labels" / split

    rows = []
    image_classes: dict[str, set[int]] = {}

    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        stem = lbl_path.stem
        img_path = img_dir / f"{stem}.jpg"
        if not img_path.exists():
            img_path = img_dir / f"{stem}.png"
        img = cv2.imread(str(img_path))
        img_h, img_w = img.shape[:2]

        present = set()
        for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
            cid_s, xc_s, yc_s, w_s, h_s = line.strip().split()
            cid = int(cid_s)
            xc, yc, w, h = float(xc_s), float(yc_s), float(w_s), float(h_s)
            present.add(cid)
            rows.append(
                {
                    "split": split,
                    "image": img_path.name,
                    "img_w": img_w,
                    "img_h": img_h,
                    "class_id": cid,
                    "xc": xc,
                    "yc": yc,
                    "w": w,
                    "h": h,
                    "area_pct": w * h * 100.0,
                    "px_w": w * img_w,
                    "px_h": h * img_h,
                    "aspect": w / max(h, 1e-6),
                    "grid_row": min(2, int(yc * 3)),
                    "grid_col": min(2, int(xc * 3)),
                }
            )
        image_classes[img_path.name] = present

    return rows, image_classes


def plot_class_distribution(train_rows, val_rows, train_imgs, val_imgs) -> None:
    names = list(CLASSES.values())
    x = np.arange(len(names))
    width = 0.36

    train_boxes = [sum(1 for r in train_rows if r["class_id"] == c) for c in CLASSES]
    val_boxes = [sum(1 for r in val_rows if r["class_id"] == c) for c in CLASSES]

    train_img_cnt = [sum(c in s for s in train_imgs.values()) for c in CLASSES]
    val_img_cnt = [sum(c in s for s in val_imgs.values()) for c in CLASSES]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].bar(x - width / 2, train_boxes, width, label="train", color="#2b7bba")
    axes[0].bar(x + width / 2, val_boxes, width, label="val", color="#e67e22")
    axes[0].set_title("Bounding Box Count per Class")
    axes[0].set_ylabel("Boxes")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=30)
    axes[0].legend()

    axes[1].bar(x - width / 2, train_img_cnt, width, label="train", color="#2b7bba")
    axes[1].bar(x + width / 2, val_img_cnt, width, label="val", color="#e67e22")
    axes[1].set_title("Image Count Containing Each Class")
    axes[1].set_ylabel("Images")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=30)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "class_distribution.png", dpi=150)
    plt.close()


def plot_bbox_stats(train_rows) -> None:
    names = list(CLASSES.values())
    areas_by_cls = [[r["area_pct"] for r in train_rows if r["class_id"] == c] for c in CLASSES]
    log_aspects_by_cls = [
        [np.log10(np.clip(r["aspect"], 1e-3, 1e3)) for r in train_rows if r["class_id"] == c]
        for c in CLASSES
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].boxplot(areas_by_cls, tick_labels=names, showfliers=False)
    axes[0].set_title("Bounding Box Area (% of Image, outliers hidden)")
    axes[0].set_ylabel("Area (%)")
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].boxplot(log_aspects_by_cls, tick_labels=names, showfliers=False)
    axes[1].axhline(0, color="gray", linestyle="--", linewidth=1)
    axes[1].set_title("Log10 Aspect Ratio (w / h): >0 wide, <0 tall")
    axes[1].set_ylabel("log10(w / h)")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "bbox_size_aspect.png", dpi=150)
    plt.close()


def plot_spatial_heatmap(train_rows) -> None:
    grid = np.zeros((3, 3), dtype=float)
    for r in train_rows:
        grid[r["grid_row"], r["grid_col"]] += 1.0
    pct = grid / grid.sum() * 100.0

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(pct, cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="% of Obstacles")

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Left", "Center", "Right"])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Top", "Middle", "Bottom"])
    ax.set_title("Obstacle Center Distribution Across 3x3 Grid (%)")

    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{pct[i, j]:.1f}%", ha="center", va="center", color="black", fontweight="bold")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "spatial_heatmap_3x3.png", dpi=150)
    plt.close()


def plot_sample_grid(train_imgs: dict[str, set[int]], seed: int = 42) -> None:
    random.seed(seed)
    img_dir = DATASET_DIR / "images" / "train"
    lbl_dir = DATASET_DIR / "labels" / "train"

    chosen = []
    for cid in CLASSES:
        candidates = [name for name, s in train_imgs.items() if cid in s]
        chosen.extend(random.sample(candidates, min(2, len(candidates))))
    chosen = list(dict.fromkeys(chosen))[:12]

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax, img_name in zip(axes.flat, chosen):
        img = cv2.imread(str(img_dir / img_name))
        img_h, img_w = img.shape[:2]
        lbl_path = lbl_dir / f"{Path(img_name).stem}.txt"

        for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
            cid_s, xc_s, yc_s, w_s, h_s = line.strip().split()
            cid = int(cid_s)
            xc, yc, w, h = float(xc_s), float(yc_s), float(w_s), float(h_s)
            x1 = int((xc - w / 2) * img_w)
            y1 = int((yc - h / 2) * img_h)
            x2 = int((xc + w / 2) * img_w)
            y2 = int((yc + h / 2) * img_h)
            cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[cid], 2)
            cv2.putText(
                img,
                CLASSES[cid],
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                COLORS[cid],
                2,
            )

        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(img_name, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "samples_gt.png", dpi=150)
    plt.close()


def main() -> None:
    train_rows, train_imgs = load_annotations("train")
    val_rows, val_imgs = load_annotations("val")

    by_cls = defaultdict(list)
    for r in train_rows:
        by_cls[r["class_id"]].append(r)

    print("=== SUMMARY STATS (TRAIN) ===")
    print(f"{'class':12s} {'boxes':>7s} {'med_area%':>10s} {'p10_w(px)':>10s} {'p10_h(px)':>10s} {'med_aspect':>11s}")
    for cid, cname in CLASSES.items():
        items = by_cls[cid]
        areas = [x["area_pct"] for x in items]
        px_ws = [x["px_w"] for x in items]
        px_hs = [x["px_h"] for x in items]
        aspects = [x["aspect"] for x in items]
        print(
            f"{cname:12s} {len(items):7d} "
            f"{np.median(areas):10.2f} "
            f"{np.percentile(px_ws, 10):10.1f} "
            f"{np.percentile(px_hs, 10):10.1f} "
            f"{np.median(aspects):11.2f}"
        )

    print("\n=== IMAGES PER CLASS (TRAIN) ===")
    for cid, cname in CLASSES.items():
        cnt = sum(cid in s for s in train_imgs.values())
        print(f"  {cname:10s}: {cnt} images ({cnt / len(train_imgs) * 100:.1f}%)")

    plot_class_distribution(train_rows, val_rows, train_imgs, val_imgs)
    plot_bbox_stats(train_rows)
    plot_spatial_heatmap(train_rows)
    plot_sample_grid(train_imgs)
    print(f"\nSaved plots to {PLOTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
