"""Audit ML-H1_obstacles dataset integrity, image readability, and YOLO labels."""

from collections import Counter
from pathlib import Path
import cv2
import yaml

DATASET_DIR = Path("ML-H1_obstacles")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
EXPECTED_CLASSES = {
    0: "power_line",
    1: "tower",
    2: "airplane",
    3: "helicopter",
    4: "drone",
    5: "bird",
}


def audit_split(split: str) -> None:
    img_dir = DATASET_DIR / "images" / split
    lbl_dir = DATASET_DIR / "labels" / split

    if not img_dir.exists() or not lbl_dir.exists():
        print(f"[ERROR] Missing directory for split '{split}': {img_dir} or {lbl_dir}")
        return

    images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    labels = {p.stem: p for p in lbl_dir.iterdir() if p.suffix.lower() == ".txt"}

    missing_labels = sorted(set(images) - set(labels))
    orphan_labels = sorted(set(labels) - set(images))

    corrupt_images = []
    resolutions = Counter()
    for stem, img_path in images.items():
        img = cv2.imread(str(img_path))
        if img is None:
            corrupt_images.append(img_path.name)
        else:
            h, w = img.shape[:2]
            resolutions[(w, h)] += 1

    empty_labels = 0
    malformed_lines = 0
    invalid_class_ids = 0
    out_of_bounds = 0
    non_positive_dims = 0
    class_counts = Counter()

    for stem, lbl_path in labels.items():
        text = lbl_path.read_text(encoding="utf-8").strip()
        if not text:
            empty_labels += 1
            continue

        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                malformed_lines += 1
                continue
            try:
                cls_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
            except ValueError:
                malformed_lines += 1
                continue

            if cls_id not in EXPECTED_CLASSES:
                invalid_class_ids += 1
            else:
                class_counts[cls_id] += 1

            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                out_of_bounds += 1
            if w <= 0.0 or h <= 0.0:
                non_positive_dims += 1

    print(f"\n=== SPLIT: {split} ===")
    print(f"Images found       : {len(images)}")
    print(f"Labels found       : {len(labels)}")
    print(f"Missing labels     : {len(missing_labels)} {missing_labels[:5]}")
    print(f"Orphan labels      : {len(orphan_labels)} {orphan_labels[:5]}")
    print(f"Corrupt images     : {len(corrupt_images)} {corrupt_images[:5]}")
    print(f"Empty label files  : {empty_labels}")
    print(f"Malformed lines    : {malformed_lines}")
    print(f"Invalid class IDs  : {invalid_class_ids}")
    print(f"Out-of-bounds boxes: {out_of_bounds}")
    print(f"Non-positive dims  : {non_positive_dims}")
    print(f"Top resolutions    : {resolutions.most_common(5)}")
    print("Class counts:")
    for cid, cname in EXPECTED_CLASSES.items():
        print(f"  {cid} ({cname:10s}): {class_counts[cid]}")


def main() -> None:
    if not DATASET_DIR.exists():
        print(f"[ERROR] '{DATASET_DIR}' not found. Unzip ML-H1_obstacles.zip into the repo root first.")
        return

    yaml_path = DATASET_DIR / "data.yaml"
    if yaml_path.exists():
        print("=== data.yaml ===")
        print(yaml.safe_load(yaml_path.read_text(encoding="utf-8")))
    else:
        print("[WARN] data.yaml not found.")

    for split in ("train", "val"):
        audit_split(split)


if __name__ == "__main__":
    main()
