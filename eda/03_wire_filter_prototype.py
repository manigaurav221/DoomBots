"""Prototype & benchmark the lightweight Thin-Wire Edge Filter on power_line images."""

from pathlib import Path
import random
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

DATASET_DIR = Path("ML-H1_obstacles")
PLOTS_DIR = Path("eda/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def enhance_thin_wires(img_bgr: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """
    Lightweight edge-enhancement filter for faint power lines against bright sky.
    Applies CLAHE on luminance + mild Scharr/Laplacian unsharp boost on top 70% (sky/horizon).
    """
    h = img_bgr.shape[0]
    sky_end = int(h * 0.70)
    out = img_bgr.copy()
    sky = out[:sky_end]

    # Local contrast enhancement on L channel
    lab = cv2.cvtColor(sky, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    sky_clahe = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # Subtle unsharp mask to sharpen thin wires without blowing up noise
    blur = cv2.GaussianBlur(sky_clahe, (0, 0), sigmaX=1.2)
    sky_sharp = cv2.addWeighted(sky_clahe, 1.0 + alpha, blur, -alpha, 0)

    out[:sky_end] = sky_sharp
    return out


def find_power_line_images(limit: int = 6) -> list[Path]:
    lbl_dir = DATASET_DIR / "labels" / "train"
    img_dir = DATASET_DIR / "images" / "train"
    matches = []
    for lbl in lbl_dir.glob("*.txt"):
        lines = lbl.read_text(encoding="utf-8").strip().splitlines()
        if any(line.startswith("0 ") for line in lines):
            img_path = img_dir / f"{lbl.stem}.jpg"
            if img_path.exists():
                matches.append(img_path)
    random.seed(42)
    return random.sample(matches, min(limit, len(matches)))


def main() -> None:
    samples = find_power_line_images(limit=4)
    if not samples:
        print("No power_line images found.")
        return

    # Benchmark latency over 50 runs
    test_img = cv2.imread(str(samples[0]))
    _ = enhance_thin_wires(test_img)  # warmup
    t0 = time.perf_counter()
    for _ in range(50):
        _ = enhance_thin_wires(test_img)
    avg_ms = (time.perf_counter() - t0) / 50.0 * 1000.0
    print(f"Thin-Wire Filter avg latency on {test_img.shape[1]}x{test_img.shape[0]}: {avg_ms:.2f} ms")

    fig, axes = plt.subplots(len(samples), 2, figsize=(12, 4 * len(samples)))
    for i, img_path in enumerate(samples):
        orig = cv2.imread(str(img_path))
        enh = enhance_thin_wires(orig)

        axes[i, 0].imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
        axes[i, 0].set_title(f"Original: {img_path.name}")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(cv2.cvtColor(enh, cv2.COLOR_BGR2RGB))
        axes[i, 1].set_title("Thin-Wire Enhanced (CLAHE + Unsharp)")
        axes[i, 1].axis("off")

    plt.tight_layout()
    out_path = PLOTS_DIR / "wire_filter_comparison.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved comparison to {out_path.resolve()}")


if __name__ == "__main__":
    main()
