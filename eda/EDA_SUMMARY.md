# ML-H1 Dataset EDA & Preprocessing Summary

## 1. Dataset Audit (`eda/01_data_audit.py`)
- **Train:** `3,066` images, `3,066` label files (`0` missing, `0` orphan, `0` corrupt, `0` empty, `0` malformed/out-of-bounds).
- **Val:** `540` images, `540` label files (`0` errors).
- **Image Resolutions:** `1024×1024` (~71%) and `1280×720` (~29%).

## 2. Class & Bounding Box Analysis (`eda/02_eda.py`)
| Class ID | Class | Train Boxes | Train Images | Median Area (%) | p10 Width (px) | p10 Height (px) | Median Aspect (w/h) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `power_line` | 7,279 | 890 (29.0%) | 4.27% | 18.9 | 23.5 | 0.77 |
| 1 | `tower` | 708 | 417 (13.6%) | 7.23% | 28.8 | 102.4 | 0.26 |
| 2 | `airplane` | 753 | 544 (17.7%) | 1.50% | 27.0 | 32.2 | 1.18 |
| 3 | `helicopter` | 726 | 544 (17.7%) | 1.82% | 43.0 | 51.0 | 0.91 |
| 4 | `drone` | 588 | 545 (17.8%) | 0.30% | 29.9 | 37.0 | 0.94 |
| 5 | `bird` | 1,139 | 541 (17.6%) | 0.86% | 39.0 | 40.0 | 0.83 |

## 3. Key Takeaways for Model Training & Pipeline
- **Small Objects (`drone`, `bird`):** `drone` has the smallest median area (`0.30%`) and fewest boxes (`588`), followed by `bird` (`0.86%`). Use `imgsz=640` for a fast baseline, then train with `imgsz=960` or `1024` if GPU time permits.
- **Tall/Narrow (`tower`):** Median aspect ratio is `0.26` and appears in the fewest images (`13.6%`).
- **Power Lines (`power_line`):** Includes both sky and top-down/nadir views over roads/vegetation (`~8.2` boxes per image).
- **Preprocessing (`preprocess.py`):** `enhance_thin_wires()` applies full-frame mild CLAHE (`clipLimit=1.4`) + unsharp mask (`alpha=0.30`) in **`10.13 ms`** on `1280×720`, avoiding horizon seams while sharpening thin wires.
