"""Image loading and preprocessing helpers for the ML-H1 drone obstacle pipeline."""

from pathlib import Path
from typing import Union

import cv2
import numpy as np


def load_image_bgr(source: Union[str, Path, bytes, np.ndarray]) -> np.ndarray:
    """Load an image from a file path, raw bytes, or existing BGR ndarray."""
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to read image from path: {source}")
        return img
    if isinstance(source, (bytes, bytearray)):
        arr = np.frombuffer(source, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image from bytes.")
        return img
    raise TypeError(f"Unsupported image source type: {type(source)}")


def enhance_thin_wires(img_bgr: np.ndarray, alpha: float = 0.30) -> np.ndarray:
    """
    Lightweight full-frame edge enhancement for faint power lines (~10 ms on 1280x720).
    Applies mild CLAHE on luminance + subtle unsharp mask without introducing seams.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    img_clahe = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    blur = cv2.GaussianBlur(img_clahe, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(img_clahe, 1.0 + alpha, blur, -alpha, 0)
