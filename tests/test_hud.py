"""Verification and latency benchmark tests for hud.py."""

from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hud import draw_cockpit_hud  # noqa: E402
from pipeline import ObstacleAvoidancePipeline  # noqa: E402


def test_hud_render_and_latency() -> None:
    pipe = ObstacleAvoidancePipeline(force_mock=True)
    try:
        # 1. Busy 1280x720 scene
        img_720p = np.full((720, 1280, 3), 90, dtype=np.uint8)
        res = pipe.run_image(img_720p, filename="hud_720p.jpg")

        # Warmup + benchmark HUD drawing latency over 20 runs
        _ = draw_cockpit_hud(res["image_bgr"], res["detections"], res, latency_ms=res["timings_ms"]["total"])
        t0 = time.perf_counter()
        for _ in range(20):
            out = draw_cockpit_hud(
                res["image_bgr"],
                res["detections"],
                res,
                latency_ms=res["timings_ms"]["total"],
            )
        avg_hud_ms = (time.perf_counter() - t0) / 20.0 * 1000.0

        assert out.shape == img_720p.shape
        assert out.dtype == np.uint8
        assert not np.array_equal(out, img_720p)

        # 2. Edge case: bounding box touching y=0 and Brake/Hover reticle + 1024x1024 frame
        img_sq = np.full((1024, 1024, 3), 140, dtype=np.uint8)
        edge_dets = [
            {
                "class_id": 1,
                "class_name": "tower",
                "confidence": 0.88,
                "bbox_xyxy": [450, 0, 570, 650],
                "distance_m": 14.5,
            }
        ]
        edge_scene = {
            "grid_clearance": np.array([[95, 25, 92], [90, 15, 88], [94, 20, 91]], dtype=np.float32),
            "risk": "Critical",
            "command": "Emergency Hover",
            "reason": "Tower at 14.5m in center corridor; emergency hover engaged.",
            "escape_target_cell": None,
        }
        out_sq = draw_cockpit_hud(img_sq, edge_dets, edge_scene, latency_ms=112.4, show_grid=True)
        assert out_sq.shape == img_sq.shape

        # 3. Narrow frame + right-edge bbox + Continue chevron + long reason truncation
        img_narrow = np.full((480, 640, 3), 180, dtype=np.uint8)
        narrow_dets = [
            {
                "class_id": 4,
                "class_name": "drone",
                "confidence": 0.77,
                "bbox_xyxy": [590, 110, 635, 165],
                "distance_m": 95.0,
            }
        ]
        narrow_scene = {
            "grid_clearance": np.full((3, 3), 99.0, dtype=np.float32),
            "risk": "Low",
            "command": "Continue",
            "reason": "Forward airspace clear despite a distant drone near the far right edge of frame " * 3,
            "escape_target_cell": None,
        }
        out_narrow = draw_cockpit_hud(img_narrow, narrow_dets, narrow_scene, latency_ms=42.5, show_grid=True)
        assert out_narrow.shape == img_narrow.shape

        print(f"HUD tests PASSED | avg_hud_ms_720p={avg_hud_ms:.2f}ms")
    finally:
        pipe.close()


if __name__ == "__main__":
    test_hud_render_and_latency()
