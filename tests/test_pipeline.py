"""Contract and batch-CSV verification tests for pipeline.py."""

import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import (  # noqa: E402
    CSV_COLUMNS,
    ObstacleAvoidancePipeline,
    VALID_COMMANDS,
    VALID_RISKS,
    build_results_dataframe,
)


def _encode_jpg_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok, "Failed to encode synthetic JPG"
    return buf.tobytes()


def test_single_and_batch_pipeline() -> None:
    pipe = ObstacleAvoidancePipeline(force_mock=True)
    try:
        # 1. Busy scene (sky gradient with thin powerline cables -> CV fallback detects power_line)
        grad = np.linspace(195, 130, 720, dtype=np.uint8)[:, None]
        busy_img = np.repeat(np.repeat(grad, 1280, axis=1)[:, :, None], 3, axis=2)
        cv2.line(busy_img, (40, 320), (1240, 290), (25, 25, 30), 3, cv2.LINE_AA)
        cv2.line(busy_img, (40, 500), (1240, 460), (245, 245, 248), 2, cv2.LINE_AA)

        res_busy = pipe.run_image(busy_img, filename="wire_test.jpg")

        assert res_busy["filename"] == "wire_test.jpg"
        assert len(res_busy["detections"]) >= 1
        assert all(d["class_name"] == "power_line" for d in res_busy["detections"])
        assert res_busy["grid_clearance"].shape == (3, 3)
        assert np.all((res_busy["grid_clearance"] >= 0.0) & (res_busy["grid_clearance"] <= 100.0))
        assert res_busy["risk"] in VALID_RISKS
        assert res_busy["command"] in VALID_COMMANDS
        assert isinstance(res_busy["reason"], str) and len(res_busy["reason"]) > 0
        assert res_busy["timings_ms"]["total"] >= 0.0

        # 2. Clear bright scene (mock detector emits 0 boxes -> Continue / Low)
        clear_img = np.full((720, 1280, 3), 250, dtype=np.uint8)
        clear_bytes = _encode_jpg_bytes(clear_img)
        res_clear = pipe.run_image(clear_bytes, filename="clear_sky.jpg")
        assert res_clear["risk"] == "Low"
        assert res_clear["command"] == "Continue"
        assert res_clear["detections"] == []

        # 3. Batch execution and exact CSV contract
        results, df, stats = pipe.run_batch(
            [("wire_test.jpg", busy_img), ("clear_sky.jpg", clear_bytes)]
        )
        assert len(results) == 2
        assert list(df.columns) == CSV_COLUMNS
        assert len(df) == 2
        assert stats["count"] == 2.0

        for _, row in df.iterrows():
            parsed = json.loads(row["detections"])
            assert isinstance(parsed, list)
            for det in parsed:
                assert set(det.keys()) == {"class", "confidence", "box", "distance"}
                assert len(det["box"]) == 4
            assert row["risk"] in VALID_RISKS
            assert row["command"] in VALID_COMMANDS

        # 4. Empty DataFrame schema check
        empty_df = build_results_dataframe([])
        assert list(empty_df.columns) == CSV_COLUMNS
        assert len(empty_df) == 0

        print(
            "Pipeline tests PASSED | "
            f"busy_ms={res_busy['timings_ms']['total']}ms | "
            f"clear_ms={res_clear['timings_ms']['total']}ms | "
            f"throughput={stats['images_per_sec']} img/s"
        )
    finally:
        pipe.close()


def test_live_grid_and_depth_integration() -> None:
    depth_path = Path("models/depth_v2_small.onnx")
    pipe = ObstacleAvoidancePipeline(
        depth_weights=str(depth_path) if depth_path.exists() else None,
        depth_input_size=266,
        force_mock=False,
    )
    try:
        assert pipe.using_mocks["grid"] is False, "Expected live grid.py to be wired"

        grad = np.linspace(195, 130, 720, dtype=np.uint8)[:, None]
        wire_img = np.repeat(np.repeat(grad, 1280, axis=1)[:, :, None], 3, axis=2)
        cv2.line(wire_img, (40, 360), (1240, 355), (20, 20, 25), 3, cv2.LINE_AA)

        res = pipe.run_image(wire_img, filename="live_integration.jpg")
        assert res["risk"] in VALID_RISKS
        assert res["command"] in VALID_COMMANDS
        assert res["grid_clearance"].shape == (3, 3)
        print(
            "Live integration PASSED | "
            f"mocks={res['using_mocks']} | "
            f"risk={res['risk']} | cmd={res['command']} | total_ms={res['timings_ms']['total']}ms"
        )
    finally:
        pipe.close()


if __name__ == "__main__":
    test_single_and_batch_pipeline()
    test_live_grid_and_depth_integration()
