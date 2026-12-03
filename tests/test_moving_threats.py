"""Tests for the 2:00 PM Time Stone Twist: Moving Threats (frame t -> t+1)."""

import io
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import extract_pairs_from_zip  # noqa: E402
from grid import analyze_frame_pair  # noqa: E402
from hud import draw_cockpit_hud  # noqa: E402
from pipeline import CSV_COLUMNS, ObstacleAvoidancePipeline  # noqa: E402


def _det(cls_name: str, box: list[int], dist_m: float, conf: float = 0.9) -> dict:
    return {
        "class_name": cls_name,
        "confidence": conf,
        "bbox_xyxy": box,
        "distance_m": dist_m,
    }


def test_fast_approaching_drone_moving_right_yaws_left() -> None:
    """Fast-approaching drone drifting right must trigger sideways Yaw Left, not Brake."""
    shape = (720, 1280)
    d_t = [_det("drone", [520, 310, 620, 390], 34.0)]
    # Box grew substantially (+100% area) and shifted right (+45px) at close range -> Approaching Fast
    d_t1 = [_det("drone", [550, 290, 690, 405], 17.5)]

    res = analyze_frame_pair(d_t, d_t1, None, None, shape)
    assert res["primary_motion"] == "Approaching Fast"
    assert res["command"] == "Yaw Left", f"Expected Yaw Left away from rightward drift, got {res['command']}"
    assert res["command"] != "Brake"
    assert res["risk"] in ("High", "Critical")


def test_fast_approaching_bird_moving_left_yaws_right() -> None:
    """Fast-approaching bird drifting left must trigger sideways Yaw Right, not Brake."""
    shape = (720, 1280)
    d_t = [_det("bird", [660, 300, 740, 370], 30.0)]
    d_t1 = [_det("bird", [590, 285, 705, 390], 16.0)]

    res = analyze_frame_pair(d_t, d_t1, None, None, shape)
    assert res["primary_motion"] == "Approaching Fast"
    assert res["command"] == "Yaw Right", f"Expected Yaw Right away from leftward drift, got {res['command']}"
    assert res["command"] != "Brake"


def test_head_on_approaching_drone_chooses_sideways_never_brake() -> None:
    """Even with nearly zero lateral shift, fast approach picks sideways Yaw instead of Brake."""
    shape = (720, 1280)
    # Slightly right of center -> should dodge Yaw Left
    d_t = [_det("drone", [625, 320, 705, 390], 32.0)]
    d_t1 = [_det("drone", [610, 295, 735, 405], 18.0)]

    res = analyze_frame_pair(d_t, d_t1, None, None, shape)
    assert res["primary_motion"] == "Approaching Fast"
    assert res["command"] in ("Yaw Left", "Yaw Right")
    assert res["command"] == "Yaw Left"


def test_crossing_bird_classified_and_evaded() -> None:
    """Crossing bird with steady box size classifies Crossing and steers away from path."""
    shape = (720, 1280)
    d_t = [_det("bird", [380, 320, 460, 380], 42.0)]
    # Same area (80x60), moved strongly right -> Crossing Right
    d_t1 = [_det("bird", [540, 320, 620, 380], 42.0)]

    res = analyze_frame_pair(d_t, d_t1, None, None, shape)
    assert res["primary_motion"] == "Crossing Right"
    assert res["command"] == "Yaw Left"


def test_sample_pairs_exact_from_answers_txt() -> None:
    """Verify exact alignment with Docs/Time twist/ML-H1/answers.txt on 1024x1024."""
    shape = (1024, 1024)

    # sample_pair_1: Approaching (1.85x), xc1=516.5 >= 512 -> Yaw Left
    s1 = analyze_frame_pair(
        [_det("drone", [486, 479, 549, 553], 28.0)],
        [_det("drone", [473, 467, 560, 566], 16.0)],
        None,
        None,
        shape,
    )
    assert s1["primary_motion"] == "Approaching Fast"
    assert s1["command"] == "Yaw Left"

    # sample_pair_2: Crossing right (+170px) out of center (xc0=516 -> xc1=686) -> Continue
    s2 = analyze_frame_pair(
        [_det("drone", [478, 472, 554, 572], 25.0)],
        [_det("drone", [648, 474, 724, 572], 25.0)],
        None,
        None,
        shape,
    )
    assert s2["primary_motion"] == "Crossing Right"
    assert s2["command"] == "Continue"

    # sample_pair_3: Approaching (1.97x), xc1=500.0 < 512 -> Yaw Right
    s3 = analyze_frame_pair(
        [_det("drone", [456, 462, 551, 552], 28.0)],
        [_det("drone", [432, 446, 568, 570], 15.0)],
        None,
        None,
        shape,
    )
    assert s3["primary_motion"] == "Approaching Fast"
    assert s3["command"] == "Yaw Right"


def test_receding_distant_bird_stays_continue() -> None:
    """Distant receding/stationary bird does not trigger evasive yaw."""
    shape = (720, 1280)
    d_t = [_det("bird", [110, 100, 160, 140], 110.0)]
    d_t1 = [_det("bird", [112, 100, 156, 136], 125.0)]

    res = analyze_frame_pair(d_t, d_t1, None, None, shape)
    assert res["primary_motion"] == "Stationary / Receding"
    assert res["command"] == "Continue"
    assert res["risk"] == "Low"


def test_pipeline_pair_hud_and_zip_grouping() -> None:
    """Verify end-to-end run_pair(), HUD motion overlay, and ZIP pair extraction."""
    grad = np.linspace(210, 160, 480, dtype=np.uint8)[:, None]
    base = np.repeat(np.repeat(grad, 640, axis=1)[:, :, None], 3, axis=2)

    img_t = base.copy()
    cv2.rectangle(img_t, (260, 200), (310, 235), (20, 20, 20), -1)

    img_t1 = base.copy()
    cv2.rectangle(img_t1, (295, 185), (370, 245), (20, 20, 20), -1)

    pipe = ObstacleAvoidancePipeline(force_mock=True)
    try:
        pair_res = pipe.run_pair(img_t, img_t1, filename_t="pair01_t.jpg", filename_t1="pair01_t1.jpg")
        assert len(pair_res["detections"]) >= 1
        hud_out = draw_cockpit_hud(
            pair_res["frame_t1"]["image_bgr"],
            pair_res["detections"],
            pair_res,
            latency_ms=pair_res["timings_ms"]["total"],
            motion_tracks=pair_res["motion_tracks"],
        )
        assert hud_out.shape == img_t1.shape

        ok_t, buf_t = cv2.imencode(".jpg", img_t)
        ok_t1, buf_t1 = cv2.imencode(".jpg", img_t1)
        assert ok_t and ok_t1

        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("pair_01/t.jpg", buf_t.tobytes())
            zf.writestr("pair_01/t1.jpg", buf_t1.tobytes())
            zf.writestr("pair_02/t.jpg", buf_t.tobytes())
            zf.writestr("pair_02/t1.jpg", buf_t1.tobytes())

        pairs, unpaired = extract_pairs_from_zip(zbuf.getvalue())
        assert len(pairs) == 2
        assert unpaired == []

        results, df, stats = pipe.run_pair_batch(pairs)
        assert len(results) == 2
        assert list(df.columns) == CSV_COLUMNS
        assert stats["count"] == 2.0
    finally:
        pipe.close()


if __name__ == "__main__":
    test_fast_approaching_drone_moving_right_yaws_left()
    test_fast_approaching_bird_moving_left_yaws_right()
    test_head_on_approaching_drone_chooses_sideways_never_brake()
    test_crossing_bird_classified_and_evaded()
    test_sample_pairs_exact_from_answers_txt()
    test_receding_distant_bird_stays_continue()
    test_pipeline_pair_hud_and_zip_grouping()
    print("All Moving Threats twist tests PASSED!")
