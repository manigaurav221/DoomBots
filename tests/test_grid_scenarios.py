"""Deterministic scenario unit tests for ``grid.py`` (Track C - Rajveer)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Ensure repo root is importable when run directly or via pytest/unittest.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grid import FLIGHT_COMMANDS, RISK_LEVELS, analyze_scene

IMG_SHAPE = (720, 1280)


def _clear_depth(val: float = 0.08) -> np.ndarray:
    return np.full(IMG_SHAPE, val, dtype=np.float32)


def _assert_contract_c(res: dict) -> None:
    assert isinstance(res, dict)
    grid = res["grid_clearance"]
    assert isinstance(grid, np.ndarray)
    assert grid.shape == (3, 3)
    assert np.all(grid >= 0.0) and np.all(grid <= 100.0)
    assert res["risk"] in RISK_LEVELS
    assert res["command"] in FLIGHT_COMMANDS
    assert isinstance(res["reason"], str) and len(res["reason"]) > 5
    cell = res["escape_target_cell"]
    if res["command"] in ("Continue", "Brake", "Emergency Hover"):
        assert cell is None
    else:
        assert isinstance(cell, tuple) and len(cell) == 2
        assert 0 <= cell[0] <= 2 and 0 <= cell[1] <= 2


def test_clear_sky_continue_low_risk() -> None:
    res = analyze_scene([], _clear_depth(0.05), IMG_SHAPE)
    _assert_contract_c(res)
    assert res["risk"] == "Low"
    assert res["command"] == "Continue"
    assert res["escape_target_cell"] is None


def test_horizontal_power_line_prefers_climb() -> None:
    dets = [
        {
            "class_id": 0,
            "class_name": "power_line",
            "confidence": 0.91,
            "bbox_xyxy": [100, 320, 1180, 380],
            "rel_depth": 0.78,
            "distance_m": 16.0,
        }
    ]
    res = analyze_scene(dets, _clear_depth(0.10), IMG_SHAPE)
    _assert_contract_c(res)
    assert res["risk"] == "Critical"
    assert res["command"] == "Climb"
    assert res["escape_target_cell"] == (0, 1)


def test_overhead_power_line_prefers_descend() -> None:
    # Wire blocks Top row and Mid-Center, while Bottom-Center is completely clear.
    dets = [
        {
            "class_id": 0,
            "class_name": "power_line",
            "confidence": 0.89,
            "bbox_xyxy": [120, 60, 1160, 260],
            "rel_depth": 0.82,
            "distance_m": 18.0,
        }
    ]
    dmap = _clear_depth(0.10)
    # Also simulate side clutter so Descend is clearly the safest exit.
    dmap[240:480, :426] = 0.85
    dmap[240:480, 853:] = 0.85

    res = analyze_scene(dets, dmap, IMG_SHAPE)
    _assert_contract_c(res)
    assert res["risk"] == "Critical"
    assert res["command"] == "Descend"
    assert res["escape_target_cell"] == (2, 1)


def test_center_tower_prefers_yaw_to_clearer_side() -> None:
    dets = [
        {
            "class_id": 1,
            "class_name": "tower",
            "confidence": 0.94,
            "bbox_xyxy": [520, 40, 760, 700],
            "rel_depth": 0.72,
            "distance_m": 25.0,
        }
    ]
    # Make right side cluttered so Yaw Left is chosen.
    dmap_left_clear = _clear_depth(0.10)
    dmap_left_clear[:, 853:] = 0.88
    res_left = analyze_scene(dets, dmap_left_clear, IMG_SHAPE)
    _assert_contract_c(res_left)
    assert res_left["risk"] == "Critical"
    assert res_left["command"] == "Yaw Left"
    assert res_left["escape_target_cell"] == (1, 0)

    # Make left side cluttered so Yaw Right is chosen.
    dmap_right_clear = _clear_depth(0.10)
    dmap_right_clear[:, :426] = 0.88
    res_right = analyze_scene(dets, dmap_right_clear, IMG_SHAPE)
    _assert_contract_c(res_right)
    assert res_right["risk"] == "Critical"
    assert res_right["command"] == "Yaw Right"
    assert res_right["escape_target_cell"] == (1, 2)


def test_moderate_close_tight_corridors_trigger_brake() -> None:
    dets = [
        {
            "class_id": 4,
            "class_name": "drone",
            "confidence": 0.88,
            "bbox_xyxy": [480, 260, 800, 460],
            "rel_depth": 0.70,
            "distance_m": 22.0,
        }
    ]
    # Clutter all 4 cardinal escape corridors (~42% clear) while keeping Mid-Center at High risk.
    dmap = _clear_depth(0.85)
    dmap[240:480, 426:853] = 0.30
    res = analyze_scene(dets, dmap, IMG_SHAPE)
    _assert_contract_c(res)
    assert res["risk"] == "High"
    assert res["command"] == "Brake"
    assert res["escape_target_cell"] is None


def test_boxed_in_close_obstacle_triggers_emergency_hover() -> None:
    dets = [
        {
            "class_id": 3,
            "class_name": "helicopter",
            "confidence": 0.95,
            "bbox_xyxy": [200, 120, 1080, 620],
            "rel_depth": 0.94,
            "distance_m": 8.5,
        }
    ]
    dmap = _clear_depth(0.95)
    res = analyze_scene(dets, dmap, IMG_SHAPE)
    _assert_contract_c(res)
    assert res["risk"] == "Critical"
    assert res["command"] == "Emergency Hover"
    assert res["escape_target_cell"] is None


def test_medium_risk_distant_bird() -> None:
    dets = [
        {
            "class_id": 5,
            "class_name": "bird",
            "confidence": 0.82,
            "bbox_xyxy": [580, 310, 690, 390],
            "rel_depth": 0.35,
            "distance_m": 60.0,
        }
    ]
    res = analyze_scene(dets, _clear_depth(0.10), IMG_SHAPE)
    _assert_contract_c(res)
    assert res["risk"] == "Medium"
    assert res["command"] in ("Yaw Left", "Yaw Right", "Climb")


def test_unboxed_depth_clutter_and_none_depth_map() -> None:
    # Unboxed wall in Mid-Center & Mid-Left -> should still trigger High/Critical and Yaw Right.
    dmap = _clear_depth(0.10)
    dmap[240:480, :853] = 0.90
    res_unboxed = analyze_scene([], dmap, IMG_SHAPE)
    _assert_contract_c(res_unboxed)
    assert res_unboxed["risk"] in ("High", "Critical")
    assert res_unboxed["command"] in ("Yaw Right", "Climb")

    # None depth map with space-separated class name should not crash.
    res_none = analyze_scene(
        [
            {
                "class_id": 0,
                "class_name": "power line",
                "confidence": 0.80,
                "bbox_xyxy": [100, 330, 1180, 370],
                "distance_m": 28.0,
            }
        ],
        None,
        IMG_SHAPE,
    )
    _assert_contract_c(res_none)
    assert res_none["command"] == "Climb"


def run_all_tests() -> None:
    tests = [
        test_clear_sky_continue_low_risk,
        test_horizontal_power_line_prefers_climb,
        test_overhead_power_line_prefers_descend,
        test_center_tower_prefers_yaw_to_clearer_side,
        test_moderate_close_tight_corridors_trigger_brake,
        test_boxed_in_close_obstacle_triggers_emergency_hover,
        test_medium_risk_distant_bird,
        test_unboxed_depth_clutter_and_none_depth_map,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} grid scenario tests passed.")


if __name__ == "__main__":
    run_all_tests()
