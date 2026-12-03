"""Tests for app.py ZIP helpers, CSV output, and Streamlit AppTest smoke check."""

import io
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import build_annotated_zip_bytes, extract_images_from_zip  # noqa: E402


def _make_jpg_bytes(color_val: int) -> bytes:
    img = np.full((240, 320, 3), color_val, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_zip_helpers() -> None:
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w") as zf:
        zf.writestr("folder/frame_b.jpg", _make_jpg_bytes(80))
        zf.writestr("folder/frame_a.png", _make_jpg_bytes(250))
        zf.writestr("__MACOSX/folder/._frame_a.png", b"junk")
        zf.writestr("notes.txt", b"ignore me")

    extracted = extract_images_from_zip(mem.getvalue())
    assert [name for name, _ in extracted] == ["frame_a.png", "frame_b.jpg"]

    dummy_hud = np.zeros((240, 320, 3), dtype=np.uint8)
    out_zip = build_annotated_zip_bytes([("frame_a.png", dummy_hud), ("frame_b.jpg", dummy_hud)])
    with zipfile.ZipFile(io.BytesIO(out_zip), "r") as zf:
        assert sorted(zf.namelist()) == ["frame_a_hud.png", "frame_b_hud.png"]


def test_streamlit_app_renders() -> None:
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception, f"Streamlit AppTest raised exception: {at.exception}"
    assert len(at.title) == 1
    assert "ML-H1" in at.title[0].value


if __name__ == "__main__":
    test_zip_helpers()
    test_streamlit_app_renders()
    print("App tests PASSED (ZIP extraction/packaging + Streamlit AppTest render)")
