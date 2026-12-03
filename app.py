"""Streamlit Flight Cockpit HUD Dashboard for ML-H1 Drone Obstacle Avoidance."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import time
from typing import Any
import urllib.request
import zipfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from hud import draw_cockpit_hud
from pipeline import ObstacleAvoidancePipeline, build_results_dataframe

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
RISK_BADGE_COLORS = {
    "Low": "#22c55e",
    "Medium": "#eab308",
    "High": "#f97316",
    "Critical": "#ef4444",
}


def extract_images_from_zip(zip_bytes: bytes) -> list[tuple[str, bytes]]:
    """Extract supported JPG/PNG files from an uploaded ZIP archive in deterministic order."""
    items: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir():
                continue
            name = info.filename
            # Skip macOS metadata entries and hidden files
            parts = Path(name).parts
            if any(p.startswith("__MACOSX") or p.startswith("._") for p in parts):
                continue
            if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            items.append((Path(name).name, zf.read(info)))
    return items


def _pair_sort_key(filename: str) -> tuple[str, int, str]:
    """Ensure frame t always sorts before frame t+1 / t1 even when '+' precedes '.' in ASCII."""
    stem = Path(filename).stem.lower()
    if stem.endswith(("_t+1", "-t+1", " t+1", "_t1", "-t1", " t1")) or stem in ("t+1", "t1"):
        base = stem
        for suf in ("_t+1", "-t+1", " t+1", "_t1", "-t1", " t1"):
            if stem.endswith(suf):
                base = stem[: -len(suf)]
                break
        return (base, 1, filename)
    if stem.endswith(("_t", "-t", " t")) or stem == "t":
        base = stem[:-2] if len(stem) > 1 else ""
        return (base, 0, filename)
    return (stem, 0, filename)


def extract_pairs_from_zip(
    zip_bytes: bytes,
) -> tuple[list[tuple[str, tuple[str, bytes], tuple[str, bytes]]], list[str]]:
    """Group ZIP images into (pair_id, (name_t, bytes_t), (name_t1, bytes_t1)) pairs.

    Supports either subfolders per pair (e.g. pair_01/t.jpg, pair_01/t1.jpg)
    or flat consecutive sorted files (frame_01_t.jpg, frame_01_t1.jpg, ...).
    """
    entries: list[tuple[str, str, bytes]] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: (str(Path(i.filename).parent), _pair_sort_key(Path(i.filename).name))):
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            if any(p.startswith("__MACOSX") or p.startswith("._") for p in parts):
                continue
            if Path(info.filename).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            parent = str(Path(info.filename).parent)
            entries.append((parent, Path(info.filename).name, zf.read(info)))

    by_folder: dict[str, list[tuple[str, bytes]]] = {}
    for parent, fname, data in entries:
        by_folder.setdefault(parent, []).append((fname, data))

    pairs: list[tuple[str, tuple[str, bytes], tuple[str, bytes]]] = []
    unpaired: list[str] = []

    # Use subfolder grouping when multiple subfolders each contain >= 2 frames
    multi_folder = len(by_folder) > 1 and all(len(v) >= 2 for v in by_folder.values())
    if multi_folder:
        for folder, imgs in sorted(by_folder.items()):
            for i in range(0, len(imgs) - 1, 2):
                pid = Path(folder).name if len(imgs) == 2 else f"{Path(folder).name}_{i // 2 + 1:02d}"
                pairs.append((pid, imgs[i], imgs[i + 1]))
            if len(imgs) % 2 == 1:
                unpaired.append(f"{folder}/{imgs[-1][0]}")
    else:
        flat = [(fname, data) for _, fname, data in entries]
        for i in range(0, len(flat) - 1, 2):
            stem_t = Path(flat[i][0]).stem
            stem_t1 = Path(flat[i + 1][0]).stem
            if stem_t.endswith("_t") and stem_t1.endswith("_t1") and stem_t[:-2] == stem_t1[:-3]:
                pid = stem_t[:-2]
            else:
                pid = f"pair_{i // 2 + 1:02d}"
            pairs.append((pid, flat[i], flat[i + 1]))
        if len(flat) % 2 == 1:
            unpaired.append(flat[-1][0])

    return pairs, unpaired


def encode_image_png_bytes(img_bgr: np.ndarray) -> bytes:
    """Encode a BGR image into PNG bytes for display/download."""
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("Failed to encode annotated HUD image.")
    return buf.tobytes()


def build_annotated_zip_bytes(annotated_items: list[tuple[str, np.ndarray]]) -> bytes:
    """Package annotated HUD images into an in-memory ZIP archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, hud_bgr in annotated_items:
            stem = Path(fname).stem
            zf.writestr(f"{stem}_hud.png", encode_image_png_bytes(hud_bgr))
    return buf.getvalue()


def _resolve_default_weight(candidates: list[str], fallback: str) -> str:
    """Return the first candidate weights path that exists on disk, or fallback."""
    for path in candidates:
        if Path(path).exists():
            return path
    return fallback


HF_MODEL_URLS: dict[str, str] = {
    "yolo_mlh1.onnx": "https://huggingface.co/spaces/GMTog/DoomBots/resolve/main/models/yolo_mlh1.onnx",
    "depth_v2_small.onnx": "https://huggingface.co/spaces/GMTog/DoomBots/resolve/main/models/depth_v2_small.onnx",
}


def _ensure_model_weights(weights_path: str) -> None:
    """Download ONNX weights from Hugging Face storage if missing locally (e.g. cloud deploy)."""
    p = Path(weights_path)
    if p.exists() or p.name not in HF_MODEL_URLS:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    url = HF_MODEL_URLS[p.name]
    with st.spinner(f"Downloading {p.name} for first-time startup..."):
        urllib.request.urlretrieve(url, str(p))


@st.cache_resource(show_spinner="Loading perception & avoidance pipeline...")
def load_pipeline(
    yolo_weights: str,
    depth_weights: str,
    imgsz: int,
    depth_input_size: int,
    conf_thresh: float,
) -> ObstacleAvoidancePipeline:
    """Cache pipeline and ONNX/PyTorch sessions across Streamlit reruns."""
    return ObstacleAvoidancePipeline(
        yolo_weights=yolo_weights,
        depth_weights=depth_weights,
        imgsz=imgsz,
        depth_input_size=depth_input_size,
        conf_thresh=conf_thresh,
        force_mock=False,
    )


def _render_depth_with_scale(depth_map: np.ndarray) -> np.ndarray:
    """Render INFERNO depth heatmap with an embedded 0.0 (Far) -> 1.0 (Near) color scale."""
    depth_u8 = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
    h, w = depth_color.shape[:2]

    bar_h = max(44, int(round(h * 0.08)))
    legend = np.full((bar_h, w, 3), 18, dtype=np.uint8)

    pad_x = max(16, int(round(w * 0.04)))
    grad_w = max(40, w - 2 * pad_x)
    grad_y1 = max(6, int(round(bar_h * 0.16)))
    grad_y2 = max(grad_y1 + 10, int(round(bar_h * 0.46)))

    ramp = np.linspace(0, 255, grad_w, dtype=np.uint8)[np.newaxis, :]
    ramp_bgr = cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO)
    legend[grad_y1:grad_y2, pad_x : pad_x + grad_w] = ramp_bgr
    cv2.rectangle(legend, (pad_x, grad_y1), (pad_x + grad_w - 1, grad_y2), (180, 180, 180), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.38, min(0.60, w / 1200.0))
    text_y = min(bar_h - 6, grad_y2 + max(14, int(round(bar_h * 0.36))))

    cv2.putText(legend, "0.0 FAR", (pad_x, text_y), font, font_scale, (220, 200, 255), 1, cv2.LINE_AA)
    mid_txt = "0.5 MID"
    mid_sz, _ = cv2.getTextSize(mid_txt, font, font_scale, 1)
    cv2.putText(
        legend,
        mid_txt,
        (pad_x + grad_w // 2 - mid_sz[0] // 2, text_y),
        font,
        font_scale,
        (255, 190, 120),
        1,
        cv2.LINE_AA,
    )
    near_txt = "1.0 NEAR (CLOSE)"
    near_sz, _ = cv2.getTextSize(near_txt, font, font_scale, 1)
    cv2.putText(
        legend,
        near_txt,
        (pad_x + grad_w - near_sz[0], text_y),
        font,
        font_scale,
        (160, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([depth_color, legend])


def _render_latency_details(
    timings_ms: dict[str, float],
    hud_ms: float | None = None,
    is_pair: bool = False,
) -> None:
    """Display detailed per-stage latency breakdown for a single image or frame pair."""
    with st.expander("Stage Latency Breakdown (ms)", expanded=True):
        if is_pair:
            cols = st.columns(5 if hud_ms is not None else 4)
            cols[0].metric("Frame t", f"{timings_ms.get('frame_t', 0.0):.1f} ms")
            cols[1].metric("Frame t+1", f"{timings_ms.get('frame_t1', 0.0):.1f} ms")
            cols[2].metric("Motion + 3×3 Grid", f"{timings_ms.get('motion_and_grid', 0.0):.1f} ms")
            if hud_ms is not None:
                cols[3].metric("HUD Render", f"{hud_ms:.1f} ms")
                cols[4].metric("Total Pair", f"{timings_ms.get('total', 0.0):.1f} ms")
            else:
                cols[3].metric("Total Pair", f"{timings_ms.get('total', 0.0):.1f} ms")
        else:
            cols = st.columns(5 if hud_ms is not None else 4)
            cols[0].metric("Wire Filter", f"{timings_ms.get('preprocess', 0.0):.1f} ms")
            cols[1].metric("Parallel YOLO + Depth", f"{timings_ms.get('perception_parallel', 0.0):.1f} ms")
            cols[2].metric("Distance + 3×3 Grid", f"{timings_ms.get('postprocess', 0.0):.1f} ms")
            if hud_ms is not None:
                cols[3].metric("HUD Render", f"{hud_ms:.1f} ms")
                cols[4].metric("Total Pipeline", f"{timings_ms.get('total', 0.0):.1f} ms")
            else:
                cols[3].metric("Total Pipeline", f"{timings_ms.get('total', 0.0):.1f} ms")


def _render_batch_latency_details(
    results: list[dict[str, Any]],
    stats: dict[str, float],
    is_pair: bool = False,
) -> None:
    """Display detailed batch latency statistics (p50, p95, min/max, stage averages)."""
    if not results:
        return
    totals = np.asarray([float(r["timings_ms"]["total"]) for r in results], dtype=np.float64)
    label = "Pair" if is_pair else "Image"
    with st.expander(f"Detailed {label} Batch Latency Breakdown", expanded=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Elapsed", f"{stats.get('elapsed_s', 0.0):.2f} s")
        c2.metric(f"Mean / {label}", f"{float(totals.mean()):.1f} ms")
        c3.metric("Median (p50)", f"{float(np.median(totals)):.1f} ms")
        c4.metric("p95 Latency", f"{float(np.percentile(totals, 95)):.1f} ms")
        c5.metric("Min / Max", f"{float(totals.min()):.0f} / {float(totals.max()):.0f} ms")

        if is_pair:
            s1, s2, s3 = st.columns(3)
            s1.metric("Avg Frame t", f"{np.mean([r['timings_ms'].get('frame_t', 0.0) for r in results]):.1f} ms")
            s2.metric("Avg Frame t+1", f"{np.mean([r['timings_ms'].get('frame_t1', 0.0) for r in results]):.1f} ms")
            s3.metric("Avg Motion + Grid", f"{np.mean([r['timings_ms'].get('motion_and_grid', 0.0) for r in results]):.1f} ms")
        else:
            s1, s2, s3 = st.columns(3)
            s1.metric("Avg Wire Filter", f"{np.mean([r['timings_ms'].get('preprocess', 0.0) for r in results]):.1f} ms")
            s2.metric("Avg Parallel YOLO + Depth", f"{np.mean([r['timings_ms'].get('perception_parallel', 0.0) for r in results]):.1f} ms")
            s3.metric("Avg Distance + Grid", f"{np.mean([r['timings_ms'].get('postprocess', 0.0) for r in results]):.1f} ms")


def _format_obstacles(detections: list[dict[str, Any]]) -> str:
    """Return comma-separated obstacle class names sorted by closest distance."""
    obs, _ = _format_obstacles_and_distances(detections)
    return obs


def _format_obstacles_and_distances(detections: list[dict[str, Any]]) -> tuple[str, str]:
    """Return aligned (obstacles, distances_m) strings sorted by closest distance."""
    if not detections:
        return "none", "-"
    ordered = sorted(
        detections,
        key=lambda d: (float(d.get("distance_m", 9999.0)), -float(d.get("confidence", 0.0))),
    )
    obs_list: list[str] = []
    dist_list: list[str] = []
    for det in ordered:
        obs_list.append(str(det.get("class_name", "unknown")))
        dist_list.append(f"{float(det.get('distance_m', 0.0)):.1f}")
    return ", ".join(obs_list), ", ".join(dist_list)


def _build_normal_summary_df(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Build CSV DataFrame: image name, obstacle, distance (m), risk, command."""
    rows = []
    for r in results:
        obs_str, dist_str = _format_obstacles_and_distances(r.get("detections", []))
        rows.append(
            {
                "image name": str(r["filename"]),
                "obstacle": obs_str,
                "distance (m)": dist_str,
                "risk": str(r["risk"]),
                "command": str(r["command"]),
            }
        )
    return pd.DataFrame(rows, columns=["image name", "obstacle", "distance (m)", "risk", "command"])


def _format_motion_label(r: dict[str, Any]) -> str:
    """Format crisp motion direction (e.g. 'moving right', 'approaching forward')."""
    tracks = r.get("motion_tracks") or []
    if not tracks:
        pm = str(r.get("primary_motion", ""))
        return "no moving obstacle" if pm in ("", "None", "Detected") else pm.lower()
    top = tracks[0]
    mtype = str(top.get("motion_type") or top.get("motion_state") or "")
    ldir = str(top.get("lateral_dir") or top.get("crossing_dir") or "").lower()
    if mtype == "Crossing Right" or (mtype.lower() == "crossing" and ldir == "right"):
        return "moving right"
    if mtype == "Crossing Left" or (mtype.lower() == "crossing" and ldir == "left"):
        return "moving left"
    if "approaching" in mtype.lower():
        if ldir in ("left", "right"):
            return f"approaching & moving {ldir}"
        return "approaching forward (head-on)"
    if "stationary" in mtype.lower() or "receding" in mtype.lower():
        return "stationary / receding"
    return mtype.lower() if mtype else "no moving obstacle"


def _build_pair_summary_df(pair_results: list[dict[str, Any]]) -> pd.DataFrame:
    """Build CSV DataFrame: image pair name, obstacle, distance (m), motion of drone, risk, command."""
    rows = []
    for r in pair_results:
        tracks = r.get("motion_tracks") or []
        if tracks:
            obs = str(tracks[0].get("class_name", "unknown"))
            dist_val = tracks[0].get("distance_t1_m")
            dist_str = f"{float(dist_val):.1f}" if dist_val is not None else _format_obstacles_and_distances(r.get("detections", []))[1]
        else:
            obs, dist_str = _format_obstacles_and_distances(r.get("detections", []))
        rows.append(
            {
                "image pair name": str(r["pair_id"]),
                "obstacle": obs,
                "distance (m)": dist_str,
                "motion of drone": _format_motion_label(r),
                "risk": str(r["risk"]),
                "command": str(r["command"]),
            }
        )
    return pd.DataFrame(
        rows,
        columns=["image pair name", "obstacle", "distance (m)", "motion of drone", "risk", "command"],
    )


@st.cache_data
def _load_bg_base64(bg_path: str) -> str:
    """Load and cache background image as base64 for CSS injection."""
    p = Path(bg_path)
    if not p.exists():
        return ""
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _inject_agamotto_theme() -> None:
    """Inject Project Agamotto emerald-green and gold cockpit styling with subtle HUD backdrop."""
    bg_b64 = _load_bg_base64("assets/hud_bg.jpg")
    if bg_b64:
        app_bg_css = (
            "background-image: "
            "linear-gradient(180deg, rgba(3, 12, 7, 0.46) 0%, rgba(4, 13, 8, 0.52) 55%, rgba(2, 8, 5, 0.60) 100%), "
            f'url("data:image/jpeg;base64,{bg_b64}"); '
            "background-size: cover; background-position: center; background-attachment: fixed;"
        )
    else:
        app_bg_css = "background: radial-gradient(circle at 50% 0%, #0d2b1a 0%, #040d08 62%, #020805 100%);"

    st.markdown(
        f"""
        <style>
        /* Deep obsidian-emerald backdrop with clearly visible radar HUD wallpaper */
        .stApp {{
            {app_bg_css}
            color: #eefbf3;
        }}
        /* Lightly frosted emerald workspace panel lets background show through while keeping text crisp */
        [data-testid="stMainBlockContainer"] {{
            background: rgba(3, 12, 7, 0.54);
            backdrop-filter: blur(2px);
            border: 1px solid rgba(212, 175, 55, 0.28);
            border-radius: 14px;
            margin-top: 1.1rem;
            margin-bottom: 1.5rem;
            padding: 2rem 2.2rem !important;
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.55);
        }}
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, rgba(6, 20, 13, 0.96) 0%, rgba(3, 11, 7, 0.98) 100%);
            border-right: 1px solid rgba(212, 175, 55, 0.28);
        }}
        [data-testid="stHeader"] {{
            background: rgba(4, 13, 8, 0.72);
            backdrop-filter: blur(8px);
        }}
        /* Golden title accent & divider */
        h1 {{
            background: linear-gradient(90deg, #f5d36c 0%, #d4af37 45%, #4ade80 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: 0.3px;
        }}
        h2, h3, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{
            color: #f0cf65 !important;
        }}
        /* Metric cards with emerald surface & subtle gold trim */
        [data-testid="stMetric"] {{
            background: linear-gradient(145deg, rgba(10, 29, 19, 0.94), rgba(5, 16, 10, 0.97));
            border: 1px solid rgba(212, 175, 55, 0.35);
            border-radius: 10px;
            padding: 12px 14px;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
        }}
        [data-testid="stMetricLabel"] {{
            color: #9ed9b5 !important;
            text-transform: uppercase;
            font-size: 0.74rem;
            letter-spacing: 0.05em;
        }}
        [data-testid="stMetricValue"] {{
            color: #f5d36c !important;
        }}
        /* Tabs with emerald & gold active highlight */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid rgba(212, 175, 55, 0.25);
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: rgba(8, 25, 16, 0.82);
            border: 1px solid rgba(34, 197, 94, 0.22);
            border-bottom: none;
            border-radius: 8px 8px 0 0;
            color: #b9e5ca;
            padding: 8px 16px;
        }}
        .stTabs [aria-selected="true"] {{
            background: linear-gradient(180deg, rgba(212, 175, 55, 0.20), rgba(16, 185, 129, 0.16)) !important;
            border-color: #d4af37 !important;
            color: #f5d36c !important;
            font-weight: 600;
        }}
        /* Download & action buttons */
        .stDownloadButton button, .stButton button {{
            background: linear-gradient(135deg, #0f3d24 0%, #14532d 65%, #856404 100%);
            color: #fef9e7 !important;
            border: 1px solid rgba(212, 175, 55, 0.65);
            border-radius: 8px;
            font-weight: 600;
            transition: all 0.2s ease;
        }}
        .stDownloadButton button:hover, .stButton button:hover {{
            border-color: #f5d36c;
            box-shadow: 0 0 14px rgba(212, 175, 55, 0.35);
            transform: translateY(-1px);
        }}
        /* File uploader dropzone & dataframes */
        [data-testid="stFileUploaderDropzone"] {{
            background: rgba(8, 25, 16, 0.85);
            border: 1px dashed rgba(212, 175, 55, 0.45);
            border-radius: 10px;
        }}
        [data-testid="stDataFrame"] {{
            background: rgba(6, 20, 12, 0.88);
            border: 1px solid rgba(212, 175, 55, 0.25);
            border-radius: 8px;
        }}
        /* Info / alert boxes */
        [data-testid="stAlert"] {{
            background: rgba(9, 28, 18, 0.90);
            border: 1px solid rgba(212, 175, 55, 0.35);
            border-radius: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_risk_and_command(res: dict[str, Any]) -> None:
    """Display primary Risk, Command, Latency, and One-Line Reason cards."""
    risk = str(res["risk"])
    risk_color = RISK_BADGE_COLORS.get(risk, "#22c55e")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"<div style='padding:12px 14px;border-radius:10px;border:1px solid {risk_color};"
            f"background:linear-gradient(145deg, rgba(10, 29, 19, 0.92), rgba(5, 16, 10, 0.96));"
            f"box-shadow:0 4px 18px rgba(0,0,0,0.35);'>"
            f"<div style='font-size:12px;color:#9ed9b5;letter-spacing:0.05em;'>COLLISION RISK</div>"
            f"<div style='font-size:24px;font-weight:700;color:{risk_color};'>{risk.upper()}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.metric("Avoidance Command", str(res["command"]))
    with c3:
        st.metric("Obstacles Detected", len(res["detections"]))
    with c4:
        st.metric("Total Latency", f"{res['timings_ms']['total']:.1f} ms")

    st.info(f"**Reason:** {res['reason']}")


def _render_grid_and_detections(res: dict[str, Any]) -> None:
    """Display the 3x3 Free-Space Grid table and per-object detections table."""
    col_grid, col_det = st.columns([1, 1.4])
    with col_grid:
        st.subheader("3×3 Free-Space Clearance (%)")
        grid_df = pd.DataFrame(
            np.round(res["grid_clearance"], 1),
            index=["Top", "Mid", "Bottom"],
            columns=["Left", "Center", "Right"],
        )
        st.dataframe(grid_df, use_container_width=True)

    with col_det:
        st.subheader("Detected Hazards")
        if res["detections"]:
            det_rows = [
                {
                    "Class": d["class_name"],
                    "Confidence": round(float(d["confidence"]), 3),
                    "Distance (m)": round(float(d.get("distance_m", 0.0)), 2),
                    "Box [x1,y1,x2,y2]": str(d["bbox_xyxy"]),
                }
                for d in res["detections"]
            ]
            st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)
        else:
            st.success("No hazards detected above confidence threshold.")


def _render_single_image_tab(
    pipeline: ObstacleAvoidancePipeline,
    apply_wire_filter: bool,
    show_grid: bool,
) -> None:
    uploaded = st.file_uploader(
        "Upload a drone camera image (JPG or PNG)",
        type=["jpg", "jpeg", "png"],
        key="single_uploader",
    )
    if uploaded is None:
        st.caption("Drag and drop a single `.jpg` or `.png` frame to inspect the Cockpit HUD.")
        return

    res = pipeline.run_image(
        uploaded.getvalue(),
        filename=uploaded.name,
        apply_wire_filter=apply_wire_filter,
    )
    t_hud0 = time.perf_counter()
    hud_bgr = draw_cockpit_hud(
        res["image_bgr"],
        res["detections"],
        res,
        latency_ms=res["timings_ms"]["total"],
        show_grid=show_grid,
    )
    hud_ms = (time.perf_counter() - t_hud0) * 1000.0

    _render_risk_and_command(res)

    view_tab_hud, view_tab_comp = st.tabs(["Cockpit HUD View", "Original / Wire Filter / Depth"])
    with view_tab_hud:
        st.image(cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    with view_tab_comp:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.caption("Original Frame")
            st.image(cv2.cvtColor(res["image_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
        with c2:
            st.caption("Thin-Wire Enhanced")
            st.image(cv2.cvtColor(res["enhanced_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
        with c3:
            st.caption("Monocular Depth Map (0.0 Far → 1.0 Near)")
            depth_vis = _render_depth_with_scale(res["depth_map"])
            st.image(cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB), use_container_width=True)

    _render_grid_and_detections(res)
    _render_latency_details(res["timings_ms"], hud_ms=hud_ms, is_pair=False)

    single_df = build_results_dataframe([res])
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download results.csv",
            data=single_df.to_csv(index=False).encode("utf-8"),
            file_name="results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "Download Annotated HUD (.png)",
            data=encode_image_png_bytes(hud_bgr),
            file_name=f"{Path(uploaded.name).stem}_hud.png",
            mime="image/png",
            use_container_width=True,
        )


def _render_batch_zip_tab(
    pipeline: ObstacleAvoidancePipeline,
    apply_wire_filter: bool,
    show_grid: bool,
) -> None:
    uploaded_zip = st.file_uploader(
        "Upload a ZIP archive of drone images (JPG / PNG)",
        type=["zip"],
        key="zip_uploader",
    )
    if uploaded_zip is None:
        st.caption("Upload a `.zip` file containing test images to generate `results.csv` and annotated HUD outputs.")
        return

    items = extract_images_from_zip(uploaded_zip.getvalue())
    if not items:
        st.warning("No valid `.jpg` or `.png` images found inside the uploaded ZIP archive.")
        return

    st.write(f"Found **{len(items)}** images in `{uploaded_zip.name}`.")
    progress_bar = st.progress(0.0, text="Starting batch inference...")

    def _on_progress(done: int, total: int, fname: str) -> None:
        progress_bar.progress(done / max(1, total), text=f"Processed {done}/{total}: {fname}")

    results, results_df, stats = pipeline.run_batch(
        items,
        apply_wire_filter=apply_wire_filter,
        progress_callback=_on_progress,
    )
    progress_bar.empty()

    annotated_items = [
        (
            r["filename"],
            draw_cockpit_hud(
                r["image_bgr"],
                r["detections"],
                r,
                latency_ms=r["timings_ms"]["total"],
                show_grid=show_grid,
            ),
        )
        for r in results
    ]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Images Processed", int(stats["count"]))
    m2.metric("Avg Latency / Image", f"{stats['avg_ms']:.1f} ms")
    m3.metric("Throughput", f"{stats['images_per_sec']:.2f} img/s")
    m4.metric("Critical Frames", int((results_df["risk"] == "Critical").sum()))
    _render_batch_latency_details(results, stats, is_pair=False)

    normal_summary_df = _build_normal_summary_df(results)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "Download Summary CSV",
            data=normal_summary_df.to_csv(index=False).encode("utf-8"),
            file_name="results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Download Full JSON CSV",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="results_full.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            "Download Annotated HUDs (.zip)",
            data=build_annotated_zip_bytes(annotated_items),
            file_name="annotated_hud_outputs.zip",
            mime="application/zip",
            use_container_width=True,
        )

    st.subheader("Batch Results Preview")
    s1, s2 = st.columns(2)
    with s1:
        st.caption("Risk Distribution")
        st.dataframe(
            results_df["risk"].value_counts().rename_axis("Risk").reset_index(name="Frames"),
            use_container_width=True,
            hide_index=True,
        )
    with s2:
        st.caption("Command Distribution")
        st.dataframe(
            results_df["command"].value_counts().rename_axis("Command").reset_index(name="Frames"),
            use_container_width=True,
            hide_index=True,
        )
    preview_df = normal_summary_df.copy()
    preview_df["latency_ms"] = [round(float(r["timings_ms"]["total"]), 1) for r in results]
    st.dataframe(preview_df, use_container_width=True, hide_index=True)

    st.subheader("Frame Inspector")
    risk_filter = st.selectbox(
        "Filter by Risk Level",
        options=["All", "Critical", "High", "Medium", "Low"],
        index=0,
    )
    filtered_indices = [
        i for i, r in enumerate(results) if risk_filter == "All" or r["risk"] == risk_filter
    ]
    if not filtered_indices:
        st.info(f"No frames matched risk level '{risk_filter}'.")
        return

    selected_idx = st.selectbox(
        "Inspect annotated frame",
        options=filtered_indices,
        format_func=lambda idx: f"{results[idx]['filename']} — {results[idx]['risk']} | {results[idx]['command']}",
    )
    sel_res = results[selected_idx]
    _, sel_hud = annotated_items[selected_idx]
    st.image(cv2.cvtColor(sel_hud, cv2.COLOR_BGR2RGB), use_container_width=True)
    _render_risk_and_command(sel_res)
    _render_grid_and_detections(sel_res)
    _render_latency_details(sel_res["timings_ms"], is_pair=False)


def _render_motion_table(motion_tracks: list[dict[str, Any]]) -> None:
    """Display frame t -> frame t+1 motion kinematics for matched objects."""
    st.subheader("Tracked Threat Kinematics (t → t+1)")
    if not motion_tracks:
        st.info("No matched moving objects between frame t and frame t+1.")
        return
    rows = []
    for tr in motion_tracks:
        verdict = tr.get("motion_type") or tr.get("motion_state", "unknown")
        ldir = tr.get("lateral_dir") or tr.get("crossing_dir", "none")
        if "area_change_pct" in tr:
            growth_pct = float(tr["area_change_pct"])
        else:
            growth_pct = (float(tr.get("area_ratio", 1.0)) - 1.0) * 100.0
        dx_val = float(tr.get("dx", tr.get("dx_norm", 0.0)))
        rows.append(
            {
                "Class": tr.get("class_name", "unknown"),
                "Motion Verdict": verdict,
                "Lateral Direction": ldir,
                "Box Growth (%)": f"{growth_pct:+.1f}%",
                "dx (norm)": f"{dx_val:+.3f}",
                "Dist t (m)": tr.get("distance_t_m", "-"),
                "Dist t+1 (m)": tr.get("distance_t1_m", "-"),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_moving_threats_tab(
    pipeline: ObstacleAvoidancePipeline,
    apply_wire_filter: bool,
    show_grid: bool,
) -> None:
    """Time Stone Twist UI: analyze frame t and frame t+1 pairs for moving drones/birds."""
    st.caption(
        "Upload a frame pair (t and t+1) or a ZIP of pairs to detect approaching vs. crossing drones/birds "
        "and choose a sideways evasive maneuver away from their motion."
    )

    pair_mode = st.radio(
        "Pair Input Mode",
        options=["Single Frame Pair (t & t+1)", "Batch ZIP of Pairs"],
        horizontal=True,
    )

    if pair_mode == "Single Frame Pair (t & t+1)":
        u1, u2 = st.columns(2)
        with u1:
            up_t = st.file_uploader("Upload Frame t (JPG / PNG)", type=["jpg", "jpeg", "png"], key="pair_t")
        with u2:
            up_t1 = st.file_uploader("Upload Frame t+1 (JPG / PNG)", type=["jpg", "jpeg", "png"], key="pair_t1")

        if up_t is None or up_t1 is None:
            st.info("Upload both **Frame t** and **Frame t+1** to evaluate threat motion and sideways evasion.")
            return

        pair_res = pipeline.run_pair(
            up_t.getvalue(),
            up_t1.getvalue(),
            filename_t=up_t.name,
            filename_t1=up_t1.name,
            pair_id="pair_01",
            apply_wire_filter=apply_wire_filter,
        )

        st.metric("Primary Threat Motion", str(pair_res["primary_motion"]))
        _render_risk_and_command(pair_res)

        t_hud0 = time.perf_counter()
        hud_t = draw_cockpit_hud(
            pair_res["frame_t"]["image_bgr"],
            pair_res["frame_t"]["detections"],
            pair_res["frame_t"],
            latency_ms=pair_res["timings_ms"]["frame_t"],
            show_grid=show_grid,
        )
        hud_t1 = draw_cockpit_hud(
            pair_res["frame_t1"]["image_bgr"],
            pair_res["frame_t1"]["detections"],
            pair_res,
            latency_ms=pair_res["timings_ms"]["total"],
            show_grid=show_grid,
            motion_tracks=pair_res["motion_tracks"],
        )
        pair_hud_ms = (time.perf_counter() - t_hud0) * 1000.0

        v1, v2 = st.columns(2)
        with v1:
            st.caption(f"Frame t — {up_t.name}")
            st.image(cv2.cvtColor(hud_t, cv2.COLOR_BGR2RGB), use_container_width=True)
        with v2:
            st.caption(f"Frame t+1 + Motion Vectors — {up_t1.name}")
            st.image(cv2.cvtColor(hud_t1, cv2.COLOR_BGR2RGB), use_container_width=True)

        _render_motion_table(pair_res["motion_tracks"])
        _render_grid_and_detections(pair_res)
        _render_latency_details(pair_res["timings_ms"], hud_ms=pair_hud_ms, is_pair=True)

        pair_df = build_results_dataframe([pair_res])
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download results.csv",
                data=pair_df.to_csv(index=False).encode("utf-8"),
                file_name="results.csv",
                mime="text/csv",
                use_container_width=True,
                key="pair_single_csv",
            )
        with dl2:
            st.download_button(
                "Download Annotated Frame t+1 HUD (.png)",
                data=encode_image_png_bytes(hud_t1),
                file_name=f"{Path(up_t1.name).stem}_pair_hud.png",
                mime="image/png",
                use_container_width=True,
                key="pair_single_png",
            )
        return

    uploaded_pair_zip = st.file_uploader(
        "Upload a ZIP containing frame pairs (subfolders or sorted t, t+1 images)",
        type=["zip"],
        key="pair_zip_uploader",
    )
    if uploaded_pair_zip is None:
        return

    pairs, unpaired = extract_pairs_from_zip(uploaded_pair_zip.getvalue())
    if unpaired:
        st.warning(f"Ignored {len(unpaired)} unpaired image(s): {', '.join(unpaired[:5])}")
    if not pairs:
        st.warning("No valid image pairs found in the uploaded ZIP.")
        return

    st.write(f"Found **{len(pairs)}** frame pairs in `{uploaded_pair_zip.name}`.")
    pbar = st.progress(0.0, text="Evaluating moving threat pairs...")
    pair_results, pair_df, pair_stats = pipeline.run_pair_batch(
        pairs,
        apply_wire_filter=apply_wire_filter,
        progress_callback=lambda done, tot, pid: pbar.progress(done / max(1, tot), text=f"Pair {done}/{tot}: {pid}"),
    )
    pbar.empty()

    annotated_pairs = [
        (
            r["filename"],
            draw_cockpit_hud(
                r["frame_t1"]["image_bgr"],
                r["frame_t1"]["detections"],
                r,
                latency_ms=r["timings_ms"]["total"],
                show_grid=show_grid,
                motion_tracks=r["motion_tracks"],
            ),
        )
        for r in pair_results
    ]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pairs Processed", int(pair_stats["count"]))
    k2.metric("Avg Latency / Pair", f"{pair_stats['avg_ms']:.1f} ms")
    k3.metric("Throughput", f"{pair_stats['pairs_per_sec']:.2f} pairs/s")
    k4.metric(
        "Approaching Threats",
        sum(1 for r in pair_results if "Approaching" in str(r["primary_motion"])),
    )
    _render_batch_latency_details(pair_results, pair_stats, is_pair=True)

    pair_summary_df = _build_pair_summary_df(pair_results)
    motion_summary_df = pair_summary_df.copy()
    motion_summary_df["latency_ms"] = [round(float(r["timings_ms"]["total"]), 1) for r in pair_results]

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Pair results.csv",
            data=pair_summary_df.to_csv(index=False).encode("utf-8"),
            file_name="pair_results.csv",
            mime="text/csv",
            use_container_width=True,
            key="pair_zip_csv",
        )
    with d2:
        st.download_button(
            "Download Annotated Pair HUDs (.zip)",
            data=build_annotated_zip_bytes(annotated_pairs),
            file_name="annotated_pair_hud_outputs.zip",
            mime="application/zip",
            use_container_width=True,
            key="pair_zip_imgs",
        )

    st.subheader("Moving Threat Pair Results")
    st.dataframe(motion_summary_df, use_container_width=True, hide_index=True)

    sel_pair_idx = st.selectbox(
        "Inspect Pair HUD",
        options=range(len(pair_results)),
        format_func=lambda idx: (
            f"{pair_results[idx]['pair_id']} ({pair_results[idx]['primary_motion']}) — "
            f"{pair_results[idx]['risk']} | {pair_results[idx]['command']}"
        ),
    )
    sel_pr = pair_results[sel_pair_idx]
    _, sel_hud = annotated_pairs[sel_pair_idx]
    st.image(cv2.cvtColor(sel_hud, cv2.COLOR_BGR2RGB), use_container_width=True)
    _render_risk_and_command(sel_pr)
    _render_motion_table(sel_pr["motion_tracks"])
    _render_latency_details(sel_pr["timings_ms"], is_pair=True)


def main() -> None:
    st.set_page_config(
        page_title="DoomBots ML-H1 · Project Agamotto Drone HUD",
        page_icon="🛸",
        layout="wide",
    )
    _inject_agamotto_theme()

    st.markdown(
        "<div style='display:inline-block;padding:4px 12px;border-radius:999px;"
        "border:1px solid rgba(212,175,55,0.6);background:rgba(13,43,26,0.75);"
        "color:#f5d36c;font-size:12px;font-weight:600;letter-spacing:0.08em;'>"
        "PROJECT AGAMOTTO · TEAM DOOMBOTS · PS CODE ML-H1"
        "</div>",
        unsafe_allow_html=True,
    )
    st.title("DoomBots ML-H1 · Drone Obstacle Detection & Avoidance HUD")
    st.caption(
        "Sub-200ms onboard perception pipeline: Thin-Wire Filter + YOLOv11s/v8s + Depth Anything V2 + 3×3 Free-Space Planner + Moving Threats"
    )

    default_yolo = _resolve_default_weight(
        ["models/yolo_mlh1.onnx", "models/best.onnx", "models/best.pt", "best.pt"],
        "models/yolo_mlh1.onnx",
    )
    default_depth = _resolve_default_weight(
        ["models/depth_v2_small.onnx"],
        "models/depth_v2_small.onnx",
    )

    with st.sidebar:
        st.header("Pipeline Configuration")
        yolo_weights = st.text_input("Detector Weights (.onnx / .pt)", value=default_yolo)
        depth_weights = st.text_input("Depth Weights (.onnx)", value=default_depth)
        imgsz = st.selectbox("Detector Input Size", options=[640, 960, 1024], index=0)
        depth_input_size = st.selectbox(
            "Depth Input Size (px)",
            options=[266, 392, 518],
            index=1,
            help="266 is fastest on CPU; 392 balances speed & wire edge detail; 518 is full resolution.",
        )
        conf_thresh = st.slider("Detection Confidence", min_value=0.10, max_value=0.80, value=0.25, step=0.05)
        apply_wire_filter = st.checkbox("Thin-Wire Edge Filter", value=True)
        show_grid = st.checkbox("Show 3×3 Grid Overlay", value=True)

    for wpath in (yolo_weights, depth_weights):
        if wpath:
            try:
                _ensure_model_weights(wpath)
            except Exception as exc:
                st.warning(f"Auto-download failed for `{wpath}`: {exc}")

    missing_weights = [p for p in (yolo_weights, depth_weights) if not p or not Path(p).exists()]
    if missing_weights:
        st.error(
            "Required model weights not found on disk: "
            + ", ".join(f"`{p}`" for p in missing_weights)
        )
        st.stop()

    pipeline = load_pipeline(
        yolo_weights=yolo_weights,
        depth_weights=depth_weights,
        imgsz=imgsz,
        depth_input_size=depth_input_size,
        conf_thresh=conf_thresh,
    )

    with st.sidebar:
        st.divider()
        st.subheader("Module Status")
        for mod_name in pipeline.using_mocks:
            st.write(f"- `{mod_name}`: **LIVE**")

    tab_single, tab_batch, tab_twist = st.tabs(
        ["Single Image Inspection", "Batch ZIP Evaluation", "Moving Threats (Frame Pair t → t+1)"]
    )
    with tab_single:
        _render_single_image_tab(pipeline, apply_wire_filter=apply_wire_filter, show_grid=show_grid)
    with tab_batch:
        _render_batch_zip_tab(pipeline, apply_wire_filter=apply_wire_filter, show_grid=show_grid)
    with tab_twist:
        _render_moving_threats_tab(pipeline, apply_wire_filter=apply_wire_filter, show_grid=show_grid)


if __name__ == "__main__":
    main()
