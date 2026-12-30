"""Streamlit Live Dashboard for Multi-Object Tracking & Counting.

Compact, above-the-fold command-center layout:
- Single-row header with embedded video spec pills
- Slim KPI strip + Run trigger
- Side-by-side video (viewport-constrained) + live chart & recent events feed
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    CLASS_PRESETS,
    COCO_CLASSES,
    CounterConfig,
    ModelConfig,
    PipelineConfig,
    TrackerConfig,
    VideoConfig,
)
from src.pipeline import TrackingPipeline
from src.video_io import get_video_metadata

ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "data" / "sample"
OUTPUTS_DIR = ROOT / "outputs"
REPORTS_DIR = ROOT / "reports"

st.set_page_config(
    page_title="MOT Counter — Multi-Object Tracking & Counting",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- Compact Dark Command-Center CSS ----------------
st.markdown(
    """
    <style>
    /* Tighten Streamlit chrome so the full dashboard fits cleanly above the fold */
    .block-container {
        padding-top: 0.75rem !important;
        padding-bottom: 0.6rem !important;
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
        max-width: 100% !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.2rem !important;
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 0.8rem !important;
    }
    /* Sidebar compactness */
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        font-size: 0.88rem !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8 !important;
        margin-top: 0.65rem !important;
        margin-bottom: 0.25rem !important;
    }
    section[data-testid="stSidebar"] .stSlider,
    section[data-testid="stSidebar"] .stSelectbox,
    section[data-testid="stSidebar"] .stRadio {
        margin-bottom: -0.35rem !important;
    }

    /* Glass Header Bar */
    .mot-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        background: linear-gradient(135deg, #0F172A 0%, #172554 55%, #0F172A 100%);
        border: 1px solid rgba(59, 130, 246, 0.28);
        border-radius: 12px;
        padding: 0.65rem 1.05rem;
        margin-bottom: 0.55rem;
        box-shadow: 0 4px 20px rgba(2, 6, 23, 0.45);
    }
    .mot-brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
    }
    .mot-logo {
        width: 34px;
        height: 34px;
        border-radius: 9px;
        background: linear-gradient(135deg, #3B82F6, #06B6D4);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.05rem;
        font-weight: 800;
        color: #FFFFFF;
        box-shadow: 0 0 14px rgba(59, 130, 246, 0.45);
    }
    .mot-title {
        font-size: 1.18rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
        margin: 0;
    }
    .mot-subtitle {
        font-size: 0.73rem;
        color: #94A3B8;
        margin: 0;
    }
    .mot-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        align-items: center;
    }
    .mot-pill {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 999px;
        padding: 0.22rem 0.65rem;
        font-size: 0.72rem;
        color: #CBD5E1;
        white-space: nowrap;
    }
    .mot-pill strong {
        color: #F8FAFC;
    }
    .mot-pill-accent {
        border-color: rgba(16, 185, 129, 0.4);
        background: rgba(16, 185, 129, 0.12);
        color: #6EE7B7;
    }

    /* Compact Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        border-bottom: 1px solid #1E293B;
        padding-bottom: 0.2rem;
        margin-bottom: 0.55rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.05rem;
        padding: 0 0.9rem;
        border-radius: 8px 8px 0 0;
        font-size: 0.82rem;
        font-weight: 600;
        color: #94A3B8;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        color: #60A5FA !important;
        background: rgba(59, 130, 246, 0.1) !important;
    }

    /* Compact KPI Cards */
    .kpi-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-top: 2px solid var(--accent, #3B82F6);
        border-radius: 10px;
        padding: 0.45rem 0.75rem;
        display: flex;
        flex-direction: column;
        justify-content: center;
        min-height: 62px;
        box-shadow: 0 2px 10px rgba(2, 6, 23, 0.3);
    }
    .kpi-label {
        font-size: 0.66rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.08rem;
    }
    .kpi-val {
        font-size: 1.45rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.05;
        font-variant-numeric: tabular-nums;
    }
    .kpi-sub {
        font-size: 0.66rem;
        color: #64748B;
        margin-top: 0.08rem;
    }

    /* Side Panel Section Card */
    .panel-title {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #94A3B8;
        margin: 0.15rem 0 0.3rem 0;
    }

    /* Primary Run Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563EB, #0EA5E9) !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
        min-height: 62px !important;
        box-shadow: 0 4px 16px rgba(37, 99, 235, 0.38) !important;
        transition: transform 0.12s ease, box-shadow 0.12s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.55) !important;
    }

    /* Constrain images & videos so they fit cleanly on one laptop screen */
    div[data-testid="stImage"] img {
        max-height: 415px !important;
        width: auto !important;
        max-width: 100% !important;
        object-fit: contain !important;
        margin: 0 auto !important;
        border-radius: 10px !important;
        border: 1px solid #1E293B !important;
        box-shadow: 0 6px 24px rgba(2, 6, 23, 0.5) !important;
    }
    div[data-testid="stImage"] [data-testid="stImageCaption"] {
        font-size: 0.72rem !important;
        color: #64748B !important;
        margin-top: 0.2rem !important;
        text-align: center !important;
    }
    div[data-testid="stVideo"] video {
        max-height: 420px !important;
        width: 100% !important;
        object-fit: contain !important;
        border-radius: 10px !important;
        border: 1px solid #1E293B !important;
        background: #020617 !important;
    }

    /* Slimmer Progress Bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #3B82F6, #10B981) !important;
        height: 6px !important;
        border-radius: 999px !important;
    }
    .stProgress [data-testid="stMarkdownContainer"] p {
        font-size: 0.73rem !important;
        color: #94A3B8 !important;
        margin-bottom: 0.2rem !important;
    }

    /* Download button polish */
    div[data-testid="stDownloadButton"] button {
        border-radius: 8px !important;
        border: 1px solid #334155 !important;
        background: #111827 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        padding: 0.35rem 0.6rem !important;
    }
    div[data-testid="stDownloadButton"] button:hover {
        border-color: #3B82F6 !important;
        color: #93C5FD !important;
    }

    /* Compact alert/info banners */
    div[data-testid="stAlert"] {
        padding: 0.45rem 0.85rem !important;
        border-radius: 9px !important;
        font-size: 0.8rem !important;
    }
    /* Spec chips inside side card */
    .spec-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.35rem;
        margin-top: 0.3rem;
    }
    .spec-box {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.35rem 0.55rem;
    }
    .spec-k {
        font-size: 0.62rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .spec-v {
        font-size: 0.78rem;
        font-weight: 700;
        color: #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _kpi_html(label: str, value: str | int, accent: str = "#3B82F6", sub: str = "") -> str:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-card" style="--accent: {accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f"{sub_html}</div>"
    )


def _preview_frame_with_line(
    video_path: str,
    line_start: tuple[float, float],
    line_end: tuple[float, float],
) -> np.ndarray | None:
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    h, w = frame.shape[:2]
    p1 = (int(line_start[0] * w), int(line_start[1] * h))
    p2 = (int(line_end[0] * w), int(line_end[1] * h))
    overlay = frame.copy()
    cv2.line(overlay, p1, p2, (0, 215, 255), 10, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.28, frame, 0.72, 0, frame)
    cv2.line(frame, p1, p2, (0, 215, 255), 3, cv2.LINE_AA)
    cv2.circle(frame, p1, 8, (0, 215, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, p2, 8, (0, 215, 255), -1, cv2.LINE_AA)
    # Normal arrow showing positive IN direction
    mx, my = int(0.5 * (p1[0] + p2[0])), int(0.5 * (p1[1] + p2[1]))
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = max(1e-6, float(np.hypot(dx, dy)))
    nx, ny = -dy / length, dx / length
    cv2.arrowedLine(
        frame, (mx, my), (int(mx + nx * 36), int(my + ny * 36)), (90, 255, 140), 3, cv2.LINE_AA, tipLength=0.35
    )
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _dark_line_chart(df: pd.DataFrame, x_col: str, y_col: str, height: int = 195) -> alt.Chart:
    base = alt.Chart(df).encode(
        x=alt.X(f"{x_col}:Q", title="Frame", axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1E293B")),
        y=alt.Y(f"{y_col}:Q", title="Crossed", axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1E293B")),
    )
    area = base.mark_area(
        line={"color": "#38BDF8", "strokeWidth": 2.2},
        color=alt.Gradient(
            gradient="linear",
            stops=[
                alt.GradientStop(color="rgba(56, 189, 248, 0.35)", offset=0),
                alt.GradientStop(color="rgba(15, 23, 42, 0.02)", offset=1),
            ],
            x1=1, x2=1, y1=1, y2=0,
        ),
    )
    return (
        area.properties(height=height)
        .configure_view(strokeWidth=0, fill="#0F172A")
        .configure(background="transparent")
    )


def _dark_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, height: int = 185) -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#3B82F6")
        .encode(
            x=alt.X(f"{x_col}:N", title=None, axis=alt.Axis(labelColor="#CBD5E1", labelAngle=0)),
            y=alt.Y(f"{y_col}:Q", title="Count", axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1E293B")),
            tooltip=[x_col, y_col],
        )
        .properties(height=height)
        .configure_view(strokeWidth=0, fill="#0F172A")
        .configure(background="transparent")
    )


def _resolve_input_video(source_mode: str) -> tuple[str | None, str]:
    if source_mode == "Sample Video":
        samples = sorted(SAMPLE_DIR.glob("*.mp4")) if SAMPLE_DIR.exists() else []
        if not samples:
            st.sidebar.warning("No sample video in `data/sample/`. Run `scripts/download_sample.py`.")
            return None, ""
        # Default to fast 720p clip if present
        default_idx = 0
        for idx, p in enumerate(samples):
            if "720p" in p.name.lower():
                default_idx = idx
                break
        chosen = st.sidebar.selectbox("Select clip", samples, index=default_idx, format_func=lambda p: p.name)
        return str(chosen), chosen.name

    if source_mode == "Upload Video":
        uploaded = st.sidebar.file_uploader("Upload MP4 / AVI / MOV", type=["mp4", "avi", "mov", "mkv"])
        if uploaded is None:
            return None, ""
        tmp_dir = Path(tempfile.gettempdir()) / "mot_counter_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        dest = tmp_dir / uploaded.name
        dest.write_bytes(uploaded.read())
        return str(dest), uploaded.name

    local_path = st.sidebar.text_input("Local file path", value="")
    if local_path and Path(local_path).exists():
        return local_path, Path(local_path).name
    if local_path:
        st.sidebar.error("File path does not exist.")
    return None, ""


# ---------------- Sidebar Controls ----------------
st.sidebar.markdown("### Controls")
source_mode = st.sidebar.radio("Video Source", ["Sample Video", "Upload Video", "Local Path"], index=0, horizontal=True)
video_path, video_name = _resolve_input_video(source_mode)

st.sidebar.markdown("### Detection & Tracking")
col_m, col_t = st.sidebar.columns(2)
model_weights = col_m.selectbox("Model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)
tracker_type = col_t.selectbox(
    "Tracker",
    ["bytetrack", "sort", "botsort"],
    index=0,
    format_func=lambda x: {"bytetrack": "ByteTrack", "sort": "SORT", "botsort": "BoT-SORT"}[x],
)

preset_name = st.sidebar.selectbox("Target Classes", list(CLASS_PRESETS.keys()) + ["Custom"], index=0)
if preset_name == "Custom":
    selected_classes = st.sidebar.multiselect(
        "COCO Classes",
        options=list(COCO_CLASSES.keys()),
        default=[2, 3, 5, 7],
        format_func=lambda cid: f"{cid}: {COCO_CLASSES[cid]}",
    )
else:
    selected_classes = CLASS_PRESETS[preset_name]

col_c, col_i = st.sidebar.columns(2)
confidence = col_c.slider("Conf", 0.10, 0.85, 0.30, 0.05)
iou_thresh = col_i.slider("NMS IoU", 0.20, 0.80, 0.50, 0.05)
lost_buffer = st.sidebar.slider("Occlusion Buffer (frames)", 10, 90, 45, 5)

st.sidebar.markdown("### Tripwire Line")
orientation = st.sidebar.radio("Orientation", ["Horizontal", "Vertical"], horizontal=True)
line_pos = st.sidebar.slider("Position (%)", 10, 90, 62, 1) / 100.0
span_start, span_end = st.sidebar.slider("Span (%)", 0, 100, (5, 95), 1)
if orientation == "Horizontal":
    line_start = (span_start / 100.0, line_pos)
    line_end = (span_end / 100.0, line_pos)
else:
    line_start = (line_pos, span_start / 100.0)
    line_end = (line_pos, span_end / 100.0)

col_a, col_age = st.sidebar.columns(2)
anchor = col_a.selectbox("Anchor", ["bottom_center", "center"], index=0)
min_age = col_age.number_input("Min Age", min_value=1, max_value=15, value=3, step=1)

st.sidebar.markdown("### Video & Overlays")
col_mf, col_fs = st.sidebar.columns(2)
max_frames = col_mf.number_input("Max Frames", min_value=0, max_value=5000, value=0, step=50, help="0 = full video")
frame_stride = col_fs.selectbox("Stride", [1, 2, 3], index=0)
chk1, chk2, chk3 = st.sidebar.columns(3)
show_trails = chk1.checkbox("Trails", value=True)
show_conf = chk2.checkbox("Conf", value=True)
show_hud = chk3.checkbox("HUD", value=True)

# Resolve metadata once for header bar
meta = get_video_metadata(video_path) if video_path else None
class_label = ", ".join(COCO_CLASSES.get(c, str(c)) for c in selected_classes)

# ---------------- Compact Header Bar ----------------
if meta is not None:
    pills_html = (
        f'<span class="mot-pill"><strong>{video_name}</strong></span>'
        f'<span class="mot-pill">{meta.width}×{meta.height}</span>'
        f'<span class="mot-pill">{meta.fps:.0f} FPS · {meta.total_frames}f · {meta.duration_sec:.1f}s</span>'
        f'<span class="mot-pill mot-pill-accent">{tracker_type.upper()} · {model_weights}</span>'
    )
else:
    pills_html = '<span class="mot-pill">No video selected</span>'

st.markdown(
    f"""
    <div class="mot-header">
        <div class="mot-brand">
            <div class="mot-logo">◎</div>
            <div>
                <p class="mot-title">MOT Counter — Multi-Object Tracking &amp; Counting</p>
                <p class="mot-subtitle">YOLOv8 Detection · ByteTrack / SORT / BoT-SORT · Anti-Double-Counting Tripwire</p>
            </div>
        </div>
        <div class="mot-pills">{pills_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- Tabs ----------------
tab_live, tab_clip, tab_eval = st.tabs(
    ["⚡ Live Tracking & Counting", "🎬 Annotated Clip & Export", "📊 Evaluation Report"]
)

with tab_live:
    if video_path is None or meta is None:
        st.info("Select a sample video, upload a clip, or enter a local path in the sidebar to begin.")
    else:
        # Single compact row: Run button + 5 KPI cards
        k_btn, k1, k2, k3, k4, k5 = st.columns([1.35, 1, 1, 1, 1, 1])
        run_clicked = k_btn.button("▶  Run Pipeline", type="primary", use_container_width=True)

        kpi_total = k1.empty()
        kpi_in = k2.empty()
        kpi_out = k3.empty()
        kpi_active = k4.empty()
        kpi_fps = k5.empty()

        # Restore last run numbers if available
        last_res = st.session_state.get("last_result")
        if last_res and not run_clicked:
            lc = last_res["summary"]["counts"]
            kpi_total.markdown(_kpi_html("Total Crossed", lc["total_crossed"], "#10B981", "deduplicated"), unsafe_allow_html=True)
            kpi_in.markdown(_kpi_html("IN / DOWN", lc["count_in"], "#3B82F6", "positive side"), unsafe_allow_html=True)
            kpi_out.markdown(_kpi_html("OUT / UP", lc["count_out"], "#06B6D4", "negative side"), unsafe_allow_html=True)
            kpi_active.markdown(_kpi_html("Unique IDs", lc["unique_confirmed_ids"], "#8B5CF6", "confirmed"), unsafe_allow_html=True)
            kpi_fps.markdown(_kpi_html("Avg FPS", f"{last_res['summary']['avg_processing_fps']:.2f}", "#F59E0B", "CPU speed"), unsafe_allow_html=True)
        else:
            kpi_total.markdown(_kpi_html("Total Crossed", 0, "#10B981", "deduplicated"), unsafe_allow_html=True)
            kpi_in.markdown(_kpi_html("IN / DOWN", 0, "#3B82F6", "positive side"), unsafe_allow_html=True)
            kpi_out.markdown(_kpi_html("OUT / UP", 0, "#06B6D4", "negative side"), unsafe_allow_html=True)
            kpi_active.markdown(_kpi_html("Active Objects", 0, "#8B5CF6", "in frame"), unsafe_allow_html=True)
            kpi_fps.markdown(_kpi_html("Proc FPS", "0.0", "#F59E0B", "real-time"), unsafe_allow_html=True)

        # Tight 2-column viewport: Left = Video Frame + Progress, Right = Chart + Specs
        st.markdown('<div style="height: 0.35rem;"></div>', unsafe_allow_html=True)
        col_vid, col_side = st.columns([2.15, 1.0], gap="medium")

        with col_vid:
            frame_slot = st.empty()
            progress_bar = st.progress(0, text="Ready — configure tripwire in the sidebar and click Run Pipeline.")

        with col_side:
            st.markdown('<div class="panel-title">Cumulative Crossings</div>', unsafe_allow_html=True)
            chart_slot = st.empty()
            st.markdown('<div class="panel-title" style="margin-top:0.35rem;">Active Configuration</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="spec-grid">
                    <div class="spec-box"><div class="spec-k">Detector</div><div class="spec-v">{model_weights}</div></div>
                    <div class="spec-box"><div class="spec-k">Tracker</div><div class="spec-v">{tracker_type.upper()}</div></div>
                    <div class="spec-box"><div class="spec-k">Confidence</div><div class="spec-v">{confidence:.2f} / IoU {iou_thresh:.2f}</div></div>
                    <div class="spec-box"><div class="spec-k">Tripwire</div><div class="spec-v">{orientation} · {int(line_pos*100)}%</div></div>
                </div>
                <div class="spec-box" style="margin-top:0.35rem;">
                    <div class="spec-k">Classes Tracked</div>
                    <div class="spec-v" style="font-size:0.74rem; color:#93C5FD;">{class_label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            status_slot = st.empty()

        if not run_clicked:
            preview = _preview_frame_with_line(video_path, line_start, line_end)
            if preview is not None:
                frame_slot.image(
                    preview,
                    caption="Tripwire Preview (Frame 0) — cyan line marks counting boundary, green arrow = IN direction.",
                    use_container_width=True,
                )
            if last_res and not last_res["timeline_df"].empty:
                tdf = last_res["timeline_df"].rename(columns={"total_crossed": "Total Crossed"})
                chart_slot.altair_chart(_dark_line_chart(tdf, "frame", "Total Crossed", height=185), use_container_width=True)
                status_slot.success(
                    f"Last run: **{last_res['summary']['counts']['total_crossed']}** unique vs "
                    f"**{last_res['summary']['naive_detection_sum']:,}** raw detections."
                )
            else:
                empty_df = pd.DataFrame({"frame": [0, 1], "Total Crossed": [0, 0]})
                chart_slot.altair_chart(_dark_line_chart(empty_df, "frame", "Total Crossed", height=185), use_container_width=True)
        else:
            cfg = PipelineConfig(
                model=ModelConfig(
                    weights=model_weights,
                    confidence=confidence,
                    iou=iou_thresh,
                    classes=selected_classes,
                ),
                tracker=TrackerConfig(
                    type=tracker_type,
                    lost_track_buffer=lost_buffer,
                    sort_max_age=lost_buffer,
                ),
                counter=CounterConfig(
                    mode="line",
                    line_start=line_start,
                    line_end=line_end,
                    anchor=anchor,
                    min_track_age=int(min_age),
                ),
                video=VideoConfig(
                    max_frames=int(max_frames),
                    frame_stride=int(frame_stride),
                    show_trails=show_trails,
                    show_confidence=show_conf,
                    show_hud=show_hud,
                    codec="h264",
                ),
            )

            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            out_vid = OUTPUTS_DIR / f"dashboard_{Path(video_name).stem}_{tracker_type}.mp4"
            out_json = OUTPUTS_DIR / f"dashboard_{Path(video_name).stem}_{tracker_type}.json"
            out_csv = OUTPUTS_DIR / f"dashboard_{Path(video_name).stem}_{tracker_type}_events.csv"

            history_rows: list[dict] = []

            def _on_progress(frame_num: int, total: int, frame_bgr: np.ndarray, stats: dict) -> None:
                frac = min(1.0, frame_num / max(1, total))
                progress_bar.progress(
                    frac,
                    text=f"Frame {frame_num}/{total} ({frac * 100:.1f}%) · Unique IDs: {stats['unique_confirmed']}",
                )
                kpi_total.markdown(_kpi_html("Total Crossed", stats["total_crossed"], "#10B981", "deduplicated"), unsafe_allow_html=True)
                kpi_in.markdown(_kpi_html("IN / DOWN", stats["count_in"], "#3B82F6", "positive side"), unsafe_allow_html=True)
                kpi_out.markdown(_kpi_html("OUT / UP", stats["count_out"], "#06B6D4", "negative side"), unsafe_allow_html=True)
                kpi_active.markdown(_kpi_html("Active Objects", stats["active_objects"], "#8B5CF6", f"{stats['unique_confirmed']} unique"), unsafe_allow_html=True)
                kpi_fps.markdown(_kpi_html("Proc FPS", f"{stats['proc_fps']:.1f}", "#F59E0B", "CPU speed"), unsafe_allow_html=True)

                frame_slot.image(
                    cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Live Stream — {tracker_type.upper()} · {frame_num}/{total}",
                    use_container_width=True,
                )
                history_rows.append({"frame": frame_num, "Total Crossed": stats["total_crossed"]})
                if len(history_rows) > 1:
                    chart_slot.altair_chart(
                        _dark_line_chart(pd.DataFrame(history_rows), "frame", "Total Crossed", height=185),
                        use_container_width=True,
                    )

            with st.spinner(f"Initializing {model_weights} + {tracker_type.upper()}..."):
                pipe = TrackingPipeline(cfg)
                result = pipe.run(
                    video_path=video_path,
                    output_video_path=out_vid,
                    output_json_path=out_json,
                    output_events_csv=out_csv,
                    save_video=True,
                    progress_callback=_on_progress,
                    callback_every=5,
                )

            st.session_state["last_result"] = {
                "summary": result.summary,
                "events_df": result.events_df,
                "timeline_df": result.timeline_df,
                "output_video_path": result.output_video_path,
            }
            c = result.summary["counts"]
            kpi_total.markdown(_kpi_html("Total Crossed", c["total_crossed"], "#10B981", "deduplicated"), unsafe_allow_html=True)
            kpi_in.markdown(_kpi_html("IN / DOWN", c["count_in"], "#3B82F6", "positive side"), unsafe_allow_html=True)
            kpi_out.markdown(_kpi_html("OUT / UP", c["count_out"], "#06B6D4", "negative side"), unsafe_allow_html=True)
            kpi_active.markdown(_kpi_html("Unique IDs", c["unique_confirmed_ids"], "#8B5CF6", "confirmed"), unsafe_allow_html=True)
            kpi_fps.markdown(_kpi_html("Avg FPS", f"{result.summary['avg_processing_fps']:.2f}", "#F59E0B", f"{result.summary['elapsed_sec']}s total"), unsafe_allow_html=True)
            progress_bar.progress(1.0, text="Complete! Open 'Annotated Clip & Export' to play or download the H.264 video.")
            status_slot.success(
                f"Done in **{result.summary['elapsed_sec']}s** · **{c['total_crossed']}** unique vs "
                f"**{result.summary['naive_detection_sum']:,}** raw detections."
            )

with tab_clip:
    last = st.session_state.get("last_result")
    fallback_vid = OUTPUTS_DIR / "annotated_bytetrack.mp4"
    active_vid: Path | None = None
    active_summary: dict | None = None
    active_events: pd.DataFrame | None = None

    if last and last.get("output_video_path") and Path(last["output_video_path"]).exists():
        active_vid = Path(last["output_video_path"])
        active_summary = last["summary"]
        active_events = last["events_df"]
    elif fallback_vid.exists():
        active_vid = fallback_vid
        sum_path = REPORTS_DIR / "summary_bytetrack.json"
        ev_path = REPORTS_DIR / "events_bytetrack.csv"
        if sum_path.exists():
            active_summary = json.loads(sum_path.read_text(encoding="utf-8"))
        if ev_path.exists():
            active_events = pd.read_csv(ev_path)

    if active_vid is not None:
        c_vid, c_info = st.columns([1.8, 1.0], gap="medium")
        with c_vid:
            st.video(str(active_vid))
            dl1, dl2, dl3 = st.columns(3)
            if active_summary is not None:
                dl1.download_button(
                    "⬇ Summary JSON",
                    data=json.dumps(active_summary, indent=2),
                    file_name="tracking_summary.json",
                    mime="application/json",
                    use_container_width=True,
                )
            if active_events is not None:
                dl2.download_button(
                    "⬇ Events CSV",
                    data=active_events.to_csv(index=False),
                    file_name="crossing_events.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            dl3.download_button(
                "⬇ Annotated MP4",
                data=active_vid.read_bytes(),
                file_name=active_vid.name,
                mime="video/mp4",
                use_container_width=True,
            )

        with c_info:
            st.markdown('<div class="panel-title">Per-Class Crossings</div>', unsafe_allow_html=True)
            if active_summary and active_summary["counts"]["class_counts_crossed"]:
                cls_df = pd.DataFrame(
                    [{"Class": k, "Count": v} for k, v in active_summary["counts"]["class_counts_crossed"].items()]
                )
                st.altair_chart(_dark_bar_chart(cls_df, "Class", "Count", height=165), use_container_width=True)
            else:
                st.info("No crossings recorded.")

            st.markdown('<div class="panel-title">Crossing Event Log</div>', unsafe_allow_html=True)
            if active_events is not None and not active_events.empty:
                show_cols = [c for c in ["frame_idx", "timestamp_sec", "track_id", "class_name", "direction", "confidence"] if c in active_events.columns]
                st.dataframe(active_events[show_cols], use_container_width=True, hide_index=True, height=235)
            else:
                st.info("No event rows available.")
    else:
        st.info("No annotated clip yet. Run the pipeline in the **Live Tracking & Counting** tab.")

with tab_eval:
    comp_csv = REPORTS_DIR / "count_comparison.csv"
    report_md = REPORTS_DIR / "count_report.md"

    if comp_csv.exists():
        comp_df = pd.read_csv(comp_csv)
        st.dataframe(comp_df, use_container_width=True, hide_index=True, height=180)

        fig_dir = REPORTS_DIR / "figures"
        f1, f2 = st.columns(2, gap="medium")
        if (fig_dir / "count_comparison.png").exists():
            f1.image(str(fig_dir / "count_comparison.png"), caption="Count Accuracy vs Naive Double-Counting", use_container_width=True)
        if (fig_dir / "cumulative_counts.png").exists():
            f2.image(str(fig_dir / "cumulative_counts.png"), caption="Cumulative Count Timeline vs Manual GT", use_container_width=True)

        if report_md.exists():
            with st.expander("View Full Markdown Count Report", expanded=False):
                md_text = report_md.read_text(encoding="utf-8")
                # Streamlit's st.markdown cannot serve local relative paths like figures/*.png,
                # so split on image tags and render them cleanly with st.image() instead.
                img_pattern = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
                pos = 0
                for match in img_pattern.finditer(md_text):
                    chunk = md_text[pos : match.start()].strip()
                    if chunk:
                        st.markdown(chunk)
                    caption, rel_path = match.group(1), match.group(2)
                    resolved = (report_md.parent / rel_path).resolve()
                    if resolved.exists():
                        st.image(str(resolved), caption=caption, use_container_width=True)
                    else:
                        st.caption(f"*(Image not found: `{rel_path}`)*")
                    pos = match.end()
                tail = md_text[pos:].strip()
                if tail:
                    st.markdown(tail)
        if (fig_dir / "class_and_stability.png").exists():
            with st.expander("View Class Distribution & Track ID Stability", expanded=False):
                st.image(str(fig_dir / "class_and_stability.png"), use_container_width=True)
    else:
        st.info("No evaluation report generated yet. Run `python -m src.evaluate`.")
