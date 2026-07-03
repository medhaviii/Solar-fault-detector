"""
streamlit_app.py
================
Streamlit web interface for the Solar PV Fault Detector.
Features:
  • Thermal heatmap overlay (INFERNO/JET/TURBO colormaps)
  • Upload thermal image → detect faults via YOLOv8 + SAHI
  • Annotated image with bounding boxes
  • Per-class detection breakdown
  • Panel Health Score
  • Standard vs SAHI comparison toggle

Run:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path
import tempfile
import io

import cv2
import numpy as np
from PIL import Image
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

st.set_page_config(
    page_title="☀️ Solar Fault Detector",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

WEIGHTS_PATH = PROJECT_ROOT / "models" / "augmented" / "best.pt"

CLASS_NAMES = [
    "Cell", "Cell-Multi", "Cracking", "Hot-Spot", "Hot-Spot-Multi",
    "Shadowing", "Diode", "Diode-Multi", "Vegetation", "Soiling", "Offline-Module"
]

CLASS_SEVERITY = {
    "Cell":           "⚠️ Medium",
    "Cell-Multi":     "🔴 High",
    "Cracking":       "🔴 High",
    "Hot-Spot":       "⚠️ Medium",
    "Hot-Spot-Multi": "🔴 High",
    "Shadowing":      "🟡 Low",
    "Diode":          "🔴 High",
    "Diode-Multi":    "🚨 Critical",
    "Vegetation":     "🟡 Low",
    "Soiling":        "🟡 Low",
    "Offline-Module": "🚨 Critical",
}

CLASS_COLORS_RGB = {
    0:  (0,   220, 80),
    1:  (0,   180, 60),
    2:  (50,  150, 255),
    3:  (255, 60,  60),
    4:  (200, 40,  40),
    5:  (255, 170, 0),
    6:  (60,  60,  255),
    7:  (40,  40,  200),
    8:  (0,   220, 220),
    9:  (220, 0,   220),
    10: (180, 0,   180),
}

CONF_THRESHOLD = 0.25
IOU_THRESHOLD  = 0.45
SLICE_HEIGHT   = 320
SLICE_WIDTH    = 320
OVERLAP_RATIO  = 0.2

HEATMAP_OPTIONS = {
    "🔥 Inferno": cv2.COLORMAP_INFERNO,
    "🌡️ Jet":     cv2.COLORMAP_JET,
    "🔴 Hot":     cv2.COLORMAP_HOT,
    "🌈 Turbo":   cv2.COLORMAP_TURBO,
    "🌿 Viridis": cv2.COLORMAP_VIRIDIS,
}


@st.cache_resource(show_spinner="Loading AI model…")
def load_detection_model():
    from sahi import AutoDetectionModel
    if not WEIGHTS_PATH.exists():
        return None
    model = AutoDetectionModel.from_pretrained(
        model_type           = "yolov8",
        model_path           = str(WEIGHTS_PATH),
        confidence_threshold = CONF_THRESHOLD,
        device               = "cpu",
    )
    return model


# ── Thermal heatmap ───────────────────────────────────────────────────────────
def apply_thermal_heatmap(img_bgr: np.ndarray, colormap: int) -> np.ndarray:
    """Convert image to grayscale and apply thermal colormap."""
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    heatmap = cv2.applyColorMap(gray, colormap)
    return heatmap


def blend_heatmap(img_bgr: np.ndarray, colormap: int, alpha: float = 0.65) -> np.ndarray:
    """Blend original image with thermal heatmap. alpha = heatmap strength."""
    heatmap  = apply_thermal_heatmap(img_bgr, colormap)
    blended  = cv2.addWeighted(heatmap, alpha, img_bgr, 1 - alpha, 0)
    return blended


def draw_preds_on_heatmap(img_bgr: np.ndarray, preds: list,
                           colormap: int, alpha: float) -> np.ndarray:
    """Apply heatmap then draw bounding boxes on top."""
    # Step 1 — apply heatmap blend
    base = blend_heatmap(img_bgr, colormap, alpha)
    h, w = base.shape[:2]

    # Step 2 — draw boxes
    for pred in preds:
        bbox  = pred.bbox
        label = pred.category.name
        score = pred.score.value
        cid   = pred.category.id

        x1, y1 = max(0, int(bbox.minx)), max(0, int(bbox.miny))
        x2, y2 = min(w-1, int(bbox.maxx)), min(h-1, int(bbox.maxy))

        r, g, b   = CLASS_COLORS_RGB.get(cid, (255, 255, 255))
        color_bgr = (b, g, r)
        thick     = max(2, int(min(w, h) / 150))
        txt       = f"{label} {score:.2f}"
        font      = cv2.FONT_HERSHEY_SIMPLEX
        fscale    = max(0.4, min(0.7, w / 1000))

        cv2.rectangle(base, (x1, y1), (x2, y2), color_bgr, thick)
        (tw, th), _ = cv2.getTextSize(txt, font, fscale, 1)
        cv2.rectangle(base, (x1, y1 - th - 6), (x1 + tw + 4, y1), color_bgr, -1)
        cv2.putText(base, txt, (x1 + 2, y1 - 4), font, fscale,
                    (0, 0, 0), 1, cv2.LINE_AA)

    return cv2.cvtColor(base, cv2.COLOR_BGR2RGB)


def draw_preds(img_bgr: np.ndarray, preds: list) -> np.ndarray:
    """Draw predictions on original image (no heatmap)."""
    img  = img_bgr.copy()
    h, w = img.shape[:2]

    for pred in preds:
        bbox  = pred.bbox
        label = pred.category.name
        score = pred.score.value
        cid   = pred.category.id

        x1, y1 = max(0, int(bbox.minx)), max(0, int(bbox.miny))
        x2, y2 = min(w-1, int(bbox.maxx)), min(h-1, int(bbox.maxy))

        r, g, b   = CLASS_COLORS_RGB.get(cid, (255, 255, 255))
        color_bgr = (b, g, r)
        thick     = max(2, int(min(w, h) / 150))
        txt       = f"{label} {score:.2f}"
        font      = cv2.FONT_HERSHEY_SIMPLEX
        fscale    = max(0.4, min(0.7, w / 1000))

        cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, thick)
        (tw, th), _ = cv2.getTextSize(txt, font, fscale, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color_bgr, -1)
        cv2.putText(img, txt, (x1 + 2, y1 - 4), font, fscale,
                    (0, 0, 0), 1, cv2.LINE_AA)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def run_inference(model, img_bgr: np.ndarray, use_sahi: bool) -> list:
    from sahi.predict import get_prediction, get_sliced_prediction
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        cv2.imwrite(tmp.name, img_bgr)
        tmp_path = tmp.name

    if use_sahi:
        result = get_sliced_prediction(
            image                       = tmp_path,
            detection_model             = model,
            slice_height                = SLICE_HEIGHT,
            slice_width                 = SLICE_WIDTH,
            overlap_height_ratio        = OVERLAP_RATIO,
            overlap_width_ratio         = OVERLAP_RATIO,
            postprocess_type            = "GREEDYNMM",
            postprocess_match_metric    = "IOS",
            postprocess_match_threshold = IOU_THRESHOLD,
            postprocess_class_agnostic  = False,
        )
    else:
        result = get_prediction(image=tmp_path, detection_model=model)

    return result.object_prediction_list


def health_score(preds: list) -> tuple:
    if not preds:
        return 100, "✅ Healthy — No Faults Detected", "#27ae60"

    severity_weight = {
        "Cell": 10, "Cell-Multi": 20, "Cracking": 25,
        "Hot-Spot": 15, "Hot-Spot-Multi": 30,
        "Shadowing": 5, "Diode": 30, "Diode-Multi": 50,
        "Vegetation": 5, "Soiling": 8, "Offline-Module": 60,
    }
    total_penalty = sum(severity_weight.get(p.category.name, 10) * p.score.value
                        for p in preds)
    score = max(0, 100 - int(total_penalty))

    if score >= 85:
        return score, "✅ Good Condition", "#27ae60"
    elif score >= 60:
        return score, "⚠️ Moderate Issues Detected", "#f39c12"
    elif score >= 35:
        return score, "🔴 Serious Faults — Maintenance Required", "#e74c3c"
    else:
        return score, "🚨 Critical Condition — Immediate Action Needed", "#c0392b"


def preds_to_table(preds: list) -> list:
    return [{
        "Class":    p.category.name,
        "Severity": CLASS_SEVERITY.get(p.category.name, "Unknown"),
        "Confidence": f"{p.score.value:.2%}",
        "BBox": f"({int(p.bbox.minx)},{int(p.bbox.miny)},{int(p.bbox.maxx)},{int(p.bbox.maxy)})",
    } for p in preds]


# ══════════════════════════════════════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&display=swap');
        html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
        .metric-card {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            border: 1px solid #0f3460; border-radius: 12px;
            padding: 20px; text-align: center; margin: 4px;
        }
        .metric-value { font-size: 2.5rem; font-weight: 700; color: #e94560; }
        .metric-label { font-size: 0.85rem; color: #aaa; margin-top: 4px; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("# ☀️ Solar PV Fault Detector")
    st.markdown("**Aerial-ThermNet** — YOLOv8 + SAHI | *JIIT Minor Project · 23102027 — Laukik Saxena*")
    st.divider()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## ⚙️ Settings")

        use_sahi = st.toggle("Use SAHI (Sliced Inference)", value=True)
        show_comparison = st.toggle("Show Standard vs SAHI", value=False)

        st.divider()
        st.markdown("## 🌡️ Thermal Heatmap")
        show_heatmap   = st.toggle("Enable Heatmap Overlay", value=True)
        heatmap_name   = st.selectbox("Colormap", list(HEATMAP_OPTIONS.keys()), index=0)
        heatmap_alpha  = st.slider("Heatmap Intensity", 0.1, 1.0, 0.65, 0.05)
        selected_cmap  = HEATMAP_OPTIONS[heatmap_name]

        st.divider()
        conf_thresh = st.slider("Confidence Threshold", 0.1, 0.9, CONF_THRESHOLD, 0.05)

        st.divider()
        st.markdown("### 📖 Class Legend")
        for cls, sev in CLASS_SEVERITY.items():
            st.markdown(f"**{cls}** — {sev}")

    # ── Load model ────────────────────────────────────────────────────────────
    model = load_detection_model()
    if model is None:
        st.error(f"🚫 Model weights not found at `{WEIGHTS_PATH}`\n\nRun training first.")
        st.stop()

    model.confidence_threshold = conf_thresh

    # ── Upload ────────────────────────────────────────────────────────────────
    uploaded = st.file_uploader(
        "📤 Upload a thermal infrared image of a solar module",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded is None:
        # Show heatmap preview with sample image
        st.info("👆 Upload a thermal image to begin fault detection.")

        st.markdown("### 🌡️ Thermal Heatmap Preview")
        st.markdown("The heatmap converts grayscale thermal images into vivid colour maps that highlight temperature differences — making faults visually obvious.")

        col1, col2, col3 = st.columns(3)
        demo = np.zeros((200, 150), dtype=np.uint8)
        for i in range(200):
            for j in range(150):
                demo[i, j] = int(((i/200) * 0.7 + (j/150) * 0.3) * 255)
        demo_bgr = cv2.cvtColor(demo, cv2.COLOR_GRAY2BGR)

        for col, (name, cmap) in zip([col1, col2, col3],
                                      list(HEATMAP_OPTIONS.items())[:3]):
            preview = apply_thermal_heatmap(demo_bgr, cmap)
            preview_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            col.image(preview_rgb, caption=name, use_column_width=True)
        return

    # ── Decode image ──────────────────────────────────────────────────────────
    file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img_bgr is None:
        st.error("Could not decode image.")
        return

    # Upscale tiny images
    h, w = img_bgr.shape[:2]
    if max(h, w) < 320:
        scale  = 320 // max(h, w) + 1
        img_bgr = cv2.resize(img_bgr, (w * scale, h * scale),
                             interpolation=cv2.INTER_CUBIC)

    if len(img_bgr.shape) == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)

    # ── Run inference ─────────────────────────────────────────────────────────
    with st.spinner("🔍 Analysing image…"):
        preds = run_inference(model, img_bgr, use_sahi=True)
        if show_comparison:
            std_preds = run_inference(model, img_bgr, use_sahi=False)

    # ── Health score ──────────────────────────────────────────────────────────
    score, status, score_color = health_score(preds)

    # ── Metrics row ───────────────────────────────────────────────────────────
    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        st.markdown(f"""<div class="metric-card">
          <div class="metric-value" style="color:{score_color}">{score}</div>
          <div class="metric-label">Health Score</div></div>""",
          unsafe_allow_html=True)
    with mc2:
        st.markdown(f"""<div class="metric-card">
          <div class="metric-value">{len(preds)}</div>
          <div class="metric-label">Faults Detected</div></div>""",
          unsafe_allow_html=True)
    with mc3:
        mode = "SAHI" if use_sahi else "Standard"
        st.markdown(f"""<div class="metric-card">
          <div class="metric-value" style="font-size:1.4rem">{mode}</div>
          <div class="metric-label">Inference Mode</div></div>""",
          unsafe_allow_html=True)
    with mc4:
        hmap = "ON 🌡️" if show_heatmap else "OFF"
        st.markdown(f"""<div class="metric-card">
          <div class="metric-value" style="font-size:1.4rem">{hmap}</div>
          <div class="metric-label">Heatmap</div></div>""",
          unsafe_allow_html=True)

    st.markdown(f"### {status}")

    # ── Image display ─────────────────────────────────────────────────────────
    if show_comparison and "std_preds" in dir():
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("#### Standard YOLOv8")
            if show_heatmap:
                img_show = draw_preds_on_heatmap(img_bgr, std_preds, selected_cmap, heatmap_alpha)
            else:
                img_show = draw_preds(img_bgr, std_preds)
            st.image(img_show, caption=f"{len(std_preds)} detections", use_column_width=True)
        with col_r:
            st.markdown("#### YOLOv8 + SAHI")
            if show_heatmap:
                img_show = draw_preds_on_heatmap(img_bgr, preds, selected_cmap, heatmap_alpha)
            else:
                img_show = draw_preds(img_bgr, preds)
            st.image(img_show, caption=f"{len(preds)} detections", use_column_width=True)

    else:
        # ── Three-view layout: Original | Heatmap | Annotated ─────────────────
        if show_heatmap:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("#### 📷 Original")
                orig_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                st.image(orig_rgb, use_column_width=True)
            with c2:
                st.markdown(f"#### 🌡️ Thermal ({heatmap_name.split()[1]})")
                heatmap_only = apply_thermal_heatmap(img_bgr, selected_cmap)
                heatmap_rgb  = cv2.cvtColor(heatmap_only, cv2.COLOR_BGR2RGB)
                st.image(heatmap_rgb, use_column_width=True)
            with c3:
                st.markdown("#### 🔍 Detected Faults")
                ann = draw_preds_on_heatmap(img_bgr, preds, selected_cmap, heatmap_alpha)
                st.image(ann, caption=f"{len(preds)} faults detected", use_column_width=True)
        else:
            ann = draw_preds(img_bgr, preds)
            st.image(ann, caption="Annotated thermal image", use_column_width=True)

    # ── Detection table ───────────────────────────────────────────────────────
    if preds:
        st.markdown("### 🔎 Detection Details")
        st.dataframe(preds_to_table(preds), use_container_width=True, hide_index=True)

        from collections import Counter
        import pandas as pd
        import plotly.express as px

        class_counts = Counter(p.category.name for p in preds)
        df = pd.DataFrame({
            "Class": list(class_counts.keys()),
            "Count": list(class_counts.values())
        }).sort_values("Count", ascending=False)

        fig = px.bar(df, x="Class", y="Count", color="Class",
                     title="Detected Fault Distribution",
                     template="plotly_dark")
        fig.update_layout(showlegend=False,
                          paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("✅ No anomalies detected — this module appears healthy.")

    # ── Download ──────────────────────────────────────────────────────────────
    if show_heatmap:
        final_img = draw_preds_on_heatmap(img_bgr, preds, selected_cmap, heatmap_alpha)
    else:
        final_img = draw_preds(img_bgr, preds)

    ann_pil = Image.fromarray(final_img)
    buf     = io.BytesIO()
    ann_pil.save(buf, format="PNG")

    st.download_button(
        label     = "⬇️ Download Annotated Image",
        data      = buf.getvalue(),
        file_name = f"solar_fault_{uploaded.name}",
        mime      = "image/png",
    )


if __name__ == "__main__":
    main()