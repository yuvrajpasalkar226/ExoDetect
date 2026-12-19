import os
import re
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

# Allow importing modules from the src/ folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from discover import (
    EARTH_TO_JUPITER_RADII,
    SOLAR_TO_EARTH_RADII,
    build_model_views,
    classify_planet_size,
    load_csv_lightcurve,
    load_star_lightcurve,
    prepare_physics_tensor,
    run_blind_bls_search,
)
from model import ExoDetectNet, count_parameters

CHECKPOINT_PATH = os.path.join("checkpoints", "best_model.pt")

st.set_page_config(
    page_title="ExoDetect",
    layout="centered",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Main workspace background */
    .stApp {
        background-color: #0f1115;
        color: #eceef2;
    }

    /* Hide Streamlit default chrome */
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
        visibility: hidden;
        height: 0;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #14171c;
        border-right: 1px solid #232730;
    }
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] label {
        color: #c9cdd6;
    }

    /* Centered container width like Claude / ChatGPT */
    .block-container {
        max-width: 860px;
        padding-top: 2.2rem;
        padding-bottom: 6rem;
    }

    /* Neutral dark buttons (remove Streamlit red) */
    .stButton > button {
        background-color: #1a1e26;
        color: #e4e7ec;
        border: 1px solid #2c313c;
        border-radius: 10px;
        font-weight: 500;
        font-size: 0.88rem;
        padding: 0.45rem 0.9rem;
        transition: all 0.15s ease;
    }
    .stButton > button:hover {
        background-color: #232833;
        border-color: #3f4656;
        color: #ffffff;
    }

    /* Floating transparent chat input bar */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {
        background: transparent !important;
        background-color: transparent !important;
        pointer-events: none;
    }
    [data-testid="stChatInput"] {
        background-color: rgba(23, 26, 33, 0.90) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid #2c313c;
        border-radius: 14px;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.55);
        pointer-events: auto;
    }
    [data-testid="stChatInput"] textarea {
        color: #eceef2 !important;
    }

    /* Landing hero */
    .hero-wrap {
        text-align: center;
        padding: 4.5rem 1rem 2rem 1rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 600;
        letter-spacing: -0.03em;
        color: #f3f4f6;
        margin-bottom: 0.5rem;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #8e96a4;
        max-width: 560px;
        margin: 0 auto 1.6rem auto;
        line-height: 1.55;
    }
    .spec-pill {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: #9aa3b2;
        background: #161920;
        border: 1px solid #252a34;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        margin: 0 0.2rem;
    }

    /* User query bubble */
    .user-turn {
        display: flex;
        justify-content: flex-end;
        margin: 1.6rem 0 0.9rem 0;
    }
    .user-bubble {
        background-color: #1e232d;
        border: 1px solid #2e3543;
        color: #f1f3f7;
        padding: 0.65rem 1rem;
        border-radius: 14px 14px 4px 14px;
        font-size: 0.94rem;
        max-width: 75%;
    }

    /* Assistant response card */
    .response-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        margin-bottom: 0.9rem;
        padding-bottom: 0.7rem;
        border-bottom: 1px solid #222630;
    }
    .response-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #f3f4f6;
        letter-spacing: -0.01em;
    }
    .badge {
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .badge-candidate {
        background: rgba(16, 185, 129, 0.14);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.35);
    }
    .badge-fp {
        background: rgba(245, 158, 11, 0.13);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.32);
    }
    .badge-noise {
        background: rgba(148, 163, 184, 0.14);
        color: #cbd5e1;
        border: 1px solid rgba(148, 163, 184, 0.3);
    }

    /* Metric grid (no truncation) */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.65rem;
        margin: 0.9rem 0 1.2rem 0;
    }
    @media (max-width: 720px) {
        .metric-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    .metric-card {
        background-color: #161920;
        border: 1px solid #242934;
        border-radius: 10px;
        padding: 0.75rem 0.85rem;
    }
    .metric-label {
        font-size: 0.72rem;
        color: #8b93a2;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.15rem;
        font-weight: 600;
        color: #f3f4f6;
        line-height: 1.25;
        word-break: break-word;
    }
    .metric-sub {
        font-size: 0.74rem;
        color: #7c8594;
        margin-top: 0.2rem;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Report prose & footer note */
    .report-body {
        color: #d6dae2;
        font-size: 0.95rem;
        line-height: 1.65;
        margin-bottom: 0.8rem;
    }
    .meta-line {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: #7c8594;
        margin-bottom: 1rem;
    }
    .disclaimer-box {
        font-size: 0.8rem;
        color: #8e96a4;
        background-color: #14171d;
        border-left: 2px solid #3b4252;
        padding: 0.6rem 0.85rem;
        border-radius: 0 6px 6px 0;
        margin-top: 0.8rem;
    }
    .turn-divider {
        border: none;
        border-top: 1px solid #1e222b;
        margin: 2rem 0 1.4rem 0;
    }
</style>
"""


@st.cache_resource
def load_exodetect_model():
    """Load the trained Multimodal ExoDetectNet v2 once and keep it in memory."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    dropout = float(checkpoint.get("dropout", 0.25))
    model = ExoDetectNet(dropout=dropout).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint, device, count_parameters(model)


def clean_star_query(raw_text: str) -> str:
    """Allow users to type 'KIC 10854555' or 'scan KIC 10854555' cleanly."""
    cleaned = re.sub(r"^(scan|check|analyze|analyse|search|inspect|find)\s+", "", raw_text.strip(), flags=re.I)
    return cleaned.strip()


def build_dark_figure(bls_periods, bls_power, global_view, local_view, period_days):
    """Render a clean dark-mode 3-panel matplotlib figure matching the workspace."""
    bg = "#14171d"
    grid_c = "#232833"
    spine_c = "#2c3240"
    text_c = "#c9cdd6"
    muted_c = "#8b93a2"

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), facecolor=bg)
    for ax in axes:
        ax.set_facecolor(bg)
        for spine in ax.spines.values():
            spine.set_color(spine_c)
            spine.set_linewidth(0.8)
        ax.tick_params(colors=muted_c, labelsize=8)
        ax.grid(True, color=grid_c, linewidth=0.6, alpha=0.8)
        ax.xaxis.label.set_color(muted_c)
        ax.yaxis.label.set_color(muted_c)
        ax.title.set_color(text_c)

    axes[0].plot(bls_periods, bls_power, color="#818cf8", linewidth=0.9)
    axes[0].axvline(period_days, color="#f87171", linestyle="--", linewidth=1.1, label=f"P = {period_days:.2f} d")
    axes[0].set_title("Blind BLS Periodogram", fontsize=9.5, pad=8)
    axes[0].set_xlabel("Orbital Period (days)", fontsize=8.5)
    axes[0].set_ylabel("BLS Power", fontsize=8.5)
    leg = axes[0].legend(frameon=True, facecolor="#1a1e26", edgecolor=spine_c, fontsize=8)
    for t in leg.get_texts():
        t.set_color(text_c)

    axes[1].plot(global_view, color="#60a5fa", linewidth=1.2)
    axes[1].set_title("Global Folded Orbit", fontsize=9.5, pad=8)
    axes[1].set_xlabel("Phase Bin", fontsize=8.5)
    axes[1].set_ylabel("Normalized Flux", fontsize=8.5)

    axes[2].plot(local_view, color="#fb923c", linewidth=1.5)
    axes[2].set_title("Local Transit Zoom", fontsize=9.5, pad=8)
    axes[2].set_xlabel("Zoomed Phase Bin", fontsize=8.5)

    plt.tight_layout(pad=1.3)
    return fig


def run_scan_pipeline(
    source_type: str,
    target_label: str,
    lc,
    nasa_star_radius,
    custom_star_radius: float,
    min_period: float,
    max_period: float,
    threshold: float,
    model,
    checkpoint,
    device,
):
    """Execute BLS search, ExoDetectNet v2 inference, and physics radius estimation."""
    if custom_star_radius > 0:
        star_radius = custom_star_radius
        radius_source = "user-provided"
    elif nasa_star_radius is not None:
        star_radius = nasa_star_radius
        radius_source = "NASA metadata"
    else:
        star_radius = 1.0
        radius_source = "assumed Sun-like"

    bls, period_days, t0_days, duration_days, depth = run_blind_bls_search(
        lc, min_period=min_period, max_period=max_period
    )
    duration_hours = duration_days * 24.0
    global_view, local_view, transit_snr = build_model_views(lc, period_days, t0_days, duration_days, depth)

    g_tensor = torch.from_numpy(global_view).unsqueeze(0).unsqueeze(0).to(device)
    l_tensor = torch.from_numpy(local_view).unsqueeze(0).unsqueeze(0).to(device)
    p_tensor = prepare_physics_tensor(period_days, duration_hours, depth, checkpoint, device)

    with torch.no_grad():
        prob = float(torch.sigmoid(model(g_tensor, l_tensor, p_tensor)).item())

    radius_ratio = float(np.sqrt(depth))
    radius_earth = float(star_radius * SOLAR_TO_EARTH_RADII * radius_ratio)
    radius_jupiter = float(radius_earth * EARTH_TO_JUPITER_RADII)
    size_class = classify_planet_size(radius_earth)

    if transit_snr < 7.1:
        status = "noise"
        verdict = "Low SNR / Likely Noise"
    elif prob >= threshold:
        status = "candidate"
        verdict = "Potential Exoplanet Candidate"
    else:
        status = "fp"
        verdict = "Likely False Positive"

    return {
        "source_type": source_type,
        "target_label": target_label,
        "status": status,
        "verdict": verdict,
        "prob": prob,
        "threshold": threshold,
        "snr": transit_snr,
        "period_days": period_days,
        "duration_hours": duration_hours,
        "depth": depth,
        "star_radius": star_radius,
        "radius_source": radius_source,
        "radius_ratio": radius_ratio,
        "radius_earth": radius_earth,
        "radius_jupiter": radius_jupiter,
        "size_class": size_class,
        "bls_periods": np.asarray(bls.period.value, dtype=np.float64),
        "bls_power": np.asarray(bls.power.value, dtype=np.float64),
        "global_view": global_view,
        "local_view": local_view,
    }


def render_scan_result(res: dict):
    """Render one completed scan in the clean conversational workspace style."""
    query_text = (
        f"Scan NASA target {res['target_label']}"
        if res["source_type"] == "star"
        else f"Analyze uploaded light curve: {res['target_label']}"
    )
    st.markdown(
        f'<div class="user-turn"><div class="user-bubble">{query_text}</div></div>',
        unsafe_allow_html=True,
    )

    badge_cls = {
        "candidate": "badge-candidate",
        "fp": "badge-fp",
        "noise": "badge-noise",
    }[res["status"]]

    st.markdown(
        f"""
        <div class="response-header">
            <div class="response-title">{res['target_label']}</div>
            <div class="badge {badge_cls}">{res['verdict']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pct = res["prob"] * 100.0
    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-label">AI Score</div>
                <div class="metric-value">{pct:.1f}%</div>
                <div class="metric-sub">Cutoff {res['threshold'] * 100:.0f}%</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Signal-to-Noise</div>
                <div class="metric-value">{res['snr']:.1f}</div>
                <div class="metric-sub">Kepler floor 7.1</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Orbital Period</div>
                <div class="metric-value">{res['period_days']:.2f} d</div>
                <div class="metric-sub">Dur {res['duration_hours']:.1f} h</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Est. Radius</div>
                <div class="metric-value">{res['radius_earth']:.2f} R<sub>&oplus;</sub></div>
                <div class="metric-sub">{res['radius_jupiter']:.2f} R_J</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Size Class</div>
                <div class="metric-value" style="font-size: 1.0rem;">{res['size_class']}</div>
                <div class="metric-sub">Depth {res['depth'] * 1e6:.0f} ppm</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if res["status"] == "noise":
        summary = (
            f"ExoDetect scanned <strong>{res['target_label']}</strong> and found a weak periodic dip every "
            f"<strong>{res['period_days']:.2f} days</strong>, but its Signal-to-Noise Ratio "
            f"(<strong>SNR = {res['snr']:.1f}</strong>) falls below NASA Kepler's 7.1 detection floor. "
            f"Although the network scored the shape at <strong>{pct:.1f}%</strong>, the dip is too close to "
            f"background noise to qualify as a reliable candidate."
        )
    elif res["status"] == "candidate":
        summary = (
            f"ExoDetect detected a repeating brightness dip on <strong>{res['target_label']}</strong> every "
            f"<strong>{res['period_days']:.2f} days</strong> (lasting ~<strong>{res['duration_hours']:.1f} hours</strong> "
            f"per transit, <strong>SNR = {res['snr']:.1f}</strong>). The 23.83M-parameter multimodal network "
            f"classifies this signal as a <strong>Potential Exoplanet Candidate</strong> at "
            f"<strong>{pct:.1f}%</strong> confidence."
        )
    else:
        summary = (
            f"ExoDetect examined the strongest periodic dip on <strong>{res['target_label']}</strong> "
            f"(period <strong>{res['period_days']:.2f} days</strong>, <strong>SNR = {res['snr']:.1f}</strong>). "
            f"Based on the global curve, local transit shape, and physical parameters, the model flags this as a "
            f"<strong>Likely False Positive</strong> (score <strong>{pct:.1f}%</strong>), typically caused by "
            f"eclipsing binaries or stellar variability."
        )

    physics = (
        f"Each dip dims the host star by <strong>{res['depth'] * 100:.4f}%</strong> ({res['depth'] * 1e6:.0f} ppm). "
        f"Using a host star radius of <strong>{res['star_radius']:.2f} Solar radii</strong> ({res['radius_source']}), "
        f"transit geometry estimates a body of <strong>{res['radius_earth']:.2f} Earth radii</strong> "
        f"({res['radius_jupiter']:.2f} Jupiter radii), placing it in the <strong>{res['size_class']}</strong> range."
    )

    st.markdown(f'<div class="report-body">{summary}<br><br>{physics}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="meta-line">Host radius: {res["star_radius"]:.2f} R_sun ({res["radius_source"]}) &middot; '
        f'Radius ratio Rp/R*: {res["radius_ratio"]:.4f}</div>',
        unsafe_allow_html=True,
    )

    fig = build_dark_figure(
        res["bls_periods"],
        res["bls_power"],
        res["global_view"],
        res["local_view"],
        res["period_days"],
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown(
        '<div class="disclaimer-box">'
        "Note: ExoDetect flags potential transit candidates from 1D light-curve shape and transit physics. "
        "Official exoplanet confirmation requires independent follow-up observations."
        "</div>",
        unsafe_allow_html=True,
    )


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if not os.path.exists(CHECKPOINT_PATH):
        st.error(f"Trained model not found at `{CHECKPOINT_PATH}`. Run `python src/train.py` first.")
        st.stop()

    model, checkpoint, device, n_params = load_exodetect_model()
    default_threshold = float(round(checkpoint.get("best_threshold", 0.72), 2))
    ckpt_epoch = checkpoint.get("epoch", "?")

    if "scans" not in st.session_state:
        st.session_state["scans"] = []
    if "pending_star" not in st.session_state:
        st.session_state["pending_star"] = None

    # Sidebar: clean workspace controls
    with st.sidebar:
        st.markdown("### ExoDetect")
        st.caption("Multimodal Transit Discovery Workspace")

        if st.button("New Session", use_container_width=True):
            st.session_state["scans"] = []
            st.session_state["pending_star"] = None
            st.rerun()

        st.divider()
        st.markdown("**Scan Parameters**")
        min_period = st.number_input("Min Period (days)", min_value=0.3, max_value=20.0, value=0.5, step=0.5)
        max_period = st.number_input("Max Period (days)", min_value=1.0, max_value=50.0, value=25.0, step=1.0)
        threshold = st.slider("Candidate Threshold", min_value=0.10, max_value=0.95, value=default_threshold, step=0.01)
        custom_star_radius = st.number_input(
            "Host Star Radius (R_sun, 0 = auto)",
            min_value=0.0,
            max_value=20.0,
            value=0.0,
            step=0.1,
        )

        st.divider()
        st.markdown("**Upload Light Curve (CSV)**")
        uploaded_csv = st.file_uploader("Columns: `time`, `flux`", type=["csv"], label_visibility="collapsed")
        run_csv_btn = st.button("Analyze CSV", use_container_width=True, disabled=uploaded_csv is None)

        st.divider()
        st.markdown("**Model Specs**")
        st.caption(
            f"Architecture: Multimodal 1D ResNet + MLP  \n"
            f"Parameters: `{n_params:,}`  \n"
            f"Checkpoint: Epoch `{ckpt_epoch}`  \n"
            f"Test Accuracy: `86.1%` (AUC `0.943`)  \n"
            f"Device: `{str(device).upper()}`"
        )

    # Empty state (Claude / ChatGPT / Gemini landing feel)
    if not st.session_state["scans"] and not st.session_state["pending_star"] and not run_csv_btn:
        st.markdown(
            f"""
            <div class="hero-wrap">
                <div class="hero-title">ExoDetect</div>
                <div class="hero-sub">
                    Enter a NASA Kepler or TESS star identifier below to run a blind Box Least Squares transit search,
                    multimodal neural vetting, and physics-based planet radius estimation.
                </div>
                <div>
                    <span class="spec-pill">23.83M Params</span>
                    <span class="spec-pill">86.1% Test Accuracy</span>
                    <span class="spec-pill">0.943 ROC-AUC</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns(3)
        if c1.button("KIC 10854555", use_container_width=True):
            st.session_state["pending_star"] = "KIC 10854555"
            st.rerun()
        if c2.button("KIC 10797460", use_container_width=True):
            st.session_state["pending_star"] = "KIC 10797460"
            st.rerun()
        if c3.button("KIC 4735826", use_container_width=True):
            st.session_state["pending_star"] = "KIC 4735826"
            st.rerun()

    # Render previous scans in this session
    for idx, scan in enumerate(st.session_state["scans"]):
        if idx > 0:
            st.markdown('<hr class="turn-divider">', unsafe_allow_html=True)
        render_scan_result(scan)

    # Bottom prompt bar (ChatGPT / Claude / Gemini style)
    user_prompt = st.chat_input("Enter a NASA Star ID (e.g., KIC 10854555, Kepler-10)")
    target_star = None
    if user_prompt:
        target_star = clean_star_query(user_prompt)
    elif st.session_state["pending_star"]:
        target_star = st.session_state["pending_star"]
        st.session_state["pending_star"] = None

    # Execute star scan
    if target_star:
        if max_period <= min_period:
            st.error("Max Period must be greater than Min Period.")
        else:
            try:
                with st.spinner(f"Scanning {target_star} (fetching data, running BLS, and vetting with ExoDetectNet)..."):
                    lc, nasa_star_radius = load_star_lightcurve(target_star)
                    res = run_scan_pipeline(
                        source_type="star",
                        target_label=target_star,
                        lc=lc,
                        nasa_star_radius=nasa_star_radius,
                        custom_star_radius=custom_star_radius,
                        min_period=min_period,
                        max_period=max_period,
                        threshold=threshold,
                        model=model,
                        checkpoint=checkpoint,
                        device=device,
                    )
                st.session_state["scans"].append(res)
                st.rerun()
            except Exception as e:
                st.error(f"Could not scan '{target_star}': {e}")

    # Execute CSV scan
    if run_csv_btn and uploaded_csv is not None:
        if max_period <= min_period:
            st.error("Max Period must be greater than Min Period.")
        else:
            try:
                with st.spinner(f"Analyzing {uploaded_csv.name}..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                        tmp.write(uploaded_csv.getvalue())
                        tmp_path = tmp.name
                    lc = load_csv_lightcurve(tmp_path)
                    os.remove(tmp_path)
                    res = run_scan_pipeline(
                        source_type="csv",
                        target_label=uploaded_csv.name,
                        lc=lc,
                        nasa_star_radius=None,
                        custom_star_radius=custom_star_radius,
                        min_period=min_period,
                        max_period=max_period,
                        threshold=threshold,
                        model=model,
                        checkpoint=checkpoint,
                        device=device,
                    )
                st.session_state["scans"].append(res)
                st.rerun()
            except Exception as e:
                st.error(f"CSV analysis failed: {e}")


if __name__ == "__main__":
    main()