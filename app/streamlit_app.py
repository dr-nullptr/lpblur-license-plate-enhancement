"""Interactive Streamlit GUI for Grayscale License Plate Enhancement (LPBlur).

Run with:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from lpe.config import load_config  # noqa: E402
from lpe.data import SubsetDataset, to_gray  # noqa: E402
from lpe.enhancement import (PIPELINES, TECHNIQUES, apply_pipeline,  # noqa: E402
                             apply_technique, method_names)
from lpe.evaluation import enhance_all, load_params  # noqa: E402
from lpe.metrics import all_metrics, diagnostics  # noqa: E402
from lpe.visualization import PALETTE, display_name  # noqa: E402

st.set_page_config(
    page_title="LPBlur License Plate Enhancement",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle modern CSS polish
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
      div[data-testid="stMetric"] {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 10px 14px;
      }
      .plate-caption { text-align: center; font-size: 0.85rem; color: #475569; margin-top: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_config_and_data():
    cfg = load_config()
    params = load_params(cfg["paths"]["params_file"])
    subset_dir = Path(cfg["paths"]["subset_dir"])
    ds = SubsetDataset(subset_dir) if (subset_dir / "manifest.json").exists() else None
    return cfg, params, ds


@st.cache_resource
def load_ocr_reader(langs: tuple[str, ...]):
    from lpe.ocr import get_reader

    return get_reader(langs, gpu=False)


def decode_uploaded(file) -> np.ndarray:
    buf = np.frombuffer(file.getvalue(), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return to_gray(rgb)


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def plot_histogram(img: np.ndarray, color: str = "#3B82F6", title: str = ""):
    fig, ax = plt.subplots(figsize=(4.0, 2.0), dpi=110)
    ax.hist(img.ravel(), bins=64, range=(0, 255), color=color, alpha=0.85)
    ax.set_xlim(0, 255)
    ax.set_xlabel("Intensity", fontsize=8)
    ax.set_yticks([])
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def render_parameter_controls(method_key: str, tuned_params: dict, prefix: str = "") -> dict:
    """Interactive sliders for the chosen technique or bonus pipeline."""
    kp = f"{prefix}{method_key}_"
    if method_key == "hist_eq":
        st.info("Histogram Equalization is parameter-free (global CDF mapping).")
        return {}
    if method_key == "clahe":
        d = tuned_params["techniques"].get("clahe", {})
        clip = st.slider("Clip Limit", 0.5, 8.0, float(d.get("clip_limit", 2.0)), 0.1, key=kp + "clip")
        grid = st.select_slider("Tile Grid Size", [2, 4, 6, 8, 12, 16], int(d.get("tile_grid", 8)), key=kp + "grid")
        return {"clip_limit": clip, "tile_grid": grid}
    if method_key == "gamma":
        d = tuned_params["techniques"].get("gamma", {})
        g = st.slider("Gamma (γ < 1 brightens, γ > 1 darkens)", 0.2, 2.5, float(d.get("gamma", 0.7)), 0.05, key=kp + "g")
        return {"gamma": g}
    if method_key == "unsharp":
        d = tuned_params["techniques"].get("unsharp", {})
        sigma = st.slider("Gaussian σ", 0.3, 5.0, float(d.get("sigma", 1.0)), 0.1, key=kp + "sigma")
        amount = st.slider("Sharpening Amount", 0.1, 3.0, float(d.get("amount", 1.0)), 0.1, key=kp + "amt")
        return {"sigma": sigma, "amount": amount}
    if method_key == "wiener":
        d = tuned_params["techniques"].get("wiener", {})
        length = st.slider("Motion PSF Length (px)", 1, 80, int(d.get("length", 7)), 1, key=kp + "len")
        angle = st.slider("Motion PSF Angle (°)", 0, 179, int(d.get("angle", 0)), 1, key=kp + "ang")
        k = st.slider("Noise-to-Signal Ratio K", 0.001, 0.25, float(d.get("k", 0.01)), 0.002, format="%.3f", key=kp + "k")
        st.caption("Tip: Real-world motion blur varies per plate (often 15–65 px). Match Length & Angle to the streak direction.")
        return {"length": length, "angle": angle, "k": k}
    if method_key == "gaussian":
        d = tuned_params["techniques"].get("gaussian", {})
        ksize = st.select_slider("Kernel Size", [3, 5, 7, 9], int(d.get("ksize", 3)), key=kp + "ks")
        sigma = st.slider("Sigma (σ)", 0.2, 3.0, float(d.get("sigma", 1.0)), 0.1, key=kp + "sig")
        return {"ksize": ksize, "sigma": sigma}
    if method_key == "median":
        d = tuned_params["techniques"].get("median", {})
        ksize = st.select_slider("Kernel Size", [3, 5, 7], int(d.get("ksize", 3)), key=kp + "ks")
        return {"ksize": ksize}
    if method_key in PIPELINES:
        st.caption(PIPELINES[method_key]["description"])
        p_out = {}
        pipe_defaults = PIPELINES[method_key].get("defaults", {})
        tuned_pipe = tuned_params.get("pipelines", {}).get(method_key, pipe_defaults)
        for idx, step in enumerate(PIPELINES[method_key]["steps"], 1):
            with st.expander(f"Stage {idx}: {TECHNIQUES[step].name}", expanded=(step in ("wiener", "gamma"))):
                step_init = tuned_pipe.get(step, pipe_defaults.get(step, TECHNIQUES[step].defaults))
                fake_tuned = {"techniques": {step: step_init}}
                p_out[step] = render_parameter_controls(step, fake_tuned, prefix=f"{method_key}_s{idx}_")
        return p_out
    return {}


def select_image_sidebar(ds: SubsetDataset | None) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    st.sidebar.subheader("1. Input License Plate")
    modes = ["Dataset Image", "Upload Image"] if ds is not None else ["Upload Image"]
    src_mode = st.sidebar.radio("Source", modes, horizontal=True)

    if src_mode == "Dataset Image" and ds is not None:
        split = st.sidebar.selectbox("Split", ["test", "val"], index=0)
        conds = ["all"] + ds.conditions
        cond = st.sidebar.selectbox("Lighting Condition", conds, index=0)
        items = ds.items(split=split, condition=None if cond == "all" else cond)
        idx = st.sidebar.number_input(f"Plate index (0 – {len(items) - 1})", 0, max(len(items) - 1, 0), 0)
        pair = items[int(idx)]
        blur, sharp = ds.load(pair)
        st.sidebar.caption(f"ID: `{pair.pair_id}` · Condition: **{pair.condition}**")
        return blur, sharp, f"{pair.pair_id}_{pair.condition}"

    up_blur = st.sidebar.file_uploader("Upload blurred image", type=["png", "jpg", "jpeg", "bmp"])
    up_sharp = st.sidebar.file_uploader("Optional sharp reference", type=["png", "jpg", "jpeg", "bmp"])
    if up_blur is None:
        return None, None, ""
    blur = decode_uploaded(up_blur)
    sharp = decode_uploaded(up_sharp) if up_sharp is not None else None
    return blur, sharp, Path(up_blur.name).stem


def page_interactive(cfg: dict, tuned_params: dict, ds: SubsetDataset | None):
    st.title("Interactive License Plate Enhancement")
    blur, sharp, label = select_image_sidebar(ds)
    if blur is None:
        st.info("Upload a blurred license plate image from the sidebar (or prepare the dataset) to start.")
        return

    st.sidebar.subheader("2. Enhancement Method")
    all_keys = list(TECHNIQUES.keys()) + list(PIPELINES.keys())
    method_key = st.sidebar.selectbox(
        "Technique",
        all_keys,
        format_func=lambda k: f"{display_name(k)} (Bonus)" if k in PIPELINES else display_name(k),
        index=all_keys.index("wiener"),
    )
    if method_key in TECHNIQUES:
        st.sidebar.caption(TECHNIQUES[method_key].description)
    st.sidebar.markdown("**Parameters** *(initialized to validation-tuned values)*")
    user_params = render_parameter_controls(method_key, tuned_params)

    # Apply enhancement
    stages: list[tuple[str, np.ndarray]] = []
    if method_key in TECHNIQUES:
        enhanced = apply_technique(method_key, blur, user_params)
    else:
        st.info(
            f"**Bonus Multi-Filter Pipeline (Optional Extension):** {PIPELINES[method_key]['description']}"
        )
        cur = blur
        stages.append(("Input (Blurred)", cur))
        for idx, step in enumerate(PIPELINES[method_key]["steps"], 1):
            cur = apply_technique(step, cur, user_params.get(step))
            stages.append((f"Stage {idx}: {TECHNIQUES[step].name}", cur))
        enhanced = cur

    # Live metrics row
    if sharp is not None and sharp.shape == blur.shape:
        m_base = all_metrics(sharp, blur)
        m_enh = all_metrics(sharp, enhanced)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("PSNR (dB) ↑", f"{m_enh['PSNR']:.2f}", f"{m_enh['PSNR'] - m_base['PSNR']:+.2f} dB")
        c2.metric("SSIM ↑", f"{m_enh['SSIM']:.4f}", f"{m_enh['SSIM'] - m_base['SSIM']:+.4f}")
        c3.metric("MSE ↓", f"{m_enh['MSE']:.1f}", f"{m_enh['MSE'] - m_base['MSE']:+.1f}", delta_color="inverse")
        d_enh = diagnostics(sharp, enhanced)
        c4.metric("Edge Similarity ↑", f"{d_enh['EdgeSim']:.3f}")
    else:
        st.caption("No sharp reference provided — showing visual output & histograms only.")

    # Side-by-side images + histograms
    cols = st.columns(3 if sharp is not None else 2)
    panels = [("Blurred (Input)", blur, "blurred"), (display_name(method_key), enhanced, method_key)]
    if sharp is not None:
        panels.append(("Sharp (Reference)", sharp, "sharp"))

    for col, (title, img, key) in zip(cols, panels):
        with col:
            st.subheader(title)
            st.image(img, clamp=True, use_container_width=True)
            fig = plot_histogram(img, color=PALETTE.get(key, "#64748B"), title=f"Histogram (μ={img.mean():.1f}, σ={img.std():.1f})")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    # Step-by-step progression strip for multi-filter bonus pipelines
    if stages:
        with st.expander("View Stage-by-Stage Filter Progression", expanded=True):
            scols = st.columns(len(stages))
            for scol, (stitle, simg) in zip(scols, stages):
                with scol:
                    st.caption(f"**{stitle}**")
                    st.image(simg, clamp=True, use_container_width=True)

    # Export + OCR row
    exp_col, ocr_col = st.columns([1, 2])
    with exp_col:
        st.download_button(
            label="Download Enhanced PNG",
            data=encode_png(enhanced),
            file_name=f"{label}_{method_key}.png",
            mime="image/png",
            use_container_width=True,
        )
    with ocr_col:
        if st.button("Run EasyOCR Readability Check (Before vs. After)", use_container_width=True):
            with st.spinner("Running EasyOCR (ch_sim + en)..."):
                from lpe.ocr import char_accuracy, read_plate

                reader = load_ocr_reader(tuple(cfg["ocr"]["languages"]))
                t_blur, c_blur = read_plate(blur, reader)
                t_enh, c_enh = read_plate(enhanced, reader)
                oc1, oc2, oc3 = st.columns(3)
                oc1.metric("Blurred OCR", t_blur or "(empty)", f"conf {c_blur:.2f}")
                oc2.metric("Enhanced OCR", t_enh or "(empty)", f"conf {c_enh:.2f}")
                if sharp is not None:
                    t_sharp, _ = read_plate(sharp, reader)
                    acc_b = char_accuracy(t_sharp, t_blur) * 100
                    acc_e = char_accuracy(t_sharp, t_enh) * 100
                    oc3.metric("Sharp Ref OCR", t_sharp or "(empty)", f"Acc: {acc_b:.0f}% → {acc_e:.0f}%")


def page_compare_all(tuned_params: dict, ds: SubsetDataset | None):
    st.title("Compare All Techniques Side-by-Side")
    blur, sharp, _ = select_image_sidebar(ds)
    if blur is None:
        st.info("Select or upload a license plate from the sidebar.")
        return

    include_pipes = st.checkbox("Include optional combined pipelines (bonus)", value=True)
    outputs = enhance_all(blur, tuned_params, include_pipelines=include_pipes)
    if sharp is not None:
        outputs["sharp"] = sharp

    keys = list(outputs.keys())
    ncols = 4
    rows = [keys[i : i + ncols] for i in range(0, len(keys), ncols)]
    metrics_rows = []
    for row in rows:
        cols = st.columns(ncols)
        for col, k in zip(cols, row):
            img = outputs[k]
            with col:
                st.markdown(f"**{display_name(k)}**")
                st.image(img, clamp=True, use_container_width=True)
                if sharp is not None and sharp.shape == img.shape and k != "sharp":
                    m = all_metrics(sharp, img)
                    st.caption(f"PSNR: `{m['PSNR']:.2f}` · SSIM: `{m['SSIM']:.3f}` · MSE: `{m['MSE']:.0f}`")
                    metrics_rows.append({"Method": display_name(k), **m})

    if metrics_rows:
        st.subheader("Metrics for This Plate")
        mdf = pd.DataFrame(metrics_rows).sort_values("SSIM", ascending=False)
        st.dataframe(mdf.style.format({"PSNR": "{:.2f}", "SSIM": "{:.4f}", "MSE": "{:.1f}"}),
                     use_container_width=True, hide_index=True)


def page_dashboard(cfg: dict, tuned_params: dict):
    st.title("Evaluation Dashboard (Test Split Results)")
    tabs = Path(cfg["paths"]["tables_dir"])
    figs = Path(cfg["paths"]["figures_dir"])

    if not (tabs / "summary_overall.csv").exists():
        st.warning("Evaluation tables not found yet. Run scripts 02–07 first.")
        return

    summ = pd.read_csv(tabs / "summary_overall.csv")
    summ_c = pd.read_csv(tabs / "summary_by_condition.csv")
    imp = pd.read_csv(tabs / "improvement.csv")
    diag = pd.read_csv(tabs / "diagnostics_summary.csv")

    summ["Display"] = summ["method"].map(display_name)
    summ_c["Display"] = summ_c["method"].map(display_name)
    imp["Display"] = imp["method"].map(display_name)

    # Highlight KPIs (best standalone method)
    core = summ[summ["method"].isin(TECHNIQUES.keys())]
    best_ssim = core.sort_values("SSIM_mean", ascending=False).iloc[0]
    best_psnr = core.sort_values("PSNR_mean", ascending=False).iloc[0]
    base = summ[summ["method"] == "blurred"].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Baseline SSIM", f"{base['SSIM_mean']:.4f}", f"PSNR {base['PSNR_mean']:.2f} dB")
    k2.metric("Best Classical (SSIM)", best_ssim["Display"], f"{best_ssim['SSIM_mean']:.4f}")
    k3.metric("Best Classical (PSNR)", best_psnr["Display"], f"{best_psnr['PSNR_mean']:.2f} dB")
    ocr_path = tabs / "ocr_summary.csv"
    if ocr_path.exists():
        ocr = pd.read_csv(ocr_path)
        ocr["Display"] = ocr["method"].map(display_name)
        best_ocr = ocr[ocr["method"].isin(TECHNIQUES.keys())].sort_values("CharAcc", ascending=False).iloc[0]
        k4.metric("Best Classical OCR", best_ocr["Display"], f"{best_ocr['CharAcc'] * 100:.1f}% CharAcc")
    else:
        k4.metric("Methods Evaluated", f"{len(TECHNIQUES)} core + {len(PIPELINES)} bonus")

    t1, t2, t3, t4, t5 = st.tabs(["Overall Metrics", "By Lighting Condition", "OCR Readability",
                                   "Visual Examples (12 Plates)", "Tuned Parameters"])

    with t1:
        metric_choice = st.radio("Metric to plot", ["SSIM", "PSNR", "MSE"], horizontal=True)
        fig = px.bar(
            summ.sort_values(f"{metric_choice}_mean", ascending=(metric_choice == "MSE")),
            x="Display",
            y=f"{metric_choice}_mean",
            error_y=f"{metric_choice}_std",
            color="Display",
            title=f"Mean {metric_choice} Across All Test Images (± std)",
            labels={"Display": "Method", f"{metric_choice}_mean": metric_choice},
        )
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Full Performance Table (PSNR, SSIM, MSE)")
        show = summ[["Display", "PSNR_mean", "PSNR_std", "SSIM_mean", "SSIM_std", "MSE_mean", "MSE_std"]] \
            .sort_values("SSIM_mean", ascending=False)
        st.dataframe(show.style.format({
            "PSNR_mean": "{:.2f}", "PSNR_std": "{:.2f}",
            "SSIM_mean": "{:.4f}", "SSIM_std": "{:.4f}",
            "MSE_mean": "{:.1f}", "MSE_std": "{:.1f}",
        }), use_container_width=True, hide_index=True)

        st.subheader("Improvement vs. Blurred Baseline")
        st.dataframe(imp[["Display", "ΔPSNR", "PSNR_improved_%", "ΔSSIM", "SSIM_improved_%",
                          "ΔMSE", "MSE_improved_%"]].sort_values("ΔSSIM", ascending=False)
                     .style.format("{:.3f}", subset=["ΔPSNR", "ΔSSIM", "ΔMSE"])
                     .format("{:.1f}%", subset=["PSNR_improved_%", "SSIM_improved_%", "MSE_improved_%"]),
                     use_container_width=True, hide_index=True)

    with t2:
        m2 = st.radio("Metric", ["SSIM", "PSNR", "MSE"], horizontal=True, key="cond_m")
        fig2 = px.bar(
            summ_c, x="Display", y=f"{m2}_mean", color="condition", barmode="group",
            title=f"Mean {m2} by Lighting Condition",
            labels={"Display": "Method", f"{m2}_mean": m2},
        )
        fig2.update_layout(height=420)
        st.plotly_chart(fig2, use_container_width=True)
        st.dataframe(summ_c[["condition", "Display", "PSNR_mean", "SSIM_mean", "MSE_mean"]]
                     .style.format({"PSNR_mean": "{:.2f}", "SSIM_mean": "{:.4f}", "MSE_mean": "{:.1f}"}),
                     use_container_width=True, hide_index=True)

        if (figs / "tradeoff_analysis.png").exists():
            st.subheader("Task 3 Trade-off: Blur Reduction vs. Noise & Edge Preservation")
            st.image(str(figs / "tradeoff_analysis.png"), use_container_width=True)

    with t3:
        if ocr_path.exists():
            ocr = pd.read_csv(ocr_path)
            ocr["Display"] = ocr["method"].map(display_name)
            ocr["CharAcc_%"] = ocr["CharAcc"] * 100
            ocr["Exact_%"] = ocr["Exact"] * 100
            fig_o = px.bar(
                ocr.sort_values("CharAcc_%", ascending=False),
                x="Display", y="CharAcc_%", color="Display",
                title="EasyOCR Character Accuracy (%) Before vs. After Enhancement",
            )
            fig_o.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig_o, use_container_width=True)
            st.dataframe(ocr[["Display", "CharAcc_%", "CER", "Exact_%", "conf"]]
                         .sort_values("CharAcc_%", ascending=False)
                         .style.format({"CharAcc_%": "{:.1f}%", "CER": "{:.4f}",
                                        "Exact_%": "{:.1f}%", "conf": "{:.3f}"}),
                         use_container_width=True, hide_index=True)
        else:
            st.info("OCR evaluation has not been run yet (`scripts/06_run_ocr.py`).")

    with t4:
        for fname, caption in [
            ("visual_comparison_part1.png", "Test Plates #01–#06 (Core 7 Techniques)"),
            ("visual_comparison_part2.png", "Test Plates #07–#12 (Core 7 Techniques)"),
            ("visual_comparison_pipelines.png", "Optional Combined Pipelines Comparison"),
        ]:
            p = figs / fname
            if p.exists():
                st.subheader(caption)
                st.image(str(p), use_container_width=True)

    with t5:
        st.subheader("Parameters Tuned on Validation Split Only")
        st.caption(f"Objective: maximize mean {tuned_params.get('objective', 'ssim').upper()} "
                   f"on {tuned_params.get('n_val', 'N/A')} validation pairs (test split untouched).")
        st.json(tuned_params)


def main():
    cfg, tuned_params, ds = get_config_and_data()
    st.sidebar.title("🚗 LPBlur Enhancer")
    page = st.sidebar.radio(
        "Navigation",
        ["Interactive Lab", "Compare All Grid", "Evaluation Dashboard"],
        index=0,
    )
    st.sidebar.divider()
    if page == "Interactive Lab":
        page_interactive(cfg, tuned_params, ds)
    elif page == "Compare All Grid":
        page_compare_all(tuned_params, ds)
    else:
        page_dashboard(cfg, tuned_params)


if __name__ == "__main__":
    main()
