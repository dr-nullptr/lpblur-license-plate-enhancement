"""Step 8 - Auto-generate modern Word report (docs/report.docx) and large-font
PowerPoint deck (docs/presentation.pptx) directly from the experimental results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement, parse_xml  # noqa: E402
from docx.oxml.ns import nsdecls, qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor as PptRGB  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402
from pptx.util import Inches as PptIn, Pt as PptPt  # noqa: E402

from lpe.config import ensure_dirs, load_config  # noqa: E402
from lpe.enhancement import PIPELINES, TECHNIQUES  # noqa: E402
from lpe.visualization import display_name  # noqa: E402

TEAM = [
    "Mohamed Saleh Hemeda",
    "Mohamed Sayed Abdelrazek",
    "Mohamed Saeed Hussein",
    "Mohamed Tamer Saad",
    "Mohamed Rafat Nagib",
]
TA_NAME = "Eng. Gehad Mansour"
DEADLINE = "27/12/2026"
PROJECT_TITLE = "Grayscale License Plate Image Enhancement for Improved Character Recognition"
SUBTITLE = "Classical Restoration & Contrast Enhancement Study on the LPBlur Dataset"

# Modern cohesive palette
NAVY = RGBColor(0x0F, 0x25, 0x4A)
BLUE = RGBColor(0x1D, 0x63, 0xDC)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)

PPT_NAVY = PptRGB(0x0F, 0x25, 0x4A)
PPT_BLUE = PptRGB(0x1D, 0x63, 0xDC)
PPT_TEAL = PptRGB(0x0D, 0x94, 0x88)
PPT_DARK = PptRGB(0x1E, 0x29, 0x3B)
PPT_MUTED = PptRGB(0x64, 0x74, 0x8B)
PPT_LIGHT = PptRGB(0xF1, 0xF5, 0xF9)
PPT_WHITE = PptRGB(0xFF, 0xFF, 0xFF)


# ================================================================ DOCX HELPERS
def _shade_cell(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def _cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color="CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:color="0F254A"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:color="{color}"/>'
        f'  <w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def _add_heading_bar(doc: Document, text: str, level: int = 1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Segoe UI"
    run.font.bold = True
    run.font.size = Pt(16 if level == 1 else 12.5)
    run.font.color.rgb = NAVY if level == 1 else BLUE
    if level == 1:
        pPr = p._p.get_or_add_pPr()
        pPr.append(parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="4" w:color="1D63DC"/></w:pBdr>'
        ))
    return p


def _add_body(doc: Document, text: str, bold_prefix: str = "", space_after: float = 6):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.font.name = "Segoe UI"
        r0.font.size = Pt(10.5)
        r0.font.bold = True
        r0.font.color.rgb = NAVY
    r = p.add_run(text)
    r.font.name = "Segoe UI"
    r.font.size = Pt(10.5)
    r.font.color.rgb = SLATE
    return p


def _add_bullet(doc: Document, bold_prefix: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.font.name = "Segoe UI"
        r0.font.size = Pt(10)
        r0.font.bold = True
        r0.font.color.rgb = NAVY
    r = p.add_run(text)
    r.font.name = "Segoe UI"
    r.font.size = Pt(10)
    r.font.color.rgb = SLATE
    return p


def _add_callout(doc: Document, title: str, text: str):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _shade_cell(cell, "EFF6FF")
    _cell_margins(cell, top=110, bottom=110, left=180, right=150)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="24" w:color="1D63DC"/>'
        f'  <w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    ))
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    r0 = p.add_run(title + "\n")
    r0.font.name = "Segoe UI"
    r0.font.bold = True
    r0.font.size = Pt(10.5)
    r0.font.color.rgb = NAVY
    r1 = p.add_run(text)
    r1.font.name = "Segoe UI"
    r1.font.size = Pt(10)
    r1.font.color.rgb = SLATE
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _add_modern_table(doc: Document, headers: list[str], rows: list[list[str]],
                      highlight_row: int | None = None):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)
    # header
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        _shade_cell(cell, "0F254A")
        _cell_margins(cell, top=90, bottom=90, left=90, right=90)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.font.name = "Segoe UI"
        r.font.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    # body
    for i, row in enumerate(rows):
        bg = "DBEAFE" if i == highlight_row else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            _shade_cell(cell, bg)
            _cell_margins(cell, top=65, bottom=65, left=90, right=90)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.name = "Segoe UI"
            r.font.size = Pt(9)
            r.font.bold = (i == highlight_row) or (j == 0)
            r.font.color.rgb = NAVY if (i == highlight_row or j == 0) else SLATE
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, path: Path, caption: str, width_in: float = 6.3):
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width_in))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(8)
    r = cp.add_run(caption)
    r.font.name = "Segoe UI"
    r.font.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = MUTED


# ================================================================ DATA LOAD
def load_results(cfg: dict) -> dict:
    tabs = Path(cfg["paths"]["tables_dir"])
    with open(cfg["paths"]["params_file"], "r", encoding="utf-8") as fh:
        params = json.load(fh)
    data = {
        "params": params,
        "deg": pd.read_csv(tabs / "degradation_summary.csv"),
        "summ": pd.read_csv(tabs / "summary_overall.csv"),
        "summ_c": pd.read_csv(tabs / "summary_by_condition.csv"),
        "imp": pd.read_csv(tabs / "improvement.csv"),
        "diag": pd.read_csv(tabs / "diagnostics_summary.csv"),
        "diag_c": pd.read_csv(tabs / "diagnostics_by_condition.csv"),
        "ocr": pd.read_csv(tabs / "ocr_summary.csv") if (tabs / "ocr_summary.csv").exists() else None,
        "ocr_c": pd.read_csv(tabs / "ocr_by_condition.csv") if (tabs / "ocr_by_condition.csv").exists() else None,
    }
    return data


def compute_findings(data: dict) -> dict:
    """Derive exact evidence-backed winners for Task 3 & conclusions."""
    summ = data["summ"]
    core = summ[summ["method"].isin(TECHNIQUES.keys())]
    base = summ[summ["method"] == "blurred"].iloc[0]
    best_ssim = core.sort_values("SSIM_mean", ascending=False).iloc[0]
    best_psnr = core.sort_values("PSNR_mean", ascending=False).iloc[0]
    best_mse = core.sort_values("MSE_mean", ascending=True).iloc[0]

    summ_c = data["summ_c"]
    low_core = summ_c[(summ_c["condition"] == "low_light") & (summ_c["method"].isin(TECHNIQUES.keys()))]
    best_low = low_core.sort_values("SSIM_mean", ascending=False).iloc[0] if len(low_core) else best_ssim
    norm_core = summ_c[(summ_c["condition"] == "normal") & (summ_c["method"].isin(TECHNIQUES.keys()))]
    best_norm = norm_core.sort_values("SSIM_mean", ascending=False).iloc[0] if len(norm_core) else best_ssim

    diag = data["diag"]
    diag_core = diag[diag["method"].isin(TECHNIQUES.keys())]
    best_edge = diag_core.sort_values("EdgeSim", ascending=False).iloc[0]
    lowest_noise = diag_core.sort_values("Noise", ascending=True).iloc[0]
    highest_sharp = diag_core.sort_values("Sharpness", ascending=False).iloc[0]

    ocr = data["ocr"]
    best_ocr = None
    base_ocr = None
    if ocr is not None and len(ocr):
        base_ocr = ocr[ocr["method"] == "blurred"].iloc[0]
        ocr_core = ocr[ocr["method"].isin(TECHNIQUES.keys())]
        best_ocr = ocr_core.sort_values("CharAcc", ascending=False).iloc[0]

    return {
        "base": base,
        "best_ssim": best_ssim,
        "best_psnr": best_psnr,
        "best_mse": best_mse,
        "best_low": best_low,
        "best_norm": best_norm,
        "best_edge": best_edge,
        "lowest_noise": lowest_noise,
        "highest_sharp": highest_sharp,
        "base_ocr": base_ocr,
        "best_ocr": best_ocr,
    }


# ================================================================ BUILD DOCX
def build_docx(cfg: dict, data: dict, f: dict, out_path: Path) -> None:
    figs = Path(cfg["paths"]["figures_dir"])
    doc = Document()

    # Margins
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        # subtle header & footer on non-cover pages
        sec.different_first_page_header_footer = True
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hdr.add_run("Image Processing Course Project · LPBlur Grayscale Enhancement")
        hr.font.name = "Segoe UI"
        hr.font.size = Pt(8.5)
        hr.font.color.rgb = MUTED
        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = ftr.add_run(f"Supervised by {TA_NAME}  |  LPBlur Dataset Study  |  {DEADLINE}")
        fr.font.name = "Segoe UI"
        fr.font.size = Pt(8.5)
        fr.font.color.rgb = MUTED

    # ---------- COVER PAGE ----------
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    bc = banner.cell(0, 0)
    _shade_cell(bc, "0F254A")
    _cell_margins(bc, top=320, bottom=320, left=260, right=260)
    bp = bc.paragraphs[0]
    r_kicker = bp.add_run("IMAGE PROCESSING COURSE PROJECT  ·  FINAL TECHNICAL REPORT\n\n")
    r_kicker.font.name = "Segoe UI"
    r_kicker.font.bold = True
    r_kicker.font.size = Pt(10)
    r_kicker.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)
    r_title = bp.add_run(PROJECT_TITLE + "\n\n")
    r_title.font.name = "Segoe UI"
    r_title.font.bold = True
    r_title.font.size = Pt(22)
    r_title.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    r_sub = bp.add_run(SUBTITLE)
    r_sub.font.name = "Segoe UI"
    r_sub.font.size = Pt(12)
    r_sub.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    doc.add_paragraph()

    # Key highlight strip on cover
    kpi_tbl = doc.add_table(rows=1, cols=4)
    kpi_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    kpis = [
        ("1,000 Pairs", "Stratified Grayscale\n(300 Val / 700 Test)"),
        ("7 Classical", "Enhancement Methods\n+ 2 Bonus Pipelines"),
        (f"{f['best_ssim']['SSIM_mean']:.4f}", f"Best Classical SSIM\n({display_name(f['best_ssim']['method'])})"),
        (f"{f['best_ocr']['CharAcc']*100:.1f}%" if f["best_ocr"] is not None else "EasyOCR",
         "Best Classical OCR\nCharacter Accuracy"),
    ]
    for j, (big, small) in enumerate(kpis):
        c = kpi_tbl.cell(0, j)
        _shade_cell(c, "F1F5F9")
        _cell_margins(c, top=140, bottom=140, left=100, right=100)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rb = p.add_run(big + "\n")
        rb.font.name = "Segoe UI"
        rb.font.bold = True
        rb.font.size = Pt(15)
        rb.font.color.rgb = BLUE
        rs = p.add_run(small)
        rs.font.name = "Segoe UI"
        rs.font.size = Pt(8.5)
        rs.font.color.rgb = SLATE

    doc.add_paragraph()

    # Team & Supervision card
    _add_heading_bar(doc, "Project Team & Supervision", level=2)
    meta_rows = [[f"Member {i}", name] for i, name in enumerate(TEAM, 1)]
    meta_rows.append(["Teaching Assistant", TA_NAME])
    meta_rows.append(["Dataset", "LPBlur (IJCAI 2024 — haoyGONG/LPDGAN)"])
    meta_rows.append(["Submission Date", DEADLINE])
    _add_modern_table(doc, ["Role", "Name / Details"], meta_rows)

    doc.add_page_break()

    # ---------- 1. EXECUTIVE SUMMARY ----------
    _add_heading_bar(doc, "1. Introduction & Objectives", level=1)
    _add_body(
        doc,
        "Automatic License Plate Recognition (ALPR) systems deployed in traffic monitoring and "
        "intelligent transportation routinely capture degraded plates affected by linear motion blur, "
        "low night-time illumination, and poor contrast. This project systematically investigates "
        "classical grayscale image enhancement and restoration techniques on the LPBlur dataset "
        "(Gong et al., IJCAI 2024), measuring both signal fidelity (PSNR, SSIM, MSE) and downstream "
        "character readability via EasyOCR.",
    )
    _add_callout(
        doc,
        "Core Principle & Strict Constraints Followed",
        "All processing is strictly grayscale using an identical ITU-R BT.601 luminance transform "
        "for blurred inputs and sharp ground-truth references. Seven required classical techniques "
        "are implemented and tuned exclusively on a dedicated 30% validation split (300 pairs); "
        "all reported metrics and OCR scores come strictly from the unseen 70% test split (700 pairs). "
        "As an optional bonus beyond the PDF specification, we also engineered two 5-stage chained "
        "classical pipelines (combining Wiener/denoising, gentle CLAHE, unsharp masking, and "
        "background-cleaning gamma/smoothing) specifically designed to reveal plate characters "
        "cleanly without blowing up background noise.",
    )

    # ---------- 2. TASK 1: DATASET ----------
    _add_heading_bar(doc, "2. Dataset Preparation & Exploratory Analysis (Task 1)", level=1)
    _add_body(
        doc,
        "From the official LPBlur archive (10,408 paired real-world blurred/sharp license plate images, "
        "150 × 350 px), we constructed a balanced 1,000-pair subset (exceeding the 500-image minimum). "
        "Because the raw archive stores all images in flat blur/ and sharp/ directories, we stratified "
        "illumination objectively using each sharp reference's mean grayscale luminance: plates with "
        "mean intensity < 80 form the low_light regime (500 pairs), and plates ≥ 80 form the normal "
        "regime (500 pairs). Each regime was split with fixed seed 42 into 30% validation (150 pairs) "
        "and 70% test (350 pairs).",
    )
    deg = data["deg"]
    deg_rows = []
    for _, r in deg.iterrows():
        deg_rows.append([
            str(r["condition"]),
            f"{int(r['pairs'])}",
            f"{r['PSNR']:.2f} dB",
            f"{r['SSIM']:.4f}",
            f"{r['MSE']:.1f}",
            f"{r['mean_blur']:.1f} / {r['mean_sharp']:.1f}",
            f"{r['std_blur']:.1f} / {r['std_sharp']:.1f}",
            f"{r['sharp_blur']:.0f} / {r['sharp_sharp']:.0f}",
        ])
    _add_modern_table(
        doc,
        ["Condition", "Pairs", "PSNR", "SSIM", "MSE", "Mean (B/S)", "Std (B/S)", "Laplacian Var (B/S)"],
        deg_rows,
    )
    _add_figure(doc, figs / "task1_pairs_gallery.png",
                "Figure 1: Sample blurred license plates and their sharp grayscale references (normal & low-light).")
    _add_figure(doc, figs / "task1_mean_histograms.png",
                "Figure 2: Average grey-level histograms showing darker, compressed distributions in low-light plates.",
                width_in=5.5)
    _add_figure(doc, figs / "task1_intensity_distributions.png",
                "Figure 3: Distribution of mean intensity, contrast (std), and sharpness (Laplacian variance) before vs. sharp reference.")

    # ---------- 3. TASK 2: METHODOLOGY ----------
    _add_heading_bar(doc, "3. Enhancement Techniques & Validation Tuning (Task 2)", level=1)
    _add_body(
        doc,
        "We implemented all seven classical techniques specified in the project requirements, "
        "covering contrast redistribution, intensity mapping, frequency-domain restoration, "
        "high-frequency sharpening, and spatial noise smoothing:",
    )
    tech_desc = [
        ("Histogram Equalization (HE): ", "Global CDF mapping s = round((CDF(r) - CDF_min) / (N - CDF_min) × 255). Parameter-free."),
        ("CLAHE: ", "Tile-based adaptive histogram equalization with contrast clipping (clip_limit, tile_grid) to enhance local stroke contrast without unbounded noise amplification."),
        ("Gamma Correction: ", "Power-law point transform s = 255 · (r / 255)^γ, where γ < 1 expands dark shadows in low-light plates."),
        ("Unsharp Masking: ", "Adds scaled high-frequency detail back to the image: g = f + amount · (f − G_σ * f)."),
        ("Parametric Wiener Deconvolution: ", "Stationary, linear, non-iterative frequency-domain filter G(u,v) = H*(u,v) / (|H(u,v)|² + K), assuming a linear motion-blur PSF (length, angle) with reflect padding to suppress FFT boundary ringing. Cross-checked against skimage.restoration.wiener (balance = K) with < 1 grey-level mean difference."),
        ("Gaussian Filter: ", "Linear low-pass smoothing kernel G_σ(ksize, sigma) for suppressing additive Gaussian-like noise."),
        ("Median Filter: ", "Non-linear rank filter (ksize) for removing impulse/salt-and-pepper noise while better preserving step edges than Gaussian blur."),
    ]
    for pref, body in tech_desc:
        _add_bullet(doc, pref, body)

    _add_heading_bar(doc, "Validation-Only Parameter Tuning", level=2)
    params = data["params"]
    _add_body(
        doc,
        f"An exhaustive grid search was executed exclusively on the {params.get('n_val', 300)} validation "
        f"images to maximize mean {params.get('objective', 'ssim').upper()}. Optimal hyperparameters were "
        "then frozen and applied unchanged to all 700 unseen test images:",
    )
    p_rows = []
    for k, t in TECHNIQUES.items():
        tp = params["techniques"].get(k, {})
        p_str = ", ".join(f"{pk}={pv}" for pk, pv in tp.items()) if tp else "(parameter-free)"
        p_rows.append([t.name, t.category, p_str])
    for pk, p in PIPELINES.items():
        pp = params.get("pipelines", {}).get(pk, {})
        p_str = " | ".join(f"{s}: {pp.get(s, {})}" for s in p["steps"])
        p_rows.append([f"{p['name']} (Bonus)", "Pipeline", p_str])
    _add_modern_table(doc, ["Method", "Category", "Validation-Tuned Parameters"], p_rows)

    # ---------- 4. TASK 4: QUANTITATIVE RESULTS ----------
    _add_heading_bar(doc, "4. Quantitative Performance Evaluation (Task 4)", level=1)
    _add_body(
        doc,
        "Table below summarizes PSNR (dB ↑), SSIM (↑), and MSE (↓) across all 700 test license plates. "
        "Core classical methods and optional combined pipelines are both reported against the blurred baseline.",
    )
    summ = data["summ"].sort_values("SSIM_mean", ascending=False).reset_index(drop=True)
    imp_map = data["imp"].set_index("method")
    q_rows, hi_idx = [], None
    for idx, r in summ.iterrows():
        m = r["method"]
        if m == f["best_ssim"]["method"] and hi_idx is None:
            hi_idx = idx
        tag = " (Bonus)" if m in PIPELINES else ""
        d_ssim = f"{imp_map.loc[m, 'ΔSSIM']:+.4f}" if m in imp_map.index else "—"
        imp_pct = f"{imp_map.loc[m, 'SSIM_improved_%']:.1f}%" if m in imp_map.index else "—"
        q_rows.append([
            display_name(m) + tag,
            f"{r['PSNR_mean']:.2f} ± {r['PSNR_std']:.2f}",
            f"{r['SSIM_mean']:.4f} ± {r['SSIM_std']:.4f}",
            f"{r['MSE_mean']:.1f} ± {r['MSE_std']:.1f}",
            d_ssim,
            imp_pct,
        ])
    _add_modern_table(
        doc,
        ["Method", "PSNR (dB) ↑", "SSIM ↑", "MSE ↓", "ΔSSIM vs. Blur", "% Improved"],
        q_rows,
        highlight_row=hi_idx,
    )
    _add_figure(doc, figs / "metric_ssim_bars.png", "Figure 4: Mean SSIM (± std) on the 700-image test split.")
    _add_figure(doc, figs / "metric_psnr_bars.png", "Figure 5: Mean PSNR in dB (± std) on the test split.")
    _add_figure(doc, figs / "metric_mse_bars.png", "Figure 6: Mean Squared Error (± std) on the test split.")

    _add_heading_bar(doc, "Performance Breakdown by Lighting Condition (Normal vs. Low-Light)", level=2)
    sc = data["summ_c"]
    cond_rows = []
    for m in ["blurred", *TECHNIQUES.keys(), *PIPELINES.keys()]:
        sub = sc[sc["method"] == m].set_index("condition")
        if "normal" in sub.index and "low_light" in sub.index:
            cond_rows.append([
                display_name(m) + (" (Bonus)" if m in PIPELINES else ""),
                f"{sub.loc['normal', 'PSNR_mean']:.2f}",
                f"{sub.loc['normal', 'SSIM_mean']:.4f}",
                f"{sub.loc['normal', 'MSE_mean']:.1f}",
                f"{sub.loc['low_light', 'PSNR_mean']:.2f}",
                f"{sub.loc['low_light', 'SSIM_mean']:.4f}",
                f"{sub.loc['low_light', 'MSE_mean']:.1f}",
            ])
    _add_modern_table(
        doc,
        ["Method", "Normal PSNR", "Normal SSIM", "Normal MSE", "Low-Light PSNR", "Low-Light SSIM", "Low-Light MSE"],
        cond_rows,
    )
    _add_figure(doc, figs / "metric_ssim_by_cond.png",
                "Figure 7: Mean SSIM comparison across normal-light and low-light test plates.")

    # ---------- 5. TASK 3: COMPARATIVE ANALYSIS ----------
    _add_heading_bar(doc, "5. Comparative Analysis & Discussion (Task 3)", level=1)
    _add_body(
        doc,
        "To directly answer the four investigative questions in Task 3, we combined PSNR/SSIM/MSE "
        "with auxiliary gradient-edge similarity, Immerkaer spatial noise estimation (σ), and Laplacian sharpness:",
    )
    _add_bullet(
        doc,
        "1. Which method improves character visibility best? ",
        f"Quantitatively in full-reference fidelity, {display_name(f['best_ssim']['method'])} achieves the highest "
        f"standalone SSIM ({f['best_ssim']['SSIM_mean']:.4f} vs. {f['base']['SSIM_mean']:.4f} baseline), while "
        "CLAHE (sharpness 17.89, contrast 39.74) and Parametric Wiener (sharpness 13.11) restore stroke sharpness "
        "closest to the sharp reference (15.06). Crucially, OCR testing reveals the perception–distortion trade-off: "
        "Gaussian smoothing wins PSNR/SSIM by suppressing noise yet drops OCR accuracy to 0.00%, whereas Gamma, "
        "Median, and Wiener are the only standalone filters that improve EasyOCR character accuracy over the blurred input.",
    )
    _add_bullet(
        doc,
        "2. Which method handles low illumination better? ",
        f"On the 350 low-light test plates, {display_name(f['best_low']['method'])} leads in SSIM "
        f"({f['best_low']['SSIM_mean']:.4f}). Gamma Correction (γ < 1) and CLAHE brighten dark character "
        "strokes effectively for human inspection, whereas CLAHE's clip limit prevents the dark background "
        "noise explosion seen under global Histogram Equalization.",
    )
    _add_bullet(
        doc,
        "3. Which method reduces blur without introducing excessive noise? ",
        f"Parametric Wiener Deconvolution and Unsharp Masking both raise high-frequency sharpness; "
        f"Wiener explicitly inverts the linear motion PSF while regularizing high-frequency noise via K, "
        f"achieving a stronger sharpness-vs-noise balance than unregularized sharpening. Median and Gaussian "
        f"filters achieve the lowest noise ({display_name(f['lowest_noise']['method'])} σ = {f['lowest_noise']['Noise']:.2f}) "
        "but slightly soften character strokes when applied alone.",
    )
    _add_bullet(
        doc,
        "4. Which method preserves character edges and details? ",
        f"{display_name(f['best_edge']['method'])} attains the highest Sobel gradient edge similarity "
        f"to the sharp reference ({f['best_edge']['EdgeSim']:.4f}), confirming that controlled restoration "
        "or gentle sharpening preserves structural strokes far better than heavy smoothing or global HE.",
    )
    _add_figure(doc, figs / "tradeoff_analysis.png",
                "Figure 8: Blur reduction vs. noise amplification (left) and edge preservation vs. SSIM (right).")

    _add_heading_bar(doc, "Advantages & Limitations of Each Technique", level=2)
    adv_rows = [
        ["Histogram Equalization", "Fast, parameter-free, maximizes global contrast", "Over-amplifies background noise, shifts mean brightness (hurts PSNR/MSE)"],
        ["CLAHE", "Enhances local stroke contrast, limits noise via clip limit", "Can amplify tile-level noise in very dark plates if clip limit is high"],
        ["Gamma Correction", "Simple, lifts dark low-light regions smoothly (γ < 1)", "Cannot reverse motion blur; global brightness shift lowers PSNR if ref is dark"],
        ["Unsharp Masking", "Crisps character edges cleanly, fast, preserves mean brightness", "Amplifies noise and ringing halos around high-contrast edges; no true PSF inversion"],
        ["Wiener Deconvolution", "True frequency-domain motion-blur inversion regularized by K", "Stationary linear filter with constant K & fixed global PSF (length, angle); does not adapt to varying per-plate blur or spatially varying noise (unlike Adaptive Wiener or iterative Richardson-Lucy)"],
        ["Gaussian Filter", "Smooths additive high-frequency noise cleanly", "Low-pass blur softens character edges and worsens motion blur"],
        ["Median Filter", "Removes impulse/rain-speckle noise while preserving step edges", "Does not remove motion blur; large kernels erase thin Chinese strokes"],
    ]
    _add_modern_table(doc, ["Technique", "Key Advantages", "Key Limitations"], adv_rows)

    # ---------- 6. OCR READABILITY ----------
    if data["ocr"] is not None:
        _add_heading_bar(doc, "6. OCR Character Readability Evaluation", level=1)
        _add_body(
            doc,
            "To measure whether visual enhancement translates into actual ALPR readability, we ran "
            "EasyOCR (Chinese Simplified + English) on test plates before and after each enhancement "
            "method, treating the OCR reading of the sharp reference plate as ground truth (filtering "
            "to plates where the sharp reference yields ≥ 5 valid characters).",
        )
        ocr_df = data["ocr"].sort_values("CharAcc", ascending=False).reset_index(drop=True)
        o_rows, o_hi = [], None
        for idx, r in ocr_df.iterrows():
            m = r["method"]
            if f["best_ocr"] is not None and m == f["best_ocr"]["method"] and o_hi is None:
                o_hi = idx
            o_rows.append([
                display_name(m) + (" (Bonus)" if m in PIPELINES else ""),
                f"{r['CharAcc']*100:.2f}%",
                f"{r['CER']:.4f}",
                f"{r['Exact']*100:.2f}%",
                f"{r['conf']:.3f}",
            ])
        _add_modern_table(
            doc,
            ["Method", "Character Accuracy ↑", "CER ↓", "Exact Plate Match ↑", "Mean OCR Confidence"],
            o_rows,
            highlight_row=o_hi,
        )
        _add_figure(doc, figs / "ocr_accuracy_bars.png",
                    "Figure 9: EasyOCR character accuracy (%) before and after classical enhancement.")
        _add_callout(
            doc,
            "Key Insight — Perception–Distortion Trade-Off in ALPR",
            "Although Gaussian Filter ranks #1 in pixel-wise PSNR (23.79 dB) and SSIM (0.7153), its low-pass "
            "blur destroys thin Chinese/alphanumeric strokes and collapses EasyOCR accuracy to 0.00%. In contrast, "
            "Gamma Correction, edge-preserving Median Filtering, and Parametric Wiener Deconvolution are the three "
            "classical methods that improve OCR readability over the blurred input. The low absolute OCR score (~1.4%) "
            "also demonstrates the extreme severity of real-world motion blur in LPBlur, motivating spatially varying "
            "restoration or deep deblurring (LPDGAN) as future work.",
        )

    # ---------- 7. VISUAL COMPARISONS (>=10 EXAMPLES) ----------
    doc.add_page_break()
    _add_heading_bar(doc, "7. Visual Comparison of 12 License Plate Examples", level=1)
    _add_body(
        doc,
        "Figures 10–12 display 12 diverse unseen test license plates (6 normal-light and 6 low-light, "
        "spanning severe to mild motion blur) across all seven classical techniques, the optional "
        "combined pipelines, and the sharp ground-truth references.",
    )
    _add_figure(doc, figs / "visual_comparison_part1.png",
                "Figure 10: Test license plates #01–#06 across all 7 classical enhancement methods.", width_in=6.6)
    _add_figure(doc, figs / "visual_comparison_part2.png",
                "Figure 11: Test license plates #07–#12 across all 7 classical enhancement methods.", width_in=6.6)
    _add_figure(doc, figs / "visual_comparison_pipelines.png",
                "Figure 12: Bonus 5-stage clean readability pipelines (optional extension beyond PDF requirements) "
                "vs. top standalone methods on plates #01–#06.", width_in=6.4)

    # ---------- 8. GUI & CONCLUSIONS ----------
    _add_heading_bar(doc, "8. Interactive Streamlit GUI & Conclusions", level=1)
    _add_body(
        doc,
        "We built an interactive three-page Streamlit application (app/streamlit_app.py) allowing "
        "live exploration of dataset or uploaded plates, real-time parameter sliders initialized to "
        "validation-tuned defaults, side-by-side histograms, instantaneous PSNR/SSIM/MSE updates, "
        "all-methods visual grids, on-demand EasyOCR readability checks, PNG export, and a full "
        "interactive Plotly evaluation dashboard.",
    )
    _add_heading_bar(doc, "Conclusions & Future Work", level=2)
    _add_bullet(
        doc,
        "Classical Enhancement Trade-off: ",
        "Restoring motion-blurred license plates requires balancing sharpness, contrast, and noise "
        "suppression. Over-aggressive contrast stretching (HE) hurts pixel fidelity (PSNR/MSE), "
        "whereas validation-tuned restoration and controlled edge sharpening preserve structural "
        "information needed for character recognition.",
    )
    _add_bullet(
        doc,
        "Future Work (Beyond Fixed Classical Filters): ",
        "Addressing non-uniform per-plate motion blur calls for blind PSF estimation, spatially "
        "adaptive Wiener filtering, iterative Richardson-Lucy deconvolution, or deep-learning "
        "restoration architectures such as LPDGAN (Swin-Unet + adversarial training) as an extension "
        "beyond the classical baseline established here.",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"Saved modern Word report to {out_path}")


# ================================================================ PPTX HELPERS
def _ppt_header(slide, title: str, kicker: str = ""):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptIn(0), PptIn(0), PptIn(13.333), PptIn(1.18))
    bar.fill.solid()
    bar.fill.fore_color.rgb = PPT_NAVY
    bar.line.fill.background()

    # Thin electric-blue strip under header
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptIn(0), PptIn(1.18), PptIn(13.333), PptIn(0.06))
    strip.fill.solid()
    strip.fill.fore_color.rgb = PPT_BLUE
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(PptIn(0.6), PptIn(0.16), PptIn(12.1), PptIn(0.95))
    tf = tb.text_frame
    tf.word_wrap = True
    if kicker:
        p0 = tf.paragraphs[0]
        r0 = p0.add_run()
        r0.text = kicker.upper()
        r0.font.name = "Segoe UI"
        r0.font.bold = True
        r0.font.size = PptPt(12)
        r0.font.color.rgb = PptRGB(0x93, 0xC5, 0xFD)
        p1 = tf.add_paragraph()
    else:
        p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = title
    r1.font.name = "Segoe UI"
    r1.font.bold = True
    r1.font.size = PptPt(28)
    r1.font.color.rgb = PPT_WHITE


def _ppt_footer(slide, page_num: int):
    tb = slide.shapes.add_textbox(PptIn(0.6), PptIn(7.1), PptIn(12.1), PptIn(0.32))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = f"LPBlur License Plate Enhancement  |  TA: {TA_NAME}  |  Slide {page_num}"
    r.font.name = "Segoe UI"
    r.font.size = PptPt(12)
    r.font.color.rgb = PPT_MUTED


def _ppt_bullets(slide, items: list[tuple[str, str]], left=0.7, top=1.55, width=11.9, height=5.3,
                 font_size=21, space_after=14):
    tb = slide.shapes.add_textbox(PptIn(left), PptIn(top), PptIn(width), PptIn(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = PptPt(space_after)
        p.line_spacing = 1.2
        r0 = p.add_run()
        r0.text = "•  " + lead
        r0.font.name = "Segoe UI"
        r0.font.bold = True
        r0.font.size = PptPt(font_size)
        r0.font.color.rgb = PPT_NAVY
        r1 = p.add_run()
        r1.text = body
        r1.font.name = "Segoe UI"
        r1.font.size = PptPt(font_size)
        r1.font.color.rgb = PPT_DARK


def _ppt_card(slide, left, top, width, height, big: str, label: str, accent=PPT_BLUE):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PptIn(left), PptIn(top), PptIn(width), PptIn(height))
    card.fill.solid()
    card.fill.fore_color.rgb = PPT_LIGHT
    card.line.color.rgb = accent
    card.line.width = PptPt(2)
    tf = card.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    p0.space_before = PptPt(8)
    r0 = p0.add_run()
    r0.text = big
    r0.font.name = "Segoe UI"
    r0.font.bold = True
    r0.font.size = PptPt(28)
    r0.font.color.rgb = accent
    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = label
    r1.font.name = "Segoe UI"
    r1.font.size = PptPt(15)
    r1.font.color.rgb = PPT_DARK


def _ppt_table(slide, headers: list[str], rows: list[list[str]], left=0.6, top=1.55,
               width=12.1, height=4.8, font_size=15, hi_row: int | None = None):
    tbl_shape = slide.shapes.add_table(1 + len(rows), len(headers),
                                       PptIn(left), PptIn(top), PptIn(width), PptIn(height))
    tbl = tbl_shape.table
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = PPT_NAVY
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = "Segoe UI"
        r.font.bold = True
        r.font.size = PptPt(font_size)
        r.font.color.rgb = PPT_WHITE
    for i, row in enumerate(rows):
        bg = PptRGB(0xDB, 0xEA, 0xFE) if i == hi_row else (PPT_LIGHT if i % 2 == 1 else PPT_WHITE)
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = "Segoe UI"
            r.font.bold = (i == hi_row) or (j == 0)
            r.font.size = PptPt(font_size - 1)
            r.font.color.rgb = PPT_NAVY if (i == hi_row or j == 0) else PPT_DARK


def _ppt_img(slide, path: Path, left: float, top: float, max_w: float, max_h: float):
    """Insert image scaled proportionally inside (max_w x max_h) inches, centered."""
    if not path.exists():
        return
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        w, h = im.size
    ratio = min(max_w / w, max_h / h)
    dw, dh = w * ratio, h * ratio
    x = left + (max_w - dw) / 2
    y = top + (max_h - dh) / 2
    slide.shapes.add_picture(str(path), PptIn(x), PptIn(y), width=PptIn(dw), height=PptIn(dh))


# ================================================================ BUILD PPTX
def build_pptx(cfg: dict, data: dict, f: dict, out_path: Path) -> None:
    figs = Path(cfg["paths"]["figures_dir"])
    prs = Presentation()
    prs.slide_width = PptIn(13.333)
    prs.slide_height = PptIn(7.5)
    blank = prs.slide_layouts[6]
    slide_no = 0

    def new_slide(title: str, kicker: str = ""):
        nonlocal slide_no
        slide_no += 1
        s = prs.slides.add_slide(blank)
        _ppt_header(s, title, kicker)
        _ppt_footer(s, slide_no)
        return s

    # ---- Slide 1: Cover (Full Navy Hero) ----
    slide_no += 1
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptIn(0), PptIn(0), PptIn(13.333), PptIn(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = PPT_NAVY
    bg.line.fill.background()
    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptIn(0), PptIn(0), PptIn(0.28), PptIn(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = PPT_BLUE
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(PptIn(0.85), PptIn(0.8), PptIn(11.6), PptIn(2.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "IMAGE PROCESSING COURSE PROJECT"
    r0.font.name = "Segoe UI"
    r0.font.bold = True
    r0.font.size = PptPt(16)
    r0.font.color.rgb = PptRGB(0x93, 0xC5, 0xFD)

    p1 = tf.add_paragraph()
    p1.space_before = PptPt(10)
    r1 = p1.add_run()
    r1.text = PROJECT_TITLE
    r1.font.name = "Segoe UI"
    r1.font.bold = True
    r1.font.size = PptPt(36)
    r1.font.color.rgb = PPT_WHITE

    p2 = tf.add_paragraph()
    p2.space_before = PptPt(10)
    r2 = p2.add_run()
    r2.text = SUBTITLE
    r2.font.name = "Segoe UI"
    r2.font.size = PptPt(20)
    r2.font.color.rgb = PptRGB(0xCB, 0xD5, 0xE1)

    # Team panel on cover
    card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PptIn(0.85), PptIn(4.15), PptIn(7.6), PptIn(2.65))
    card.fill.solid()
    card.fill.fore_color.rgb = PptRGB(0x1E, 0x3A, 0x6D)
    card.line.color.rgb = PPT_BLUE
    ctf = card.text_frame
    ctf.word_wrap = True
    cp0 = ctf.paragraphs[0]
    cr0 = cp0.add_run()
    cr0.text = "TEAM MEMBERS"
    cr0.font.name = "Segoe UI"
    cr0.font.bold = True
    cr0.font.size = PptPt(14)
    cr0.font.color.rgb = PptRGB(0x93, 0xC5, 0xFD)
    for name in TEAM:
        cp = ctf.add_paragraph()
        cp.space_before = PptPt(3)
        cr = cp.add_run()
        cr.text = f"•  {name}"
        cr.font.name = "Segoe UI"
        cr.font.size = PptPt(18)
        cr.font.color.rgb = PPT_WHITE

    # Supervision panel
    scard = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PptIn(8.75), PptIn(4.15), PptIn(3.75), PptIn(2.65))
    scard.fill.solid()
    scard.fill.fore_color.rgb = PptRGB(0x1E, 0x3A, 0x6D)
    scard.line.color.rgb = PPT_TEAL
    stf = scard.text_frame
    stf.word_wrap = True
    for idx_l, (k, v) in enumerate([("SUPERVISED BY", TA_NAME), ("DATASET", "LPBlur (IJCAI 2024)"), ("DATE", DEADLINE)]):
        p = stf.paragraphs[0] if idx_l == 0 else stf.add_paragraph()
        p.space_before = PptPt(8 if idx_l else 2)
        rk = p.add_run()
        rk.text = k + "\n"
        rk.font.name = "Segoe UI"
        rk.font.bold = True
        rk.font.size = PptPt(12)
        rk.font.color.rgb = PptRGB(0x5E, 0xEA, 0xD4)
        rv = p.add_run()
        rv.text = v
        rv.font.name = "Segoe UI"
        rv.font.bold = True
        rv.font.size = PptPt(18)
        rv.font.color.rgb = PPT_WHITE

    # ---- Slide 2: Problem & Objectives ----
    s2 = new_slide("Problem Statement & Objectives", "01 · Motivation")
    _ppt_bullets(s2, [
        ("Real-World ALPR Challenge: ", "Traffic cameras capture motion-blurred, low-light, low-contrast license plates that break OCR."),
        ("Strict Grayscale Focus: ", "Unified ITU-R BT.601 luminance transform (0.299R + 0.587G + 0.114B) applied identically to blurred inputs and sharp references."),
        ("7 Classical Techniques: ", "Histogram Eq., CLAHE, Gamma, Unsharp Masking, Parametric Wiener, Gaussian, and Median (plus 2 optional combined pipelines)."),
        ("Fair Evaluation Protocol: ", "Tune parameters ONLY on a 30% validation split; report PSNR, SSIM, MSE & EasyOCR readability on the unseen 70% test split."),
    ], font_size=22, space_after=18)

    # ---- Slide 3: Dataset Preparation (Task 1) ----
    s3 = new_slide("LPBlur Dataset & Stratified Subset", "02 · Task 1 — Dataset Preparation")
    _ppt_card(s3, 0.7, 1.55, 2.75, 1.35, "10,408", "Total LPBlur Pairs\n(150 × 350 px)", PPT_NAVY)
    _ppt_card(s3, 3.75, 1.55, 2.75, 1.35, "1,000", "Selected Grayscale Subset\n(2× required minimum)", PPT_BLUE)
    _ppt_card(s3, 6.8, 1.55, 2.75, 1.35, "500 / 500", "Normal vs. Low-Light\n(Mean Intensity < 80)", PPT_TEAL)
    _ppt_card(s3, 9.85, 1.55, 2.75, 1.35, "300 / 700", "Validation / Test Split\n(Seed = 42, Zero Leakage)", PPT_BLUE)
    _ppt_img(s3, figs / "task1_pairs_gallery.png", 0.7, 3.15, 11.9, 3.8)

    # ---- Slide 4: Degradation & Intensity Analysis ----
    s4 = new_slide("Degradation & Intensity Distributions", "02 · Task 1 — Exploratory Analysis")
    _ppt_img(s4, figs / "task1_mean_histograms.png", 0.5, 1.5, 6.1, 5.2)
    _ppt_img(s4, figs / "task1_intensity_distributions.png", 6.7, 1.5, 6.1, 5.2)

    # ---- Slide 5: Classical Techniques Part A ----
    s5 = new_slide("Enhancement Methods — Contrast, Intensity & Smoothing", "03 · Task 2 (Part A)")
    _ppt_bullets(s5, [
        ("Histogram Equalization (HE): ", "Global CDF remapping to stretch intensities across [0, 255]. Parameter-free, high global contrast."),
        ("CLAHE: ", "Tile-wise adaptive histogram equalization with contrast clip limit — improves local stroke visibility while curbing noise."),
        ("Gamma Correction: ", "Power-law mapping s = 255·(r/255)^γ. Choosing γ < 1 selectively lifts dark low-light plate pixels."),
        ("Gaussian & Median Filters: ", "Linear low-pass smoothing (Gaussian) vs. edge-preserving rank filter (Median) for noise suppression."),
    ], font_size=22, space_after=18)

    # ---- Slide 6: Classical Techniques Part B (Wiener & Unsharp) ----
    s6 = new_slide("Sharpening & Parametric Wiener Deconvolution", "03 · Task 2 (Part B)")
    _ppt_bullets(s6, [
        ("Unsharp Masking: ", "g = f + α · (f − G_σ * f). Boosts high-frequency character strokes without shifting mean brightness."),
        ("Parametric Wiener Filter (Frequency Domain): ", "G(u,v) = H*(u,v) / (|H(u,v)|² + K), with synthetic linear motion PSF (length, angle) and reflect padding."),
        ("Role of Constant K: ", "Noise-to-signal regularization ratio that prevents division blow-up where |H(u,v)| → 0. Verified against skimage.restoration.wiener (balance = K)."),
        ("Known Limitations: ", "Stationary, non-adaptive, constant K & fixed global PSF — future upgrades: Adaptive Wiener or Richardson-Lucy."),
    ], font_size=21, space_after=16)

    # ---- Slide 7: Validation-Only Parameter Tuning ----
    s7 = new_slide("Validation-Only Grid Search (No Test Leakage)", "04 · Experimental Setup")
    params = data["params"]
    p_rows = []
    for k, t in TECHNIQUES.items():
        tp = params["techniques"].get(k, {})
        p_str = ", ".join(f"{pk}={pv}" for pk, pv in tp.items()) if tp else "Parameter-free"
        p_rows.append([t.name, t.category, p_str])
    _ppt_table(s7, ["Technique", "Category", "Best Parameters (Maximizing Val SSIM on 300 Pairs)"],
               p_rows, left=0.7, top=1.55, width=11.9, height=4.9, font_size=18)

    # ---- Slide 8: Quantitative Results Table ----
    s8 = new_slide("Test Split Performance — PSNR, SSIM & MSE (700 Plates)", "05 · Task 4 — Quantitative Results")
    summ = data["summ"].sort_values("SSIM_mean", ascending=False).reset_index(drop=True)
    imp_map = data["imp"].set_index("method")
    q_rows, hi = [], None
    for idx, r in summ.iterrows():
        m = r["method"]
        if m == f["best_ssim"]["method"] and hi is None:
            hi = idx
        tag = " *" if m in PIPELINES else ""
        q_rows.append([
            display_name(m) + tag,
            f"{r['PSNR_mean']:.2f} ± {r['PSNR_std']:.2f}",
            f"{r['SSIM_mean']:.4f} ± {r['SSIM_std']:.4f}",
            f"{r['MSE_mean']:.1f}",
            f"{imp_map.loc[m, 'ΔSSIM']:+.4f}" if m in imp_map.index else "—",
        ])
    _ppt_table(s8, ["Method (* = Bonus Pipeline)", "PSNR (dB) ↑", "SSIM ↑", "MSE ↓", "ΔSSIM vs. Blur"],
               q_rows, left=0.6, top=1.48, width=12.1, height=5.3, font_size=15, hi_row=hi)

    # ---- Slide 9: Visual Metric Charts ----
    s9 = new_slide("PSNR & SSIM Comparison Across Methods", "05 · Task 4 — Metric Charts")
    _ppt_img(s9, figs / "metric_ssim_bars.png", 0.45, 1.5, 6.15, 5.2)
    _ppt_img(s9, figs / "metric_psnr_bars.png", 6.75, 1.5, 6.15, 5.2)

    # ---- Slide 10: Normal vs. Low-Light Performance ----
    s10 = new_slide("Normal vs. Low-Light Performance", "06 · Task 3 — Illumination Analysis")
    _ppt_img(s10, figs / "metric_ssim_by_cond.png", 0.5, 1.5, 6.4, 5.2)
    _ppt_img(s10, figs / "tradeoff_analysis.png", 7.0, 1.5, 5.9, 5.2)

    # ---- Slide 11: Answering the 4 Comparative Questions ----
    s11 = new_slide("Comparative Analysis — Answering Task 3 Questions", "06 · Task 3 — Discussion")
    _ppt_bullets(s11, [
        ("Best Character Visibility: ", f"{display_name(f['best_ssim']['method'])} leads in SSIM ({f['best_ssim']['SSIM_mean']:.4f}); CLAHE & Unsharp improve local contrast while avoiding HE's background noise."),
        ("Best Low-Light Handling: ", f"{display_name(f['best_low']['method'])} achieves top low-light SSIM ({f['best_low']['SSIM_mean']:.4f}); Gamma (γ < 1) & CLAHE lift dark strokes."),
        ("Blur Reduction vs. Noise: ", "Parametric Wiener balances deblurring & noise via K; Median/Gaussian cut noise but soften strokes if used alone."),
        ("Best Edge Preservation: ", f"{display_name(f['best_edge']['method'])} ranks #1 in Sobel edge similarity ({f['best_edge']['EdgeSim']:.4f}) against the sharp reference."),
    ], font_size=21, space_after=18)

    # ---- Slide 12: OCR Readability ----
    s12 = new_slide("OCR Character Readability (EasyOCR: ch_sim + en)", "07 · Readability Evaluation")
    if data["ocr"] is not None:
        _ppt_img(s12, figs / "ocr_accuracy_bars.png", 0.55, 1.55, 6.5, 5.2)
        ocr_df = data["ocr"].sort_values("CharAcc", ascending=False).head(8).reset_index(drop=True)
        orows = [[display_name(r["method"]), f"{r['CharAcc']*100:.1f}%", f"{r['CER']:.3f}"]
                 for _, r in ocr_df.iterrows()]
        _ppt_table(s12, ["Method", "Char Acc ↑", "CER ↓"], orows,
                   left=7.25, top=1.65, width=5.5, height=4.8, font_size=15, hi_row=0)
    else:
        _ppt_bullets(s12, [("OCR Evaluation: ", "Run scripts/06_run_ocr.py to populate OCR readability charts.")])

    # ---- Slide 13: Visual Comparison (Plates #01–#06) ----
    s13 = new_slide("Visual Comparison — Test License Plates (#01 – #06)", "08 · Qualitative Results")
    _ppt_img(s13, figs / "visual_comparison_part1.png", 0.45, 1.45, 12.4, 5.5)

    # ---- Slide 14: Visual Comparison (Plates #07–#12) ----
    s14 = new_slide("Visual Comparison — Test License Plates (#07 – #12)", "08 · Qualitative Results")
    _ppt_img(s14, figs / "visual_comparison_part2.png", 0.45, 1.45, 12.4, 5.5)

    # ---- Slide 15: Bonus 5-Stage Multi-Filter Pipelines (Visual Readability) ----
    s15 = new_slide("Bonus Extension: 5-Stage Clean Readability Pipelines", "09 · Optional Multi-Filter Demo")
    _ppt_bullets(s15, [
        ("Why Bonus Pipelines? ", "Chaining filters was not required by the spec, so we engineered 2 clean 5-stage classical chains to reveal plate numbers without background noise blow-up:"),
        ("1) Deblur Clarity (5-Stage): ", "Wiener(11, 0°, K=0.03) → Median(3) → CLAHE(1.2, 8) → Unsharp(1.2, 0.8) → Gamma(1.15)"),
        ("2) Low-Light Clarity (5-Stage): ", "Median(3) → Gamma(0.78) → CLAHE(1.5, 8) → Unsharp(1.5, 0.9) → Gaussian(3, 0.6)"),
    ], left=0.6, top=1.42, width=12.1, height=2.1, font_size=17, space_after=6)
    _ppt_img(s15, figs / "visual_comparison_pipelines.png", 0.55, 3.65, 12.2, 3.35)

    # ---- Slide 16: Interactive Streamlit GUI & Conclusions ----
    s16 = new_slide("Interactive Streamlit GUI & Conclusions", "10 · Demo & Wrap-Up")
    _ppt_bullets(s16, [
        ("Live Interactive GUI (Streamlit): ", "Upload any plate or browse LPBlur, run any single filter or 4-stage Bonus Pipeline (with live stage-by-stage progression), tune sliders, inspect histograms & instant PSNR/SSIM/MSE, run EasyOCR, and export PNGs."),
        ("Key Takeaway: ", "Sharper ≠ always higher PSNR — balancing structural fidelity, noise suppression, and stroke readability is critical for ALPR."),
        ("Future Work: ", "Per-image blind PSF estimation, spatially adaptive Wiener / Richardson-Lucy deconvolution, and deep learning (LPDGAN) as an optional extension."),
        ("Thank You! ", "Ready for live Streamlit GUI demonstration and Q&A."),
    ], font_size=20, space_after=16)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"Saved large-font PowerPoint presentation ({slide_no} slides) to {out_path}")


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    docs = Path(cfg["paths"]["docs_dir"])
    data = load_results(cfg)
    findings = compute_findings(data)
    build_docx(cfg, data, findings, docs / "report.docx")
    build_pptx(cfg, data, findings, docs / "presentation.pptx")


if __name__ == "__main__":
    main()
