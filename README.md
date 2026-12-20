# Grayscale License Plate Image Enhancement (LPBlur Dataset)

Classical grayscale image enhancement and restoration study on the **LPBlur** (License Plate Blur) dataset, evaluating 7 classical enhancement techniques (plus 2 optional combined pipelines) using **PSNR**, **SSIM**, **MSE**, and **EasyOCR** character readability, with an interactive **Streamlit GUI**.

**Team Members**
- Mohamed Saleh Hemeda
- Mohamed Sayed Abdelrazek
- Mohamed Saeed Hussein
- Mohamed Tamer Saad
- Mohamed Rafat Mohamed

**Teaching Assistant:** Eng. Gehad Mansour

---

## Project Structure

```text
image/
├── config.yaml                  # Paths, fixed seed (42), split ratios, parameter grids
├── requirements.txt             # Python dependencies
├── README.md
├── data/
│   ├── raw/                     # Downloaded & extracted LPBlur dataset
│   └── subset/                  # 1,000 grayscale pairs split into val (30%) / test (70%)
├── src/lpe/
│   ├── config.py                # YAML loader & directory helpers
│   ├── data/                    # Pairing, illumination stratification, ITU-R BT.601 grayscale
│   ├── enhancement/             # HE, CLAHE, Gamma, Unsharp, Parametric Wiener, Gaussian, Median + Pipelines
│   ├── metrics/                 # PSNR, SSIM, MSE + Task 3 diagnostics (EdgeSim, Noise, Sharpness)
│   ├── ocr/                     # EasyOCR (ch_sim + en) wrapper, CER, Character Accuracy
│   ├── evaluation/              # Validation-only grid search + Test-split batch evaluation
│   └── visualization/           # Publication-quality plots, histograms & 12-plate comparison grids
├── scripts/
│   ├── 01_download_dataset.py   # Download LPBlur from Google Drive & extract
│   ├── 02_prepare_subset.py     # Task 1: 1,000 stratified grayscale pairs (val / test)
│   ├── 03_analyze_dataset.py    # Task 1: Degradation & intensity distribution analysis
│   ├── 04_tune_parameters.py    # Validation-only SSIM grid search (test untouched)
│   ├── 05_evaluate.py           # Tasks 3 & 4: Full test-split PSNR / SSIM / MSE + diagnostics
│   ├── 06_run_ocr.py            # EasyOCR readability before vs. after enhancement
│   ├── 07_make_figures.py       # 12 visual comparison examples & summary figures
│   └── 08_build_docs.py         # Auto-generate modern DOCX report & large-font PPTX slides
├── notebooks/
│   └── analysis.ipynb           # End-to-end exploratory & results notebook
├── app/
│   └── streamlit_app.py         # Interactive GUI (Live Lab, All-Methods Grid, Dashboard)
├── tests/
│   └── test_sanity.py           # Unit tests & Wiener FFT vs. scikit-image cross-check
├── results/
│   ├── figures/                 # All generated plots & 12 visual examples
│   ├── tables/                  # CSV performance tables (overall, per-condition, OCR)
│   └── params/best_params.json  # Frozen validation-tuned parameters
└── docs/
    ├── report.docx              # Modern-styled final project report
    ├── presentation.pptx        # Presentation deck with large, clear typography
    └── team_responsibilities.md # Module & presentation division across the 5 team members
```

---

## Quick Start

### 1. Activate Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Run the Full Pipeline (Reproducible)
```powershell
python tests/test_sanity.py
python scripts/01_download_dataset.py
python scripts/02_prepare_subset.py
python scripts/03_analyze_dataset.py
python scripts/04_tune_parameters.py
python scripts/05_evaluate.py
python scripts/06_run_ocr.py
python scripts/07_make_figures.py
python scripts/08_build_docs.py
```

### 3. Launch the Interactive GUI
```powershell
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

---

## Key Project Constraints Verified
- **Mandatory Grayscale:** Identical ITU-R BT.601 luminance transform ($0.299R + 0.587G + 0.114B$) for blurred and sharp pairs.
- **7 Classical Techniques:** Histogram Equalization, CLAHE, Gamma Correction, Unsharp Masking, Parametric Wiener Deconvolution ($G = H^*/(|H|^2 + K)$ with linear motion PSF), Gaussian Filter, Median Filter (plus 2 optional combined pipelines reported separately).
- **No Tuning on Test Images:** Strict 30% validation (300 pairs) / 70% test (700 pairs) split with fixed random seed `42`.
- **Full Quantitative & Readability Evaluation:** PSNR, SSIM, MSE overall & per lighting condition (`normal` vs. `low_light`), plus EasyOCR Character Accuracy / CER and 12 visual plate examples.
