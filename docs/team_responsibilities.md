# Team Responsibilities & Discussion Division

**Project:** Grayscale License Plate Image Enhancement for Improved Character Recognition (LPBlur Dataset)  
**Teaching Assistant:** Eng. Gehad Mansour  
**Submission / Discussion Date:** 27/12/2026  

---

## Team Members & Module Ownership

| # | Student Name | Owned Code Modules & Scripts | Project Tasks | Presentation & Defense Focus |
|---|---|---|---|---|
| 1 | **Mohamed Saleh Hemeda** | `src/lpe/data/` (`dataset.py`, `grayscale.py`), `config.yaml`, `scripts/01_download_dataset.py`, `scripts/02_prepare_subset.py`, `scripts/03_analyze_dataset.py` | **Task 1: Dataset Preparation & Exploratory Analysis** — LPBlur pairing, stratified subset (1,000 pairs across illumination regimes), unified ITU-R BT.601 grayscale conversion, intensity/histogram & degradation analysis | Slides 1–4: Problem statement, ALPR motivation, LPBlur dataset structure, grayscale conversion consistency, degradation & histogram distributions |
| 2 | **Mohamed Sayed Abdelrazek** | `src/lpe/enhancement/histogram.py`, `intensity.py`, `smoothing.py` (HE, CLAHE, Gamma, Gaussian, Median) | **Task 2 (Part A): Point, Histogram & Spatial Filtering** — Mathematical formulation and implementation of Histogram Equalization, CLAHE, Gamma Correction, Gaussian, and Median filters | Slides 5–6: Contrast enhancement (global CDF vs. tile-based clip-limited CLAHE), power-law Gamma for low light, linear vs. non-linear noise smoothing |
| 3 | **Mohamed Saeed Hussein** | `src/lpe/enhancement/sharpening.py`, `restoration.py`, `registry.py` (Unsharp Masking, Parametric Wiener Deconvolution + Motion PSF, 2 Bonus 4-Stage Readability Pipelines), `tests/test_sanity.py` | **Task 2 (Part B): Sharpening, Frequency-Domain Restoration & Bonus Readability Pipelines** — Unsharp Masking, linear motion PSF construction, parametric Wiener filter $G = H^*/(|H|^2 + K)$ via FFT, cross-check vs. `skimage.restoration.wiener`, plus two 4-stage visual readability pipelines (`Deblur Clarity` & `Low-Light Clarity`) | Slides 6 & 15: Frequency-domain motion deblurring, role of PSF (length, angle) and regularization constant $K$, Wiener assumptions & limitations, plus the 2 optional 4-stage readability pipelines |
| 4 | **Mohamed Tamer Saad** | `src/lpe/metrics/` (`quality.py`, `diagnostics.py`), `src/lpe/evaluation/` (`tuning.py`, `runner.py`), `scripts/04_tune_parameters.py`, `scripts/05_evaluate.py` | **Task 3 & Task 4: Validation Grid Search & Quantitative Evaluation** — Strict val/test isolation (no tuning on test), SSIM-maximizing grid search, PSNR/SSIM/MSE computation, edge/noise/sharpness diagnostics & lighting breakdown | Slides 7–11: Experimental protocol (30% val / 70% test), tuned hyperparameters, PSNR/SSIM/MSE tables, normal vs. low-light analysis, answering the 4 comparative questions |
| 5 | **Mohamed Rafat Nagib** | `src/lpe/ocr/` (`reader.py`), `src/lpe/visualization/` (`plots.py`), `app/streamlit_app.py`, `scripts/06_run_ocr.py`, `scripts/07_make_figures.py`, `scripts/08_build_docs.py`, `notebooks/analysis.ipynb` | **OCR Readability, Visual Comparisons & Interactive GUI** — EasyOCR (`ch_sim` + `en`) CER/Character Accuracy pipeline, 12-plate visual comparison grids, Streamlit interactive GUI (with stage-by-stage bonus progression), report & slide automation | Slides 12–16: OCR character readability before/after, 12 visual plate examples, live Streamlit GUI demonstration (including uploading a plate & running the 4-stage bonus pipelines), conclusions & Future Work (LPDGAN / deep learning) |

---

## Quick Q&A Prep Guide for Tomorrow's Discussion

1. **Why is grayscale conversion mandatory and identical for blurred & sharp?** *(Mohamed Saleh)*  
   Using the exact same ITU-R BT.601 luminance weights ($Y = 0.299R + 0.587G + 0.114B$) for both blurred inputs and sharp references guarantees that full-reference metrics (PSNR/SSIM/MSE) measure actual blur/contrast restoration rather than color-channel conversion discrepancies.
2. **Why does CLAHE usually outperform Global Histogram Equalization?** *(Mohamed Sayed)*  
   Global HE stretches the entire image histogram at once, over-amplifying dark background noise and washing out plate strokes. CLAHE operates on local tiles and clips histogram peaks (`clip_limit`), improving local character-to-background contrast without excessive noise blow-up.
3. **What exact Wiener filter did we implement, and what are its limitations?** *(Mohamed Saeed)*  
   A stationary, linear, non-iterative **parametric Wiener deconvolution** filter in the frequency domain: $G(u,v) = H^*(u,v) / (|H(u,v)|^2 + K)$, using a synthetic line motion-blur PSF (length, angle) and a constant noise-to-signal ratio $K$ (cross-checked with `skimage.restoration.wiener` where `balance = K`). Key limitations: constant $K$ across all frequencies (no per-image noise power spectrum estimation), fixed global PSF (whereas real plates have varying motion lengths/angles), and no spatial adaptation; improvements include adaptive Wiener filtering, blind PSF estimation, or iterative Richardson-Lucy deconvolution.
4. **How did we guarantee no tuning on test images?** *(Mohamed Tamer)*  
   The 1,000-pair stratified subset is split with fixed seed (`42`) into 300 validation pairs (30%) and 700 test pairs (70%). `04_tune_parameters.py` only reads `data/subset/val/` and freezes optimal parameters into `results/params/best_params.json`. `05_evaluate.py` and `06_run_ocr.py` only read `data/subset/test/`.
5. **Why can a method have higher visual sharpness/contrast yet lower PSNR?** *(Mohamed Tamer & Mohamed Rafat)*  
   PSNR/MSE penalize global intensity shifts (e.g., HE or Gamma shifting mean brightness away from the reference) and ringing/amplified noise, even when strokes look crisper to the human eye or OCR. That is why evaluating **PSNR + SSIM + MSE + OCR Character Accuracy + visual inspection** together is essential.
