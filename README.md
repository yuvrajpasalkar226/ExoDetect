# ExoDetect

**ExoDetect** is an end-to-end exoplanet transit discovery and vetting system built from scratch in PyTorch. Given only a NASA Kepler/TESS star identifier (or a raw `time, flux` light-curve CSV), ExoDetect runs a blind Box Least Squares (BLS) period search, vets the discovered signal using a custom **23.83M-parameter Multimodal 1D ResNet + Physics MLP**, and estimates the orbiting body's physical radius from transit geometry.
<p align="center">
  <img src="assets/app_preview.png" alt="ExoDetect Dark-Mode Discovery Workspace" width="95%"/>
</p>

---

## Key Results (Unseen Test Set)

All models were trained from scratch (Kaiming initialization, zero pretrained weights) and evaluated on a strictly held-out test set grouped by host star (`kepid`) so **zero stars overlap** between Train, Validation, and Test splits.

| Metric (Unseen Test Set) | ExoDetect v1 (Light Curve Only) | ExoDetect v2 (Multimodal + Scaled Data) | Delta |
| :--- | :---: | :---: | :---: |
| **Dataset Size** | 261 signals (236 stars) | **897 signals (812 stars)** | +3.4x |
| **Test Split** | 39 signals (36 stars) | **137 signals (122 stars)** | +3.5x |
| **Accuracy** | 69.2% | **86.1%** | **+16.9%** |
| **Precision** | 0.500 | **0.804** | **+0.304** |
| **Recall** | 0.750 | **0.849** | **+0.099** |
| **F1 Score** | 0.600 | **0.826** | **+0.226** |
| **ROC-AUC** | 0.833 | **0.943** | **+0.110** |

*Decision threshold (`0.72`) was selected strictly on the Validation set (`Val Acc: 88.0%`, `Val ROC-AUC: 0.930`) before touching the locked Test set.*

### Blind Discovery Verification: Kepler-4b (`KIC 11853905`)
Running ExoDetect v2 completely blind (providing only the star ID, with no orbital period or radius hints):

| Parameter | ExoDetect v2 (Blind Scan) | NASA Published (Kepler-4b) |
| :--- | :---: | :---: |
| **Verdict** | Potential Exoplanet Candidate (`93.2%`, SNR `84.1`) | Confirmed Exoplanet |
| **Orbital Period** | 3.21 days | 3.2135 days |
| **Radius Ratio ($R_p / R_\star$)** | 0.0253 | 0.0247 |
| **Estimated Planet Radius** | 4.23 $R_\oplus$ (0.38 $R_J$) | 3.99 ± 0.21 $R_\oplus$ |
| **Size Category** | Neptune-sized | Neptune-sized |

---

## Architecture

Normalizing light-curve dips to `[-1, 0]` preserves transit shape (U-shaped planetary transits vs. V-shaped eclipsing binaries) but removes physical scale. **ExoDetect v2** solves this with a 3-branch multimodal architecture (`23,825,473` trainable parameters):

```text
Global Folded Light Curve [1, 201] ──► 1D ResNet (128 → 256 → 512 → 768) ──► 768-dim ──┐
Local Transit Zoom        [1,  61] ──► 1D ResNet (128 → 256 → 512)       ──► 512-dim ──┼─► Fusion MLP (1408 → 512 → 128 → 1) ─► Transit Probability
Physical Parameters       [4]      ──► Physics MLP (4 → 64 → 128)        ──► 128-dim ──┘
 (log period, duration, depth, duty cycle)
```

### 3-Stage Live Discovery Pipeline
1. **Blind Dip Search (BLS):** Downloads NASA Kepler/TESS light curves via `lightkurve` (with local FITS caching and upward-only outlier clipping so deep transits are preserved) and scans for the strongest periodic dip.
2. **Multimodal Neural Vetting + SNR Gate:** Folds the curve into Global/Local views, extracts physical transit features standardized with training-set statistics, and applies NASA Kepler's **7.1 Signal-to-Noise Ratio (SNR)** floor to reject background noise.
3. **Physics Radius Estimation:** Reads the host star radius ($R_\star$) from NASA FITS metadata and estimates planet radius via $R_p \approx R_\star \sqrt{\text{depth}}$.

---

## Evaluation Plots

<p align="center">
  <img src="assets/training_curves.png" alt="Training and Validation Curves" width="54%"/>
  <img src="assets/confusion_matrix.png" alt="Unseen Test Set Confusion Matrix" width="42%"/>
</p>

---

## Project Structure

```text
ExoDetect/
├── app.py                    # Dark-mode Streamlit discovery workspace
├── requirements.txt          # Python dependencies
├── assets/                   # Evaluation plots for documentation
└── src/
    ├── download_catalog.py   # Fetches labeled NASA Kepler KOI catalog
    ├── preprocess_data.py    # Parallel light-curve download, detrending & dual-view folding
    ├── dataset.py            # Star-grouped splits, augmentation & train-only physics scaling
    ├── model.py              # 23.83M-parameter Multimodal 1D ResNet + Physics MLP
    ├── train.py              # Mixed-precision (AMP) PyTorch training + validation threshold tuning
    ├── evaluate.py           # Locked unseen test-set evaluation & error analysis
    └── discover.py           # CLI blind BLS scanner, SNR filter & radius estimator
```

---

## Quickstart

### 1. Setup Environment
```bash
git clone [https://github.com/](https://github.com/)<yuvrajpasalkar226>/ExoDetect.git
cd ExoDetect
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Build Dataset & Train From Scratch
```bash
python src/download_catalog.py
python src/preprocess_data.py --max-stars 1800 --workers 6
python src/train.py --epochs 45 --batch-size 32
python src/evaluate.py
```

### 3. Run the Interactive Web App or CLI Scanner
```bash
# Launch the dark-mode web workspace
streamlit run app.py

# Or run a blind scan directly from the terminal
python src/discover.py --star "KIC 11853905"
```

---

## Scientific Scope & Limitations

* **Candidate triage, not official confirmation:** ExoDetect flags *potential* exoplanet candidates from 1D photometry. Official planet confirmation always requires independent follow-up (e.g., radial velocity measurements, high-resolution imaging, and centroid vetting).
* **1D photometry limits:** Some blended eclipsing binaries closely mimic planetary transits in 1D starlight alone. Production NASA pipelines (such as ExoMiner) additionally incorporate 2D pixel-level difference images and centroid offsets.
* **Single-signal BLS search:** The current blind scanner extracts the single strongest periodic dip within the configured period window (`0.5–25 days` by default) across two Kepler quarters, so multi-planet systems and longer-period orbits require iterative masking and wider search windows.
