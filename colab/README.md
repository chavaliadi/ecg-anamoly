# Google Colab Research & Experimentation Workspace

This directory contains research workflows, experiment tracking configurations, and interactive notebooks for the ECG Anomaly Detection project.

> [!IMPORTANT]
> **Heavy Data Boundary:** Large raw dataset files (e.g., PhysioNet MIT-BIH recordings) and intensive model training must remain inside Google Colab and should **never** be checked into the local Git repository. Only lightweight serialized artifacts (`model.joblib`, `scaler.joblib`, `metadata.json`, `< 5 MB` total) are brought back into `backend/models/`.

---

## Notebook Progression

Experiments must follow a systematic ladder to build empirical evidence:

### `01_data_exploration_and_labels.ipynb`
* **Objective:** Connect to PhysioNet via `wfdb`, download sample records (e.g., 100, 105, 119), and visualize raw signals.
* **Outputs:** Empirical distribution of MIT-BIH annotation symbols (`N`, `V`, `S`, `F`, `Q`), class counts across DS1 (train) and DS2 (test) patient splits, and formalization of the V1 classification target.

### `02_dsp_and_peak_detection_benchmark.ipynb`
* **Objective:** Benchmark candidate digital filters and R-peak detection algorithms against physician-annotated ground-truth (`.atr`).
* **Outputs:** Sensitivity ($Se$) and Positive Predictivity ($+P$) metrics for candidate detectors; empirical validation of zero-phase filter band limits ($0.5–40\text{ Hz}$).

### `03_feature_engineering_and_selection.ipynb`
* **Objective:** Extract candidate temporal, morphological, and spectral features across segmented beats.
* **Outputs:** Feature correlation matrices, permutation importance analysis, and export of the approved `feature_schema.json`.

### `04_model_training_and_export.ipynb`
* **Objective:** Train classical baseline model (Random Forest) under strict inter-patient evaluation protocol (DS1 train, DS2 test).
* **Outputs:** Benchmark against naive rule-based baseline; export of `model.joblib`, `scaler.joblib`, and `metadata.json` with SHA-256 schema hashes.

---

## Shared Package Integration in Colab

To ensure the training notebook uses the exact same signal processing code as the local backend, install the repository package directly inside Colab:

```bash
# In Colab notebook setup cell:
!git clone https://github.com/<your-username>/ecg-anomaly-detection.git
%cd ecg-anomaly-detection
!pip install -e .
```
