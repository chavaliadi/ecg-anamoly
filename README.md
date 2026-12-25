# ECG Anomaly Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-155%20passing-brightgreen.svg)]()
[![Status](https://img.shields.io/badge/phase-3%20code%20done-orange.svg)]()

An end-to-end ECG signal processing and anomaly detection research prototype being developed in phases. The project combines Digital Signal Processing (DSP), feature engineering, machine learning, and interactive visualization.

---

> [!IMPORTANT]
> **Non-Diagnostic Research Disclaimer**  
> This software is strictly an engineering and scientific research prototype designed for educational demonstration and digital signal processing exploration. It is **not** certified as a medical device and must **never** be used for clinical diagnosis, patient monitoring, or treatment decision-making.

---

## 1. Project Purpose

Most applied machine learning projects on physiological data operate on pre-extracted tabular CSVs, skipping the most critical phase of biomedical engineering: **the Digital Signal Processing (DSP) pipeline**.

The system is being engineered around the following intended end-to-end pipeline:

$$\text{Raw ECG} \longrightarrow \text{Signal Preprocessing} \longrightarrow \text{R-Peak Detection} \longrightarrow \text{Beat Segmentation} \longrightarrow \text{Feature Extraction} \longrightarrow \text{ML Classification} \longrightarrow \text{Interactive Visualization}$$

Key architectural principles:
* **Single Source of Truth (`ecg_pipeline`):** Core signal processing and feature calculation logic is centralized in a shared Python package used identically by both Google Colab (training) and FastAPI (serving).
* **Leakage-Aware Evaluation:** Designed around record- and patient-independent evaluation principles to prevent information leakage from naive random beat splitting, with protocols validated empirically during dataset exploration.
* **Classical ML First:** Prioritizes interpretable, lightweight classical ML models (such as Random Forest) as baseline candidates before exploring complex deep learning.
* **Stateless & Lightweight:** Simple REST API and modern React visualizer without unnecessary infrastructure.

---

## 2. High-Level Architecture

The project intentionally separates the heavy research environment from the lightweight serving environment:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│              GOOGLE COLAB (Research & Heavy Training)                   │
│  PhysioNet MIT-BIH ──► ecg_pipeline ──► Inter-Patient Split ──► Export │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Serialized Model Artifacts
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│           LOCAL REPOSITORY (Serving, Testing & Visualization)           │
│  FastAPI Backend ──► ecg_pipeline ──► Model Artifact ──► React Dashboard│
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Repository Structure

```text
ecg-anomaly-detection/
├── ecg_pipeline/                      # Core shared signal processing library
│   ├── __init__.py
│   ├── config.py                      # Signal limits & pipeline configuration
│   ├── dsp/
│   │   ├── __init__.py
│   │   └── base.py                    # BaseRPeakDetector abstract interface
│   ├── features/
│   │   ├── __init__.py
│   │   └── base.py                    # BaseFeatureExtractor abstract interface
│   └── utils/
│       ├── __init__.py
│       ├── io.py                      # Generic CSV and array ingestion
│       └── validation.py              # Generic numerical and duration validation
│
├── colab/                             # Cloud research & training workspace
│   ├── README.md                      # Instructions & notebook progression
│   ├── configs/                       # Experiment configuration files
│   ├── experiments/                   # Experiment evaluation outputs
│   └── notebooks/                     # Exploratory & training notebooks
│
├── backend/                           # FastAPI inference service
│   └── models/                        # Serialized model artifacts
│
├── frontend/                          # React + Vite visualizer dashboard
├── samples/                           # Standalone sample recordings for demo
│
├── tests/                             # Automated test suite (pytest)
│   ├── conftest.py                    # Shared synthetic signal fixtures
│   ├── test_interfaces.py             # Abstract research interface tests
│   ├── test_io.py                     # Signal input/output tests
│   └── test_validation.py             # Signal & sampling rate validation tests
│
├── docs/                              # System documentation
│   ├── architecture.md                # Frozen system architecture
│   ├── decisions.md                   # Approved architecture decisions (AD-01 to AD-12)
│   └── research-boundaries.md         # Separation of architecture vs. research
│
├── pyproject.toml                     # Package definition for ecg_pipeline
└── README.md
```

---

## 4. Development Setup

### Prerequisites
* Python 3.10 or higher
* Node.js 18+ (for frontend development in later phases)

### Local Python Environment
```bash
# 1. Clone the repository
git clone https://github.com/chavaliadi/ecg-anamoly.git
cd ecg-anamoly

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install ecg_pipeline in editable mode with development dependencies
pip install -e ".[dev]"

# 4. Verify installation
python -c "import ecg_pipeline; print(ecg_pipeline.__version__)"

# 5. Run the test suite
pytest
```

---

## 5. Implementation Roadmap & Current Status

| Phase | Description | Status |
|---|---|---|
| **Phase 1: Project Foundation** | Repository structure, installable `ecg_pipeline` package, generic validation, safe CSV/array ingestion, abstract research interfaces, automated test suite, and documentation. | **COMPLETE** |
| **Phase 2: Dataset Exploration** | MIT-BIH dataset inspection, AAMI label mapping, inter-patient splits, concentration analysis, baselines, and second-DB decision (`INCART` primary, `SVDB` secondary). | **COMPLETE** |
| **Phase 3: DSP Preprocessing & Peak Detection** | Zero-phase bandpass filter, `FindPeaksDetector`, `PanTompkinsDetector`, peak-matching metrics, beat segmentation, `DspConfig`, and Colab benchmark notebook. | *Code done, benchmark pending* |
| **Phase 4: Feature Engineering** | Candidate feature extraction (temporal, morphological, spectral), feature correlation analysis, and feature schema locking. | *Pending* |
| **Phase 5: Baseline Classical ML** | Baseline classical ML training, inter-patient benchmark evaluation, and artifact export. | *Pending* |
| **Phase 6: Backend Service** | Stateless FastAPI endpoints (`/analyze`, `/health`) with startup artifact schema verification. | *Pending* |
| **Phase 7: Frontend Visualizer** | React waveform viewer with detected anomaly highlighting and feature explanations. | *Pending* |
| **Phase 8: End-to-End Verification** | System integration testing, latency verification, and final documentation. | *Pending* |

### Current Status Summary

* **Currently Implemented (Phases 1–2 complete; Phase 3 code done):**
  * Core repository skeleton with clear environment boundaries
  * Installable `ecg_pipeline` package (`pyproject.toml`, `[dev]` and `[research]` extras)
  * Scale-invariant signal and sampling rate validation (`ecg_pipeline.utils.validation`, serving 600 s cap isolated from research defaults)
  * Safe, unambiguous CSV and array ingestion (`ecg_pipeline.utils.io`)
  * Inter-patient MIT-BIH splits (`ecg_pipeline.data.splits`), AAMI EC57 symbol mapping (`ecg_pipeline.data.aami`), lazy `wfdb` loader (`ecg_pipeline.data.mitdb`)
  * Pure Python/NumPy evaluation metrics (`ecg_pipeline.eval.metrics`), naive RR-threshold baseline (`ecg_pipeline.eval.baselines`), and peak-matching metrics (`ecg_pipeline.eval.peaks`)
  * Zero-phase Butterworth bandpass filter (`ecg_pipeline.dsp.filters`), `FindPeaksDetector` and `PanTompkinsDetector` (`ecg_pipeline.dsp.detectors`), beat segmentation (`ecg_pipeline.dsp.segmentation`), and strict JSON `DspConfig` (`ecg_pipeline.dsp.config`)
  * Colab notebooks `01_data_exploration_and_labels.ipynb` and `02_dsp_and_peak_detection_benchmark.ipynb`
  * 155 unit and contract tests passing
  * System architecture, decision log (AD-01 to AD-12), and research-boundary documentation (`docs/`)

* **Pending / Deferred to Future Phases:**
  * Executing the Phase 3 Colab benchmark notebook (`02_dsp_and_peak_detection_benchmark.ipynb`) on MIT-BIH
  * Feature extraction and schema locking (Phase 4)
  * Classical ML training, evaluation, and artifact export (Phase 5)
  * FastAPI prediction endpoints (Phase 6)
  * React dashboard components (Phase 7)

---

## 6. Phase 2 Results & Findings

All numbers below come from [docs/decisions.md](docs/decisions.md) (**AD-12**), evaluated strictly on the inter-patient MIT-BIH **DS2** split (`49,712` beats across 22 records; paced records `102, 104, 107, 217` excluded).

### DS2 Naive Baselines (Ground-Truth Beat Positions, Untuned)

| Baseline | Accuracy | Macro-F1 (5-class) | Macro-F1 (`N/S/V/F`) | `N` F1 | `S` F1 | `V` F1 | `F` F1 | `Q` F1 (`support=7`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All-`N` majority** | `0.8903` | `0.1884` | `0.2355` | — | — | — | — | — |
| **RR-threshold** | `0.9190` | `0.3620` | `0.4525` | `0.9595` | `0.1391` | `0.7113` | `0.0` | `0.0` |

*Per AD-11/AD-12, headline metric is macro-F1 over `N/S/V/F`; 5-class macro-F1 is also reported and `Q` is flagged as statistically meaningless due to tiny support (`7` beats in DS2).*

### What Failed and Why

* **Severe `S`-class concentration in DS2:** `4` of `22` records hold `92.3%` of all `S` beats, and record `232` alone holds `75.2%` (`1,382` of `1,837`). Aggregate `S` scores therefore reflect one patient more than population generalization; per AD-12, `S` metrics are reported overall, without record `232`, and per record.
* **`F`-class is effectively one patient per split:** `DS1` record `208` accounts for `89.9%` of `F` beats and `DS2` record `213` accounts for `93.3%`, making `F` evidence single-patient-dominated in both splits.
* **RR intervals alone cannot detect `F`:** Fusion (`F`) beats combine ventricular and normal depolarization morphology and cannot be separated from RR timing alone — it is a morphology problem.

### Modeling Status

* **No deep learning yet.** Classical baselines are built first by design (**AD-05**).
* A **PyTorch 1D-CNN comparison** under the same inter-patient (`DS1`/`DS2`) protocol is **PLANNED**, not done.
