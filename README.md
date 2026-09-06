# ECG Anomaly Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)]()
[![Status](https://img.shields.io/badge/phase-1%20foundation-orange.svg)]()

An end-to-end ECG signal processing and anomaly detection research prototype combining Digital Signal Processing (DSP), feature engineering, machine learning, and interactive visualization.

---

> [!IMPORTANT]
> **Non-Diagnostic Research Disclaimer**  
> This software is strictly an engineering and scientific research prototype designed for educational demonstration and digital signal processing exploration. It is **not** certified as a medical device and must **never** be used for clinical diagnosis, patient monitoring, or treatment decision-making.

---

## 1. Project Purpose

Most applied machine learning projects on physiological data operate on pre-extracted tabular CSVs, skipping the most critical phase of biomedical engineering: **the Digital Signal Processing (DSP) pipeline**.

This system implements the complete cardiac cycle pipeline:
$$\text{Raw ECG} \longrightarrow \text{Filtering} \longrightarrow \text{R-Peak Detection} \longrightarrow \text{Beat Segmentation} \longrightarrow \text{Feature Extraction} \longrightarrow \text{ML Classification} \longrightarrow \text{Interactive Visualization}$$

Key design highlights:
* **Single Source of Truth (`ecg_pipeline`):** Core signal processing and feature calculation logic is centralized in a shared Python package used identically by both Google Colab (training) and FastAPI (serving).
* **Leakage-Free Evaluation:** Avoids naive random beat splitting by enforcing an inter-patient (record-independent) protocol on the MIT-BIH Arrhythmia Dataset.
* **Classical ML First:** Prioritizes interpretable, low-latency tree-based models before exploring deep learning.
* **Stateless & Lightweight:** Simple REST API and modern React visualizer without unnecessary infrastructure.

---

## 2. High-Level Architecture

The project intentionally separates the heavy research environment from the lightweight serving environment:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│              GOOGLE COLAB (Research & Heavy Training)                   │
│  PhysioNet MIT-BIH ──► ecg_pipeline ──► Inter-Patient Split ──► Export │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Artifacts (< 5 MB)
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
│   └── models/                        # Serialized model artifacts (< 5 MB)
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
│   ├── decisions.md                   # Approved architecture decisions (AD-01 to AD-09)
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
git clone https://github.com/<your-username>/ecg-anomaly-detection.git
cd ecg-anomaly-detection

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

## 5. Current Implementation Phase

| Phase | Description | Status |
|---|---|---|
| **Phase 1: Project Foundation** | Repository structure, shared package setup, generic validation, abstract research interfaces, test suite, and documentation. | **COMPLETE** |
| **Phase 2: Dataset Exploration** | MIT-BIH data inspection, label distribution analysis, and inter-patient split definition in Google Colab. | *Next* |
| **Phase 3: DSP Implementation** | Zero-phase bandpass filtering and R-peak detection benchmarking. | *Pending* |
| **Phase 4: Feature Engineering** | Candidate feature extraction, correlation analysis, and feature schema locking. | *Pending* |
| **Phase 5: Baseline ML Training** | Random forest training, inter-patient benchmark, and artifact export. | *Pending* |
| **Phase 6: Backend Service** | FastAPI endpoints (`/analyze`, `/health`) and artifact schema verification. | *Pending* |
| **Phase 7: Frontend Visualizer** | React waveform viewer with anomaly highlighting and feature explanations. | *Pending* |
| **Phase 8: End-to-End Verification** | Integration tests, latency benchmarks, and final documentation. | *Pending* |
