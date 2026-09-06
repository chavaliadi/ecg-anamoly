# System Architecture: ECG Anomaly Detection

**System Type:** Research and Engineering Prototype  
**Scope:** Offline single-lead ECG signal analysis and pattern detection  

---

## 1. High-Level Architecture

The system operates across two clearly decoupled environments linked only by versioned code and small serialized artifacts:

```text
══════════════════════════════════════════════════════════════════════════════════════════
                          OFFLINE RESEARCH ENVIRONMENT (Google Colab)
══════════════════════════════════════════════════════════════════════════════════════════
 PhysioNet MIT-BIH Arrhythmia Dataset
       │
       ▼
 Shared Python Core: `ecg_pipeline`
   ├── Signal Validation & Generic I/O
   ├── Digital Signal Processing Interfaces
   └── Modular Feature Extraction Interfaces
       │
       ▼
 Leakage-Free Inter-Patient Evaluation Protocol (AAMI DS1 / DS2)
       │
       ▼
 Trained Artifact Export:
   ├── model.joblib          (Trained classifier)
   ├── scaler.joblib         (Fitted feature scaler)
   ├── dsp_config.json       (Selected filter & peak detector settings)
   ├── feature_schema.json   (Locked feature list and types)
   └── metadata.json         (Git commit, metrics, and schema SHA-256 hash)
══════════════════════════════════════════════════════════════════════════════════════════
                                          │
                                          │ Version-Controlled Artifacts (< 5 MB)
                                          ▼
══════════════════════════════════════════════════════════════════════════════════════════
                       ONLINE SERVING ENVIRONMENT (Local Antigravity Workspace)
══════════════════════════════════════════════════════════════════════════════════════════
 FastAPI Stateless Backend
   ├── Lifespan Boot Check: Verifies active `ecg_pipeline` matches artifact schema hash
   ├── Ingests user CSV via POST /api/v1/analyze
   ├── Executes: Validate -> Filter -> Detect Peaks -> Extract Features -> Predict
   └── Returns Structured JSON (Metadata, Rhythm Summary, Flagged Beats, Waveform)
       │
       ▼ REST API / JSON
 React + Vite Visualization Dashboard
   ├── Single-lead time-series waveform display
   ├── Highlighted anomaly intervals (Reference Areas)
   ├── Chronological anomaly feed with confidence badges
   └── Global feature weights and signal analysis insights
══════════════════════════════════════════════════════════════════════════════════════════
```

---

## 2. Core Processing Pipeline Contract

```text
Raw Signal (CSV / Array + fs)
   │
   ▼
[Stage 1: Validation & Ingestion] ──► Rejects: empty, non-numeric, flatline, invalid fs
   │ Valid 1D array
   ▼
[Stage 2: Signal Preprocessing]   ──► Zero-phase bandpass filter (removes wander & high-freq noise)
   │ Clean signal
   ▼
[Stage 3: R-Peak Detection]       ──► Locates R-peaks with refractory blanking window
   │ Peak sample indices
   ▼
[Stage 4: Beat Segmentation]       ──► Slices cardiac cycle windows around each peak
   │ Beat segments
   ▼
[Stage 5: Feature Extraction]     ──► Calculates active temporal, morphological, spectral features
   │ Feature matrix (N x D)
   ▼
[Stage 6: Schema Validation]       ──► Verifies feature column count, ordering, and finite values
   │ Validated matrix
   ▼
[Stage 7: Model Scoring]          ──► Scaler transform -> Classifier predict_proba()
   │
   ▼
Prediction Output & Analysis Summary
```

---

## 3. Technology Stack & Boundaries

| Component | Technology | Rationale |
|---|---|---|
| **Core Package** | Python 3.10+, NumPy, SciPy, Pydantic | Minimal, high-performance numerical and DSP operations. |
| **Research / Training** | Google Colab, WFDB, scikit-learn | Offloads heavy computation; official PhysioNet library. |
| **Backend API** | FastAPI, Uvicorn | High-performance async REST service with native Pydantic validation. |
| **Frontend UI** | React 18, Vite | Component-based, instant HMR, responsive charting. |
| **Test Suite** | pytest | Robust parameterized unit and contract testing. |
| **Excluded Infrastructure** | Kafka, Redis, PostgreSQL, Kubernetes | Explicitly rejected for V1 under KISS principles. |
