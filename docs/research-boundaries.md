# Research Boundaries Specification

This document defines the strict boundary between **Frozen Architecture Decisions** and **Configurable Experimental Decisions** in the ECG Anomaly Detection system.

---

## Core Principle

* **Architecture defines HOW the system works:** The contracts, abstract interfaces, data schemas, API routes, and validation barriers. These are **frozen** and must remain stable.
* **Experiments determine WHICH algorithms and parameters perform best:** The numerical filter cutoffs, specific peak-finding algorithms, feature extraction mathematics, and label mappings. These are **configurable research variables** determined by empirical evidence on real ECG data.

---

## Separation Matrix

| Category | Frozen Architecture (Stable) | Configurable Research (Experimental) |
|---|---|---|
| **Package Structure** | `ecg_pipeline` as single shared library across Colab and FastAPI. | Internal implementations of specific candidate extractors or peak finders. |
| **Data Flow** | Ingest $\to$ Validate $\to$ Filter $\to$ Detect Peaks $\to$ Segment $\to$ Extract Features $\to$ Predict. | Numerical filter cutoff frequencies ($f_{low}, f_{high}$), filter order, and window boundaries. |
| **R-Peak Detection** | `BaseRPeakDetector` abstract strategy interface. | Specific detector algorithms (e.g. adaptive threshold vs. Pan-Tompkins vs. SciPy find_peaks). |
| **Feature Extraction** | `BaseFeatureExtractor` abstract interface; schema hashing; order enforcement. | Active feature names, candidate feature pool, feature selection, and final feature count. |
| **Evaluation Strategy** | Inter-patient record-independent partitioning protocol (leakage prevention). | Target classification task (e.g. Normal vs. PVC vs. Multi-class AAMI). |
| **Model Serving** | Stateless FastAPI REST service; startup integrity checksum validation. | Classifier algorithm selection (Random Forest vs. Gradient Boosting) and hyperparameters. |
| **System Language** | Non-diagnostic research prototype terminology and disclaimer. | Interpretation of feature importance weights in signal context. |

---

## Feature Development Lifecycle

No feature set is hardcoded into the production schema. Features must progress through an evidence-based lifecycle:

```text
Candidate Feature Extractors (in ecg_pipeline/features/)
       │
       ▼
Feature Registry & Experiment Configuration (in colab/configs/)
       │
       ▼
Empirical Evaluation on MIT-BIH (Train on DS1, Evaluate on DS2)
       │
       ▼
Feature Selection & Pruning (Permutation Importance, Collinearity Check)
       │
       ▼
Approved Production Feature Schema (Exported to feature_schema.json)
       │
       ▼
Model Artifact Packaging (Schema hash embedded in metadata.json)
       │
       ▼
Inference Validation (FastAPI verifies active pipeline matches schema hash)
```

---

## DSP Development Lifecycle

DSP parameters must be tuned based on empirical signal quality and peak-matching metrics:

```text
Candidate DSP Parameters (Defaults in config.py)
       │
       ▼
Signal Filtering Experiments (Evaluate powerline 50/60 Hz and baseline drift removal)
       │
       ▼
R-Peak Detection Benchmark (Sensitivity & Positive Predictivity against PhysioNet .atr)
       │
       ▼
Beat Segmentation Validation (Ensure QRS and T-wave capture without truncation)
       │
       ▼
Frozen Pipeline Configuration (Exported to dsp_config.json)
```
