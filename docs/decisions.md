# Approved Architecture Decisions

This document records the formally approved architecture decisions governing the ECG Anomaly Detection system.

---

## AD-01 — Shared Pipeline Core (`ecg_pipeline`)
* **Status:** APPROVED & FROZEN
* **Context:** The system requires digital signal processing and feature extraction in both the offline training environment (Google Colab) and the online serving environment (FastAPI).
* **Decision:** All signal validation, preprocessing, peak detection interfaces, beat windowing, and feature extraction code must reside in a standalone, version-controlled Python package called `ecg_pipeline`.
* **Rationale:** Copy-pasting code between notebooks and server files causes silent parameter drift and invalidates model predictions. Both environments import the exact same package.

---

## AD-02 — Two-Environment Architecture
* **Status:** APPROVED & FROZEN
* **Context:** High-volume physiological datasets (such as MIT-BIH) and compute-heavy training should not burden local developer machines.
* **Decision:** Strict environment separation:
  * **Google Colab:** Dataset exploration, DSP experiments, model training, evaluation, and benchmark logging.
  * **Local Antigravity Workspace:** Source code, backend API, frontend dashboard, test suite, and small serialized artifacts ($< 5\text{ MB}$).
* **Rationale:** Prevents storing large datasets in Git and ensures reproducible cloud training.

---

## AD-03 — Offline Analysis for V1
* **Status:** APPROVED & FROZEN
* **Context:** The system needs to analyze user-uploaded ECG recordings.
* **Decision:** V1 strictly processes discrete, complete ECG recordings (batch/offline mode). Real-time streaming protocols (WebSockets, SSE) are out of scope. Offline signal techniques such as zero-phase forward-backward filtering (`sosfiltfilt`) are permitted.
* **Rationale:** Reduces operational complexity and avoids phase distortion in R-peak detection.

---

## AD-04 — Leakage Prevention Protocol
* **Status:** APPROVED & FROZEN
* **Context:** ECG signals exhibit strong patient-specific morphological signatures. Randomly splitting individual beats between train and test sets causes massive data leakage and artificially inflated accuracy.
* **Decision:** Model evaluation must use an inter-patient (record-independent) protocol (such as the standard AAMI DS1/DS2 split). Beats from the same patient or recording must never appear in both training and test sets.
* **Rationale:** Guarantees that evaluation reflects real-world generalization to unseen individuals.

---

## AD-05 — Classical Machine Learning First
* **Status:** APPROVED & FROZEN
* **Context:** Need for rapid, explainable, lightweight inference without high computational overhead.
* **Decision:** V1 prioritizes classical tree-based models (such as Random Forest) trained on domain-engineered features. Deep learning (1D-CNN, LSTM) is deferred to future comparative research.
* **Rationale:** Classical models offer native feature importance, sub-20ms inference latency, low memory footprint, and high interpretability.

---

## AD-06 — Multiclass-Ready Pipeline Architecture
* **Status:** APPROVED & FROZEN
* **Context:** Arrhythmias span multiple cardiac classes, but binary classification is simpler for initial end-to-end validation.
* **Decision:** Pipeline data contracts, feature matrices, and evaluation interfaces must support $K \ge 2$ classes. The initial experimental benchmark may target binary classification (e.g. Normal vs. Ectopic) once class distributions are empirically verified.
* **Rationale:** Prevents costly architectural rewrites when expanding to 5-class AAMI categorization in V2.

---

## AD-07 — Lightweight Stateless Backend
* **Status:** APPROVED & FROZEN
* **Context:** Serving predictions to the frontend client.
* **Decision:** The V1 backend architecture is strictly stateless:
  $$\text{React UI} \longrightarrow \text{FastAPI} \longrightarrow \text{ecg\_pipeline} \longrightarrow \text{Model Artifact} \longrightarrow \text{JSON Response}$$
  No database (PostgreSQL/MongoDB), message queue (Kafka), in-memory cache (Redis), or container orchestrator (Kubernetes) is allowed for V1.
* **Rationale:** Keeps the system simple, maintainable, and deployable on standard serverless or container platforms.

---

## AD-08 — Feature Contract System
* **Status:** APPROVED & FROZEN
* **Context:** Feature ordering or naming mismatch between training and inference causes garbage predictions.
* **Decision:** Features are strictly named, ordered, and versioned. Deployed model artifacts include a canonical schema hash. The backend calculates the SHA-256 hash of its active feature pipeline at boot and rejects requests if a mismatch is detected.
* **Rationale:** Guarantees zero-defect feature parity between training and serving.

---

## AD-09 — Artifact Integrity & Provenance
* **Status:** APPROVED & FROZEN
* **Context:** Serialized `.joblib` model binaries alone lack contextual tracking of pipeline compatibility.
* **Decision:** Model artifacts must be accompanied by `metadata.json`, `feature_schema.json`, and `dsp_config.json`. The backend validates these files at startup and aborts if files are missing or checksums fail.
* **Rationale:** Eliminates deployment ambiguity and guarantees full experimental provenance.
