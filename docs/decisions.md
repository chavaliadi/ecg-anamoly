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
* **Status:** APPROVED & AMENDED (Phase 2)
* **Context:** ECG signals exhibit strong patient-specific morphological signatures. Randomly splitting individual beats between train and test sets causes massive data leakage and artificially inflated accuracy.
* **Decision:** Model evaluation must use an inter-patient (record-independent) protocol. On MIT-BIH Arrhythmia Database, we use the **de Chazal et al. (2004)** DS1 (train, 22 records) / DS2 (test, 22 records) split. Beat classes are defined separately by **AAMI EC57** (see AD-10) — de Chazal et al. defines the DS1/DS2 partition, not AAMI EC57. The 4 paced records **`102, 104, 107, 217`** are excluded from both DS1 and DS2 per AAMI EC57 / de Chazal et al. (2004). Beats from the same patient or recording must never appear in both training and test sets.
* **Rationale:** Guarantees that evaluation reflects real-world generalization to unseen individuals and enables direct comparison with published inter-patient benchmarks.
* **Reference:** de Chazal, O'Dwyer, & Reilly (2004), *IEEE Trans. Biomed. Eng.* 51(7):1196–1206; ANSI/AAMI EC57:1998/(R)2008.

---

## AD-05 — Classical Machine Learning First
* **Status:** APPROVED & FROZEN
* **Context:** Need for rapid, explainable, lightweight inference without high computational overhead.
* **Decision:** V1 prioritizes classical tree-based models (such as Random Forest) trained on domain-engineered features. Deep learning (1D-CNN, LSTM) is deferred to future comparative research.
* **Rationale:** Classical models offer native feature importance, sub-20ms inference latency, low memory footprint, and high interpretability.

---

## AD-06 — 5-Class AAMI Primary Target
* **Status:** APPROVED & AMENDED (Phase 2)
* **Context:** Arrhythmias span clinically distinct heartbeat superclasses. Training or storing only binary labels discards diagnostic nuance and forces rework when evaluating against standard benchmarks.
* **Decision:** The **5-class AAMI EC57 heartbeat taxonomy (`N, S, V, F, Q`)** is the primary label representation throughout data loading, pipeline contracts, feature matrices, and evaluation interfaces. Any binary formulation (e.g., Normal `N` vs. Non-Normal `{S, V, F, Q}`) is strictly a **derived view** computed from the 5-class labels and must never replace them as the source of truth.
* **Rationale:** Preserves comparability with AAMI EC57 / de Chazal et al. (2004) literature while allowing binary summaries to be derived deterministically at evaluation or presentation time.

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

---

## AD-10 — AAMI EC57 Label Mapping
* **Status:** APPROVED (Phase 2)
* **Context:** MIT-BIH `.atr` annotations contain both beat symbols and non-beat auxiliary annotations (rhythm changes, signal quality flags, noise markers). An explicit, versioned mapping prevents ad-hoc relabeling across notebooks and tests.
* **Decision:** Map MIT-BIH beat annotation symbols to the 5 AAMI EC57 superclasses via `ecg_pipeline.data.aami.symbol_to_aami`:

  | AAMI Class | Description | MIT-BIH `.atr` Symbols |
  |---|---|---|
  | `N` | Normal / bundle branch block / escape beats | `N`, `L`, `R`, `e`, `j` |
  | `S` | Supraventricular ectopic beats | `A`, `a`, `J`, `S` |
  | `V` | Ventricular ectopic beats | `V`, `E` |
  | `F` | Fusion beats | `F` |
  | `Q` | Unknown / paced / unclassifiable beats | `/`, `f`, `Q` |
  | `None` | Non-beat annotations (excluded) | `+`, `~`, `|`, `"`, `x`, `[`, `]`, `!`, and other non-beat markers |

* **Rationale:** Standardizes label handling across MIT-BIH and cross-database compatibility checks (e.g., INCART, SVDB) while cleanly excluding non-beat annotations.

---

## AD-11 — Evaluation Protocol & Metrics
* **Status:** APPROVED (Phase 2)
* **Context:** Severe class imbalance in MIT-BIH DS2 (~89% `N`, very few `F`, and single-digit `Q` after excluding paced records) makes overall accuracy misleading. An all-`N` predictor achieves ~0.890 accuracy while missing every arrhythmia.
* **Decision:** All experiments evaluated on DS2 (trained strictly on DS1, no beat-level random splits) must report:
  1. **Per-class Precision, Recall (Sensitivity), F1, and Support** for all 5 AAMI classes (`N`, `S`, `V`, `F`, `Q`).
  2. **Macro-F1 over all 5 classes** (`N, S, V, F, Q`) for full reporting completeness.
  3. **Headline Macro-F1 over the 4 non-`Q` classes** (`N, S, V, F`) as the primary summary metric.
  4. **Explicit `Q` caveat:** Class `Q` is always reported, but explicitly flagged as **statistically meaningless** due to its tiny support in DS2 after excluding records `102, 104, 107, 217`.
  5. **Reference baselines:** Compare against naive baselines (all-`N` majority predictor and RR-interval threshold rule).
* **Rationale:** Prevents accuracy-driven blind spots and ensures honest, statistically grounded comparison across models and iterations.

---

## AD-12 — Phase 2 Evidence
* **Status:** APPROVED & COMPLETE (Phase 2)
* **Context:** Records the empirical outputs of Phase 2 dataset exploration, concentration analysis, cross-database compatibility scan, and naive baseline benchmarking on MIT-BIH (excluding paced records `102, 104, 107, 217`).
* **Evidence & Decisions:**
  1. **Data loading & annotation audit:** All 44 non-paced MIT-BIH records load cleanly; `fs=360` Hz on all 44 records; channel chosen strictly by name `MLII`; `0` unknown symbols; `2,991` known non-beat annotations excluded.
  2. **Observed AAMI counts (reproduced by this pipeline):**

     | Split | `N` | `S` | `V` | `F` | `Q` | Total |
     |---|---:|---:|---:|---:|---:|---:|
     | `DS1` | 45,866 | 944 | 3,788 | 415 | 8 | 51,021 |
     | `DS2` | 44,259 | 1,837 | 3,221 | 388 | 7 | 49,712 |

     Differences vs the *BioMedical Engineering Online* 2014, 13:90 Table 1 variant (`doi 10.1186/1475-925X-13-90`) are `<=2` beats per class.
  3. **Class concentration (records holding `>=90%` of each class):**

     | Split | `S` | `V` | `F` |
     |---|---|---|---|
     | `DS1` | `6/22` (record `209` = `40.6%`) | `8/22` | `2/22` (record `208` = `89.9%`) |
     | `DS2` | `4/22` (`92.3%`; record `232` = `1,382/1,837`, `75.2%`) | `7/22` | `1/22` (record `213` = `93.3%`) |

  4. **Reporting & uncertainty policy:**
     * `F` and `Q` are flagged as single-patient / tiny-support evidence in every results table.
     * `S` is reported **overall**, **without record `232`**, and **per record**.
     * `V` is the primary trustworthy per-class metric.
     * Phase 5 uncertainty is estimated by **bootstrapping over RECORDS, not beats**.
  5. **Baselines on `DS2` (ground-truth beat positions, untuned defaults):**

     | Baseline | Accuracy | Macro-F1 (5-class) | Macro-F1 (`N/S/V/F`) |
     |---|---:|---:|---:|
     | All-`N` | 0.8903 | 0.1884 | 0.2355 |
     | RR-threshold | 0.9190 | 0.3620 | 0.4525 |

     RR-threshold per-class F1 on `DS2`: `N` `0.9595`, `S` `0.1391`, `V` `0.7113`, `F` `0`, `Q` `0` (`Q` support `7`). **Phase 5 must beat the RR-threshold baseline.**
  6. **Headline metric:** Macro-F1 over `N/S/V/F`; 5-class macro-F1 also reported; `Q` flagged as statistically meaningless.
  7. **Second-DB decision (DECIDED):**
     * **Pre-registered selection rule (set before seeing full-scan data):** `INCART` primary if lead `II` is present in `>=90%` of records, `>=99%` AAMI-mappable, `>=5,000` `V` beats, and `>=300` `S` beats across `>=5` records.
     * **`INCART` (`incartdb`) — PRIMARY:** `75` records, `fs=257` Hz, 12 leads incl. `II`, `99.97%` AAMI-mappable (`175,874` mapped; `12` known non-beat; `33` unknown: `B`, `n`); `N=153,676`, `S=1,960`, `V=20,013`, `F=219`, `Q=6`; `8` records hold `90%` of `S`.
     * **`SVDB` (`svdb`) — SECONDARY (`S`-class stress test only):** `78` records, `fs=128` Hz, leads `ECG1`/`ECG2` (identity unverified), `98.25%` AAMI-mappable; `N=162,339`, `S=12,198`, `V=9,943`, `F=23`, `Q=79`; `35` records hold `90%` of `S`. Caveats: `128 Hz` upsampling confound, unverified lead identity.
     * **Peak-detection benchmark caveat:** `INCART` beat positions come from an automatic algorithm over all 12 leads and are not manually corrected (PhysioNet README); use **MIT-BIH** as the primary peak-detection benchmark.
  8. **Tuning boundary:** Baseline hyperparameters are untuned; any tuning uses `DS1` only.
  9. **Artifacts:**
     * `colab/experiments/phase2/phase2_results.txt`
     * `colab/experiments/phase2/per_record_class.csv`
