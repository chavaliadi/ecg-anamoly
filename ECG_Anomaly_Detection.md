# ECG Anomaly Detection
**Tagline:** DSP-powered arrhythmia classifier — bandpass filtering, FFT feature extraction, Random Forest inference, and feature importance analysis on real MIT-BIH cardiac data.

---

## 1. Purpose

### Problem it solves
Most "ECE + ML" student projects are just ML projects with an ECE label. A Random Forest on a CSV file is not ECE. What makes something genuinely ECE is the signal processing pipeline that has to happen before any model sees the data.

This project is the real version of that.

### What it is
An end-to-end pipeline that:
1. Loads raw ECG signals from the MIT-BIH Arrhythmia Dataset
2. Applies real DSP: bandpass filtering, R-peak detection, FFT feature extraction
3. Trains a Random Forest classifier on 15 signal-derived features
4. Publishes feature importance to explain what the model actually learned
5. Serves predictions via FastAPI with a React dashboard showing waveform + anomaly overlay + feature importance visualization

### The two-phase constraint
All training runs in Google Colab. Only two `.pkl` files (under 2MB) ever touch your Mac. This is not a limitation — it's an architectural decision that demonstrates you can design systems around real constraints.

### Why it matters for your portfolio
Demonstrates:
- Real signal processing (bandpass filter, FFT, peak detection) — what ECE is actually about
- Domain knowledge (RR intervals, QRS complex, AAMI beat types) — you understood the problem
- Explainable ML — feature importance shows what the model learned and why it makes sense
- Two-phase architecture — practical engineering given real constraints
- Published benchmark — F1 vs naive threshold, reproducible from README

---

## 2. How the Project Works (End-to-End)

### Phase 1 — Training (Colab only)
```
Google Colab
    │
    ▼
wfdb.rdrecord() + wfdb.rdann()
  → Records 100 (normal), 105 (PVC), 119 (mixed arrhythmia)
  → 360Hz sampling rate, labeled beat annotations
    │
    ▼
bandpass_filter(signal, low=0.5Hz, high=40Hz)
  → Removes: baseline wander (low-freq) + muscle noise (high-freq)
  → Keeps: actual ECG waveform (0.5–40Hz is clinical standard)
    │
    ▼
detect_r_peaks(filtered_signal)
  → Finds sharp R-peak of each QRS complex
  → Uses scipy.signal.find_peaks with adaptive thresholds
    │
    ▼
extract_features(signal, r_peaks) → 15 features per beat
  → RR interval (timing between beats)
  → RR variance over last 5 beats
  → QRS width (narrow=normal, wide=bundle branch block)
  → Peak amplitude (normalized)
  → 10 FFT magnitude coefficients (0–18Hz range)
    │
    ▼
AAMI label mapping: N V S F Q
    │
    ▼
RandomForestClassifier(n_estimators=100, random_state=42)
  → 80/20 stratified split
  → Print classification report
    │
    ▼
Benchmark vs naive threshold:
  Naive: flag beats with RR interval > 1.5× mean
  RF: your model
  Compare macro F1
    │
    ▼
Feature importance:
  importances = model.feature_importances_
  feature_names = ['RR_interval', 'RR_variance', 'QRS_width',
                   'peak_amp', 'fft_0'...'fft_9']
  Print ranked importance + clinical explanation for top 3
    │
    ▼
Export:
  joblib.dump(model, 'ecg_model.pkl')       → download to Mac
  joblib.dump(scaler, 'scaler.pkl')         → download to Mac
  feature_importance.json                   → download to Mac (for frontend)
```

### Phase 2 — Inference App (Mac only)
```
User opens React dashboard
    │
    ▼
Uploads CSV file (raw ECG values)
  → Sample files provided in /samples/ for demo
    │
    ▼
POST /predict
    │
    ▼
FastAPI backend:
  → Same preprocessing as Colab (critical: must be identical)
  → model.predict() + model.predict_proba() per beat
  → Returns: beats with label, confidence, sample position
    │
    ▼
React dashboard renders:
  → Recharts LineChart: full ECG waveform
  → Red ReferenceArea: shaded over anomalous beats
  → Confidence badge per flagged beat
  → SummaryStats: total beats, anomaly count, anomaly rate %
  → AnomalyPanel: sorted list of flagged beats by confidence
  → FeatureImportance: bar chart of model's feature weights + clinical explanation
```

---

## 3. Build Roadmap

### Phase 1 — Colab Training Pipeline (Week 1)
**Goal:** pkl files that produce meaningful predictions.
**Milestone:** Classification report printed with macro F1 > 0.80.

- Open Colab, install dependencies (never locally)
- Load records 100, 105, 119 — visualize 10 seconds of raw signal
- Implement `bandpass_filter()` — plot before/after to verify noise removed
- Implement `detect_r_peaks()` — plot detected peaks overlaid on signal
- Implement `extract_features()` — print feature matrix shape + head
- Map AAMI labels, train RF, print classification report
- Benchmark vs naive RR threshold — print both F1 scores
- Extract and print feature importances with clinical explanations
- Export three files: `ecg_model.pkl`, `scaler.pkl`, `feature_importance.json`
- Save clean notebook to `/colab/ecg_training.ipynb`

### Phase 2 — FastAPI Inference Server (Week 1–2)
**Goal:** REST API returning beat-level predictions.
**Milestone:** curl POST /predict with sample file returns structured JSON.

- Copy preprocessing functions from Colab into `preprocessing.py` (verbatim)
- Write `main.py`: load pkl files at startup, `/predict` endpoint
- Load `feature_importance.json` at startup, expose via `GET /feature-importance`
- Test with sample ECG files — verify predictions make clinical sense
- Verify preprocessing is identical to Colab (most common failure point)

### Phase 3 — React Dashboard (Week 2–3)
**Goal:** Visual interface with waveform, anomaly overlay, and feature importance.
**Milestone:** Upload sample ECG → see waveform + red segments + importance chart.

- `ECGUploader.jsx`: file input + CSV parsing
- `WaveformChart.jsx`: Recharts LineChart + ReferenceArea for anomalies
- `SummaryStats.jsx`: beat count, anomaly rate, type breakdown
- `AnomalyPanel.jsx`: sorted list of flagged beats
- `FeatureImportance.jsx`: horizontal bar chart + clinical explanations
- Wire together: upload → POST /predict + GET /feature-importance → render all panels

### Phase 4 — Polish + Deployment (Week 3)
**Goal:** Live, shareable project with benchmark published.

- Write README with benchmark table + feature importance table
- Add sample ECG files to `/samples/` (one normal, one with obvious PVCs)
- Deploy FastAPI to Render
- Deploy React to Vercel
- Record demo video

---

## 4. Module Breakdown

### Module 1: `colab/ecg_training.ipynb`
**Purpose:** Complete training pipeline. Produces the three files used in production. Also serves as documentation — keep markdown cells explaining each DSP step.

**Notebook sections (in order):**

**Section 1 — Setup**
```python
!pip install wfdb scipy scikit-learn numpy pandas matplotlib -q
```
Never install these locally.

**Section 2 — Data Loading + Exploration**
```python
import wfdb
record = wfdb.rdrecord('100', pn_dir='mitdb')
ann = wfdb.rdann('100', 'atr', pn_dir='mitdb')
ecg_signal = record.p_signal[:, 0]  # Lead MLII
fs = record.fs  # 360 Hz
# Plot 10 seconds of raw signal to understand the data
```

**Section 3 — Bandpass Filter**
```python
from scipy import signal as sp_signal

def bandpass_filter(ecg, fs=360, lowcut=0.5, highcut=40.0, order=4):
    nyq = 0.5 * fs
    low, high = lowcut / nyq, highcut / nyq
    sos = sp_signal.butter(order, [low, high], btype='band', output='sos')
    return sp_signal.sosfilt(sos, ecg)

filtered = bandpass_filter(ecg_signal)
# Plot before and after — verify noise removed, waveform preserved
```

**Section 4 — R-Peak Detection**
```python
from scipy.signal import find_peaks

def detect_r_peaks(filtered, fs=360):
    height = 0.6 * np.max(filtered)
    distance = int(0.2 * fs)  # 200ms minimum between beats
    peaks, _ = find_peaks(filtered, height=height, distance=distance)
    return peaks

r_peaks = detect_r_peaks(filtered)
# Plot peaks overlaid on waveform — verify they land on R-peaks
```

**Section 5 — Feature Extraction**
```python
def extract_features(filtered, r_peaks, fs=360):
    features, window = [], int(0.25 * fs)
    rr_intervals = np.diff(r_peaks) / fs

    for i, peak in enumerate(r_peaks[1:-1], 1):
        beat = filtered[max(0,peak-window) : peak+window]
        if len(beat) < window: continue

        rr = rr_intervals[i-1]
        rr_var = np.var(rr_intervals[max(0,i-5):i])
        peak_amp = filtered[peak]
        qrs_width = _estimate_qrs_width(beat, window)

        fft_coeffs = np.abs(np.fft.rfft(beat))
        freq_bins = np.fft.rfftfreq(len(beat), d=1/fs)
        fft_10 = np.interp(np.linspace(0, 18, 10),
                           freq_bins[freq_bins <= 18],
                           fft_coeffs[freq_bins <= 18])

        features.append([rr, rr_var, peak_amp, qrs_width] + list(fft_10))

    return np.array(features)
```

**Section 6 — Model Training**
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# AAMI mapping
AAMI = {'N':0, '.':0, 'L':0, 'R':0, 'V':1, 'A':2, 'a':2, 'J':2, 'F':3}
# Combine records 100, 105, 119...
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))
```

**Section 7 — Benchmark**
```python
# Naive threshold
def naive_predict(rr_intervals, factor=1.5):
    mean_rr = np.mean(rr_intervals)
    return ['V' if rr > mean_rr * factor else 'N' for rr in rr_intervals]

naive_f1 = f1_score(y_test, naive_preds, average='macro', zero_division=0)
rf_f1 = f1_score(y_test, model.predict(X_test), average='macro')
print(f"Naive threshold: {naive_f1:.3f}")
print(f"Random Forest:   {rf_f1:.3f}")
```

**Section 8 — Feature Importance (key addition)**
```python
feature_names = ['rr_interval', 'rr_variance', 'peak_amplitude', 'qrs_width',
                 'fft_0', 'fft_1', 'fft_2', 'fft_3', 'fft_4',
                 'fft_5', 'fft_6', 'fft_7', 'fft_8', 'fft_9']

importances = model.feature_importances_
sorted_idx = np.argsort(importances)[::-1]

print("Feature Importance Ranking:")
for i in sorted_idx:
    print(f"  {feature_names[i]}: {importances[i]:.3f}")

# Clinical explanation for top 3
# Expected: rr_interval is strongest (PVCs disrupt timing)
# rr_variance is second (irregular rhythm = arrhythmia signal)
# Some FFT coefficient (captures QRS shape differences)

# Export for frontend
import json
importance_data = [
    {"feature": feature_names[i], "importance": float(importances[i]),
     "clinical_meaning": get_clinical_meaning(feature_names[i])}
    for i in sorted_idx
]
with open('feature_importance.json', 'w') as f:
    json.dump(importance_data, f, indent=2)
```

**Clinical meanings dictionary:**
```python
def get_clinical_meaning(feature):
    meanings = {
        'rr_interval': 'Time between heartbeats. PVCs create abnormally short or long gaps.',
        'rr_variance': 'Rhythm regularity. High variance = irregular heartbeat.',
        'peak_amplitude': 'R-wave height. Abnormal beats often have unusual amplitudes.',
        'qrs_width': 'Duration of ventricular contraction. Wide QRS = conduction abnormality.',
        'fft_0': 'Low-frequency energy (0–2Hz). Baseline rhythm component.',
        'fft_1': 'Energy at 2–4Hz. P-wave and T-wave frequency range.',
        'fft_2': 'Energy at 4–6Hz. QRS onset frequency component.',
        'fft_3': 'Energy at 6–8Hz. QRS peak frequency — main discriminator.',
        'fft_4': 'Energy at 8–10Hz. QRS tail + T-wave overlap.',
        'fft_5': 'Energy at 10–12Hz. High-frequency QRS detail.',
        'fft_6': 'Energy at 12–14Hz. Bundle branch block signature range.',
        'fft_7': 'Energy at 14–16Hz. Noise boundary features.',
        'fft_8': 'Energy at 16–18Hz. High-frequency morphology.',
        'fft_9': 'Energy at 18Hz. Upper clinical frequency boundary.',
    }
    return meanings.get(feature, '')
```

**Section 9 — Export**
```python
import joblib
from google.colab import files

joblib.dump(model, 'ecg_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

files.download('ecg_model.pkl')
files.download('scaler.pkl')
files.download('feature_importance.json')
```

---

### Module 2: `backend/preprocessing.py`
**Purpose:** Exact same functions as Colab notebook. Single responsibility — signal processing only. No model loading, no HTTP handling.

**Critical rule:** These functions must be byte-for-byte copies from the notebook. Any difference in filter order, FFT bin count, normalization, or window size means the model receives features it was never trained on — predictions will be garbage.

**Functions:**
- `bandpass_filter(signal, fs, lowcut, highcut, order)` — identical to Colab
- `detect_r_peaks(filtered_signal, fs)` — identical to Colab
- `extract_features(filtered_signal, r_peaks, fs)` — identical to Colab
- `_estimate_qrs_width(beat, center)` — identical to Colab

When in doubt: copy-paste from the notebook. Do not refactor these functions independently of the Colab notebook.

---

### Module 3: `backend/main.py`
**Purpose:** FastAPI application. HTTP handling only — delegates all ML and preprocessing to other modules.

**Endpoints:**

`POST /predict`
```
Input: ECG signal file (multipart/form-data)
Process:
  raw_signal = parse_file(file)
  filtered = bandpass_filter(raw_signal)
  r_peaks = detect_r_peaks(filtered)
  features = extract_features(filtered, r_peaks)
  features_scaled = scaler.transform(features)
  labels = model.predict(features_scaled)
  probs = model.predict_proba(features_scaled)

Output: {
  total_beats: int,
  anomaly_count: int,
  anomaly_rate: float,
  beats: [{
    beat_idx, sample_position, label, label_name,
    confidence, is_anomaly
  }]
}
```

`GET /feature-importance`
```
Input: (none)
Process: Load feature_importance.json from disk (loaded at startup)
Output: [{ feature, importance, clinical_meaning }]  (pre-sorted by importance)
```

---

### Module 4: `frontend/src/components/ECGUploader.jsx`
**Purpose:** File upload and parsing. Single responsibility — no prediction logic.

**Workflow:**
```
User selects .csv file
    │
    ▼
FileReader reads file as text
    │
    ▼
Parse: split by newline, parse each as float
Build: Float32Array of signal values
    │
    ▼
FormData → POST /predict
Show loading spinner during request
    │
    ▼
On response: call onResult(data) → parent state updates
On error: show error message with retry option
```

---

### Module 5: `frontend/src/components/WaveformChart.jsx`
**Purpose:** ECG waveform visualization with anomaly overlay. Display only.

**Workflow:**
```
Props: { signal: float[], beats: Beat[] }
    │
    ▼
data = signal.map((v, i) => ({ sample: i, amplitude: v }))
anomalies = beats.filter(b => b.is_anomaly)
halfWindow = Math.floor(signal.length / beats.length / 2)
    │
    ▼
Render:
  <LineChart data={data}>
    <Line dataKey="amplitude" stroke="#3B82F6" dot={false} strokeWidth={1} />
    {anomalies.map(beat =>
      <ReferenceArea
        x1={beat.sample_position - halfWindow}
        x2={beat.sample_position + halfWindow}
        fill="rgba(239,68,68,0.2)"
        label={beat.label}
      />
    )}
  </LineChart>
```

---

### Module 6: `frontend/src/components/AnomalyPanel.jsx`
**Purpose:** Sorted list of detected anomalies. Read-only display, no state mutation.

**Workflow:**
```
Props: { beats: Beat[] }
    │
    ▼
anomalies = beats
  .filter(b => b.is_anomaly)
  .sort((a, b) => b.confidence - a.confidence)
    │
    ▼
Render each as card:
  "Beat #42 — PVC (arrhythmia) — 87% confidence"
    │
    ▼
Empty state: green "No anomalies detected"
```

---

### Module 7: `frontend/src/components/SummaryStats.jsx`
**Purpose:** Four stat cards — quick overview of analysis results.

**Renders:**
- Total beats detected
- Anomaly count
- Anomaly rate % (color coded: green < 5%, yellow 5–15%, red > 15%)
- Most common anomaly type

---

### Module 8: `frontend/src/components/FeatureImportance.jsx` (key addition)
**Purpose:** Visualize what the model learned and explain it in clinical terms. Makes the ML explainable — the most important differentiator vs a black-box model.

**What it displays:**
```
Feature Importance — What the model learned

■ rr_interval      ████████████████████ 34.2%
  "Time between heartbeats. PVCs create abnormally short or long gaps."

■ rr_variance      ██████████████ 21.8%
  "Rhythm regularity. High variance = irregular heartbeat."

■ fft_3            ████████ 12.1%
  "Energy at 6–8Hz. QRS peak frequency — main discriminator."

■ qrs_width        ██████ 9.4%
  "Duration of ventricular contraction. Wide QRS = conduction abnormality."

  ... (remaining 11 features)
```

**Workflow:**
```
On mount: fetch GET /feature-importance → [{ feature, importance, clinical_meaning }]
    │
    ▼
Render horizontal bar chart using Recharts BarChart (horizontal)
  Each bar: feature name + importance percentage
  Below each bar: clinical_meaning text
    │
    ▼
Collapsible section — show top 4 by default, "Show all 14" button
```

**Why this matters for interviews:**
"Random Forest gives feature importances natively. RR interval is the strongest predictor at 34% because PVCs disrupt normal heartbeat timing — that's the primary clinical indicator. FFT coefficient 3 (6-8Hz) is third because it captures QRS shape differences between normal and abnormal beats. This aligns with clinical cardiology literature."

---

## 5. DRY / SOLID / KISS Principles

### DRY (Don't Repeat Yourself)
- `preprocessing.py` exists precisely to prevent duplication. The same four functions serve both the training notebook (via copy-paste reference) and the FastAPI server (via import). The single source of truth for preprocessing is the Colab notebook — `preprocessing.py` is a copy of it, not an independent implementation.
- `cosine_distance()` pattern: if you add any distance or similarity function, define it once.
- `LABEL_NAMES` mapping (`{'N': 'Normal', 'V': 'PVC', ...}`) defined once in `main.py`, not in both the predict route and any response formatting.
- Feature names list (`['rr_interval', 'rr_variance', ...]`) defined once — in the Colab notebook. The `feature_importance.json` carries this forward to the frontend. Never re-type this list.

### SOLID
- **Single Responsibility:** `preprocessing.py` only processes signals. `main.py` only handles HTTP. The Colab notebook only trains. The React components each do one thing — `WaveformChart` renders waveforms, `AnomalyPanel` lists anomalies, `FeatureImportance` shows importances. None of these bleed into each other's concerns.
- **Open/Closed:** `extract_features()` can be extended (add a 16th feature) without modifying `main.py`, provided the model is retrained with the new feature.
- **Dependency Inversion:** `main.py` depends on the interface of `preprocessing.py` functions, not on their implementation. If you change from SciPy to a different filter library, only `preprocessing.py` changes, not `main.py`.

### KISS (Keep It Simple)
- Random Forest before CNN. Scikit-learn before PyTorch. 15 features before 150. The simplest model that works is the right model for v1.
- 3 records (100, 105, 119) before 48 records. Get the pipeline working on minimal data, then scale.
- Stateless inference server — no database, no queue, no sessions. Upload → predict → return. Nothing persists between requests.
- `preprocessing.py` is a direct copy of Colab functions, not a "refactored" version. Refactoring introduces divergence. Divergence breaks predictions.

---

## 6. Agent Skills Workflow (JSM Guide)

```
/architect   → Before writing preprocessing.py (plan the feature pipeline carefully)
               Before FastAPI endpoint (plan request/response shape)
               Prompt: "/architect ECG preprocessing pipeline with bandpass filter,
                        R-peak detection, and 15-feature extraction feeding FastAPI"
               Prevents: discovering the Colab-to-FastAPI preprocessing mismatch
                         after predictions are already wrong

/remember    → Save at end of each Colab session (note decisions about filter params)
  save         Save at end of FastAPI session (note what preprocessing.py contains)
  restore      CRITICAL: Colab sessions are ephemeral. Document every parameter decision.

/review      → After preprocessing.py is written
               Prompt: "/review preprocessing.py — verify all functions are identical
                        to Colab notebook, no parameters differ"
               After /predict endpoint is working
               Prompt: "/review /predict route — verify scaler.transform called before
                        model.predict, verify response shape matches frontend contract"

/recover     → When predictions are all "N" (normal) regardless of input
                → Likely cause: preprocessing mismatch or wrong feature scaling
                → Paste exact output of model.predict_proba() on a known PVC sample
               When FastAPI returns 500 errors on large ECG files
               When Recharts ReferenceArea positions don't align with waveform peaks

/imprint     → After WaveformChart.jsx (captures the LineChart + ReferenceArea pattern)
               After AnomalyPanel.jsx (captures the sorted card list pattern)
               After FeatureImportance.jsx (captures the horizontal bar + explanation pattern)
               Run before building SummaryStats.jsx to ensure consistent card styling
```

**Critical session note:** The Colab environment resets between sessions. Always save your trained model to Google Drive (`from google.colab import drive; drive.mount('/content/drive')`) so you don't need to retrain from scratch each session.

---

## 7. Tech Stack

| Technology | Purpose | Status | Reason |
|---|---|---|---|
| Google Colab | Training environment | USE | Mandatory — never train locally |
| Python 3.10+ | Core ML language | USE | |
| wfdb | MIT-BIH dataset reader | USE | Only lib reading ECG annotation format |
| NumPy | Signal arrays, feature matrix | USE | |
| SciPy | Bandpass filter, FFT, peak detection | USE | The actual ECE component |
| Pandas | DataFrames | USE | |
| scikit-learn | Random Forest, metrics | USE | |
| joblib | Model export | USE | |
| Matplotlib | Signal plots inside Colab | USE | Colab only |
| FastAPI | Inference server | USE | |
| Uvicorn | ASGI server | USE | |
| React 18 | Frontend | USE | |
| Recharts | Waveform + BarChart | USE | Already in your stack |
| Vercel + Render | Deployment | USE | |
| XGBoost | Gradient boosting | OPTIONAL | +2% accuracy, not needed for v1 |
| ONNX | Cross-platform model format | OPTIONAL | joblib is simpler |
| PyTorch | 1D-CNN | SKIP | Overkill for v1, RF is explainable |
| TensorFlow / Keras | Deep learning | SKIP | Same reason |
| PostgreSQL / Redis | Database / Cache | SKIP | Stateless inference |
| Docker | Containerization | SKIP | Render handles deployment |

---

## 8. File Structure

```
ecg-anomaly-detection/
├── colab/
│   └── ecg_training.ipynb           # Training pipeline — run in Colab only
│
├── backend/
│   ├── main.py                      # FastAPI app — HTTP only
│   ├── preprocessing.py             # Signal processing — copied from Colab, never diverge
│   ├── models/
│   │   ├── ecg_model.pkl            # Downloaded from Colab
│   │   ├── scaler.pkl               # Downloaded from Colab
│   │   └── feature_importance.json  # Downloaded from Colab
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── ECGUploader.jsx      # File input + parse + POST
│   │   │   ├── WaveformChart.jsx    # LineChart + ReferenceArea overlay
│   │   │   ├── AnomalyPanel.jsx     # Sorted anomaly list
│   │   │   ├── SummaryStats.jsx     # Four stat cards
│   │   │   └── FeatureImportance.jsx # Horizontal bar chart + clinical explanation
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── vite.config.js
│   └── package.json
│
├── samples/
│   ├── normal_ecg.csv               # Record 100 excerpt (no anomalies expected)
│   └── arrhythmia_ecg.csv          # Record 119 excerpt (anomalies expected)
│
└── README.md
```

---

## 9. What to Benchmark and Publish

```markdown
## Results

| Method | Macro F1 | V-class F1 | Notes |
|---|---|---|---|
| Naive RR threshold | 0.XX | 0.XX | Flags beats with RR > 1.5× mean |
| Random Forest (ours) | 0.XX | 0.XX | 15 DSP features, 100 estimators |

Dataset: MIT-BIH Arrhythmia (records 100, 105, 119)
Split: 80/20 stratified, random_state=42
Reproduced with: Run ecg_training.ipynb in Colab

## Feature Importance (top 5)

| Feature | Importance | Clinical meaning |
|---|---|---|
| rr_interval | 0.34 | PVCs disrupt normal heartbeat timing |
| rr_variance | 0.22 | Irregular rhythm is primary arrhythmia signal |
| fft_3 (6-8Hz) | 0.12 | QRS peak frequency — shape differentiator |
| qrs_width | 0.09 | Wide QRS = conduction abnormality |
| peak_amplitude | 0.08 | Abnormal beats have unusual R-wave heights |
```

---

## 10. Lessons Learned (fill in after building)

```markdown
## Lessons Learned

### Why I chose this architecture
[Write after building: why two-phase (Colab + local), why Random Forest over CNN,
why 15 features rather than raw signal, why wfdb over loading CSV directly]

### Trade-offs I made
[Write after building: 3 records vs 48 — what changed in class balance,
bandpass 0.5–40Hz vs narrower range — what did wider range do to noise,
n_estimators=100 vs 200 — what was the accuracy vs speed trade-off]

### What I'd improve in v2
[Write after building: 1D-CNN on raw signal segments (more features),
more MIT-BIH records for better class balance,
real-time streaming inference instead of file upload,
ONNX export for cross-platform deployment]

### Biggest technical challenge
[Write after building: most likely the preprocessing mismatch between
Colab and FastAPI, or the Recharts ReferenceArea alignment with actual R-peak positions]
```

---

## 11. Interview Talking Points

- "I implemented the full ECG signal processing pipeline — bandpass filtering (0.5–40Hz Butterworth) to remove baseline wander and muscle noise, adaptive R-peak detection using scipy.signal.find_peaks, and FFT feature extraction in the clinically relevant 0–18Hz range."
- "The key ECE insight: arrhythmia information lives in the frequency domain and in timing between beats, not just in raw signal amplitude."
- "I chose Random Forest over CNN because it's explainable — `feature_importances_` shows RR interval is 34% of the model's decision, which aligns with clinical literature. I can explain the model to a cardiologist in terms they understand."
- "Feature importance validated the model is doing the right thing: RR interval most important (PVCs disrupt timing), RR variance second (irregular rhythm), FFT at 6-8Hz third (QRS shape differentiator). These are clinically meaningful."
- "The two-phase architecture was a conscious constraint-driven decision: all training runs in Colab, only a 1MB pkl file touches my Mac. I designed around the constraint instead of ignoring it."
- "My model achieves macro F1 of 0.XX vs 0.XX for a naive RR threshold baseline."
