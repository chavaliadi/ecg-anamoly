"""Peak-matching metrics for R-peak detector evaluation (NumPy only)."""

from typing import Any

import numpy as np


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0.0 else 0.0


def _validate_peak_array(peaks: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(peaks)
    if arr.dtype == np.bool_:
        raise ValueError(f"{name} must be numeric, not bool.")
    if arr.size == 0:
        return np.array([], dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.all(arr == np.floor(arr)):
            raise ValueError(f"{name} must contain integer sample indices.")
    out = arr.astype(np.int64)
    if out.size > 1 and not np.all(np.diff(out) >= 0):
        raise ValueError(f"{name} must be sorted in non-decreasing order.")
    return out


def match_peaks(
    reference: np.ndarray,
    detected: np.ndarray,
    tol_samples: int,
) -> dict[str, Any]:
    """Greedy one-to-one nearest matching between reference and detected peaks.

    All candidate pairs ``(ref_i, det_j)`` with ``|det_j - ref_i| <= tol_samples``
    are sorted by ``(abs(det_j - ref_i), ref_i, det_j)`` and matched greedily so
    each reference and each detection can participate in at most one pair.
    Matched outputs are returned ordered chronologically by ``ref_i``.

    Args:
        reference: 1D sorted array of ground-truth peak sample indices.
        detected: 1D sorted array of detected peak sample indices.
        tol_samples: Maximum inclusive matching distance in samples (>= 0).

    Returns:
        Dictionary with keys:
            - ``"tp"``: int, number of matched pairs.
            - ``"fp"``: int, unmatched detected peaks.
            - ``"fn"``: int, unmatched reference peaks.
            - ``"offsets"``: 1D ``int64`` array of ``detected - reference`` for
              each matched pair.
            - ``"matched_ref_idx"``: 1D ``int64`` array of matched indices into
              ``reference``.
            - ``"matched_det_idx"``: 1D ``int64`` array of matched indices into
              ``detected``.

    Raises:
        ValueError: If inputs are not 1D sorted integer indices or
            ``tol_samples < 0``.
    """
    if isinstance(tol_samples, bool) or not isinstance(
        tol_samples, (int, np.integer)
    ):
        raise ValueError(f"tol_samples must be an integer >= 0, got {tol_samples!r}.")
    tol = int(tol_samples)
    if tol < 0:
        raise ValueError(f"tol_samples must be >= 0, got {tol}.")

    ref = _validate_peak_array(reference, "reference")
    det = _validate_peak_array(detected, "detected")

    n_ref = ref.size
    n_det = det.size
    if n_ref == 0 or n_det == 0:
        empty = np.array([], dtype=np.int64)
        return {
            "tp": 0,
            "fp": int(n_det),
            "fn": int(n_ref),
            "offsets": empty.copy(),
            "matched_ref_idx": empty.copy(),
            "matched_det_idx": empty.copy(),
        }

    # Build candidate pairs within tol_samples using a sliding window (sorted arrays).
    candidates: list[tuple[int, int, int]] = []
    lo = 0
    for i in range(n_ref):
        r = int(ref[i])
        while lo < n_det and int(det[lo]) < r - tol:
            lo += 1
        j = lo
        while j < n_det and int(det[j]) <= r + tol:
            candidates.append((abs(int(det[j]) - r), i, j))
            j += 1

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    used_ref = np.zeros(n_ref, dtype=bool)
    used_det = np.zeros(n_det, dtype=bool)
    matched: list[tuple[int, int]] = []
    for _, i, j in candidates:
        if not used_ref[i] and not used_det[j]:
            used_ref[i] = True
            used_det[j] = True
            matched.append((i, j))

    # Return chronologically ordered by reference index
    matched.sort(key=lambda pair: pair[0])
    tp = len(matched)
    if tp == 0:
        empty = np.array([], dtype=np.int64)
        matched_ref_idx = empty.copy()
        matched_det_idx = empty.copy()
        offsets = empty.copy()
    else:
        matched_ref_idx = np.array([i for i, _ in matched], dtype=np.int64)
        matched_det_idx = np.array([j for _, j in matched], dtype=np.int64)
        offsets = det[matched_det_idx] - ref[matched_ref_idx]

    return {
        "tp": tp,
        "fp": int(n_det - tp),
        "fn": int(n_ref - tp),
        "offsets": offsets,
        "matched_ref_idx": matched_ref_idx,
        "matched_det_idx": matched_det_idx,
    }


def sensitivity_ppv(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute Sensitivity (Se), Positive Predictivity (+P/PPV), and F1.

    Uses ``0/0 -> 0.0``.
    """
    if tp < 0 or fp < 0 or fn < 0:
        raise ValueError(f"Counts must be non-negative, got tp={tp}, fp={fp}, fn={fn}.")
    se = _safe_div(tp, tp + fn)
    ppv = _safe_div(tp, tp + fp)
    f1 = _safe_div(2.0 * se * ppv, se + ppv)
    return {"sensitivity": se, "ppv": ppv, "f1": f1}


def summarize_offsets(offsets: np.ndarray, fs: float) -> dict[str, float | int]:
    """Summarize signed peak timing offsets (``detected - reference``) in milliseconds."""
    if isinstance(fs, bool) or not isinstance(fs, (int, float, np.integer, np.floating)):
        raise ValueError(f"fs must be a positive finite number, got {fs!r}.")
    fs_val = float(fs)
    if not np.isfinite(fs_val) or fs_val <= 0.0:
        raise ValueError(f"fs must be finite and > 0, got {fs_val}.")

    arr = np.asarray(offsets, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"offsets must be 1D, got shape {arr.shape}.")
    if arr.size == 0:
        return {"mean_ms": 0.0, "std_ms": 0.0, "count": 0}
    offsets_ms = arr * (1000.0 / fs_val)
    return {
        "mean_ms": float(np.mean(offsets_ms)),
        "std_ms": float(np.std(offsets_ms)),
        "count": int(arr.size),
    }
