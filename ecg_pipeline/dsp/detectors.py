"""Concrete R-peak detector implementations (NumPy and SciPy only).

All algorithmic parameters are explicit constructor arguments / dataclass fields.
No experimental values are tuned on DS2; selection happens on DS1 only.
"""

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.signal import find_peaks

from ecg_pipeline.dsp.base import BaseRPeakDetector
from ecg_pipeline.dsp.filters import bandpass_filter


class FindPeaksDetector(BaseRPeakDetector):
    """Adaptive-threshold ``scipy.signal.find_peaks`` R-peak detector.

    Operates on an already bandpass-filtered 1D ECG signal. Computes a
    scale-invariant height threshold from the signal's upper percentile relative
    to its median:

        ``height = median + threshold_factor * (percentile(x, p) - median)``

    and enforces a refractory blanking window of ``refractory_s * sampling_rate``
    samples. Flat or very short signals return an empty ``int64`` array.
    """

    def __init__(
        self,
        refractory_s: float = 0.25,
        threshold_factor: float = 0.5,
        threshold_percentile: float = 99.0,
    ) -> None:
        if refractory_s <= 0.0 or not np.isfinite(refractory_s):
            raise ValueError(f"refractory_s must be finite and > 0, got {refractory_s}.")
        if threshold_factor <= 0.0 or not np.isfinite(threshold_factor):
            raise ValueError(
                f"threshold_factor must be finite and > 0, got {threshold_factor}."
            )
        if not (0.0 < threshold_percentile <= 100.0):
            raise ValueError(
                f"threshold_percentile must be in (0, 100], got {threshold_percentile}."
            )
        self.refractory_s = float(refractory_s)
        self.threshold_factor = float(threshold_factor)
        self.threshold_percentile = float(threshold_percentile)

    def detect(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        **kwargs: Any,
    ) -> np.ndarray:
        """Locate R-peaks in a filtered 1D ECG signal.

        Returns:
            Sorted 1D ``int64`` NumPy array of detected R-peak sample indices.
        """
        if (
            isinstance(sampling_rate, bool)
            or not np.isfinite(float(sampling_rate))
            or float(sampling_rate) <= 0.0
        ):
            raise ValueError(f"sampling_rate must be finite and > 0, got {sampling_rate!r}.")
        fs = float(sampling_rate)

        arr = np.asarray(signal, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"signal must be 1D, got shape {arr.shape}.")
        if arr.size < 3:
            return np.array([], dtype=np.int64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("signal must contain only finite values.")

        if float(np.ptp(arr)) == 0.0:
            return np.array([], dtype=np.int64)

        median = float(np.median(arr))
        upper = float(np.percentile(arr, self.threshold_percentile))
        scale = upper - median
        if scale <= 0.0:
            # Sparse/bradycardic waveforms may have fewer than (100 - p)% samples above median.
            scale = float(np.max(arr)) - median
        if scale <= 0.0:
            return np.array([], dtype=np.int64)

        height = median + self.threshold_factor * scale
        distance = max(1, int(round(self.refractory_s * fs)))
        peaks, _ = find_peaks(arr, distance=distance, height=height)
        return np.sort(peaks.astype(np.int64))


@dataclass(frozen=True)
class PanTompkinsParams:
    """Configuration parameters for ``PanTompkinsDetector``."""

    low_hz: float = 5.0
    high_hz: float = 15.0
    filter_order: int = 2
    mwi_window_s: float = 0.15
    refractory_s: float = 0.25
    threshold_factor: float = 0.25
    refine_window_s: float = 0.10
    init_seconds: float = 2.0
    searchback_rr_ratio: float = 1.66
    learning_rate: float = 0.125

    def __post_init__(self) -> None:
        if not (0.0 < self.low_hz < self.high_hz):
            raise ValueError(
                f"Must have 0 < low_hz < high_hz, got {self.low_hz}, {self.high_hz}."
            )
        if self.filter_order < 1:
            raise ValueError(f"filter_order must be >= 1, got {self.filter_order}.")
        if self.mwi_window_s <= 0.0 or not np.isfinite(self.mwi_window_s):
            raise ValueError(f"mwi_window_s must be finite and > 0, got {self.mwi_window_s}.")
        if self.refractory_s <= 0.0 or not np.isfinite(self.refractory_s):
            raise ValueError(f"refractory_s must be finite and > 0, got {self.refractory_s}.")
        if self.threshold_factor <= 0.0 or not np.isfinite(self.threshold_factor):
            raise ValueError(
                f"threshold_factor must be finite and > 0, got {self.threshold_factor}."
            )
        if self.refine_window_s < 0.0 or not np.isfinite(self.refine_window_s):
            raise ValueError(
                f"refine_window_s must be finite and >= 0, got {self.refine_window_s}."
            )
        if self.init_seconds <= 0.0 or not np.isfinite(self.init_seconds):
            raise ValueError(f"init_seconds must be finite and > 0, got {self.init_seconds}.")
        if self.searchback_rr_ratio <= 1.0 or not np.isfinite(self.searchback_rr_ratio):
            raise ValueError(
                f"searchback_rr_ratio must be > 1.0, got {self.searchback_rr_ratio}."
            )
        if not (0.0 < self.learning_rate <= 1.0):
            raise ValueError(f"learning_rate must be in (0, 1], got {self.learning_rate}.")


class PanTompkinsDetector(BaseRPeakDetector):
    """Pan-Tompkins-style QRS detector with input-signal peak refinement.

    Pipeline:
        1. Internal zero-phase bandpass (``low_hz``–``high_hz``, default 5–15 Hz).
        2. 5-point derivative filter (``[-1, -2, 0, 2, 1] / 8 * fs``).
        3. Squaring.
        4. Centered moving-window integration (``mwi_window_s`` seconds).
        5. Adaptive dual signal/noise thresholding with searchback.
        6. Peak refinement to ``argmax`` of the input (preprocessed) signal
           within ``+/- refine_window_s``.

    Flat signals or signals too short for internal filtering return an empty
    ``int64`` array.
    """

    def __init__(self, params: Optional[PanTompkinsParams] = None) -> None:
        self.params = params if params is not None else PanTompkinsParams()

    def detect(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        **kwargs: Any,
    ) -> np.ndarray:
        """Locate R-peaks in a 1D ECG signal.

        Returns:
            Sorted 1D ``int64`` NumPy array of refined R-peak sample indices.
        """
        if (
            isinstance(sampling_rate, bool)
            or not np.isfinite(float(sampling_rate))
            or float(sampling_rate) <= 0.0
        ):
            raise ValueError(f"sampling_rate must be finite and > 0, got {sampling_rate!r}.")
        fs = float(sampling_rate)
        p = self.params

        arr = np.asarray(signal, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"signal must be 1D, got shape {arr.shape}.")
        if arr.size < 5 or float(np.ptp(arr)) == 0.0:
            return np.array([], dtype=np.int64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("signal must contain only finite values.")

        # 1. Internal bandpass (returns empty gracefully if signal is shorter than padlen)
        try:
            bp = bandpass_filter(
                arr, fs=fs, low_hz=p.low_hz, high_hz=p.high_hz, order=p.filter_order
            )
        except ValueError as exc:
            if "too short" in str(exc):
                return np.array([], dtype=np.int64)
            raise

        # 2. Classic 5-point derivative (centered so zero phase shift)
        deriv_kernel = np.array([-1.0, -2.0, 0.0, 2.0, 1.0], dtype=np.float64) * (fs / 8.0)
        deriv = np.convolve(bp, deriv_kernel, mode="same")

        # 3. Squaring
        squared = deriv * deriv

        # 4. Centered moving-window integration
        mwi_win = max(1, int(round(p.mwi_window_s * fs)))
        mwi_kernel = np.ones(mwi_win, dtype=np.float64) / float(mwi_win)
        mwi = np.convolve(squared, mwi_kernel, mode="same")

        if float(np.ptp(mwi)) == 0.0:
            return np.array([], dtype=np.int64)

        refractory_samples = max(1, int(round(p.refractory_s * fs)))
        cand_idx, _ = find_peaks(mwi, distance=refractory_samples)
        if cand_idx.size == 0:
            return np.array([], dtype=np.int64)

        # 5. Adaptive signal/noise thresholding with searchback
        init_len = min(mwi.size, max(1, int(round(p.init_seconds * fs))))
        init_slice = mwi[:init_len]
        spki = 0.25 * float(np.max(init_slice))
        npki = 0.5 * float(np.mean(init_slice))
        lr = p.learning_rate

        accepted: list[int] = []
        recent_rr: list[int] = []

        for k, idx_raw in enumerate(cand_idx):
            idx = int(idx_raw)
            val = float(mwi[idx])
            thr1 = npki + p.threshold_factor * (spki - npki)
            thr2 = 0.5 * thr1

            if val >= thr1:
                if accepted and (idx - accepted[-1]) < refractory_samples:
                    if val > float(mwi[accepted[-1]]):
                        accepted[-1] = idx
                else:
                    if accepted:
                        recent_rr.append(idx - accepted[-1])
                        if len(recent_rr) > 8:
                            recent_rr.pop(0)
                    accepted.append(idx)
                spki = lr * val + (1.0 - lr) * spki
            else:
                # Searchback if RR interval has grown unusually long
                if accepted and recent_rr:
                    rr_avg = float(np.mean(recent_rr))
                    if (idx - accepted[-1]) > p.searchback_rr_ratio * rr_avg:
                        prev_idx = accepted[-1]
                        best_idx = -1
                        best_val = -1.0
                        for sb_i in range(k - 1, -1, -1):
                            c_idx = int(cand_idx[sb_i])
                            if c_idx <= prev_idx + refractory_samples:
                                break
                            c_val = float(mwi[c_idx])
                            if c_val >= thr2 and c_val > best_val:
                                best_idx = c_idx
                                best_val = c_val
                        if best_idx >= 0:
                            recent_rr.append(best_idx - prev_idx)
                            if len(recent_rr) > 8:
                                recent_rr.pop(0)
                            accepted.append(best_idx)
                            spki = 0.25 * best_val + 0.75 * spki
                npki = lr * val + (1.0 - lr) * npki

        if not accepted:
            return np.array([], dtype=np.int64)

        # 6. Refine each peak to argmax of the input (preprocessed) signal within +/- refine_window_s
        half_refine = int(round(p.refine_window_s * fs))
        refined: list[int] = []
        for idx in accepted:
            lo = max(0, idx - half_refine)
            hi = min(arr.size, idx + half_refine + 1)
            r_idx = lo + int(np.argmax(arr[lo:hi]))
            if refined and (r_idx - refined[-1]) < refractory_samples:
                if arr[r_idx] > arr[refined[-1]]:
                    refined[-1] = r_idx
            else:
                refined.append(r_idx)

        return np.sort(np.asarray(refined, dtype=np.int64))
