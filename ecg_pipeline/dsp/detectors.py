"""Concrete R-peak detector implementations (NumPy and SciPy only).

All algorithmic parameters are explicit constructor arguments / dataclass fields.
No experimental values are tuned on DS2; selection happens on DS1 only.
"""

from typing import Any

import numpy as np
from scipy.signal import find_peaks

from ecg_pipeline.dsp.base import BaseRPeakDetector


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
        if isinstance(sampling_rate, bool) or not np.isfinite(float(sampling_rate)) or float(sampling_rate) <= 0.0:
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
