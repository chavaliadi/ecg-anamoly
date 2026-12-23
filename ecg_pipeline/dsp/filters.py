"""Zero-phase digital filtering utilities for offline ECG preprocessing.

Library uses NumPy and SciPy only. All cutoff frequencies and filter orders
are explicit parameters — no experimental values are hardcoded here.
See docs/decisions.md (AD-03) and docs/research-boundaries.md.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt


def _min_sosfiltfilt_length(sos: np.ndarray) -> int:
    """Compute scipy's default odd-extension padlen for ``sosfiltfilt``."""
    ntaps = 2 * sos.shape[0] + 1
    ntaps -= min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    return int(3 * ntaps)


def bandpass_filter(
    signal: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter using SOS + ``sosfiltfilt``.

    Args:
        signal: 1D numeric array of ECG samples.
        fs: Sampling frequency in Hertz (must be finite and > 0).
        low_hz: Low cutoff frequency in Hertz (0 < low_hz < high_hz).
        high_hz: High cutoff frequency in Hertz (low_hz < high_hz < fs / 2).
        order: Butterworth filter order (integer >= 1). Defaults to 4.

    Returns:
        1D ``float64`` NumPy array of the same length as ``signal``.

    Raises:
        ValueError: If inputs, sampling rate, cutoff frequencies, or order are
            invalid, or if ``signal`` is too short for ``sosfiltfilt`` padding.
    """
    if isinstance(fs, bool) or not isinstance(fs, (int, float, np.integer, np.floating)):
        raise ValueError(f"fs must be a positive finite number, got {fs!r}.")
    fs_val = float(fs)
    if not np.isfinite(fs_val) or fs_val <= 0.0:
        raise ValueError(f"fs must be finite and > 0, got {fs_val}.")

    nyquist = fs_val / 2.0
    if isinstance(low_hz, bool) or isinstance(high_hz, bool):
        raise ValueError("Cutoff frequencies must be numeric, not bool.")
    low_val = float(low_hz)
    high_val = float(high_hz)
    if not (np.isfinite(low_val) and np.isfinite(high_val)):
        raise ValueError(
            f"Cutoff frequencies must be finite, got low_hz={low_hz!r}, high_hz={high_hz!r}."
        )
    if not (0.0 < low_val < high_val < nyquist):
        raise ValueError(
            f"Cutoffs must satisfy 0 < low_hz < high_hz < fs/2 ({nyquist} Hz); "
            f"got low_hz={low_val}, high_hz={high_val}."
        )

    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or int(order) < 1:
        raise ValueError(f"order must be an integer >= 1, got {order!r}.")
    order_val = int(order)

    arr = np.asarray(signal)
    if arr.dtype == np.bool_:
        raise ValueError("signal must be numeric, not bool.")
    try:
        x = arr.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"signal must be numeric: {exc}") from exc

    if x.ndim != 1:
        raise ValueError(f"signal must be 1D, got shape {x.shape}.")
    if x.size == 0:
        raise ValueError("signal must be non-empty.")
    if not np.all(np.isfinite(x)):
        raise ValueError("signal must contain only finite values (no NaN/Inf).")

    sos = butter(order_val, [low_val, high_val], btype="bandpass", fs=fs_val, output="sos")
    padlen = _min_sosfiltfilt_length(sos)
    if x.size <= padlen:
        raise ValueError(
            f"signal length ({x.size} samples) is too short for zero-phase bandpass "
            f"filter padding (order={order_val} requires > {padlen} samples)."
        )

    return np.asarray(sosfiltfilt(sos, x), dtype=np.float64)
