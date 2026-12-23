"""Beat segmentation utility (NumPy only, no silent padding)."""

import numpy as np


def segment_beats(
    signal: np.ndarray,
    peaks: np.ndarray,
    fs: float,
    pre_s: float,
    post_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice fixed-length beat windows centered on detected R-peak indices.

    For each peak ``p``, extracts ``signal[p - pre_samples : p + post_samples]``
    where ``pre_samples = int(round(pre_s * fs))`` and
    ``post_samples = int(round(post_s * fs))``. Output width is
    ``win = pre_samples + post_samples`` with the peak aligned at column
    ``pre_samples``.

    Beats whose window falls outside ``[0, len(signal)]`` are **dropped** and
    marked ``False`` in ``kept_mask`` (never silently padded).

    Args:
        signal: 1D numeric ECG array.
        peaks: 1D array of integer peak sample indices.
        fs: Sampling frequency in Hertz (must be finite and > 0).
        pre_s: Pre-peak window duration in seconds (>= 0).
        post_s: Post-peak window duration in seconds (>= 0).

    Returns:
        Tuple ``(segments, kept_mask)``:
            - ``segments``: 2D ``float64`` array of shape ``(n_kept, win)``.
            - ``kept_mask``: 1D ``bool`` array of shape ``(len(peaks),)``.

    Raises:
        ValueError: If inputs or window parameters are invalid.
    """
    if isinstance(fs, bool) or not np.isfinite(float(fs)) or float(fs) <= 0.0:
        raise ValueError(f"fs must be finite and > 0, got {fs!r}.")
    fs_val = float(fs)

    if isinstance(pre_s, bool) or isinstance(post_s, bool):
        raise ValueError("pre_s and post_s must be numeric, not bool.")
    pre_val = float(pre_s)
    post_val = float(post_s)
    if not (np.isfinite(pre_val) and np.isfinite(post_val)) or pre_val < 0.0 or post_val < 0.0:
        raise ValueError(
            f"pre_s and post_s must be finite and >= 0, got pre_s={pre_s}, post_s={post_s}."
        )

    pre_samples = int(round(pre_val * fs_val))
    post_samples = int(round(post_val * fs_val))
    win = pre_samples + post_samples
    if win <= 0:
        raise ValueError(
            f"Window length must be > 0 samples (got pre_samples={pre_samples}, post_samples={post_samples})."
        )

    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim != 1:
        raise ValueError(f"signal must be 1D, got shape {sig.shape}.")

    pk_arr = np.asarray(peaks)
    if pk_arr.dtype == np.bool_:
        raise ValueError("peaks must contain integer indices, not bool.")
    if pk_arr.size == 0:
        return np.empty((0, win), dtype=np.float64), np.zeros(0, dtype=bool)
    if pk_arr.ndim != 1:
        raise ValueError(f"peaks must be 1D, got shape {pk_arr.shape}.")
    if not np.issubdtype(pk_arr.dtype, np.integer):
        if not np.all(np.isfinite(pk_arr)) or not np.all(pk_arr == np.floor(pk_arr)):
            raise ValueError("peaks must contain integer sample indices.")
    pk = pk_arr.astype(np.int64)

    n_samples = sig.size
    kept_mask = np.zeros(pk.size, dtype=bool)
    segments: list[np.ndarray] = []

    for i, p_raw in enumerate(pk):
        p = int(p_raw)
        start = p - pre_samples
        end = p + post_samples
        if start >= 0 and end <= n_samples:
            kept_mask[i] = True
            segments.append(sig[start:end])

    if not segments:
        return np.empty((0, win), dtype=np.float64), kept_mask

    return np.vstack(segments).astype(np.float64), kept_mask
