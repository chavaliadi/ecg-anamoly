"""Naive reference baselines for beat classification (no ML, no DSP filters)."""

import numpy as np


def rr_threshold_predict(
    beat_samples: np.ndarray,
    fs: float,
    ratio_threshold: float = 0.8,
    local_window: int = 8,
) -> np.ndarray:
    """Predict beat labels from RR-interval ratios alone (naive baseline).

    Compares each beat's preceding RR interval against the local reference RR
    interval (e.g., median of the preceding `local_window` RR intervals). Beats
    whose RR interval is substantially shorter than the local reference
    (`rr / ref_rr < ratio_threshold`) are flagged as ectopic (non-`"N"`);
    otherwise `"N"`.

    Args:
        beat_samples: 1D array of chronologically sorted beat sample indices.
        fs: Sampling frequency in Hertz (must be > 0).
        ratio_threshold: Prematurity threshold ratio relative to local RR.
        local_window: Number of preceding RR intervals used for local reference.

    Returns:
        1D NumPy array of predicted AAMI class labels (length == len(beat_samples)),
        with values in `("N", "S", "V", "F", "Q")`.
    """
    raise NotImplementedError(
        "TODO: implement rr_threshold_predict baseline using RR-interval ratios"
    )
