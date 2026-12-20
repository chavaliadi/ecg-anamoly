"""Naive reference baselines for beat classification (no ML, no DSP filters)."""

import numpy as np

_MIN_PRIOR_RR = 3


def rr_threshold_predict(
    beat_samples: np.ndarray,
    fs: float,
    ratio_threshold: float = 0.8,
    local_window: int = 8,
    compensatory_tol: float = 0.2,
) -> np.ndarray:
    """Predict beat labels from RR-interval ratios alone (naive baseline).

    Rule (for each beat ``i`` judged on its preceding interval ``rr[i]``):
        - ``rr[i] = beat_samples[i] - beat_samples[i - 1]`` for ``i >= 1``.
        - ``ref`` is the median of up to ``local_window`` RR intervals
          immediately before ``rr[i]``. If fewer than 3 prior RR intervals
          exist (beats 0..3), predict ``"N"``.
        - Beat ``i`` is *premature* if ``rr[i] / ref < ratio_threshold``.
        - If premature and followed by a compensatory pause — i.e., ``rr[i + 1]``
          exists and ``abs((rr[i] + rr[i + 1]) - 2 * ref) <= compensatory_tol * (2 * ref)``
          — predict ``"V"``.
        - If premature without a compensatory pause (or on the last beat, where
          no following RR exists), predict ``"S"``.
        - Otherwise predict ``"N"``.

    Limitations:
        - RR intervals alone cannot distinguish fusion (``"F"``) or paced /
          unclassifiable (``"Q"``) beats, so this baseline never emits ``"F"``
          or ``"Q"``.
        - Default thresholds (``ratio_threshold=0.8``, ``local_window=8``,
          ``compensatory_tol=0.2``) are fixed heuristics and are **NOT** tuned
          on DS2. Any future tuning must use DS1 only.

    Args:
        beat_samples: 1D array of strictly increasing beat sample indices.
        fs: Sampling frequency in Hertz (must be finite and > 0).
        ratio_threshold: Prematurity threshold ratio relative to local RR.
        local_window: Max number of preceding RR intervals used for local median.
        compensatory_tol: Relative tolerance around ``2 * ref`` for the
            ``rr[i] + rr[i + 1]`` compensatory-pause check.

    Returns:
        1D NumPy string array of predicted AAMI labels (length == len(beat_samples)),
        containing only ``"N"``, ``"S"``, and ``"V"``.

    Raises:
        ValueError: If ``fs`` is not finite and > 0, ``beat_samples`` is not 1D
            or not strictly increasing, or parameters are out of range.
    """
    if isinstance(fs, bool) or not isinstance(fs, (int, float, np.integer, np.floating)):
        raise ValueError(f"fs must be a positive finite number, got {fs!r}.")
    fs_val = float(fs)
    if not np.isfinite(fs_val) or fs_val <= 0.0:
        raise ValueError(f"fs must be finite and > 0, got {fs_val}.")

    if local_window < 1:
        raise ValueError(f"local_window must be >= 1, got {local_window}.")
    if ratio_threshold <= 0.0:
        raise ValueError(f"ratio_threshold must be > 0, got {ratio_threshold}.")
    if compensatory_tol < 0.0:
        raise ValueError(f"compensatory_tol must be >= 0, got {compensatory_tol}.")

    arr = np.asarray(beat_samples)
    if arr.dtype == np.bool_:
        raise ValueError("beat_samples must be numeric, not bool.")
    try:
        samples = arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"beat_samples must be numeric: {exc}") from exc

    if samples.ndim != 1:
        raise ValueError(f"beat_samples must be 1D, got shape {samples.shape}.")
    if samples.size == 0:
        return np.array([], dtype="<U1")
    if not np.all(np.isfinite(samples)):
        raise ValueError("beat_samples must contain only finite values.")

    diffs = np.diff(samples)
    if not np.all(diffs > 0):
        raise ValueError("beat_samples must be sorted strictly increasing.")

    n_beats = samples.size
    preds = np.full(n_beats, "N", dtype="<U1")

    # Align rr[i] with beat i (index 0 unused) so indexing matches the docstring directly.
    rr = np.empty(n_beats, dtype=np.float64)
    rr[0] = np.nan
    rr[1:] = diffs

    for i in range(1, n_beats):
        start = max(1, i - local_window)
        prior = rr[start:i]
        if prior.size < _MIN_PRIOR_RR:
            continue

        ref = float(np.median(prior))
        if rr[i] / ref < ratio_threshold:
            if i + 1 < n_beats:
                expected_pair = 2.0 * ref
                pair_sum = rr[i] + rr[i + 1]
                if abs(pair_sum - expected_pair) <= compensatory_tol * expected_pair:
                    preds[i] = "V"
                else:
                    preds[i] = "S"
            else:
                preds[i] = "S"

    return preds
