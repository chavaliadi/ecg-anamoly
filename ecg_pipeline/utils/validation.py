"""Signal validation foundation for ecg_pipeline.

Generic signal validation rules:
- Numeric type checking
- 1-dimensional shape enforcement
- Non-empty and finite value constraints
- Sampling rate positivity and range checks
- Non-constant amplitude check (flatline rejection)
- Duration bounds check
"""

from typing import Optional, Union
import numpy as np

from ecg_pipeline.config import SamplingRateLimits, SignalValidationLimits


class SignalValidationError(ValueError):
    """Raised when an input signal fails structural or numerical validation."""
    pass


def validate_sampling_rate(
    sampling_rate: Union[int, float],
    limits: Optional[SamplingRateLimits] = None,
) -> float:
    """Validates that a sampling rate is positive and within physiological boundaries.

    Args:
        sampling_rate: The sampling rate in Hertz.
        limits: Optional SamplingRateLimits configuration.

    Returns:
        Validated sampling rate as float.

    Raises:
        SignalValidationError: If sampling rate is non-numeric, <= 0, or outside limits.
    """
    if not isinstance(sampling_rate, (int, float, np.integer, np.floating)):
        raise SignalValidationError(
            f"Sampling rate must be numeric, got {type(sampling_rate).__name__}"
        )

    fs = float(sampling_rate)
    if not np.isfinite(fs) or fs <= 0.0:
        raise SignalValidationError(
            f"Sampling rate must be a finite positive number, got {fs}"
        )

    if limits is not None:
        if fs < limits.min_hz or fs > limits.max_hz:
            raise SignalValidationError(
                f"Sampling rate {fs} Hz is outside allowed range "
                f"[{limits.min_hz}, {limits.max_hz}] Hz"
            )

    return fs


def validate_signal(
    signal: Union[np.ndarray, list, tuple],
    sampling_rate: Union[int, float],
    limits: Optional[SignalValidationLimits] = None,
    fs_limits: Optional[SamplingRateLimits] = None,
) -> np.ndarray:
    """Validates raw 1D signal time series against generic numerical and duration constraints.

    Args:
        signal: Input sequence or array of signal amplitudes.
        sampling_rate: Sampling frequency in Hertz.
        limits: Optional SignalValidationLimits constraints.
        fs_limits: Optional SamplingRateLimits constraints.

    Returns:
        Validated 1D numpy array of dtype float64.

    Raises:
        SignalValidationError: If the signal violates any validation condition.
    """
    # 1. Validate sampling rate first
    fs = validate_sampling_rate(sampling_rate, limits=fs_limits)

    # 2. Check input type and convert to numpy array
    try:
        arr = np.asarray(signal, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SignalValidationError(
            f"Signal must be numeric and convertible to float64: {exc}"
        ) from exc

    # 3. Check emptiness
    if arr.size == 0:
        raise SignalValidationError("Signal is empty (contains 0 samples).")

    # 4. Check dimensionality
    # Allow (N, 1) or (1, N) by squeezing, but reject multi-channel (N, C) with C > 1
    squeezed = np.squeeze(arr)
    if squeezed.ndim == 0:
        raise SignalValidationError("Signal must have at least 1 dimension (got scalar).")
    if squeezed.ndim > 1:
        raise SignalValidationError(
            f"Signal must be single-channel 1D time series, got shape {arr.shape}"
        )
    arr = squeezed

    # 5. Check finite values (reject NaN and Inf)
    if not np.all(np.isfinite(arr)):
        nan_count = int(np.isnan(arr).sum())
        inf_count = int(np.isinf(arr).sum())
        raise SignalValidationError(
            f"Signal contains non-finite values (NaN: {nan_count}, Inf: {inf_count})."
        )

    # 6. Check for flatline / constant / repeated-sample signal (scale-invariant)
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0 or float(np.ptp(arr)) == 0.0:
        raise SignalValidationError(
            "Signal is constant or has negligible variance (ptp=0.0). "
            "Flatline / disconnected lead detected."
        )
    # Normalize by max magnitude to avoid overflow/underflow across unit scales (V, mV, uV, ADC)
    rel_std = float(np.std(arr / max_abs))
    min_rel_std = limits.min_relative_std if limits is not None else 1e-9
    if rel_std < min_rel_std:
        raise SignalValidationError(
            f"Signal is constant or has negligible variance "
            f"(relative std {rel_std:.2e} < {min_rel_std:.2e}). "
            "Flatline / disconnected lead detected."
        )

    # 7. Check duration bounds if limits provided
    if limits is not None:
        duration_sec = len(arr) / fs
        if duration_sec < limits.min_duration_sec:
            raise SignalValidationError(
                f"Signal duration ({duration_sec:.2f}s) is shorter than minimum allowed "
                f"({limits.min_duration_sec:.2f}s)."
            )
        if limits.max_duration_sec is not None and duration_sec > limits.max_duration_sec:
            raise SignalValidationError(
                f"Signal duration ({duration_sec:.2f}s) exceeds maximum allowed "
                f"({limits.max_duration_sec:.2f}s)."
            )

    return arr
