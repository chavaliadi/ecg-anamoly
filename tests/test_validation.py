"""Unit tests for signal and sampling rate validation."""

import numpy as np
import pytest

from ecg_pipeline.config import SamplingRateLimits, SignalValidationLimits
from ecg_pipeline.utils.validation import (
    SignalValidationError,
    validate_sampling_rate,
    validate_signal,
)


class TestSamplingRateValidation:
    """Tests for sampling rate validation."""

    def test_valid_sampling_rate(self):
        fs = validate_sampling_rate(360)
        assert fs == 360.0
        assert isinstance(fs, float)

    def test_valid_float_sampling_rate(self):
        fs = validate_sampling_rate(250.5)
        assert fs == 250.5

    @pytest.mark.parametrize("invalid_fs", [0, -100, -0.001])
    def test_rejects_non_positive_sampling_rate(self, invalid_fs):
        with pytest.raises(SignalValidationError, match="finite positive number"):
            validate_sampling_rate(invalid_fs)

    @pytest.mark.parametrize("invalid_fs", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_non_finite_sampling_rate(self, invalid_fs):
        with pytest.raises(SignalValidationError, match="finite positive number"):
            validate_sampling_rate(invalid_fs)

    def test_rejects_non_numeric_sampling_rate(self):
        with pytest.raises(SignalValidationError, match="must be numeric"):
            validate_sampling_rate("360Hz")  # type: ignore

    def test_sampling_rate_limits_enforced(self):
        limits = SamplingRateLimits(min_hz=100.0, max_hz=1000.0)
        with pytest.raises(SignalValidationError, match="outside allowed range"):
            validate_sampling_rate(50.0, limits=limits)

        with pytest.raises(SignalValidationError, match="outside allowed range"):
            validate_sampling_rate(1200.0, limits=limits)

        assert validate_sampling_rate(500.0, limits=limits) == 500.0


class TestSignalValidation:
    """Tests for generic signal validation."""

    def test_valid_signal_passes(self, synthetic_sine_signal, default_fs):
        validated = validate_signal(synthetic_sine_signal, sampling_rate=default_fs)
        assert isinstance(validated, np.ndarray)
        assert validated.dtype == np.float64
        assert validated.shape == synthetic_sine_signal.shape
        assert np.array_equal(validated, synthetic_sine_signal)

    def test_valid_python_list_converted(self, default_fs):
        raw_list = [0.1, -0.2, 0.5, 0.8, -0.1, 0.3] * 100
        validated = validate_signal(raw_list, sampling_rate=default_fs)
        assert isinstance(validated, np.ndarray)
        assert validated.ndim == 1
        assert len(validated) == len(raw_list)

    def test_squeezes_column_vector_to_1d(self, synthetic_sine_signal, default_fs):
        col_vector = synthetic_sine_signal[:, np.newaxis]
        assert col_vector.shape == (len(synthetic_sine_signal), 1)

        validated = validate_signal(col_vector, sampling_rate=default_fs)
        assert validated.ndim == 1
        assert validated.shape == synthetic_sine_signal.shape

    def test_rejects_empty_signal(self, default_fs):
        with pytest.raises(SignalValidationError, match="Signal is empty"):
            validate_signal(np.array([]), sampling_rate=default_fs)

    def test_rejects_scalar(self, default_fs):
        with pytest.raises(SignalValidationError, match="at least 1 dimension"):
            validate_signal(1.5, sampling_rate=default_fs)

    def test_rejects_multi_channel_signal(self, default_fs):
        multi_channel = np.ones((500, 3))
        with pytest.raises(SignalValidationError, match="single-channel 1D"):
            validate_signal(multi_channel, sampling_rate=default_fs)

    def test_rejects_nan_values(self, synthetic_sine_signal, default_fs):
        signal_with_nan = synthetic_sine_signal.copy()
        signal_with_nan[10] = np.nan
        with pytest.raises(SignalValidationError, match="non-finite values"):
            validate_signal(signal_with_nan, sampling_rate=default_fs)

    def test_rejects_inf_values(self, synthetic_sine_signal, default_fs):
        signal_with_inf = synthetic_sine_signal.copy()
        signal_with_inf[20] = np.inf
        with pytest.raises(SignalValidationError, match="non-finite values"):
            validate_signal(signal_with_inf, sampling_rate=default_fs)

    def test_rejects_flatline_constant_signal(self, flatline_signal, default_fs):
        with pytest.raises(SignalValidationError, match="constant or has negligible variance"):
            validate_signal(flatline_signal, sampling_rate=default_fs)

    def test_rejects_signal_shorter_than_minimum_duration(self, default_fs):
        # 0.2 seconds is shorter than default min_duration_sec (0.5s)
        short_signal = np.sin(np.linspace(0, 1, int(default_fs * 0.2)))
        limits = SignalValidationLimits(min_duration_sec=0.5)
        with pytest.raises(SignalValidationError, match="shorter than minimum allowed"):
            validate_signal(short_signal, sampling_rate=default_fs, limits=limits)

    def test_rejects_signal_longer_than_maximum_duration(self, default_fs):
        limits = SignalValidationLimits(max_duration_sec=1.0)
        long_signal = np.sin(np.linspace(0, 10, int(default_fs * 2.0)))
        with pytest.raises(SignalValidationError, match="exceeds maximum allowed"):
            validate_signal(long_signal, sampling_rate=default_fs, limits=limits)
