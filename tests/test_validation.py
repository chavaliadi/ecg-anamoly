"""Unit tests for signal and sampling rate validation."""

import numpy as np
import pytest

from ecg_pipeline.config import (
    DEFAULT_SERVING_MAX_DURATION_SEC,
    SERVING_VALIDATION_LIMITS,
    SamplingRateLimits,
    SignalValidationLimits,
)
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

    @pytest.mark.parametrize("constant_val", [0.0, 1.0, -3.3, 1e-4, 1e4])
    def test_rejects_repeated_sample_signals_at_any_scale(self, constant_val, default_fs):
        repeated = np.full(int(default_fs * 2.0), constant_val, dtype=np.float64)
        with pytest.raises(SignalValidationError, match="constant or has negligible variance"):
            validate_signal(repeated, sampling_rate=default_fs)

    def test_rejects_near_constant_float_noise_signal(self, default_fs):
        rng = np.random.default_rng(42)
        near_flat = 100.0 + rng.normal(0.0, 1e-12, size=int(default_fs * 2.0))
        with pytest.raises(SignalValidationError, match="constant or has negligible variance"):
            validate_signal(near_flat, sampling_rate=default_fs)

    @pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1e3])
    def test_scale_invariant_valid_signal_passes(self, synthetic_sine_signal, default_fs, scale):
        # e.g., 1e-3 models an ECG signal expressed in volts (~1 mV peak)
        scaled = synthetic_sine_signal * scale
        validated = validate_signal(scaled, sampling_rate=default_fs)
        assert np.array_equal(validated, scaled)

    def test_ecg_in_volts_with_dc_offset_passes(self, synthetic_sine_signal, default_fs):
        volts_with_offset = 1.0 + 1e-3 * synthetic_sine_signal
        validated = validate_signal(volts_with_offset, sampling_rate=default_fs)
        assert np.array_equal(validated, volts_with_offset)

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

    def test_default_research_limits_allow_recording_over_600s(self, default_fs):
        # 650 s exceeds the serving cap (600 s) but must pass the default research path
        n_samples = int(default_fs * 650.0)
        t = np.arange(n_samples, dtype=np.float64) / default_fs
        long_signal = 1e-3 * np.sin(2 * np.pi * 1.2 * t)
        assert SignalValidationLimits().max_duration_sec is None
        validated_no_limits = validate_signal(long_signal, sampling_rate=default_fs)
        validated_default = validate_signal(
            long_signal, sampling_rate=default_fs, limits=SignalValidationLimits()
        )
        assert len(validated_no_limits) == n_samples
        assert len(validated_default) == n_samples

    def test_serving_limits_reject_signal_over_600s(self, default_fs):
        assert SERVING_VALIDATION_LIMITS.max_duration_sec == DEFAULT_SERVING_MAX_DURATION_SEC
        assert DEFAULT_SERVING_MAX_DURATION_SEC == 600.0
        n_samples = int(default_fs * 601.0)
        t = np.arange(n_samples, dtype=np.float64) / default_fs
        long_signal = np.sin(2 * np.pi * 1.2 * t)
        with pytest.raises(SignalValidationError, match="exceeds maximum allowed"):
            validate_signal(
                long_signal, sampling_rate=default_fs, limits=SERVING_VALIDATION_LIMITS
            )
