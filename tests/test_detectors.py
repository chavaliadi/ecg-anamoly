"""Unit tests for concrete R-peak detectors."""

import numpy as np
import pytest

from ecg_pipeline.dsp.base import BaseRPeakDetector
from ecg_pipeline.dsp.detectors import FindPeaksDetector
from ecg_pipeline.dsp.filters import bandpass_filter
from ecg_pipeline.eval.peaks import match_peaks, sensitivity_ppv


class TestFindPeaksDetector:
    """Tests for `FindPeaksDetector` on the synthetic ECG fixture."""

    def test_is_base_detector_subclass(self):
        detector = FindPeaksDetector()
        assert isinstance(detector, BaseRPeakDetector)

    def test_achieves_high_se_and_ppv_on_synthetic_ecg(self, synthetic_ecg):
        noisy, _, true_peaks, fs = synthetic_ecg
        filtered = bandpass_filter(noisy, fs=fs, low_hz=0.5, high_hz=40.0, order=4)
        detector = FindPeaksDetector(refractory_s=0.25, threshold_factor=0.5)

        detected = detector.detect(filtered, sampling_rate=fs)

        assert detected.dtype == np.int64
        assert np.all(np.diff(detected) > 0)
        tol = int(round(0.05 * fs))  # +/- 50 ms
        match = match_peaks(true_peaks, detected, tol_samples=tol)
        metrics = sensitivity_ppv(match["tp"], match["fp"], match["fn"])
        assert metrics["sensitivity"] >= 0.99
        assert metrics["ppv"] >= 0.99

    def test_refractory_period_is_respected(self, default_fs):
        n = int(5.0 * default_fs)
        sig = np.zeros(n, dtype=np.float64)
        # Two spikes only 0.1s apart (shorter than 0.25s refractory)
        sig[200] = 1.0
        sig[236] = 0.9
        sig[700] = 1.0
        detector = FindPeaksDetector(refractory_s=0.25, threshold_factor=0.5)
        detected = detector.detect(sig, sampling_rate=default_fs)
        min_dist = int(round(0.25 * default_fs))
        assert np.all(np.diff(detected) >= min_dist)
        assert len(detected) == 2

    def test_flat_and_short_signals_return_empty(self, default_fs):
        detector = FindPeaksDetector()
        flat = np.full(1000, 1.5, dtype=np.float64)
        short = np.array([0.1, 0.2], dtype=np.float64)
        empty = np.array([], dtype=np.float64)

        for sig in (flat, short, empty):
            peaks = detector.detect(sig, sampling_rate=default_fs)
            assert peaks.dtype == np.int64
            assert peaks.size == 0

    def test_invalid_params_raise(self):
        with pytest.raises(ValueError, match="refractory_s"):
            FindPeaksDetector(refractory_s=0.0)
        with pytest.raises(ValueError, match="threshold_factor"):
            FindPeaksDetector(threshold_factor=-0.1)
        with pytest.raises(ValueError, match="threshold_percentile"):
            FindPeaksDetector(threshold_percentile=101.0)
