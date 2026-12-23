"""Unit tests for zero-phase Butterworth bandpass filter."""

import numpy as np
import pytest

from ecg_pipeline.dsp.filters import bandpass_filter


def _attenuation_db(raw: np.ndarray, filtered: np.ndarray) -> float:
    """Positive dB reduction measured on the steady-state interior of a tone."""
    sl = slice(len(raw) // 4, 3 * len(raw) // 4)
    in_rms = float(np.sqrt(np.mean(raw[sl] ** 2)))
    out_rms = float(np.sqrt(np.mean(filtered[sl] ** 2)))
    return float(20.0 * np.log10(in_rms / max(out_rms, 1e-15)))


class TestBandpassFilter:
    """Verifies attenuation, passband gain, zero-phase property, and validation."""

    def test_attenuates_0_1hz_baseline_drift(self, default_fs):
        t = np.arange(int(30.0 * default_fs), dtype=np.float64) / default_fs
        drift = np.sin(2.0 * np.pi * 0.1 * t)
        filtered = bandpass_filter(drift, fs=default_fs, low_hz=0.5, high_hz=40.0, order=4)
        assert _attenuation_db(drift, filtered) >= 20.0

    def test_attenuates_50hz_powerline_interference(self, default_fs):
        t = np.arange(int(10.0 * default_fs), dtype=np.float64) / default_fs
        hum = np.sin(2.0 * np.pi * 50.0 * t)
        filtered = bandpass_filter(hum, fs=default_fs, low_hz=0.5, high_hz=40.0, order=4)
        # 4th-order Butterworth zero-phase at 50 Hz with 40 Hz cutoff gives ~16.8 dB attenuation
        assert _attenuation_db(hum, filtered) >= 15.0

    def test_passes_10hz_tone_within_3db(self, default_fs):
        t = np.arange(int(10.0 * default_fs), dtype=np.float64) / default_fs
        tone = np.sin(2.0 * np.pi * 10.0 * t)
        filtered = bandpass_filter(tone, fs=default_fs, low_hz=0.5, high_hz=40.0, order=4)
        assert abs(_attenuation_db(tone, filtered)) <= 3.0

    def test_zero_phase_preserves_peak_positions(self, synthetic_ecg):
        noisy, _, true_peaks, fs = synthetic_ecg
        filtered = bandpass_filter(noisy, fs=fs, low_hz=0.5, high_hz=40.0, order=4)
        half_win = int(0.05 * fs)
        for p in true_peaks:
            local_max = (p - half_win) + int(np.argmax(filtered[p - half_win : p + half_win + 1]))
            assert abs(local_max - p) <= 1

    @pytest.mark.parametrize(
        "low_hz,high_hz",
        [
            (0.0, 40.0),
            (-1.0, 40.0),
            (40.0, 40.0),
            (45.0, 30.0),
            (0.5, 180.0),  # == fs/2
            (0.5, 200.0),  # > fs/2
            (float("nan"), 40.0),
        ],
    )
    def test_invalid_cutoffs_raise(self, default_fs, low_hz, high_hz):
        sig = np.zeros(500, dtype=np.float64)
        with pytest.raises(ValueError):
            bandpass_filter(sig, fs=default_fs, low_hz=low_hz, high_hz=high_hz)

    def test_short_signal_raises_clear_error(self, default_fs):
        short_sig = np.zeros(10, dtype=np.float64)
        with pytest.raises(ValueError, match="too short"):
            bandpass_filter(short_sig, fs=default_fs, low_hz=0.5, high_hz=40.0, order=4)

    def test_invalid_signal_fs_order_raise(self, default_fs):
        sig = np.zeros(500, dtype=np.float64)
        with pytest.raises(ValueError, match="fs"):
            bandpass_filter(sig, fs=0.0, low_hz=0.5, high_hz=40.0)
        with pytest.raises(ValueError, match="order"):
            bandpass_filter(sig, fs=default_fs, low_hz=0.5, high_hz=40.0, order=0)
        with pytest.raises(ValueError, match="1D"):
            bandpass_filter(np.zeros((50, 2)), fs=default_fs, low_hz=0.5, high_hz=40.0)
        with pytest.raises(ValueError, match="non-empty"):
            bandpass_filter(np.array([]), fs=default_fs, low_hz=0.5, high_hz=40.0)
        bad = sig.copy()
        bad[5] = np.nan
        with pytest.raises(ValueError, match="finite"):
            bandpass_filter(bad, fs=default_fs, low_hz=0.5, high_hz=40.0)
