"""Shared pytest fixtures for ecg_pipeline test suite."""

import numpy as np
import pytest


@pytest.fixture
def default_fs() -> float:
    """Standard physiological sampling rate (MIT-BIH default: 360 Hz)."""
    return 360.0


@pytest.fixture
def synthetic_sine_signal(default_fs: float) -> np.ndarray:
    """Generates a 2-second 1.2 Hz synthetic sinusoid with varying amplitude.

    Duration: 2.0s (720 samples at 360 Hz).
    Non-constant, purely numeric, no NaNs or Infs.
    """
    duration = 2.0
    t = np.linspace(0, duration, int(default_fs * duration), endpoint=False)
    # 1.2 Hz base wave + 10 Hz harmonic to simulate a fluctuating physiological waveform
    signal = 1.0 * np.sin(2 * np.pi * 1.2 * t) + 0.25 * np.cos(2 * np.pi * 10.0 * t)
    return signal.astype(np.float64)


@pytest.fixture
def flatline_signal(default_fs: float) -> np.ndarray:
    """Generates a 2-second constant 0.0V flatline signal."""
    return np.zeros(int(default_fs * 2.0), dtype=np.float64)


@pytest.fixture
def synthetic_ecg(default_fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Synthetic ECG-like spike train with known peaks + drift + 50 Hz + noise.

    Returns:
        (noisy_signal, clean_signal, true_peaks, fs)
    """
    fs = default_fs
    duration = 20.0
    n_samples = int(duration * fs)
    t = np.arange(n_samples, dtype=np.float64) / fs

    # Deterministic peak schedule (~0.8s spacing with mild physiological variation)
    rng = np.random.default_rng(42)
    peaks = []
    pos = int(0.8 * fs)
    while pos < n_samples - int(0.8 * fs):
        peaks.append(pos)
        pos += int(round(fs * rng.uniform(0.72, 0.88)))
    true_peaks = np.asarray(peaks, dtype=np.int64)

    clean = np.zeros(n_samples, dtype=np.float64)
    r_sigma = 0.012
    qs_sigma = 0.010
    t_sigma = 0.040
    for p in true_peaks:
        center = t[p]
        # QRS complex (sharp positive R, modest Q/S deflections) + broad T wave
        clean += 1.2 * np.exp(-0.5 * ((t - center) / r_sigma) ** 2)
        clean -= 0.25 * np.exp(-0.5 * ((t - (center - 0.030)) / qs_sigma) ** 2)
        clean -= 0.30 * np.exp(-0.5 * ((t - (center + 0.032)) / qs_sigma) ** 2)
        clean += 0.20 * np.exp(-0.5 * ((t - (center + 0.220)) / t_sigma) ** 2)

    baseline_wander = 0.35 * np.sin(2.0 * np.pi * 0.1 * t)
    powerline_50hz = 0.25 * np.sin(2.0 * np.pi * 50.0 * t)
    noise = rng.normal(0.0, 0.02, size=n_samples)
    noisy = clean + baseline_wander + powerline_50hz + noise
    return noisy, clean, true_peaks, fs
