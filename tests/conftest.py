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
