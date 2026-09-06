"""Abstract base interfaces for Digital Signal Processing (DSP).

NOTE: Concrete peak-finding algorithms and filter implementations are research
decisions and will be implemented after dataset exploration and benchmarking.
"""

from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class BaseRPeakDetector(ABC):
    """Abstract interface for R-Peak detection algorithms.

    Subclasses implement specific peak-finding strategies (e.g., adaptive thresholding,
    envelope integration, Pan-Tompkins derivative) evaluated during research.
    """

    @abstractmethod
    def detect(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        **kwargs: Any,
    ) -> np.ndarray:
        """Locates R-peaks in a 1D ECG signal.

        Args:
            signal: 1D NumPy array of preprocessed ECG signal amplitudes.
            sampling_rate: Sampling frequency in Hertz.
            **kwargs: Additional algorithm-specific hyperparameters.

        Returns:
            1D integer NumPy array of detected peak sample indices sorted chronologically.
        """
        pass
