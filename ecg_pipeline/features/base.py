"""Abstract base interfaces for Feature Extraction.

NOTE: Concrete feature sets (temporal, morphological, spectral) are research
decisions and will be implemented and evaluated during the experimentation phase.
"""

from abc import ABC, abstractmethod
from typing import Any, Sequence
import numpy as np


class BaseFeatureExtractor(ABC):
    """Abstract interface for feature extraction modules.

    Subclasses implement extraction of candidate feature groups (temporal, morphological,
    spectral) to be registered, evaluated, and selected during research.
    """

    @property
    @abstractmethod
    def feature_names(self) -> Sequence[str]:
        """Returns the strictly ordered list of feature keys produced by this extractor."""
        pass

    @abstractmethod
    def extract(
        self,
        signal: np.ndarray,
        r_peaks: np.ndarray,
        sampling_rate: float,
        **kwargs: Any,
    ) -> np.ndarray:
        """Extracts features for segmented cardiac cycles.

        Args:
            signal: 1D NumPy array of preprocessed ECG signal amplitudes.
            r_peaks: 1D integer NumPy array of detected R-peak sample indices.
            sampling_rate: Sampling frequency in Hertz.
            **kwargs: Additional extractor-specific hyperparameters.

        Returns:
            2D NumPy array of shape (num_beats, len(feature_names)) with dtype float64.
        """
        pass
