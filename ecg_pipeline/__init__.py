"""ecg_pipeline: Core signal processing and feature extraction package for ECG anomaly detection."""

__version__ = "0.1.0"

from ecg_pipeline.config import (
    PipelineConfig,
    SamplingRateLimits,
    SignalValidationLimits,
)
from ecg_pipeline.dsp.base import BaseRPeakDetector
from ecg_pipeline.features.base import BaseFeatureExtractor
from ecg_pipeline.utils.io import (
    load_signal_from_array,
    load_signal_from_csv,
)
from ecg_pipeline.utils.validation import (
    SignalValidationError,
    validate_sampling_rate,
    validate_signal,
)

__all__ = [
    "__version__",
    "PipelineConfig",
    "SamplingRateLimits",
    "SignalValidationLimits",
    "BaseRPeakDetector",
    "BaseFeatureExtractor",
    "load_signal_from_array",
    "load_signal_from_csv",
    "SignalValidationError",
    "validate_sampling_rate",
    "validate_signal",
]
