"""Digital Signal Processing (DSP) interfaces and components."""

from ecg_pipeline.dsp.base import BaseRPeakDetector
from ecg_pipeline.dsp.config import DspConfig
from ecg_pipeline.dsp.detectors import (
    FindPeaksDetector,
    PanTompkinsDetector,
    PanTompkinsParams,
)
from ecg_pipeline.dsp.filters import bandpass_filter
from ecg_pipeline.dsp.segmentation import segment_beats

__all__ = [
    "BaseRPeakDetector",
    "DspConfig",
    "FindPeaksDetector",
    "PanTompkinsDetector",
    "PanTompkinsParams",
    "bandpass_filter",
    "segment_beats",
]
