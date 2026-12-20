"""Configuration foundation for ecg_pipeline.

NOTE ON RESEARCH BOUNDARIES:
Physical and pipeline constraints (e.g., sampling rate bounds, signal duration limits)
are defined here. Specific DSP parameters (e.g., filter cutoff frequencies, filter order,
window sizes) and active feature lists are EXPERIMENTAL and will be managed via
experiment configuration files rather than hardcoded scientific constants.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class SamplingRateLimits:
    """Allowed physiological boundaries for input sampling rate."""
    min_hz: float = 50.0
    max_hz: float = 2000.0
    default_hz: float = 360.0  # Standard MIT-BIH sampling rate


DEFAULT_SERVING_MAX_DURATION_SEC: float = 600.0  # 10 minutes max for V1 offline serving


@dataclass(frozen=True)
class SignalValidationLimits:
    """Generic signal validation constraints.

    The default configuration is intended for research use and does NOT impose a
    maximum duration cap so full recordings (e.g., 30-minute MIT-BIH records) pass.
    Use ``SERVING_VALIDATION_LIMITS`` for the serving path.
    """
    min_duration_sec: float = 0.5
    max_duration_sec: Optional[float] = None
    min_relative_std: float = 1e-9  # Scale-invariant guard against flatlines / repeated samples


SERVING_VALIDATION_LIMITS = SignalValidationLimits(
    min_duration_sec=0.5,
    max_duration_sec=DEFAULT_SERVING_MAX_DURATION_SEC,
)


@dataclass
class PipelineConfig:
    """Core pipeline configuration."""
    version: str = "0.1.0"
    sampling_rate: float = 360.0
    sampling_rate_limits: SamplingRateLimits = field(default_factory=SamplingRateLimits)
    validation_limits: SignalValidationLimits = field(default_factory=SignalValidationLimits)
