"""Serializable DSP configuration contract with strict JSON key validation."""

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np


@dataclass(frozen=True)
class DspConfig:
    """Frozen DSP pipeline configuration exported to ``dsp_config.json``."""

    filter_low_hz: float
    filter_high_hz: float
    filter_order: int
    detector_name: str
    detector_params: dict[str, Any]
    pre_s: float
    post_s: float
    tolerance_ms: float

    def __post_init__(self) -> None:
        if not (0.0 < float(self.filter_low_hz) < float(self.filter_high_hz)):
            raise ValueError(
                f"Must satisfy 0 < filter_low_hz < filter_high_hz; "
                f"got {self.filter_low_hz}, {self.filter_high_hz}."
            )
        if (
            isinstance(self.filter_order, bool)
            or not isinstance(self.filter_order, int)
            or self.filter_order < 1
        ):
            raise ValueError(f"filter_order must be an integer >= 1, got {self.filter_order!r}.")
        if not isinstance(self.detector_name, str) or not self.detector_name.strip():
            raise ValueError(f"detector_name must be a non-empty string, got {self.detector_name!r}.")
        if not isinstance(self.detector_params, dict):
            raise ValueError(
                f"detector_params must be a dict, got {type(self.detector_params).__name__}."
            )
        if not np.isfinite(self.pre_s) or self.pre_s < 0.0:
            raise ValueError(f"pre_s must be finite and >= 0, got {self.pre_s}.")
        if not np.isfinite(self.post_s) or self.post_s < 0.0:
            raise ValueError(f"post_s must be finite and >= 0, got {self.post_s}.")
        if self.pre_s + self.post_s <= 0.0:
            raise ValueError("pre_s + post_s must be > 0.")
        if not np.isfinite(self.tolerance_ms) or self.tolerance_ms < 0.0:
            raise ValueError(f"tolerance_ms must be finite and >= 0, got {self.tolerance_ms}.")

    def to_json(self, path: Optional[Union[str, Path]] = None) -> str:
        """Serialize this config to JSON; optionally write it to ``path``."""
        payload = json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"
        if path is not None:
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload, encoding="utf-8")
        return payload

    @classmethod
    def from_json(cls, source: Union[str, Path]) -> "DspConfig":
        """Deserialize a ``DspConfig`` from a JSON file path or JSON string.

        Enforces strict key validation: unknown or missing keys raise ``ValueError``.
        """
        if isinstance(source, Path):
            raw = source.read_text(encoding="utf-8")
        elif isinstance(source, str):
            stripped = source.strip()
            if not stripped.startswith("{"):
                raw = Path(source).read_text(encoding="utf-8")
            else:
                raw = stripped
        else:
            raise TypeError(f"source must be str or Path, got {type(source).__name__}.")

        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object for DspConfig, got {type(data).__name__}.")

        expected_keys = {f.name for f in fields(cls)}
        actual_keys = set(data.keys())
        unknown = sorted(actual_keys - expected_keys)
        missing = sorted(expected_keys - actual_keys)
        if unknown:
            raise ValueError(f"Unknown key(s) in DspConfig JSON: {unknown}.")
        if missing:
            raise ValueError(f"Missing required key(s) in DspConfig JSON: {missing}.")

        return cls(**data)
