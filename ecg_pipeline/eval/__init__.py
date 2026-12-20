"""Evaluation metrics and naive reference baselines (pure Python/NumPy)."""

from ecg_pipeline.eval.baselines import rr_threshold_predict
from ecg_pipeline.eval.metrics import per_class_report

__all__ = [
    "per_class_report",
    "rr_threshold_predict",
]
