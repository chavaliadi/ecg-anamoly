"""Evaluation metrics and naive reference baselines (pure Python/NumPy)."""

from ecg_pipeline.eval.baselines import rr_threshold_predict
from ecg_pipeline.eval.metrics import per_class_report
from ecg_pipeline.eval.peaks import match_peaks, sensitivity_ppv, summarize_offsets

__all__ = [
    "match_peaks",
    "per_class_report",
    "rr_threshold_predict",
    "sensitivity_ppv",
    "summarize_offsets",
]
