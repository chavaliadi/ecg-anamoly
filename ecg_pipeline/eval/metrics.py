"""Evaluation metrics for 5-class AAMI heartbeat classification.

Pure Python/NumPy implementation (no scikit-learn or pandas imports).
See docs/decisions.md (AD-11) for the evaluation protocol.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from ecg_pipeline.data.aami import AAMI_CLASSES

_NO_Q_LABELS: tuple[str, ...] = ("N", "S", "V", "F")


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0.0 else 0.0


def per_class_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = AAMI_CLASSES,
) -> dict[str, Any]:
    """Compute per-class Precision, Recall, F1, Support, Accuracy, and Macro-F1.

    Builds a confusion matrix with shape ``(len(labels), len(labels))`` where
    rows correspond to true labels and columns correspond to predicted labels,
    and derives all metrics from it (with ``0/0 -> 0.0``).

    Predictions outside ``labels`` count as wrong: they reduce overall accuracy
    and hurt the true class's recall (tracked via true-label support), without
    adding a false positive to any column in the confusion matrix. Consequently,
    confusion-matrix rows may sum to less than ``"support"`` when predictions
    fall outside ``labels``.

    Args:
        y_true: Sequence of ground-truth class labels (all must be in ``labels``).
        y_pred: Sequence of predicted class labels (same length as ``y_true``).
        labels: Ordered sequence of unique class labels to score
            (default: ``AAMI_CLASSES``).

    Returns:
        Dictionary with structure:
            {
                "labels": list[str],
                "confusion_matrix": list[list[int]],
                "per_class": {
                    label: {
                        "precision": float,
                        "recall": float,
                        "f1": float,
                        "support": int,
                    },
                    ...
                },
                "accuracy": float,
                "macro_f1": float,
                "macro_f1_no_q": float | None,  # macro-F1 over ("N", "S", "V", "F")
            }

        ``macro_f1_no_q`` is computed across ``("N", "S", "V", "F")`` when all four
        labels are present in ``labels``, otherwise ``None``. Class ``"Q"`` should
        always be reported for completeness but flagged as statistically
        meaningless on MIT-BIH DS2.

    Raises:
        ValueError: If inputs are empty, lengths differ, ``labels`` is empty or
            contains duplicates, or any ``y_true`` value is outside ``labels``.
    """
    label_list = list(labels)
    if not label_list:
        raise ValueError("labels must be non-empty.")
    if len(set(label_list)) != len(label_list):
        raise ValueError(f"labels must contain unique values, got {label_list}.")

    y_true_list = list(y_true)
    y_pred_list = list(y_pred)

    if len(y_true_list) == 0:
        raise ValueError("y_true and y_pred must be non-empty.")
    if len(y_true_list) != len(y_pred_list):
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_true_list)} != len(y_pred)={len(y_pred_list)}."
        )

    label_to_idx = {label: idx for idx, label in enumerate(label_list)}
    n_labels = len(label_list)
    cm = np.zeros((n_labels, n_labels), dtype=np.int64)
    support = np.zeros(n_labels, dtype=np.int64)

    for yt, yp in zip(y_true_list, y_pred_list):
        if yt not in label_to_idx:
            raise ValueError(
                f"Ground-truth label {yt!r} is not in labels {label_list}."
            )
        row = label_to_idx[yt]
        support[row] += 1
        col = label_to_idx.get(yp)
        if col is not None:
            cm[row, col] += 1

    total = len(y_true_list)
    correct = int(np.trace(cm))
    accuracy = _safe_div(correct, total)

    per_class: dict[str, dict[str, float | int]] = {}
    f1_scores: dict[str, float] = {}

    for idx, label in enumerate(label_list):
        tp = int(cm[idx, idx])
        pred_total = int(cm[:, idx].sum())
        sup = int(support[idx])

        precision = _safe_div(tp, pred_total)
        recall = _safe_div(tp, sup)
        f1 = _safe_div(2.0 * precision * recall, precision + recall)

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sup,
        }
        f1_scores[label] = f1

    macro_f1 = float(np.mean([f1_scores[label] for label in label_list]))
    if all(cls in f1_scores for cls in _NO_Q_LABELS):
        macro_f1_no_q: float | None = float(np.mean([f1_scores[cls] for cls in _NO_Q_LABELS]))
    else:
        macro_f1_no_q = None

    return {
        "labels": label_list,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "macro_f1_no_q": macro_f1_no_q,
    }
