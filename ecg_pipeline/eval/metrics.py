"""Evaluation metrics for 5-class AAMI heartbeat classification.

See docs/decisions.md (AD-11) for the evaluation protocol.
"""

from collections.abc import Sequence
from typing import Any

from ecg_pipeline.data.aami import AAMI_CLASSES


def per_class_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = AAMI_CLASSES,
) -> dict[str, Any]:
    """Compute per-class Precision, Recall, F1, Support, Accuracy, and Macro-F1.

    Uses zero-division = 0.0 for undefined Precision/Recall/F1 (matching
    `sklearn.metrics.precision_recall_fscore_support(..., zero_division=0)`).

    Args:
        y_true: Sequence of ground-truth class labels.
        y_pred: Sequence of predicted class labels (same length as `y_true`).
        labels: Ordered sequence of class labels to score (default: `AAMI_CLASSES`).

    Returns:
        Dictionary with structure:
            {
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

        `macro_f1_no_q` is computed across ("N", "S", "V", "F") when all four
        labels are present in `labels`, otherwise `None`. Class "Q" should
        always be reported for completeness but flagged as statistically
        meaningless on MIT-BIH DS2.
    """
    raise NotImplementedError(
        "TODO: implement per_class_report (pure python/numpy; see AD-11 in docs/decisions.md)"
    )
