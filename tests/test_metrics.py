"""Stub tests for evaluation metrics (intentionally failing until implemented)."""

import numpy as np
import pytest

from ecg_pipeline.data.aami import AAMI_CLASSES
from ecg_pipeline.eval.metrics import per_class_report


class TestPerClassReport:
    """Tests for `per_class_report` against sklearn and DS2 reference counts."""

    def test_matches_sklearn_on_random_labels(self):
        sklearn_metrics = pytest.importorskip("sklearn.metrics")
        rng = np.random.default_rng(12345)
        labels = list(AAMI_CLASSES)
        y_true = rng.choice(labels, size=500, p=[0.6, 0.1, 0.15, 0.1, 0.05]).tolist()
        y_pred = rng.choice(labels, size=500, p=[0.55, 0.12, 0.18, 0.1, 0.05]).tolist()

        report = per_class_report(y_true, y_pred, labels=AAMI_CLASSES)

        p, r, f1, sup = sklearn_metrics.precision_recall_fscore_support(
            y_true, y_pred, labels=labels, zero_division=0
        )
        expected_acc = sklearn_metrics.accuracy_score(y_true, y_pred)
        expected_macro_f1 = float(np.mean(f1))
        expected_macro_f1_no_q = float(np.mean(f1[:4]))

        assert report["accuracy"] == pytest.approx(expected_acc)
        assert report["macro_f1"] == pytest.approx(expected_macro_f1)
        assert report["macro_f1_no_q"] == pytest.approx(expected_macro_f1_no_q)

        for idx, label in enumerate(labels):
            entry = report["per_class"][label]
            assert entry["precision"] == pytest.approx(float(p[idx]))
            assert entry["recall"] == pytest.approx(float(r[idx]))
            assert entry["f1"] == pytest.approx(float(f1[idx]))
            assert entry["support"] == int(sup[idx])

    def test_all_n_predictor_on_ds2_reference_counts(self):
        # de Chazal et al. (2004) DS2 reference counts (total = 49,712 beats)
        ds2_counts = {
            "N": 44259,
            "S": 1837,
            "V": 3221,
            "F": 388,
            "Q": 7,
        }
        y_true = [label for label, count in ds2_counts.items() for _ in range(count)]
        y_pred = ["N"] * len(y_true)

        report = per_class_report(y_true, y_pred, labels=AAMI_CLASSES)

        assert report["accuracy"] == pytest.approx(0.890, abs=1e-3)
        assert report["macro_f1"] == pytest.approx(0.188, abs=1e-3)
        assert report["macro_f1_no_q"] == pytest.approx(0.235, abs=1e-3)
        assert report["per_class"]["N"]["recall"] == pytest.approx(1.0)
        for cls in ("S", "V", "F", "Q"):
            assert report["per_class"][cls]["f1"] == pytest.approx(0.0)
