"""Unit tests for evaluation metrics."""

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
        assert report["labels"] == labels
        expected_cm = sklearn_metrics.confusion_matrix(y_true, y_pred, labels=labels)
        assert report["confusion_matrix"] == expected_cm.tolist()

        for idx, label in enumerate(labels):
            entry = report["per_class"][label]
            assert entry["precision"] == pytest.approx(float(p[idx]))
            assert entry["recall"] == pytest.approx(float(r[idx]))
            assert entry["f1"] == pytest.approx(float(f1[idx]))
            assert entry["support"] == int(sup[idx])

    def test_prediction_outside_labels_counts_wrong_without_adding_fp(self):
        y_true = ["N", "N", "S", "V"]
        y_pred = ["N", "UNKNOWN", "S", "N"]
        labels = ("N", "S", "V")

        report = per_class_report(y_true, y_pred, labels=labels)

        # 2 of 4 correct overall
        assert report["accuracy"] == pytest.approx(0.5)
        # "N" true=2: 1 TP, 1 UNKNOWN (not in cm); pred="N" is (N,N) and (V,N) -> prec=1/2, rec=1/2
        assert report["per_class"]["N"]["support"] == 2
        assert report["per_class"]["N"]["precision"] == pytest.approx(0.5)
        assert report["per_class"]["N"]["recall"] == pytest.approx(0.5)
        assert report["per_class"]["S"]["precision"] == pytest.approx(1.0)
        assert report["per_class"]["S"]["recall"] == pytest.approx(1.0)
        assert report["per_class"]["V"]["precision"] == pytest.approx(0.0)
        assert report["per_class"]["V"]["recall"] == pytest.approx(0.0)
        # Confusion matrix excludes the "UNKNOWN" column completely
        assert report["confusion_matrix"] == [
            [1, 0, 0],
            [0, 1, 0],
            [1, 0, 0],
        ]
        assert report["macro_f1_no_q"] is None

    def test_class_absent_from_y_true_and_class_never_predicted(self):
        y_true = ["N", "N", "S"]
        y_pred = ["N", "V", "N"]
        labels = ("N", "S", "V")

        report = per_class_report(y_true, y_pred, labels=labels)

        # "V" absent from y_true (support=0, predicted once -> all 0.0)
        assert report["per_class"]["V"] == {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "support": 0,
        }
        # "S" never predicted (support=1, pred=0 -> all 0.0)
        assert report["per_class"]["S"] == {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "support": 1,
        }

    def test_raises_value_error_on_invalid_inputs(self):
        with pytest.raises(ValueError, match="non-empty"):
            per_class_report([], [], labels=AAMI_CLASSES)
        with pytest.raises(ValueError, match="Length mismatch"):
            per_class_report(["N", "S"], ["N"], labels=AAMI_CLASSES)
        with pytest.raises(ValueError, match="not in labels"):
            per_class_report(["N", "Z"], ["N", "N"], labels=AAMI_CLASSES)
        with pytest.raises(ValueError, match="non-empty"):
            per_class_report(["N"], ["N"], labels=())
        with pytest.raises(ValueError, match="unique"):
            per_class_report(["N"], ["N"], labels=("N", "N"))

    def test_all_n_predictor_on_ds2_reference_counts(self):
        # Source: BioMedical Engineering Online 2014, 13:90, Table 1
        # (doi 10.1186/1475-925X-13-90); DS2 total = 49,711 beats.
        # Note: published papers differ by a few beats depending on first-beat and non-beat handling.
        ds2_counts = {
            "N": 44258,
            "S": 1837,
            "V": 3221,
            "F": 388,
            "Q": 7,
        }
        assert sum(ds2_counts.values()) == 49711
        y_true = [label for label, count in ds2_counts.items() for _ in range(count)]
        y_pred = ["N"] * len(y_true)

        report = per_class_report(y_true, y_pred, labels=AAMI_CLASSES)

        assert report["accuracy"] == pytest.approx(0.890, abs=1e-3)
        assert report["macro_f1"] == pytest.approx(0.188, abs=1e-3)
        assert report["macro_f1_no_q"] == pytest.approx(0.235, abs=1e-3)
        assert report["per_class"]["N"]["recall"] == pytest.approx(1.0)
        for cls in ("S", "V", "F", "Q"):
            assert report["per_class"][cls]["f1"] == pytest.approx(0.0)
