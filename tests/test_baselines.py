"""Unit tests for RR-threshold baseline."""

import numpy as np
import pytest

from ecg_pipeline.data.aami import AAMI_CLASSES
from ecg_pipeline.eval.baselines import rr_threshold_predict


class TestRRThresholdBaseline:
    """Tests for `rr_threshold_predict` naive baseline contract."""

    def test_regular_rhythm_predicts_all_normal(self):
        fs = 360.0
        # 20 beats spaced evenly at 0.8s (288 samples = 75 bpm)
        beat_samples = np.arange(0, 20 * 288, 288, dtype=np.int64)
        preds = rr_threshold_predict(beat_samples, fs=fs)

        assert len(preds) == len(beat_samples)
        assert set(preds).issubset(set(AAMI_CLASSES))
        assert all(p == "N" for p in preds)

    def test_premature_beat_is_flagged_non_normal(self):
        fs = 360.0
        # 12 regular beats at 300-sample intervals, then a markedly premature beat (+150)
        # followed by a full compensatory pause (+450; 150 + 450 = 600 == 2 * 300) -> "V"
        intervals = [300] * 12 + [150, 450] + [300] * 4
        beat_samples = np.concatenate(([0], np.cumsum(intervals))).astype(np.int64)

        preds = rr_threshold_predict(beat_samples, fs=fs, ratio_threshold=0.8)

        assert len(preds) == len(beat_samples)
        assert set(preds).issubset(set(AAMI_CLASSES))
        assert preds[13] != "N"
        assert preds[13] == "V"

    def test_premature_without_compensatory_pause_predicts_s(self):
        fs = 360.0
        # Interpolated/non-compensatory pair: 150 + 150 = 300 (far from 2 * 300 = 600)
        intervals = [300] * 12 + [150, 150] + [300] * 4
        beat_samples = np.concatenate(([0], np.cumsum(intervals))).astype(np.int64)

        preds = rr_threshold_predict(
            beat_samples, fs=fs, ratio_threshold=0.8, compensatory_tol=0.2
        )

        assert preds[13] == "S"
        assert "F" not in set(preds)
        assert "Q" not in set(preds)

    def test_first_beats_with_fewer_than_three_prior_rr_are_normal(self):
        fs = 360.0
        # Even severely short intervals at beats 1, 2, 3 must be predicted "N"
        intervals = [100, 100, 100, 300, 300, 300]
        beat_samples = np.concatenate(([0], np.cumsum(intervals))).astype(np.int64)

        preds = rr_threshold_predict(beat_samples, fs=fs, ratio_threshold=0.8)

        assert list(preds[:4]) == ["N", "N", "N", "N"]

    def test_last_beat_premature_predicts_s(self):
        fs = 360.0
        intervals = [300] * 8 + [150]
        beat_samples = np.concatenate(([0], np.cumsum(intervals))).astype(np.int64)

        preds = rr_threshold_predict(beat_samples, fs=fs, ratio_threshold=0.8)

        assert preds[-1] == "S"

    def test_empty_input_returns_empty_array(self):
        preds = rr_threshold_predict(np.array([], dtype=np.int64), fs=360.0)
        assert len(preds) == 0

    def test_unsorted_or_duplicate_input_raises(self):
        with pytest.raises(ValueError, match="strictly increasing"):
            rr_threshold_predict(np.array([100, 400, 300, 600]), fs=360.0)
        with pytest.raises(ValueError, match="strictly increasing"):
            rr_threshold_predict(np.array([100, 400, 400, 700]), fs=360.0)

    def test_invalid_fs_or_shape_raises(self):
        with pytest.raises(ValueError, match="fs"):
            rr_threshold_predict(np.array([100, 400]), fs=0.0)
        with pytest.raises(ValueError, match="fs"):
            rr_threshold_predict(np.array([100, 400]), fs=-360.0)
        with pytest.raises(ValueError, match="fs"):
            rr_threshold_predict(np.array([100, 400]), fs=float("nan"))
        with pytest.raises(ValueError, match="1D"):
            rr_threshold_predict(np.array([[100, 400], [700, 1000]]), fs=360.0)
