"""Stub tests for RR-threshold baseline (intentionally failing until implemented)."""

import numpy as np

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
        # 12 regular beats at 300-sample intervals, then a markedly premature beat (+150 samples)
        intervals = [300] * 12 + [150, 450] + [300] * 4
        beat_samples = np.concatenate(([0], np.cumsum(intervals))).astype(np.int64)

        preds = rr_threshold_predict(beat_samples, fs=fs, ratio_threshold=0.8)

        assert len(preds) == len(beat_samples)
        assert set(preds).issubset(set(AAMI_CLASSES))
        assert preds[13] != "N"
