"""Unit tests for peak-matching metrics, Se/+P, and offset summaries."""

import numpy as np
import pytest

from ecg_pipeline.eval.peaks import match_peaks, sensitivity_ppv, summarize_offsets


class TestPeakMatching:
    """Tests for `match_peaks`, `sensitivity_ppv`, and `summarize_offsets`."""

    def test_exact_match(self):
        ref = np.array([100, 400, 700], dtype=np.int64)
        det = np.array([100, 400, 700], dtype=np.int64)
        res = match_peaks(ref, det, tol_samples=10)
        assert res["tp"] == 3
        assert res["fp"] == 0
        assert res["fn"] == 0
        assert np.array_equal(res["offsets"], [0, 0, 0])
        assert np.array_equal(res["matched_ref_idx"], [0, 1, 2])
        assert np.array_equal(res["matched_det_idx"], [0, 1, 2])

    def test_within_and_outside_tolerance(self):
        ref = np.array([100, 500, 900], dtype=np.int64)
        # +10 (inclusive edge), -11 (outside), +5 (inside)
        det = np.array([110, 489, 905], dtype=np.int64)
        res = match_peaks(ref, det, tol_samples=10)
        assert res["tp"] == 2
        assert res["fp"] == 1
        assert res["fn"] == 1
        assert np.array_equal(res["offsets"], [10, 5])
        assert np.array_equal(res["matched_ref_idx"], [0, 2])
        assert np.array_equal(res["matched_det_idx"], [0, 2])

    def test_duplicate_detections_near_one_reference_only_one_tp(self):
        ref = np.array([500], dtype=np.int64)
        det = np.array([495, 500, 503], dtype=np.int64)
        res = match_peaks(ref, det, tol_samples=10)
        assert res["tp"] == 1
        assert res["fp"] == 2
        assert res["fn"] == 0
        # Picks nearest detection (500 -> offset 0)
        assert np.array_equal(res["offsets"], [0])
        assert np.array_equal(res["matched_det_idx"], [1])

    def test_global_nearest_prevents_stealing(self):
        # ref[0]=100, ref[1]=110; det[0]=108 is closer to ref[1] than ref[0]
        ref = np.array([100, 110], dtype=np.int64)
        det = np.array([108], dtype=np.int64)
        res = match_peaks(ref, det, tol_samples=10)
        assert res["tp"] == 1
        assert res["fn"] == 1
        assert res["fp"] == 0
        assert np.array_equal(res["matched_ref_idx"], [1])
        assert np.array_equal(res["offsets"], [-2])

    def test_empty_inputs(self):
        empty = np.array([], dtype=np.int64)
        peaks = np.array([100, 200], dtype=np.int64)

        r1 = match_peaks(empty, empty, tol_samples=10)
        assert (r1["tp"], r1["fp"], r1["fn"]) == (0, 0, 0)
        assert r1["offsets"].size == 0

        r2 = match_peaks(peaks, empty, tol_samples=10)
        assert (r2["tp"], r2["fp"], r2["fn"]) == (0, 0, 2)

        r3 = match_peaks(empty, peaks, tol_samples=10)
        assert (r3["tp"], r3["fp"], r3["fn"]) == (0, 2, 0)

    def test_unsorted_or_invalid_inputs_raise(self):
        with pytest.raises(ValueError, match="non-decreasing"):
            match_peaks(np.array([200, 100]), np.array([100, 200]), tol_samples=10)
        with pytest.raises(ValueError, match="non-decreasing"):
            match_peaks(np.array([100, 200]), np.array([200, 100]), tol_samples=10)
        with pytest.raises(ValueError, match="tol_samples"):
            match_peaks(np.array([100]), np.array([100]), tol_samples=-1)

    def test_sensitivity_ppv_and_zero_division(self):
        m = sensitivity_ppv(tp=8, fp=2, fn=2)
        assert m["sensitivity"] == pytest.approx(0.8)
        assert m["ppv"] == pytest.approx(0.8)
        assert m["f1"] == pytest.approx(0.8)

        z = sensitivity_ppv(tp=0, fp=0, fn=0)
        assert z == {"sensitivity": 0.0, "ppv": 0.0, "f1": 0.0}

        with pytest.raises(ValueError, match="non-negative"):
            sensitivity_ppv(-1, 0, 0)

    def test_summarize_offsets_ms(self):
        # At 500 Hz, 1 sample = 2 ms
        offsets = np.array([-2, 0, 2], dtype=np.int64)
        s = summarize_offsets(offsets, fs=500.0)
        assert s["mean_ms"] == pytest.approx(0.0)
        assert s["std_ms"] == pytest.approx(np.std([-4.0, 0.0, 4.0]))
        assert s["count"] == 3

        empty = summarize_offsets(np.array([], dtype=np.int64), fs=360.0)
        assert empty == {"mean_ms": 0.0, "std_ms": 0.0, "count": 0}

        with pytest.raises(ValueError, match="fs"):
            summarize_offsets(offsets, fs=0.0)
