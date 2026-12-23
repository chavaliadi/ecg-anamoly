"""Unit tests for beat segmentation and DspConfig JSON serialization."""

import json

import numpy as np
import pytest

from ecg_pipeline.dsp.config import DspConfig
from ecg_pipeline.dsp.segmentation import segment_beats


class TestSegmentBeats:
    """Tests for `segment_beats` windowing and boundary-drop semantics."""

    def test_window_length_and_peak_alignment(self, default_fs):
        sig = np.arange(1000, dtype=np.float64)
        peaks = np.array([200, 500, 750], dtype=np.int64)
        pre_s, post_s = 0.25, 0.40  # 90 and 144 samples at 360 Hz -> win = 234

        segments, kept_mask = segment_beats(sig, peaks, fs=default_fs, pre_s=pre_s, post_s=post_s)

        pre_n = int(round(pre_s * default_fs))
        post_n = int(round(post_s * default_fs))
        assert segments.shape == (3, pre_n + post_n)
        assert segments.dtype == np.float64
        assert np.all(kept_mask)
        # Peak sample itself sits at column pre_n
        assert np.array_equal(segments[:, pre_n], peaks.astype(np.float64))

    def test_edge_peaks_are_dropped_not_padded(self, default_fs):
        sig = np.arange(500, dtype=np.float64)
        # pre=90, post=144 -> peak 50 leaves left edge; peak 400 leaves right edge
        peaks = np.array([50, 200, 300, 400], dtype=np.int64)

        segments, kept_mask = segment_beats(sig, peaks, fs=default_fs, pre_s=0.25, post_s=0.40)

        assert np.array_equal(kept_mask, [False, True, True, False])
        assert segments.shape == (2, 234)
        assert np.array_equal(segments[:, 90], [200.0, 300.0])

    def test_empty_or_all_dropped_peaks(self, default_fs):
        sig = np.zeros(200, dtype=np.float64)
        segs_empty, mask_empty = segment_beats(sig, np.array([], dtype=np.int64), default_fs, 0.2, 0.3)
        assert segs_empty.shape == (0, int(round(0.2 * default_fs)) + int(round(0.3 * default_fs)))
        assert mask_empty.size == 0

        segs_drop, mask_drop = segment_beats(sig, np.array([5, 195], dtype=np.int64), default_fs, 0.2, 0.3)
        assert segs_drop.shape[0] == 0
        assert np.array_equal(mask_drop, [False, False])

    def test_invalid_inputs_raise(self, default_fs):
        sig = np.zeros(500, dtype=np.float64)
        peaks = np.array([200], dtype=np.int64)
        with pytest.raises(ValueError, match="fs"):
            segment_beats(sig, peaks, fs=0.0, pre_s=0.2, post_s=0.3)
        with pytest.raises(ValueError, match="pre_s"):
            segment_beats(sig, peaks, fs=default_fs, pre_s=-0.1, post_s=0.3)
        with pytest.raises(ValueError, match="Window length"):
            segment_beats(sig, peaks, fs=default_fs, pre_s=0.0, post_s=0.0)
        with pytest.raises(ValueError, match="1D"):
            segment_beats(np.zeros((100, 2)), peaks, fs=default_fs, pre_s=0.2, post_s=0.3)


class TestDspConfig:
    """Tests for `DspConfig` serialization and strict key validation."""

    def _sample_config(self) -> DspConfig:
        return DspConfig(
            filter_low_hz=0.5,
            filter_high_hz=40.0,
            filter_order=4,
            detector_name="pan_tompkins",
            detector_params={"threshold_factor": 0.25, "mwi_window_s": 0.15},
            pre_s=0.25,
            post_s=0.40,
            tolerance_ms=150.0,
        )

    def test_round_trip_json_string_and_file(self, tmp_path):
        cfg = self._sample_config()
        raw = cfg.to_json()
        assert DspConfig.from_json(raw) == cfg

        json_file = tmp_path / "nested" / "dsp_config.json"
        cfg.to_json(json_file)
        assert json_file.is_file()
        assert DspConfig.from_json(json_file) == cfg

    def test_unknown_keys_raise(self):
        cfg = self._sample_config()
        data = json.loads(cfg.to_json())
        data["extra_field"] = 123
        with pytest.raises(ValueError, match="Unknown key"):
            DspConfig.from_json(json.dumps(data))

    def test_missing_keys_raise(self):
        cfg = self._sample_config()
        data = json.loads(cfg.to_json())
        del data["tolerance_ms"]
        with pytest.raises(ValueError, match="Missing required key"):
            DspConfig.from_json(json.dumps(data))

    def test_invalid_field_values_raise(self):
        with pytest.raises(ValueError, match="filter_low_hz"):
            DspConfig(40.0, 10.0, 4, "find_peaks", {}, 0.2, 0.4, 150.0)
        with pytest.raises(ValueError, match="detector_name"):
            DspConfig(0.5, 40.0, 4, "   ", {}, 0.2, 0.4, 150.0)
        with pytest.raises(ValueError, match="tolerance_ms"):
            DspConfig(0.5, 40.0, 4, "find_peaks", {}, 0.2, 0.4, -1.0)
