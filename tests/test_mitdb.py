"""Unit tests for MIT-BIH loader (fully mocked, no network or wfdb required)."""

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from ecg_pipeline.data import mitdb


def _install_fake_wfdb(monkeypatch, record_obj, ann_obj):
    fake_wfdb = types.ModuleType("wfdb")
    calls = {}

    def fake_rdrecord(*args, **kwargs):
        calls["rdrecord"] = (args, kwargs)
        return record_obj

    def fake_rdann(*args, **kwargs):
        calls["rdann"] = (args, kwargs)
        return ann_obj

    fake_wfdb.rdrecord = fake_rdrecord
    fake_wfdb.rdann = fake_rdann
    monkeypatch.setitem(sys.modules, "wfdb", fake_wfdb)
    return calls


class TestMitdbLoader:
    """Verifies lazy wfdb import, lead selection by name, and fs assertion."""

    def test_wfdb_not_imported_at_module_level(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "wfdb", raising=False)
        monkeypatch.delitem(sys.modules, "ecg_pipeline.data.mitdb", raising=False)
        import ecg_pipeline.data.mitdb  # noqa: F401

        assert "wfdb" not in sys.modules

    def test_raises_clear_import_error_when_wfdb_missing(self, monkeypatch):
        # Setting sys.modules["wfdb"] = None forces ImportError even if wfdb is installed.
        monkeypatch.setitem(sys.modules, "wfdb", None)
        with pytest.raises(
            ImportError,
            match=r"wfdb is required for load_record\(\)\. Install with: pip install -e '\.\[research\]'",
        ):
            mitdb.load_record(100)

    def test_selects_mlii_by_name_not_position(self, monkeypatch):
        ch0 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        ch1_mlii = np.array([0.1, 0.5, -0.2, 0.3], dtype=np.float64)
        fake_record = SimpleNamespace(
            fs=360,
            sig_name=["V1", "MLII"],
            p_signal=np.column_stack([ch0, ch1_mlii]),
        )
        fake_ann = SimpleNamespace(
            sample=np.array([1, 3]),
            symbol=["N", "V"],
        )
        calls = _install_fake_wfdb(monkeypatch, fake_record, fake_ann)

        signal, beat_samples, symbols = mitdb.load_record(114)

        assert calls["rdrecord"][0] == ("114",)
        assert calls["rdrecord"][1] == {"pn_dir": "mitdb"}
        assert calls["rdann"][1] == {"extension": "atr", "pn_dir": "mitdb"}
        assert np.array_equal(signal, ch1_mlii)
        assert signal.dtype == np.float64
        assert np.array_equal(beat_samples, np.array([1, 3], dtype=np.int64))
        assert symbols == ["N", "V"]

    def test_raises_if_mlii_missing(self, monkeypatch):
        fake_record = SimpleNamespace(
            fs=360,
            sig_name=["V5", "V2"],
            p_signal=np.zeros((10, 2), dtype=np.float64),
        )
        fake_ann = SimpleNamespace(sample=np.array([1]), symbol=["N"])
        _install_fake_wfdb(monkeypatch, fake_record, fake_ann)

        with pytest.raises(ValueError, match="MLII"):
            mitdb.load_record(102)

    def test_raises_if_fs_not_360(self, monkeypatch):
        fake_record = SimpleNamespace(
            fs=250,
            sig_name=["MLII", "V1"],
            p_signal=np.zeros((10, 2), dtype=np.float64),
        )
        fake_ann = SimpleNamespace(sample=np.array([1]), symbol=["N"])
        _install_fake_wfdb(monkeypatch, fake_record, fake_ann)

        with pytest.raises(ValueError, match="360"):
            mitdb.load_record(100)

    def test_supports_local_data_dir(self, monkeypatch, tmp_path):
        fake_record = SimpleNamespace(
            fs=360,
            sig_name=["MLII", "V5"],
            p_signal=np.array([[0.2, 0.9], [0.4, 0.8]], dtype=np.float64),
        )
        fake_ann = SimpleNamespace(sample=np.array([0]), symbol=["N"])
        calls = _install_fake_wfdb(monkeypatch, fake_record, fake_ann)

        signal, _, _ = mitdb.load_record(100, data_dir=tmp_path)

        assert calls["rdrecord"][0] == (str(tmp_path / "100"),)
        assert calls["rdrecord"][1] == {}
        assert np.array_equal(signal, np.array([0.2, 0.4]))
