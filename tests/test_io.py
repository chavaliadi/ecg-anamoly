"""Unit tests for generic signal I/O utilities."""

from io import StringIO
from pathlib import Path
import numpy as np
import pytest

from ecg_pipeline.utils.io import (
    load_signal_from_array,
    load_signal_from_csv,
)


class TestArrayLoading:
    """Tests for array loading utility."""

    def test_load_from_numpy_array(self):
        arr = np.array([0.1, -0.2, 0.5])
        loaded = load_signal_from_array(arr)
        assert isinstance(loaded, np.ndarray)
        assert loaded.dtype == np.float64
        assert np.array_equal(loaded, arr)

    def test_load_from_list(self):
        raw = [1, 2, 3]
        loaded = load_signal_from_array(raw)
        assert isinstance(loaded, np.ndarray)
        assert loaded.dtype == np.float64
        assert np.array_equal(loaded, np.array([1.0, 2.0, 3.0]))


class TestCSVLoading:
    """Tests for CSV loading utility."""

    def test_load_headerless_single_column_csv(self):
        csv_data = StringIO("0.12\n-0.45\n0.89\n1.02\n")
        signal = load_signal_from_csv(csv_data)
        assert isinstance(signal, np.ndarray)
        assert len(signal) == 4
        assert np.allclose(signal, [0.12, -0.45, 0.89, 1.02])

    def test_load_csv_with_voltage_header(self):
        csv_data = StringIO("voltage\n0.15\n0.30\n-0.10\n")
        signal = load_signal_from_csv(csv_data)
        assert len(signal) == 3
        assert np.allclose(signal, [0.15, 0.30, -0.10])

    def test_load_csv_with_two_columns_time_and_voltage(self):
        csv_data = StringIO("time,voltage\n0.00,0.12\n0.01,0.25\n0.02,0.38\n")
        signal = load_signal_from_csv(csv_data)
        assert len(signal) == 3
        assert np.allclose(signal, [0.12, 0.25, 0.38])

    def test_load_csv_with_explicit_requested_column(self):
        csv_data = StringIO("lead_i,lead_ii\n0.01,0.55\n0.02,0.65\n")
        signal = load_signal_from_csv(csv_data, column="lead_ii")
        assert len(signal) == 2
        assert np.allclose(signal, [0.55, 0.65])

    def test_rejects_missing_requested_column(self):
        csv_data = StringIO("lead_i,lead_v1\n0.01,0.55\n")
        with pytest.raises(ValueError, match="Requested column 'lead_ii' not found"):
            load_signal_from_csv(csv_data, column="lead_ii")

    def test_rejects_empty_csv(self):
        csv_data = StringIO("   \n\n  ")
        with pytest.raises(ValueError, match="CSV input is empty"):
            load_signal_from_csv(csv_data)

    def test_rejects_header_only_csv(self):
        csv_data = StringIO("voltage\n")
        with pytest.raises(ValueError, match="contains header but no numeric data"):
            load_signal_from_csv(csv_data)

    def test_rejects_corrupted_row(self):
        csv_data = StringIO("voltage\n0.15\ncorrupted_data\n0.20\n")
        with pytest.raises(ValueError, match="Non-numeric value"):
            load_signal_from_csv(csv_data)

    def test_rejects_nonexistent_file(self):
        with pytest.raises(FileNotFoundError, match="File not found"):
            load_signal_from_csv(Path("/nonexistent/path/signal.csv"))
