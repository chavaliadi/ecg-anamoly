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

    def test_load_single_column_csv_with_header(self):
        """1. Single-column CSV with header."""
        csv_data = StringIO("arbitrary_header\n0.15\n0.30\n-0.10\n")
        signal = load_signal_from_csv(csv_data)
        assert len(signal) == 3
        assert np.allclose(signal, [0.15, 0.30, -0.10])

    def test_load_headerless_single_column_csv(self):
        """2. Headerless single-column CSV."""
        csv_data = StringIO("0.12\n-0.45\n0.89\n1.02\n")
        signal = load_signal_from_csv(csv_data)
        assert isinstance(signal, np.ndarray)
        assert len(signal) == 4
        assert np.allclose(signal, [0.12, -0.45, 0.89, 1.02])

    def test_load_explicit_named_column(self):
        """3. Explicit named column."""
        csv_data = StringIO("lead_i,lead_ii\n0.01,0.55\n0.02,0.65\n")
        signal = load_signal_from_csv(csv_data, column="lead_ii")
        assert len(signal) == 2
        assert np.allclose(signal, [0.55, 0.65])

    def test_load_explicit_integer_index_with_header(self):
        """4. Explicit integer column index with header."""
        csv_data = StringIO("time,lead_a,lead_b\n0.0,0.11,0.22\n0.01,0.33,0.44\n")
        signal = load_signal_from_csv(csv_data, column=2)
        assert len(signal) == 2
        assert np.allclose(signal, [0.22, 0.44])

    def test_load_explicit_integer_index_without_header(self):
        """5. Explicit integer column index without header."""
        csv_data = StringIO("0.0,0.11,0.22\n0.01,0.33,0.44\n")
        signal = load_signal_from_csv(csv_data, column=1)
        assert len(signal) == 2
        assert np.allclose(signal, [0.11, 0.33])

    def test_rejects_missing_requested_column_name(self):
        """6. Invalid column name."""
        csv_data = StringIO("lead_i,lead_v1\n0.01,0.55\n")
        with pytest.raises(ValueError, match="Requested column 'lead_ii' not found"):
            load_signal_from_csv(csv_data, column="lead_ii")

    @pytest.mark.parametrize("invalid_idx", [-1, 3, 10])
    def test_rejects_out_of_bounds_integer_index(self, invalid_idx):
        """7. Invalid column index."""
        csv_data = StringIO("time,voltage\n0.0,0.5\n0.1,0.6\n")
        with pytest.raises(ValueError, match="out of bounds"):
            load_signal_from_csv(csv_data, column=invalid_idx)

    def test_rejects_ambiguous_multi_column_with_header_and_no_column(self):
        """8. Ambiguous multi-column CSV with header and no column argument -> error."""
        csv_data = StringIO("time,ch1,ch2\n0.0,0.15,0.25\n0.01,0.18,0.28\n")
        with pytest.raises(ValueError, match="Ambiguous multi-column CSV"):
            load_signal_from_csv(csv_data)

    def test_rejects_ambiguous_multi_column_headerless_and_no_column(self):
        """9. Ambiguous multi-column headerless CSV and no column argument -> error."""
        csv_data = StringIO("0.0,0.15,0.25\n0.01,0.18,0.28\n")
        with pytest.raises(ValueError, match="Ambiguous multi-column headerless CSV"):
            load_signal_from_csv(csv_data)

    def test_recognized_voltage_header_automatic_selection(self):
        """10. Recognized voltage header -> automatic selection."""
        csv_data = StringIO("time,voltage,annotation\n0.00,0.12,N\n0.01,0.25,N\n")
        signal = load_signal_from_csv(csv_data)
        assert len(signal) == 2
        assert np.allclose(signal, [0.12, 0.25])

    def test_rejects_named_column_for_headerless_csv(self):
        csv_data = StringIO("0.0,0.15\n0.01,0.18\n")
        with pytest.raises(ValueError, match="CSV has no header"):
            load_signal_from_csv(csv_data, column="voltage")

    def test_rejects_invalid_column_type(self):
        csv_data = StringIO("time,voltage\n0.0,0.5\n")
        with pytest.raises(TypeError, match="column must be str, int, or None"):
            load_signal_from_csv(csv_data, column=True)  # type: ignore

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
