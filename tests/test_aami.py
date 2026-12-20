"""Stub tests for AAMI EC57 symbol mapping (intentionally failing until implemented)."""

import pytest

from ecg_pipeline.data.aami import AAMI_CLASSES, symbol_to_aami


class TestAamiMapping:
    """Tests for `symbol_to_aami` against AD-10 symbol table."""

    def test_aami_classes_constant(self):
        assert AAMI_CLASSES == ("N", "S", "V", "F", "Q")

    @pytest.mark.parametrize(
        "symbol,expected",
        [
            # N class
            ("N", "N"),
            ("L", "N"),
            ("R", "N"),
            ("e", "N"),
            ("j", "N"),
            # S class
            ("A", "S"),
            ("a", "S"),
            ("J", "S"),
            ("S", "S"),
            # V class
            ("V", "V"),
            ("E", "V"),
            # F class
            ("F", "F"),
            # Q class
            ("/", "Q"),
            ("f", "Q"),
            ("Q", "Q"),
        ],
    )
    def test_beat_symbols_map_to_aami_classes(self, symbol, expected):
        assert symbol_to_aami(symbol) == expected

    @pytest.mark.parametrize("symbol", ["+", "~", "|", '"', "x", "[", "]", "!"])
    def test_non_beat_symbols_return_none(self, symbol):
        assert symbol_to_aami(symbol) is None
