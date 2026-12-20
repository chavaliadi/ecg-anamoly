"""Unit tests for AAMI EC57 symbol mapping."""

import pytest

from ecg_pipeline.data.aami import (
    AAMI_CLASSES,
    BEAT_SYMBOL_MAP,
    NON_BEAT_SYMBOLS,
    is_known_symbol,
    symbol_to_aami,
)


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
        assert is_known_symbol(symbol) is True

    def test_symbol_sets_are_disjoint_and_valid(self):
        assert len(BEAT_SYMBOL_MAP) == 15
        assert len(NON_BEAT_SYMBOLS) == 8
        assert set(BEAT_SYMBOL_MAP.keys()).isdisjoint(NON_BEAT_SYMBOLS)
        assert set(BEAT_SYMBOL_MAP.values()).issubset(set(AAMI_CLASSES))

    def test_beat_symbols_are_known(self):
        for symbol in BEAT_SYMBOL_MAP:
            assert is_known_symbol(symbol) is True

    @pytest.mark.parametrize("symbol", ["B", "?", "s", "T", ""])
    def test_unknown_symbol_returns_none_and_is_not_known(self, symbol):
        assert symbol_to_aami(symbol) is None
        assert is_known_symbol(symbol) is False
