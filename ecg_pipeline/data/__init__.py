"""MIT-BIH dataset constants, inter-patient splits, AAMI label mapping, and loaders.

All modules in this package avoid importing `wfdb` at module level so core code
and tests remain runnable without the optional [research] dependencies.
"""

from ecg_pipeline.data.aami import (
    AAMI_CLASSES,
    BEAT_SYMBOL_MAP,
    NON_BEAT_SYMBOLS,
    is_known_symbol,
    symbol_to_aami,
)
from ecg_pipeline.data.mitdb import load_record
from ecg_pipeline.data.splits import DS1, DS2, PACED, assert_inter_patient

__all__ = [
    "AAMI_CLASSES",
    "BEAT_SYMBOL_MAP",
    "DS1",
    "DS2",
    "NON_BEAT_SYMBOLS",
    "PACED",
    "assert_inter_patient",
    "is_known_symbol",
    "load_record",
    "symbol_to_aami",
]
