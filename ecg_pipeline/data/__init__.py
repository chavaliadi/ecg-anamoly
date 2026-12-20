"""MIT-BIH dataset constants, inter-patient splits, AAMI label mapping, and loaders.

All modules in this package avoid importing `wfdb` at module level so core code
and tests remain runnable without the optional [research] dependencies.
"""

from ecg_pipeline.data.aami import AAMI_CLASSES, symbol_to_aami
from ecg_pipeline.data.mitdb import load_record
from ecg_pipeline.data.splits import DS1, DS2, PACED, assert_inter_patient

__all__ = [
    "AAMI_CLASSES",
    "DS1",
    "DS2",
    "PACED",
    "assert_inter_patient",
    "load_record",
    "symbol_to_aami",
]
