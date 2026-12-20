"""Inter-patient MIT-BIH dataset split definitions (de Chazal et al., 2004).

Reference:
    de Chazal, P., O'Dwyer, M., & Reilly, R. B. (2004). Automatic classification
    of heartbeats using ECG morphology and heartbeat interval features.
    IEEE Transactions on Biomedical Engineering, 51(7), 1196-1206.

Notes:
    - DS1 (22 records) and DS2 (22 records) are patient/record-disjoint.
    - The 4 paced records (102, 104, 107, 217) are excluded per AAMI EC57 /
      de Chazal et al. (2004).
    - DS1 | DS2 | PACED covers all 48 MIT-BIH Arrhythmia Database records.
"""

from collections.abc import Iterable
from typing import Union

RecordId = Union[int, str]

DS1: tuple[int, ...] = (
    101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
    124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230,
)

DS2: tuple[int, ...] = (
    100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
    212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234,
)

PACED: tuple[int, ...] = (102, 104, 107, 217)


def _normalize_id(record_id: RecordId) -> str:
    return str(record_id).strip()


def assert_inter_patient(
    train_ids: Iterable[RecordId],
    test_ids: Iterable[RecordId],
) -> None:
    """Assert that training and test record ID sets are strictly disjoint.

    Normalizes IDs to stripped strings so mixing `int` (e.g., 100) and `str`
    (e.g., "100") is still caught as leakage.

    Args:
        train_ids: Record IDs assigned to training.
        test_ids: Record IDs assigned to testing/evaluation.

    Raises:
        ValueError: If any record ID appears in both `train_ids` and `test_ids`.
    """
    train_set = {_normalize_id(rid) for rid in train_ids}
    test_set = {_normalize_id(rid) for rid in test_ids}
    overlap = sorted(train_set & test_set)
    if overlap:
        raise ValueError(
            f"Inter-patient leakage detected: record(s) {overlap} appear in both "
            "train and test splits."
        )
