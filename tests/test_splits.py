"""Unit tests for inter-patient MIT-BIH split definitions and leakage guard."""

import pytest

from ecg_pipeline.data.splits import DS1, DS2, PACED, assert_inter_patient

ALL_MITDB_RECORDS = {
    100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
    111, 112, 113, 114, 115, 116, 117, 118, 119,
    121, 122, 123, 124,
    200, 201, 202, 203, 205, 207, 208, 209,
    210, 212, 213, 214, 215, 217, 219,
    220, 221, 222, 223, 228,
    230, 231, 232, 233, 234,
}


class TestMitdbSplits:
    """Verifies de Chazal et al. (2004) DS1/DS2 split invariants."""

    def test_split_sizes(self):
        assert len(DS1) == 22
        assert len(DS2) == 22
        assert len(PACED) == 4
        assert len(set(DS1)) == 22
        assert len(set(DS2)) == 22
        assert len(set(PACED)) == 4

    def test_splits_are_pairwise_disjoint(self):
        ds1, ds2, paced = set(DS1), set(DS2), set(PACED)
        assert ds1.isdisjoint(ds2)
        assert ds1.isdisjoint(paced)
        assert ds2.isdisjoint(paced)

    def test_union_plus_paced_equals_all_48_mitdb_records(self):
        assert len(ALL_MITDB_RECORDS) == 48
        assert set(DS1) | set(DS2) | set(PACED) == ALL_MITDB_RECORDS

    def test_assert_inter_patient_passes_for_ds1_ds2(self):
        assert_inter_patient(DS1, DS2)

    def test_assert_inter_patient_rejects_overlap(self):
        with pytest.raises(ValueError, match="Inter-patient leakage detected"):
            assert_inter_patient([100, 101, 106], [100, 103])

    def test_assert_inter_patient_rejects_mixed_int_and_str_overlap(self):
        with pytest.raises(ValueError, match="100"):
            assert_inter_patient([100, 101], ["100", "103"])
