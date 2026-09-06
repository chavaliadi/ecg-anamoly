"""Unit tests for abstract research interfaces."""

from typing import Any, Sequence
import numpy as np
import pytest

from ecg_pipeline.dsp.base import BaseRPeakDetector
from ecg_pipeline.features.base import BaseFeatureExtractor


class TestBaseRPeakDetectorInterface:
    """Verifies the BaseRPeakDetector contract."""

    def test_cannot_instantiate_abstract_detector(self):
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            BaseRPeakDetector()  # type: ignore

    def test_concrete_subclass_must_implement_detect(self):
        class IncompleteDetector(BaseRPeakDetector):
            pass

        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            IncompleteDetector()  # type: ignore

    def test_valid_subclass_instantiation(self):
        class DummyDetector(BaseRPeakDetector):
            def detect(
                self,
                signal: np.ndarray,
                sampling_rate: float,
                **kwargs: Any,
            ) -> np.ndarray:
                return np.array([10, 50, 90], dtype=np.int64)

        detector = DummyDetector()
        peaks = detector.detect(np.zeros(100), sampling_rate=360.0)
        assert isinstance(peaks, np.ndarray)
        assert np.array_equal(peaks, [10, 50, 90])


class TestBaseFeatureExtractorInterface:
    """Verifies the BaseFeatureExtractor contract."""

    def test_cannot_instantiate_abstract_extractor(self):
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            BaseFeatureExtractor()  # type: ignore

    def test_concrete_subclass_must_implement_all_abstract_members(self):
        class MissingExtract(BaseFeatureExtractor):
            @property
            def feature_names(self) -> Sequence[str]:
                return ["feat_1"]

        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            MissingExtract()  # type: ignore

        class MissingNames(BaseFeatureExtractor):
            def extract(
                self,
                signal: np.ndarray,
                r_peaks: np.ndarray,
                sampling_rate: float,
                **kwargs: Any,
            ) -> np.ndarray:
                return np.zeros((len(r_peaks), 1))

        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            MissingNames()  # type: ignore

    def test_valid_subclass_instantiation(self):
        class DummyExtractor(BaseFeatureExtractor):
            @property
            def feature_names(self) -> Sequence[str]:
                return ["test_rr", "test_amp"]

            def extract(
                self,
                signal: np.ndarray,
                r_peaks: np.ndarray,
                sampling_rate: float,
                **kwargs: Any,
            ) -> np.ndarray:
                return np.ones((len(r_peaks), len(self.feature_names)), dtype=np.float64)

        extractor = DummyExtractor()
        assert extractor.feature_names == ["test_rr", "test_amp"]
        feats = extractor.extract(np.zeros(100), np.array([10, 50]), 360.0)
        assert feats.shape == (2, 2)
        assert feats.dtype == np.float64
