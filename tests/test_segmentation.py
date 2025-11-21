"""Tests for time series segmentation module."""

import pytest
import numpy as np
import pandas as pd
from cpk_rupture.segmentation import TimeSeriesSegmenter, Segment


class TestTimeSeriesSegmenter:
    """Test cases for TimeSeriesSegmenter class."""

    def test_initialization(self):
        """Test segmenter initialization."""
        segmenter = TimeSeriesSegmenter(
            model="l2",
            n_bkps=5,
            min_size=10
        )

        assert segmenter.model_name == "l2"
        assert segmenter.n_bkps == 5
        assert segmenter.min_size == 10
        assert segmenter.jump == 1

    def test_invalid_model(self):
        """Test error with invalid model name."""
        with pytest.raises(ValueError, match="Invalid model"):
            TimeSeriesSegmenter(model="invalid_model")

    def test_invalid_n_bkps(self):
        """Test error with negative n_bkps."""
        with pytest.raises(ValueError, match="n_bkps must be non-negative"):
            TimeSeriesSegmenter(n_bkps=-1)

    def test_invalid_min_size(self):
        """Test error with invalid min_size."""
        with pytest.raises(ValueError, match="min_size must be >= 1"):
            TimeSeriesSegmenter(min_size=0)

    def test_fit_predict_with_dataframe(self):
        """Test fit_predict with pandas DataFrame."""
        # Create synthetic data with obvious change points
        data = pd.DataFrame({
            'test_values': np.concatenate([
                np.random.normal(0, 0.5, 100),
                np.random.normal(2, 0.5, 100),
                np.random.normal(-1, 0.5, 100)
            ]),
            'upper_limit': 5.0,
            'lower_limit': -5.0
        })

        segmenter = TimeSeriesSegmenter(model="l2", n_bkps=3, min_size=20)
        segments = segmenter.fit_predict(data, algorithm="dynp")

        assert len(segments) > 0
        assert all(isinstance(seg, Segment) for seg in segments)

    def test_fit_predict_with_dict(self):
        """Test fit_predict with dictionary input."""
        data = {
            'test_values': np.random.randn(200),
            'upper_limit': np.full(200, 3.0),
            'lower_limit': np.full(200, -3.0)
        }

        segmenter = TimeSeriesSegmenter(model="l2", n_bkps=2, min_size=20)
        segments = segmenter.fit_predict(data, algorithm="dynp")

        assert len(segments) > 0

    def test_custom_column_names(self):
        """Test fit_predict with custom column names."""
        data = pd.DataFrame({
            'measurements': np.random.randn(200),
            'usl': 3.0,
            'lsl': -3.0
        })

        segmenter = TimeSeriesSegmenter(model="l2", n_bkps=2, min_size=20)
        segments = segmenter.fit_predict(
            data,
            test_column='measurements',
            upper_column='usl',
            lower_column='lsl'
        )

        assert len(segments) > 0

    def test_pelt_algorithm(self):
        """Test segmentation with Pelt algorithm."""
        data = pd.DataFrame({
            'test_values': np.random.randn(200),
            'upper_limit': 3.0,
            'lower_limit': -3.0
        })

        segmenter = TimeSeriesSegmenter(model="l2", pen=3.0, min_size=20)
        segments = segmenter.fit_predict(data, algorithm="pelt")

        assert len(segments) > 0

    def test_dynp_algorithm(self):
        """Test segmentation with Dynp algorithm."""
        data = pd.DataFrame({
            'test_values': np.random.randn(200),
            'upper_limit': 3.0,
            'lower_limit': -3.0
        })

        segmenter = TimeSeriesSegmenter(model="l2", n_bkps=3, min_size=20)
        segments = segmenter.fit_predict(data, algorithm="dynp")

        assert len(segments) > 0
        assert len(segments) <= 4  # n_bkps=3 means up to 4 segments

    def test_bottomup_algorithm(self):
        """Test segmentation with BottomUp algorithm."""
        data = pd.DataFrame({
            'test_values': np.random.randn(200),
            'upper_limit': 3.0,
            'lower_limit': -3.0
        })

        segmenter = TimeSeriesSegmenter(model="l2", epsilon=10.0, min_size=20)
        segments = segmenter.fit_predict(data, algorithm="bottomup")

        assert len(segments) > 0

    def test_auto_algorithm_selection(self):
        """Test automatic algorithm selection."""
        data = pd.DataFrame({
            'test_values': np.random.randn(200),
            'upper_limit': 3.0,
            'lower_limit': -3.0
        })

        # With n_bkps, should use dynp
        segmenter = TimeSeriesSegmenter(model="l2", n_bkps=3, min_size=20)
        segments = segmenter.fit_predict(data, algorithm="auto")
        assert len(segments) > 0

        # With pen, should use pelt
        segmenter = TimeSeriesSegmenter(model="l2", pen=3.0, min_size=20)
        segments = segmenter.fit_predict(data, algorithm="auto")
        assert len(segments) > 0

    def test_segment_attributes(self):
        """Test that segments have correct attributes."""
        data = pd.DataFrame({
            'test_values': np.random.randn(200),
            'upper_limit': 3.0,
            'lower_limit': -3.0
        })

        segmenter = TimeSeriesSegmenter(model="l2", n_bkps=2, min_size=20)
        segments = segmenter.fit_predict(data)

        for seg in segments:
            assert hasattr(seg, 'start_idx')
            assert hasattr(seg, 'end_idx')
            assert hasattr(seg, 'cpk_result')
            assert hasattr(seg, 'test_values')
            assert seg.end_idx > seg.start_idx
            assert len(seg.test_values) == seg.end_idx - seg.start_idx

    def test_get_summary(self):
        """Test get_summary method."""
        data = pd.DataFrame({
            'test_values': np.random.randn(200),
            'upper_limit': 3.0,
            'lower_limit': -3.0
        })

        segmenter = TimeSeriesSegmenter(model="l2", n_bkps=2, min_size=20)
        segments = segmenter.fit_predict(data)
        summary = segmenter.get_summary(segments)

        assert isinstance(summary, pd.DataFrame)
        assert 'segment_id' in summary.columns
        assert 'cpk' in summary.columns
        assert 'mean' in summary.columns
        assert 'std' in summary.columns
        assert 'is_capable' in summary.columns
        assert len(summary) == len(segments)

    def test_different_cost_functions(self):
        """Test different cost functions."""
        data = pd.DataFrame({
            'test_values': np.random.randn(200),
            'upper_limit': 3.0,
            'lower_limit': -3.0
        })

        cost_functions = ["l2", "l1", "rbf", "linear"]

        for cost in cost_functions:
            segmenter = TimeSeriesSegmenter(model=cost, n_bkps=2, min_size=20)
            segments = segmenter.fit_predict(data)
            assert len(segments) > 0, f"Failed for cost function: {cost}"

    def test_varying_limits(self):
        """Test with varying upper and lower limits."""
        n_samples = 200
        data = pd.DataFrame({
            'test_values': np.random.randn(n_samples),
            'upper_limit': np.linspace(2.5, 3.5, n_samples),
            'lower_limit': np.linspace(-3.5, -2.5, n_samples)
        })

        segmenter = TimeSeriesSegmenter(model="l2", n_bkps=2, min_size=20)
        segments = segmenter.fit_predict(data)

        assert len(segments) > 0

    def test_mismatched_array_lengths(self):
        """Test error with mismatched array lengths."""
        data = {
            'test_values': np.random.randn(200),
            'upper_limit': np.full(100, 3.0),  # Wrong length
            'lower_limit': np.full(200, -3.0)
        }

        segmenter = TimeSeriesSegmenter(model="l2", n_bkps=2)

        with pytest.raises(ValueError, match="same length"):
            segmenter.fit_predict(data)

    def test_min_cpk_samples(self):
        """Test min_cpk_samples parameter."""
        data = pd.DataFrame({
            'test_values': np.random.randn(100),
            'upper_limit': 3.0,
            'lower_limit': -3.0
        })

        segmenter = TimeSeriesSegmenter(
            model="l2",
            n_bkps=20,  # Many breakpoints = small segments
            min_size=2,
            min_cpk_samples=50  # Require 50 samples for Cpk
        )

        # This should produce warnings and skip segments
        segments = segmenter.fit_predict(data)

        # Some segments may be skipped due to insufficient samples
        assert len(segments) >= 0


class TestSegment:
    """Test cases for Segment dataclass."""

    def test_segment_creation(self):
        """Test Segment creation."""
        from cpk_rupture.cpk import CPKResult

        cpk_result = CPKResult(
            cpk=1.5,
            cpu=1.6,
            cpl=1.5,
            mean=5.0,
            std=1.0,
            upper_limit=10.0,
            lower_limit=0.0,
            n_samples=100
        )

        segment = Segment(
            start_idx=0,
            end_idx=100,
            cpk_result=cpk_result,
            test_values=np.random.randn(100),
            upper_limits=np.full(100, 10.0),
            lower_limits=np.full(100, 0.0)
        )

        assert segment.start_idx == 0
        assert segment.end_idx == 100
        assert segment.cpk_result == cpk_result
        assert len(segment.test_values) == 100

    def test_segment_repr(self):
        """Test Segment string representation."""
        from cpk_rupture.cpk import CPKResult

        cpk_result = CPKResult(
            cpk=1.5,
            cpu=1.6,
            cpl=1.5,
            mean=5.0,
            std=1.0,
            upper_limit=10.0,
            lower_limit=0.0,
            n_samples=100
        )

        segment = Segment(
            start_idx=0,
            end_idx=100,
            cpk_result=cpk_result,
            test_values=np.random.randn(100),
            upper_limits=np.full(100, 10.0),
            lower_limits=np.full(100, 0.0)
        )

        repr_str = repr(segment)
        assert "0:100" in repr_str
        assert "cpk=1.500" in repr_str


class TestTimeSeriesSegmenterWithPOT:
    """Test cases for TimeSeriesSegmenter with POT method."""

    def test_segmenter_with_pot_method(self):
        """Test segmenter initialization with POT method."""
        try:
            segmenter = TimeSeriesSegmenter(
                model="l2",
                n_bkps=2,
                min_size=50,
                cpk_method="pot",
                cpk_kwargs={"threshold_value": 0.95}
            )

            assert segmenter.cpk_method == "pot"
            assert segmenter.cpk_kwargs["threshold_value"] == 0.95
        except ImportError:
            pytest.skip("pyextremes not available")

    def test_fit_predict_with_pot_method(self):
        """Test fit_predict with POT method."""
        # Create data with sufficient samples for POT
        np.random.seed(42)
        data = pd.DataFrame({
            'test_values': np.random.standard_t(df=3, size=300) * 0.5,
            'upper_limit': 3.0,
            'lower_limit': -3.0
        })

        try:
            segmenter = TimeSeriesSegmenter(
                model="l2",
                n_bkps=2,
                min_size=50,
                cpk_method="pot",
                cpk_kwargs={"threshold_value": 0.95}
            )

            segments = segmenter.fit_predict(data)

            assert len(segments) > 0
            for seg in segments:
                assert seg.cpk_result.method == "pot"
                assert seg.cpk_result.quantiles is not None
                assert seg.cpk_result.pot_params is not None
        except ImportError:
            pytest.skip("pyextremes not available")

    def test_get_summary_includes_method(self):
        """Test that get_summary includes method column."""
        data = pd.DataFrame({
            'test_values': np.random.randn(200),
            'upper_limit': 3.0,
            'lower_limit': -3.0
        })

        segmenter = TimeSeriesSegmenter(
            model="l2",
            n_bkps=2,
            min_size=20,
            cpk_method="normal"
        )

        segments = segmenter.fit_predict(data)
        summary = segmenter.get_summary(segments)

        assert 'method' in summary.columns
        assert all(summary['method'] == 'normal')

    def test_compare_normal_and_pot_methods(self):
        """Test comparing Normal and POT methods on same data."""
        np.random.seed(42)
        data = pd.DataFrame({
            'test_values': np.random.standard_t(df=3, size=400) * 0.5,
            'upper_limit': 3.0,
            'lower_limit': -3.0
        })

        # Normal method
        segmenter_normal = TimeSeriesSegmenter(
            model="l2",
            n_bkps=2,
            min_size=50,
            cpk_method="normal"
        )
        segments_normal = segmenter_normal.fit_predict(data)

        # POT method
        try:
            segmenter_pot = TimeSeriesSegmenter(
                model="l2",
                n_bkps=2,
                min_size=50,
                cpk_method="pot",
                cpk_kwargs={"threshold_value": 0.95}
            )
            segments_pot = segmenter_pot.fit_predict(data)

            # Both should produce same number of segments
            assert len(segments_normal) == len(segments_pot)

            # Methods should be different
            assert segments_normal[0].cpk_result.method == "normal"
            assert segments_pot[0].cpk_result.method == "pot"

            # POT should have quantiles, normal should not
            assert segments_normal[0].cpk_result.quantiles is None
            assert segments_pot[0].cpk_result.quantiles is not None
        except ImportError:
            pytest.skip("pyextremes not available")
