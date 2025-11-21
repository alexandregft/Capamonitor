"""Tests for CPK calculation module."""

import pytest
import numpy as np
from cpk_rupture.cpk import calculate_cpk, CPKResult


class TestCalculateCpk:
    """Test cases for calculate_cpk function."""

    def test_basic_cpk_calculation(self):
        """Test basic Cpk calculation with centered process."""
        # Process centered at 0, within limits
        test_values = np.random.normal(0, 0.5, 100)
        upper_limit = 3.0
        lower_limit = -3.0

        result = calculate_cpk(test_values, upper_limit, lower_limit)

        assert isinstance(result, CPKResult)
        assert result.cpk > 0
        assert result.cpu > 0
        assert result.cpl > 0
        assert result.n_samples == 100
        assert result.upper_limit == upper_limit
        assert result.lower_limit == lower_limit

    def test_cpk_equals_min_of_cpu_cpl(self):
        """Test that Cpk equals minimum of Cpu and Cpl."""
        test_values = np.array([1, 2, 3, 4, 5])
        result = calculate_cpk(test_values, 10, 0)

        assert result.cpk == min(result.cpu, result.cpl)

    def test_perfectly_centered_process(self):
        """Test process perfectly centered between limits."""
        # Mean = 5, which is center of [0, 10]
        test_values = np.random.normal(5, 0.5, 100)
        result = calculate_cpk(test_values, 10, 0)

        # Cpu and Cpl should be approximately equal
        assert abs(result.cpu - result.cpl) < 0.5

    def test_zero_standard_deviation_within_limits(self):
        """Test when all values are identical and within limits."""
        test_values = np.array([5.0] * 10)
        result = calculate_cpk(test_values, 10, 0)

        assert result.std == 0
        assert result.cpk == np.inf
        assert result.mean == 5.0

    def test_zero_standard_deviation_outside_limits(self):
        """Test when all values are identical but outside limits."""
        test_values = np.array([15.0] * 10)
        result = calculate_cpk(test_values, 10, 0)

        assert result.std == 0
        assert result.cpk == 0.0

    def test_invalid_limits(self):
        """Test error when upper limit <= lower limit."""
        test_values = np.array([1, 2, 3])

        with pytest.raises(ValueError, match="Upper limit.*must be greater than lower limit"):
            calculate_cpk(test_values, 5, 10)  # Inverted limits

    def test_insufficient_samples(self):
        """Test error when too few samples."""
        test_values = np.array([1])

        with pytest.raises(ValueError, match="Insufficient samples"):
            calculate_cpk(test_values, 10, 0, min_samples=2)

    def test_nan_handling(self):
        """Test that NaN values are removed."""
        test_values = np.array([1, 2, np.nan, 3, 4, np.nan, 5])
        result = calculate_cpk(test_values, 10, 0)

        assert result.n_samples == 5  # 2 NaN values removed

    def test_array_limits(self):
        """Test with varying limits (arrays)."""
        test_values = np.array([1, 2, 3, 4, 5])
        upper_limits = np.array([10, 10, 10, 10, 10])
        lower_limits = np.array([0, 0, 0, 0, 0])

        result = calculate_cpk(test_values, upper_limits, lower_limits)

        assert result.upper_limit == 10.0
        assert result.lower_limit == 0.0

    def test_is_capable_method(self):
        """Test the is_capable method."""
        # High Cpk - capable
        test_values = np.random.normal(0, 0.3, 100)
        result = calculate_cpk(test_values, 3, -3)
        assert result.is_capable(threshold=1.33)

        # Low Cpk - not capable
        test_values = np.random.normal(0, 1.5, 100)
        result = calculate_cpk(test_values, 3, -3)
        assert not result.is_capable(threshold=1.33)

    def test_list_input(self):
        """Test with list inputs instead of arrays."""
        test_values = [1, 2, 3, 4, 5]
        result = calculate_cpk(test_values, 10, 0)

        assert isinstance(result, CPKResult)
        assert result.n_samples == 5

    def test_pandas_series_input(self):
        """Test with pandas Series input."""
        import pandas as pd

        test_values = pd.Series([1, 2, 3, 4, 5])
        result = calculate_cpk(test_values, 10, 0)

        assert isinstance(result, CPKResult)
        assert result.n_samples == 5


class TestCPKResult:
    """Test cases for CPKResult dataclass."""

    def test_cpk_result_creation(self):
        """Test CPKResult creation."""
        result = CPKResult(
            cpk=1.5,
            cpu=1.6,
            cpl=1.5,
            mean=5.0,
            std=1.0,
            upper_limit=10.0,
            lower_limit=0.0,
            n_samples=100
        )

        assert result.cpk == 1.5
        assert result.cpu == 1.6
        assert result.cpl == 1.5
        assert result.mean == 5.0
        assert result.std == 1.0
        assert result.n_samples == 100

    def test_cpk_result_repr(self):
        """Test CPKResult string representation."""
        result = CPKResult(
            cpk=1.5,
            cpu=1.6,
            cpl=1.5,
            mean=5.0,
            std=1.0,
            upper_limit=10.0,
            lower_limit=0.0,
            n_samples=100
        )

        repr_str = repr(result)
        assert "cpk=1.500" in repr_str
        assert "cpu=1.600" in repr_str
        assert "mean=5.000" in repr_str
        assert "n=100" in repr_str


class TestCalculateCpkPOT:
    """Test cases for calculate_cpk_pot function (POT method)."""

    def test_pot_basic_calculation(self):
        """Test basic POT Cpk calculation."""
        # Generate sufficient samples for POT
        np.random.seed(42)
        test_values = np.random.standard_t(df=3, size=200) * 0.5
        upper_limit = 3.0
        lower_limit = -3.0

        try:
            from cpk_rupture.cpk import calculate_cpk_pot
            result = calculate_cpk_pot(test_values, upper_limit, lower_limit)

            assert isinstance(result, CPKResult)
            assert result.method == "pot"
            assert result.cpk > 0
            assert result.cpu > 0
            assert result.cpl > 0
            assert result.n_samples == 200
            assert result.quantiles is not None
            assert result.pot_params is not None
        except ImportError:
            pytest.skip("pyextremes not available")

    def test_pot_insufficient_samples(self):
        """Test POT with insufficient samples."""
        test_values = np.array([1, 2, 3, 4, 5])

        try:
            from cpk_rupture.cpk import calculate_cpk_pot
            with pytest.raises(ValueError, match="Insufficient samples"):
                calculate_cpk_pot(test_values, 10, 0, min_samples=30)
        except ImportError:
            pytest.skip("pyextremes not available")

    def test_pot_quantiles_structure(self):
        """Test that POT result contains proper quantiles."""
        np.random.seed(42)
        test_values = np.random.standard_t(df=3, size=200) * 0.5

        try:
            from cpk_rupture.cpk import calculate_cpk_pot
            result = calculate_cpk_pot(test_values, 3.0, -3.0)

            assert "q_50" in result.quantiles
            assert "q_99.865" in result.quantiles
            assert "q_0.135" in result.quantiles

            # Check quantile ordering
            assert result.quantiles["q_0.135"] < result.quantiles["q_50"]
            assert result.quantiles["q_50"] < result.quantiles["q_99.865"]
        except ImportError:
            pytest.skip("pyextremes not available")

    def test_pot_params_structure(self):
        """Test that POT result contains proper parameters."""
        np.random.seed(42)
        test_values = np.random.standard_t(df=3, size=200) * 0.5

        try:
            from cpk_rupture.cpk import calculate_cpk_pot
            result = calculate_cpk_pot(test_values, 3.0, -3.0)

            assert "n_extremes_high" in result.pot_params
            assert "n_extremes_low" in result.pot_params
            assert "threshold_value" in result.pot_params

            # Should detect some extremes
            assert result.pot_params["n_extremes_high"] >= 0
            assert result.pot_params["n_extremes_low"] >= 0
        except ImportError:
            pytest.skip("pyextremes not available")


class TestCalculateCpkWrapper:
    """Test cases for calculate_cpk wrapper function."""

    def test_wrapper_normal_method(self):
        """Test wrapper with normal method."""
        test_values = np.random.randn(100)
        result = calculate_cpk(test_values, 3, -3, method="normal")

        assert result.method == "normal"
        assert isinstance(result, CPKResult)

    def test_wrapper_pot_method(self):
        """Test wrapper with POT method."""
        np.random.seed(42)
        test_values = np.random.standard_t(df=3, size=200) * 0.5

        try:
            result = calculate_cpk(test_values, 3, -3, method="pot", threshold_value=0.95)

            assert result.method == "pot"
            assert isinstance(result, CPKResult)
            assert result.quantiles is not None
        except ImportError:
            pytest.skip("pyextremes not available")

    def test_wrapper_invalid_method(self):
        """Test wrapper with invalid method."""
        test_values = np.array([1, 2, 3, 4, 5])

        with pytest.raises(ValueError, match="Unknown method"):
            calculate_cpk(test_values, 10, 0, method="invalid")

    def test_wrapper_method_case_insensitive(self):
        """Test that method parameter is case insensitive."""
        test_values = np.random.randn(100)

        result1 = calculate_cpk(test_values, 3, -3, method="NORMAL")
        result2 = calculate_cpk(test_values, 3, -3, method="Normal")
        result3 = calculate_cpk(test_values, 3, -3, method="normal")

        assert result1.method == "normal"
        assert result2.method == "normal"
        assert result3.method == "normal"
