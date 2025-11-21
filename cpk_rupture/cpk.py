"""
Process Capability Index (Cpk) calculation module.

Cpk measures how well a process meets specification limits.

This module provides two methods for Cpk calculation:
1. Normal Distribution Method (traditional): Uses mean and standard deviation
2. Peak Over Threshold (POT) Method: Uses Extreme Value Theory with pyextremes
"""

from dataclasses import dataclass
from typing import Union, Optional, Dict, Any
import numpy as np
import pandas as pd
import warnings

try:
    from pyextremes import get_extremes
    from scipy.stats import genpareto
    PYEXTREMES_AVAILABLE = True
except ImportError:
    PYEXTREMES_AVAILABLE = False
    warnings.warn(
        "pyextremes not available. POT method will not work. "
        "Install with: pip install pyextremes"
    )


@dataclass
class CPKResult:
    """Results from Cpk calculation."""

    cpk: float
    cpu: float  # Upper capability index
    cpl: float  # Lower capability index
    mean: float
    std: float
    upper_limit: float
    lower_limit: float
    n_samples: int
    method: str = "normal"  # "normal" or "pot"
    quantiles: Optional[Dict[str, float]] = None  # For POT method
    pot_params: Optional[Dict[str, Any]] = None  # For POT method

    def __repr__(self):
        method_str = f", method={self.method}"
        return (
            f"CPKResult(cpk={self.cpk:.3f}, cpu={self.cpu:.3f}, cpl={self.cpl:.3f}, "
            f"mean={self.mean:.3f}, std={self.std:.3f}, n={self.n_samples}{method_str})"
        )

    def is_capable(self, threshold: float = 1.33) -> bool:
        """
        Check if the process is capable based on Cpk threshold.

        A Cpk >= 1.33 is typically considered capable.

        Args:
            threshold: Minimum Cpk value for capability (default: 1.33)

        Returns:
            True if Cpk >= threshold
        """
        return self.cpk >= threshold


def calculate_cpk_normal(
    test_values: Union[np.ndarray, pd.Series, list],
    upper_limit: Union[float, np.ndarray, pd.Series, list],
    lower_limit: Union[float, np.ndarray, pd.Series, list],
    min_samples: int = 2
) -> CPKResult:
    """
    Calculate Process Capability Index (Cpk) using Normal Distribution method.

    This is the traditional method that assumes normal distribution.

    Cpk = min(Cpu, Cpl)
    where:
        Cpu = (USL - mean) / (3 * std)  # Upper capability
        Cpl = (mean - LSL) / (3 * std)  # Lower capability

    Args:
        test_values: Array of test/measurement values
        upper_limit: Upper specification limit(s) (USL)
        lower_limit: Lower specification limit(s) (LSL)
        min_samples: Minimum number of samples required for calculation

    Returns:
        CPKResult object containing Cpk and related metrics

    Raises:
        ValueError: If inputs are invalid or insufficient samples
    """
    # Convert inputs to numpy arrays
    test_values = np.asarray(test_values)

    # Handle scalar or array limits
    if np.isscalar(upper_limit):
        usl = float(upper_limit)
    else:
        upper_limit = np.asarray(upper_limit)
        usl = np.mean(upper_limit)  # Use mean if limits vary

    if np.isscalar(lower_limit):
        lsl = float(lower_limit)
    else:
        lower_limit = np.asarray(lower_limit)
        lsl = np.mean(lower_limit)  # Use mean if limits vary

    # Validate inputs
    n_samples = len(test_values)
    if n_samples < min_samples:
        raise ValueError(
            f"Insufficient samples: {n_samples} < {min_samples}"
        )

    if usl <= lsl:
        raise ValueError(
            f"Upper limit ({usl}) must be greater than lower limit ({lsl})"
        )

    # Remove NaN values
    valid_mask = ~np.isnan(test_values)
    test_values = test_values[valid_mask]

    if len(test_values) < min_samples:
        raise ValueError(
            f"Insufficient valid samples after removing NaN: {len(test_values)} < {min_samples}"
        )

    # Calculate statistics
    mean = np.mean(test_values)
    std = np.std(test_values, ddof=1)  # Sample standard deviation

    # Handle zero standard deviation
    if std == 0:
        # If all values are identical, check if they're within limits
        if lsl <= mean <= usl:
            cpu = cpl = cpk = np.inf
        else:
            cpu = cpl = cpk = 0.0
    else:
        # Calculate capability indices
        cpu = (usl - mean) / (3 * std)
        cpl = (mean - lsl) / (3 * std)
        cpk = min(cpu, cpl)

    return CPKResult(
        cpk=cpk,
        cpu=cpu,
        cpl=cpl,
        mean=mean,
        std=std,
        upper_limit=usl,
        lower_limit=lsl,
        n_samples=len(test_values),
        method="normal"
    )


def calculate_cpk_pot(
    test_values: Union[np.ndarray, pd.Series, list],
    upper_limit: Union[float, np.ndarray, pd.Series, list],
    lower_limit: Union[float, np.ndarray, pd.Series, list],
    min_samples: int = 30,
    extremes_type: str = "high",
    threshold_method: str = "quantile",
    threshold_value: float = 0.95,
    r: str = "24h"
) -> CPKResult:
    """
    Calculate Process Capability Index (Cpk) using Peak Over Threshold (POT) method.

    This method uses Extreme Value Theory (EVT) with the Generalized Pareto Distribution
    to model the tails of the distribution, making it suitable for non-normal processes
    and processes with extreme values.

    The POT-based Cpk is calculated as:
        Cpk_POT = min[(USL - Q_50)/(3*(Q_99.865 - Q_50)), (Q_50 - LSL)/(3*(Q_50 - Q_0.135))]

    Where Q_x are quantiles estimated from the fitted extreme value distribution.

    Args:
        test_values: Array of test/measurement values
        upper_limit: Upper specification limit(s) (USL)
        lower_limit: Lower specification limit(s) (LSL)
        min_samples: Minimum number of samples required (default: 30, POT needs more data)
        extremes_type: Type of extremes to extract ("high" or "low")
        threshold_method: Method for threshold selection ("quantile" or "value")
        threshold_value: Threshold quantile (0-1) or absolute value
        r: Block size for extremes extraction (e.g., "24h", "1D")

    Returns:
        CPKResult object containing Cpk and related metrics

    Raises:
        ValueError: If inputs are invalid or insufficient samples
        ImportError: If pyextremes is not available
    """
    if not PYEXTREMES_AVAILABLE:
        raise ImportError(
            "pyextremes is required for POT method. "
            "Install with: pip install pyextremes"
        )

    # Convert inputs to numpy arrays
    test_values = np.asarray(test_values)

    # Handle scalar or array limits
    if np.isscalar(upper_limit):
        usl = float(upper_limit)
    else:
        upper_limit = np.asarray(upper_limit)
        usl = np.mean(upper_limit)

    if np.isscalar(lower_limit):
        lsl = float(lower_limit)
    else:
        lower_limit = np.asarray(lower_limit)
        lsl = np.mean(lower_limit)

    # Validate inputs
    n_samples = len(test_values)
    if n_samples < min_samples:
        raise ValueError(
            f"Insufficient samples for POT method: {n_samples} < {min_samples}"
        )

    if usl <= lsl:
        raise ValueError(
            f"Upper limit ({usl}) must be greater than lower limit ({lsl})"
        )

    # Remove NaN values
    valid_mask = ~np.isnan(test_values)
    test_values = test_values[valid_mask]

    if len(test_values) < min_samples:
        raise ValueError(
            f"Insufficient valid samples after removing NaN: {len(test_values)} < {min_samples}"
        )

    # Convert to pandas Series for pyextremes
    ts = pd.Series(test_values, index=pd.date_range(start='2020-01-01', periods=len(test_values), freq='h'))

    # Calculate basic statistics (for compatibility)
    mean = np.median(test_values)  # Use median instead of mean for POT
    std = np.std(test_values, ddof=1)

    # Extract extremes and fit GPD
    try:
        # For upper tail (high extremes)
        extremes_high = get_extremes(
            ts=ts,
            method="POT",
            extremes_type="high",
            threshold=np.quantile(test_values, threshold_value)
        )

        # For lower tail (low extremes)
        extremes_low = get_extremes(
            ts=ts,
            method="POT",
            extremes_type="low",
            threshold=np.quantile(test_values, 1 - threshold_value)
        )

        # Fit GPD to extremes
        if len(extremes_high) > 5:
            # Fit GPD to upper tail excesses
            excesses_high = extremes_high.values - np.quantile(test_values, threshold_value)
            params_high = genpareto.fit(excesses_high)
        else:
            # Fallback to normal distribution if not enough extremes
            warnings.warn("Not enough upper extremes, using normal approximation")
            params_high = None

        if len(extremes_low) > 5:
            # Fit GPD to lower tail excesses
            excesses_low = np.quantile(test_values, 1 - threshold_value) - extremes_low.values
            params_low = genpareto.fit(excesses_low)
        else:
            warnings.warn("Not enough lower extremes, using normal approximation")
            params_low = None

        # Calculate quantiles using EVT
        # Q_50 (median)
        q_50 = np.median(test_values)

        # Q_99.865 (equivalent to +3 sigma in normal distribution)
        # This is the 99.865th percentile
        if params_high is not None:
            threshold_high = np.quantile(test_values, threshold_value)
            # Calculate high quantile using GPD
            prob_exceed = 1 - 0.99865
            n_exceed = len(extremes_high)
            n_total = len(test_values)
            # Probability of exceedance given threshold is exceeded
            cond_prob = prob_exceed / (n_exceed / n_total)
            if cond_prob < 1:
                q_99865 = threshold_high + genpareto.ppf(1 - cond_prob, *params_high)
            else:
                q_99865 = np.quantile(test_values, 0.99865)
        else:
            q_99865 = np.quantile(test_values, 0.99865)

        # Q_0.135 (equivalent to -3 sigma in normal distribution)
        # This is the 0.135th percentile
        if params_low is not None:
            threshold_low = np.quantile(test_values, 1 - threshold_value)
            prob_exceed = 0.00135
            n_exceed = len(extremes_low)
            n_total = len(test_values)
            cond_prob = prob_exceed / (n_exceed / n_total)
            if cond_prob < 1:
                q_00135 = threshold_low - genpareto.ppf(1 - cond_prob, *params_low)
            else:
                q_00135 = np.quantile(test_values, 0.00135)
        else:
            q_00135 = np.quantile(test_values, 0.00135)

        # Store quantiles
        quantiles = {
            "q_50": q_50,
            "q_99.865": q_99865,
            "q_0.135": q_00135
        }

        # Calculate POT-based Cpk
        # Cpu_POT = (USL - Q_50) / (3 * (Q_99.865 - Q_50))
        # Cpl_POT = (Q_50 - LSL) / (3 * (Q_50 - Q_0.135))

        spread_upper = q_99865 - q_50
        spread_lower = q_50 - q_00135

        if spread_upper > 0:
            cpu = (usl - q_50) / (3 * spread_upper)
        else:
            cpu = 0.0

        if spread_lower > 0:
            cpl = (q_50 - lsl) / (3 * spread_lower)
        else:
            cpl = 0.0

        cpk = min(cpu, cpl)

        # Store POT parameters
        pot_params = {
            "extremes_type": extremes_type,
            "threshold_method": threshold_method,
            "threshold_value": threshold_value,
            "n_extremes_high": len(extremes_high) if extremes_high is not None else 0,
            "n_extremes_low": len(extremes_low) if extremes_low is not None else 0,
            "gpd_params_high": params_high if params_high is not None else None,
            "gpd_params_low": params_low if params_low is not None else None
        }

    except Exception as e:
        warnings.warn(f"POT calculation failed: {e}. Falling back to normal method.")
        # Fallback to normal distribution method
        return calculate_cpk_normal(test_values, usl, lsl, min_samples=2)

    return CPKResult(
        cpk=cpk,
        cpu=cpu,
        cpl=cpl,
        mean=mean,
        std=std,
        upper_limit=usl,
        lower_limit=lsl,
        n_samples=len(test_values),
        method="pot",
        quantiles=quantiles,
        pot_params=pot_params
    )


def calculate_cpk(
    test_values: Union[np.ndarray, pd.Series, list],
    upper_limit: Union[float, np.ndarray, pd.Series, list],
    lower_limit: Union[float, np.ndarray, pd.Series, list],
    min_samples: int = 2,
    method: str = "normal",
    **kwargs
) -> CPKResult:
    """
    Calculate Process Capability Index (Cpk) using specified method.

    This is a wrapper function that calls either the normal distribution method
    or the Peak Over Threshold (POT) method based on the 'method' parameter.

    Args:
        test_values: Array of test/measurement values
        upper_limit: Upper specification limit(s) (USL)
        lower_limit: Lower specification limit(s) (LSL)
        min_samples: Minimum number of samples required for calculation
        method: Calculation method - "normal" or "pot" (default: "normal")
        **kwargs: Additional parameters for the selected method
            For POT method:
                - extremes_type: "high" or "low" (default: "high")
                - threshold_method: "quantile" or "value" (default: "quantile")
                - threshold_value: float (default: 0.95)
                - r: Block size (default: "24h")

    Returns:
        CPKResult object containing Cpk and related metrics

    Raises:
        ValueError: If inputs are invalid or method is unknown

    Examples:
        >>> # Normal distribution method
        >>> result = calculate_cpk(data, 10, 0, method="normal")

        >>> # POT method
        >>> result = calculate_cpk(data, 10, 0, method="pot", threshold_value=0.95)
    """
    method = method.lower()

    if method == "normal":
        return calculate_cpk_normal(
            test_values=test_values,
            upper_limit=upper_limit,
            lower_limit=lower_limit,
            min_samples=min_samples
        )
    elif method == "pot":
        # Extract POT-specific parameters
        pot_kwargs = {
            "min_samples": kwargs.get("min_samples", 30),
            "extremes_type": kwargs.get("extremes_type", "high"),
            "threshold_method": kwargs.get("threshold_method", "quantile"),
            "threshold_value": kwargs.get("threshold_value", 0.95),
            "r": kwargs.get("r", "24h")
        }
        return calculate_cpk_pot(
            test_values=test_values,
            upper_limit=upper_limit,
            lower_limit=lower_limit,
            **pot_kwargs
        )
    else:
        raise ValueError(
            f"Unknown method '{method}'. Valid options: 'normal', 'pot'"
        )
