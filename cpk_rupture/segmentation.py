"""
Time series segmentation using change point detection (ruptures library).
"""

from typing import List, Dict, Union, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import pandas as pd
import ruptures as rpt

from .cpk import calculate_cpk, CPKResult


@dataclass
class Segment:
    """Represents a time series segment with Cpk analysis."""

    start_idx: int
    end_idx: int
    cpk_result: CPKResult
    test_values: np.ndarray
    upper_limits: np.ndarray
    lower_limits: np.ndarray

    def __repr__(self):
        return (
            f"Segment(idx=[{self.start_idx}:{self.end_idx}], "
            f"n={len(self.test_values)}, cpk={self.cpk_result.cpk:.3f})"
        )


class TimeSeriesSegmenter:
    """
    Segments time series data using change point detection and calculates Cpk for each segment.

    This class uses the ruptures library to detect change points in time series data,
    then calculates the process capability index (Cpk) for each detected segment.

    Example:
        >>> segmenter = TimeSeriesSegmenter(
        ...     model="l2",
        ...     n_bkps=5,
        ...     min_size=10
        ... )
        >>> results = segmenter.fit_predict(df)
    """

    def __init__(
        self,
        model: str = "l2",
        n_bkps: Optional[int] = None,
        pen: Optional[float] = None,
        epsilon: Optional[float] = None,
        min_size: int = 5,
        jump: int = 1,
        min_cpk_samples: int = 2,
        cpk_method: str = "normal",
        cpk_kwargs: Optional[Dict] = None,
        **kwargs
    ):
        """
        Initialize the TimeSeriesSegmenter.

        Args:
            model: Ruptures model to use. Options:
                - "l2": Least squared deviation (default)
                - "l1": Least absolute deviation
                - "rbf": Radial basis function
                - "linear": Linear model
                - "normal": Gaussian process
                - "ar": Autoregressive model
                - "rank": Rank-based cost
                - "mahalanobis": Mahalanobis-based cost
            n_bkps: Number of breakpoints to detect (for Dynp, Pelt, BottomUp)
            pen: Penalty value (for Pelt algorithm)
            epsilon: Threshold value (for BottomUp algorithm)
            min_size: Minimum segment size (number of samples)
            jump: Subsample parameter (jump > 1 speeds up computation)
            min_cpk_samples: Minimum samples required for Cpk calculation
            cpk_method: Method for Cpk calculation ("normal" or "pot")
            cpk_kwargs: Additional parameters for Cpk calculation method
            **kwargs: Additional parameters passed to the ruptures model
        """
        self.model_name = model
        self.n_bkps = n_bkps
        self.pen = pen
        self.epsilon = epsilon
        self.min_size = min_size
        self.jump = jump
        self.min_cpk_samples = min_cpk_samples
        self.cpk_method = cpk_method
        self.cpk_kwargs = cpk_kwargs if cpk_kwargs is not None else {}
        self.model_kwargs = kwargs

        self._validate_params()

    def _validate_params(self):
        """Validate initialization parameters."""
        valid_models = ["l2", "l1", "rbf", "linear", "normal", "ar", "rank", "mahalanobis"]
        if self.model_name not in valid_models:
            raise ValueError(
                f"Invalid model '{self.model_name}'. "
                f"Valid options: {valid_models}"
            )

        if self.n_bkps is not None and self.n_bkps < 0:
            raise ValueError(f"n_bkps must be non-negative, got {self.n_bkps}")

        if self.min_size < 1:
            raise ValueError(f"min_size must be >= 1, got {self.min_size}")

    def _create_ruptures_model(self, signal: np.ndarray) -> rpt.BaseEstimator:
        """
        Create a ruptures detection model.

        Args:
            signal: Input signal for segmentation

        Returns:
            Configured ruptures model
        """
        # Map model names to ruptures cost functions
        cost_map = {
            "l2": "l2",
            "l1": "l1",
            "rbf": "rbf",
            "linear": "linear",
            "normal": "normal",
            "ar": "ar",
            "rank": "rank",
            "mahalanobis": "mahalanobis"
        }

        cost_function = cost_map[self.model_name]

        # Create base model with cost function
        model = rpt.Pelt(
            model=cost_function,
            min_size=self.min_size,
            jump=self.jump,
            **self.model_kwargs
        )

        return model

    def _detect_breakpoints(
        self,
        signal: np.ndarray,
        algorithm: str = "auto"
    ) -> List[int]:
        """
        Detect change points in the signal.

        Args:
            signal: Input signal (1D or 2D array)
            algorithm: Detection algorithm ("auto", "pelt", "dynp", "bottomup")

        Returns:
            List of breakpoint indices (includes end of signal)
        """
        # Ensure signal is 2D for ruptures
        if signal.ndim == 1:
            signal = signal.reshape(-1, 1)

        # Auto-select algorithm based on parameters
        if algorithm == "auto":
            if self.pen is not None:
                algorithm = "pelt"
            elif self.epsilon is not None:
                algorithm = "bottomup"
            elif self.n_bkps is not None:
                algorithm = "dynp"
            else:
                algorithm = "pelt"
                # Use default penalty if not specified
                if self.pen is None:
                    self.pen = 1.0

        # Create and fit model based on algorithm
        if algorithm == "pelt":
            model = rpt.Pelt(
                model=self.model_name,
                min_size=self.min_size,
                jump=self.jump,
                **self.model_kwargs
            )
            model.fit(signal)
            pen = self.pen if self.pen is not None else 1.0
            breakpoints = model.predict(pen=pen)

        elif algorithm == "dynp":
            if self.n_bkps is None:
                raise ValueError("n_bkps must be specified for Dynp algorithm")
            model = rpt.Dynp(
                model=self.model_name,
                min_size=self.min_size,
                jump=self.jump,
                **self.model_kwargs
            )
            model.fit(signal)
            breakpoints = model.predict(n_bkps=self.n_bkps)

        elif algorithm == "bottomup":
            if self.epsilon is None:
                raise ValueError("epsilon must be specified for BottomUp algorithm")
            model = rpt.BottomUp(
                model=self.model_name,
                min_size=self.min_size,
                jump=self.jump,
                **self.model_kwargs
            )
            model.fit(signal)
            breakpoints = model.predict(epsilon=self.epsilon)

        else:
            raise ValueError(
                f"Invalid algorithm '{algorithm}'. "
                "Valid options: 'auto', 'pelt', 'dynp', 'bottomup'"
            )

        return breakpoints

    def fit_predict(
        self,
        data: Union[pd.DataFrame, Dict[str, np.ndarray]],
        test_column: str = "test_values",
        upper_column: str = "upper_limit",
        lower_column: str = "lower_limit",
        algorithm: str = "auto"
    ) -> List[Segment]:
        """
        Segment time series and calculate Cpk for each segment.

        Args:
            data: DataFrame or dict with columns/keys:
                - test_values: Measured values
                - upper_limit: Upper specification limits
                - lower_limit: Lower specification limits
            test_column: Name of the test values column
            upper_column: Name of the upper limit column
            lower_column: Name of the lower limit column
            algorithm: Ruptures algorithm ("auto", "pelt", "dynp", "bottomup")

        Returns:
            List of Segment objects with Cpk analysis

        Raises:
            ValueError: If required columns are missing or data is invalid
        """
        # Extract data
        if isinstance(data, pd.DataFrame):
            test_values = data[test_column].values
            upper_limits = data[upper_column].values
            lower_limits = data[lower_column].values
        elif isinstance(data, dict):
            test_values = np.asarray(data[test_column])
            upper_limits = np.asarray(data[upper_column])
            lower_limits = np.asarray(data[lower_column])
        else:
            raise ValueError(
                "data must be a pandas DataFrame or dictionary"
            )

        # Validate data
        if len(test_values) != len(upper_limits) or len(test_values) != len(lower_limits):
            raise ValueError(
                "All input arrays must have the same length"
            )

        # Detect breakpoints using test_values
        breakpoints = self._detect_breakpoints(test_values, algorithm=algorithm)

        # Create segments
        segments = []
        start_idx = 0

        for end_idx in breakpoints:
            # Extract segment data
            segment_values = test_values[start_idx:end_idx]
            segment_upper = upper_limits[start_idx:end_idx]
            segment_lower = lower_limits[start_idx:end_idx]

            # Calculate Cpk for this segment
            try:
                cpk_result = calculate_cpk(
                    test_values=segment_values,
                    upper_limit=segment_upper,
                    lower_limit=segment_lower,
                    min_samples=self.min_cpk_samples,
                    method=self.cpk_method,
                    **self.cpk_kwargs
                )

                segment = Segment(
                    start_idx=start_idx,
                    end_idx=end_idx,
                    cpk_result=cpk_result,
                    test_values=segment_values,
                    upper_limits=segment_upper,
                    lower_limits=segment_lower
                )
                segments.append(segment)

            except ValueError as e:
                # Skip segments that don't have enough samples
                print(f"Warning: Skipping segment [{start_idx}:{end_idx}]: {e}")

            start_idx = end_idx

        return segments

    def get_summary(self, segments: List[Segment]) -> pd.DataFrame:
        """
        Get a summary DataFrame of all segments and their Cpk values.

        Args:
            segments: List of Segment objects from fit_predict()

        Returns:
            DataFrame with segment summary
        """
        summary_data = []
        for i, seg in enumerate(segments):
            summary_data.append({
                "segment_id": i,
                "start_idx": seg.start_idx,
                "end_idx": seg.end_idx,
                "n_samples": seg.cpk_result.n_samples,
                "method": seg.cpk_result.method,
                "cpk": seg.cpk_result.cpk,
                "cpu": seg.cpk_result.cpu,
                "cpl": seg.cpk_result.cpl,
                "mean": seg.cpk_result.mean,
                "std": seg.cpk_result.std,
                "upper_limit": seg.cpk_result.upper_limit,
                "lower_limit": seg.cpk_result.lower_limit,
                "is_capable": seg.cpk_result.is_capable()
            })

        return pd.DataFrame(summary_data)
