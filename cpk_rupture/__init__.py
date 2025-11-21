"""
CPK Rupture - Time Series Segmentation and Process Capability Analysis

A library for segmenting time series data using change point detection (ruptures)
and calculating Cpk (process capability index) for each segment.
"""

from .segmentation import TimeSeriesSegmenter
from .cpk import calculate_cpk, calculate_cpk_normal, calculate_cpk_pot, CPKResult

__version__ = "0.2.0"
__all__ = [
    "TimeSeriesSegmenter",
    "calculate_cpk",
    "calculate_cpk_normal",
    "calculate_cpk_pot",
    "CPKResult"
]
