"""
Quick start example for cpk_rupture library.
"""

import numpy as np
import pandas as pd
from cpk_rupture import TimeSeriesSegmenter

# Create sample data with 3 regimes
np.random.seed(42)
data_parts = [
    np.random.normal(0, 0.5, 300),    # Regime 1: mean=0, std=0.5
    np.random.normal(1.5, 0.3, 400),  # Regime 2: mean=1.5, std=0.3
    np.random.normal(-0.5, 0.6, 300)  # Regime 3: mean=-0.5, std=0.6
]

data = pd.DataFrame({
    'test_values': np.concatenate(data_parts),
    'upper_limit': 3.0,
    'lower_limit': -3.0
})

print("Data shape:", data.shape)
print("\nFirst few rows:")
print(data.head())

# Create segmenter and analyze
segmenter = TimeSeriesSegmenter(
    model="l2",
    n_bkps=3,
    min_size=50
)

segments = segmenter.fit_predict(data)

print(f"\nDetected {len(segments)} segments:")
for i, seg in enumerate(segments):
    print(f"  Segment {i}: [{seg.start_idx}:{seg.end_idx}], "
          f"Cpk={seg.cpk_result.cpk:.3f}, "
          f"Capable={seg.cpk_result.is_capable()}")

# Get summary
summary = segmenter.get_summary(segments)
print("\nSummary:")
print(summary[['segment_id', 'start_idx', 'end_idx', 'cpk', 'mean', 'is_capable']])
