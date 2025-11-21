# CPK Rupture

A Python library for time series segmentation using change point detection (via the [ruptures](https://github.com/deepcharles/ruptures) library) and Process Capability Index (Cpk) analysis for each detected segment.

## Features

- **Time Series Segmentation**: Detect change points in your time series data using multiple algorithms (Pelt, Dynp, BottomUp)
- **Multiple Cost Functions**: Support for L2, L1, RBF, Linear, Normal, AR, Rank, and Mahalanobis cost functions
- **Two Cpk Calculation Methods**:
  - **Normal Distribution Method**: Traditional approach using mean and standard deviation
  - **Peak Over Threshold (POT) Method**: Advanced method using Extreme Value Theory for non-normal distributions
- **Flexible Parameterization**: Fine-tune segmentation with customizable parameters
- **Easy to Use**: Simple API for quick analysis

## Installation

```bash
pip install -r requirements.txt
```

Or install the package:

```bash
pip install -e .
```

## Quick Start

```python
import pandas as pd
import numpy as np
from cpk_rupture import TimeSeriesSegmenter

# Create sample data
n_points = 1000
data = pd.DataFrame({
    'test_values': np.random.randn(n_points),
    'upper_limit': 2.0,
    'lower_limit': -2.0
})

# Create segmenter
segmenter = TimeSeriesSegmenter(
    model="l2",          # Cost function
    n_bkps=5,           # Number of breakpoints
    min_size=10         # Minimum segment size
)

# Segment and analyze
segments = segmenter.fit_predict(data)

# Get summary
summary_df = segmenter.get_summary(segments)
print(summary_df)
```

## Usage Examples

### Example 1: Basic Segmentation with Pelt Algorithm

```python
from cpk_rupture import TimeSeriesSegmenter

# Use Pelt algorithm with penalty parameter
segmenter = TimeSeriesSegmenter(
    model="l2",
    pen=3.0,           # Penalty value (higher = fewer breakpoints)
    min_size=10
)

segments = segmenter.fit_predict(data, algorithm="pelt")
```

### Example 2: Fixed Number of Breakpoints

```python
# Use Dynp algorithm for exactly 10 breakpoints
segmenter = TimeSeriesSegmenter(
    model="l1",
    n_bkps=10,
    min_size=5
)

segments = segmenter.fit_predict(data, algorithm="dynp")
```

### Example 3: Bottom-Up Algorithm

```python
# Use BottomUp algorithm with epsilon threshold
segmenter = TimeSeriesSegmenter(
    model="rbf",
    epsilon=10.0,      # Merge threshold
    min_size=15
)

segments = segmenter.fit_predict(data, algorithm="bottomup")
```

### Example 4: Custom Column Names

```python
# Use custom column names
data = pd.DataFrame({
    'measurements': np.random.randn(1000),
    'usl': 3.0,
    'lsl': -3.0
})

segmenter = TimeSeriesSegmenter(model="l2", n_bkps=5)
segments = segmenter.fit_predict(
    data,
    test_column='measurements',
    upper_column='usl',
    lower_column='lsl'
)
```

### Example 5: Analyzing Results

```python
# Analyze segments
for i, segment in enumerate(segments):
    print(f"\nSegment {i}:")
    print(f"  Range: [{segment.start_idx}:{segment.end_idx}]")
    print(f"  Samples: {segment.cpk_result.n_samples}")
    print(f"  Cpk: {segment.cpk_result.cpk:.3f}")
    print(f"  Mean: {segment.cpk_result.mean:.3f}")
    print(f"  Std: {segment.cpk_result.std:.3f}")
    print(f"  Capable: {segment.cpk_result.is_capable()}")

# Get summary DataFrame
summary = segmenter.get_summary(segments)
print(summary[['segment_id', 'n_samples', 'cpk', 'mean', 'is_capable']])
```

### Example 6: Using POT Method for Non-Normal Data

```python
from cpk_rupture import TimeSeriesSegmenter, calculate_cpk

# For non-normal distributions with heavy tails or outliers
# Use the POT (Peak Over Threshold) method
segmenter = TimeSeriesSegmenter(
    model="l2",
    n_bkps=5,
    min_size=50,        # POT needs more samples
    cpk_method="pot",   # Use POT method instead of normal
    cpk_kwargs={
        "threshold_value": 0.95  # Use 95th percentile as threshold
    }
)

segments = segmenter.fit_predict(data)

# POT results include quantile information
for seg in segments:
    print(f"Segment Cpk: {seg.cpk_result.cpk:.3f}")
    print(f"Method: {seg.cpk_result.method}")
    if seg.cpk_result.quantiles:
        print(f"Quantiles: {seg.cpk_result.quantiles}")
```

### Example 7: Comparing Normal and POT Methods

```python
from cpk_rupture import calculate_cpk_normal, calculate_cpk_pot

# Calculate using both methods
result_normal = calculate_cpk_normal(
    test_values=data['test_values'],
    upper_limit=3.0,
    lower_limit=-3.0
)

result_pot = calculate_cpk_pot(
    test_values=data['test_values'],
    upper_limit=3.0,
    lower_limit=-3.0,
    threshold_value=0.95
)

print(f"Normal method Cpk: {result_normal.cpk:.3f}")
print(f"POT method Cpk: {result_pot.cpk:.3f}")
```

## Cpk Calculation Methods

This library provides two methods for calculating Cpk:

### 1. Normal Distribution Method (Traditional)

**When to use:**
- Data follows normal (Gaussian) distribution
- No heavy tails or extreme outliers
- Quick calculation with minimal data (min 2 samples)

**Formula:**
```
Cpk = min(Cpu, Cpl)
Cpu = (USL - mean) / (3 × σ)
Cpl = (mean - LSL) / (3 × σ)
```

**Usage:**
```python
segmenter = TimeSeriesSegmenter(cpk_method="normal")
# or
result = calculate_cpk(data, usl, lsl, method="normal")
```

### 2. Peak Over Threshold (POT) Method (Advanced)

**When to use:**
- Non-normal distributions
- Heavy-tailed data
- Presence of outliers or extreme values
- Skewed distributions

**Formula:**
```
Cpk_POT = min(Cpu_POT, Cpl_POT)
Cpu_POT = (USL - Q_50) / (3 × (Q_99.865 - Q_50))
Cpl_POT = (Q_50 - LSL) / (3 × (Q_50 - Q_0.135))
```

Where Q_x are quantiles estimated using Extreme Value Theory (Generalized Pareto Distribution).

**Usage:**
```python
segmenter = TimeSeriesSegmenter(
    cpk_method="pot",
    cpk_kwargs={"threshold_value": 0.95}
)
# or
result = calculate_cpk(data, usl, lsl, method="pot", threshold_value=0.95)
```

**POT Parameters:**
- `threshold_value` (default: 0.95): Quantile threshold for extremes detection
  - Lower (0.90): More extremes, more stable estimates
  - Higher (0.98): Fewer extremes, focus on true extremes
- `min_samples` (default: 30): Minimum samples required for POT

**Key Advantages of POT:**
1. No normality assumption required
2. Better tail modeling using Extreme Value Theory
3. Robust to outliers
4. More accurate extreme quantile estimation
5. Suitable for processes with non-constant variance

## Understanding Cpk

The Process Capability Index (Cpk) measures how well a process meets specification limits:

- **Cpk = min(Cpu, Cpl)**
  - **Cpu** = (USL - μ) / (3σ) - Upper capability
  - **Cpl** = (μ - LSL) / (3σ) - Lower capability

Where:
- USL = Upper Specification Limit
- LSL = Lower Specification Limit
- μ = Process mean
- σ = Process standard deviation

**Interpretation:**
- **Cpk < 1.0**: Process not capable (produces defects)
- **Cpk = 1.0**: Process barely capable (3σ fits exactly)
- **Cpk = 1.33**: Industry standard for capable process
- **Cpk > 1.67**: Excellent process capability

## API Reference

### TimeSeriesSegmenter

Main class for segmenting time series and calculating Cpk.

#### Parameters

- `model` (str): Cost function to use
  - Options: "l2", "l1", "rbf", "linear", "normal", "ar", "rank", "mahalanobis"
  - Default: "l2"
- `n_bkps` (int, optional): Number of breakpoints (for Dynp algorithm)
- `pen` (float, optional): Penalty value (for Pelt algorithm)
- `epsilon` (float, optional): Threshold value (for BottomUp algorithm)
- `min_size` (int): Minimum segment size in samples
  - Default: 5
- `jump` (int): Subsample parameter (jump > 1 speeds up computation)
  - Default: 1
- `min_cpk_samples` (int): Minimum samples required for Cpk calculation
  - Default: 2

#### Methods

**fit_predict(data, test_column='test_values', upper_column='upper_limit', lower_column='lower_limit', algorithm='auto')**

Segment time series and calculate Cpk for each segment.

- **data**: DataFrame or dict with test values and limits
- **test_column**: Name of the test values column
- **upper_column**: Name of the upper limit column
- **lower_column**: Name of the lower limit column
- **algorithm**: "auto", "pelt", "dynp", or "bottomup"
- **Returns**: List of Segment objects

**get_summary(segments)**

Get a summary DataFrame of all segments.

- **segments**: List of Segment objects from fit_predict()
- **Returns**: DataFrame with segment summary

### Segment

Represents a time series segment with Cpk analysis.

#### Attributes

- `start_idx`: Segment start index
- `end_idx`: Segment end index
- `cpk_result`: CPKResult object
- `test_values`: Array of test values in segment
- `upper_limits`: Array of upper limits in segment
- `lower_limits`: Array of lower limits in segment

### CPKResult

Results from Cpk calculation.

#### Attributes

- `cpk`: Process capability index
- `cpu`: Upper capability index
- `cpl`: Lower capability index
- `mean`: Process mean (or median for POT method)
- `std`: Process standard deviation
- `upper_limit`: Upper specification limit
- `lower_limit`: Lower specification limit
- `n_samples`: Number of samples
- `method`: Calculation method ("normal" or "pot")
- `quantiles`: Dict of quantiles used (POT method only)
- `pot_params`: Dict of POT parameters (POT method only)

#### Methods

**is_capable(threshold=1.33)**

Check if process is capable.

- **threshold**: Minimum Cpk value
- **Returns**: True if Cpk >= threshold

## Algorithm Selection Guide

Choose the right algorithm based on your needs:

| Algorithm | When to Use | Parameter |
|-----------|-------------|-----------|
| **Pelt** | Unknown number of breakpoints, fast | `pen` (penalty) |
| **Dynp** | Fixed number of breakpoints | `n_bkps` |
| **BottomUp** | Hierarchical segmentation | `epsilon` (merge threshold) |

## Cost Function Guide

| Cost Function | Description | Use Case |
|---------------|-------------|----------|
| **l2** | Least squared deviation | General purpose, Gaussian noise |
| **l1** | Least absolute deviation | Robust to outliers |
| **rbf** | Radial basis function | Non-linear changes |
| **normal** | Gaussian likelihood | Mean and variance changes |
| **ar** | Autoregressive | Time-dependent processes |

## Complete Examples

The `examples/` directory contains comprehensive examples:

- `basic_usage.py`: Basic time series segmentation with visualization
- `quick_start.py`: Simple quick-start example
- `pot_method_example.py`: Detailed POT method usage and parameter tuning
- `compare_methods.py`: Side-by-side comparison of Normal vs POT methods

Run an example:
```bash
python examples/compare_methods.py
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License

## Credits

This library uses the following excellent libraries:
- [ruptures](https://github.com/deepcharles/ruptures) for change point detection
- [pyextremes](https://github.com/georgebv/pyextremes) for extreme value analysis (POT method)

## References

- Ruptures library: https://github.com/deepcharles/ruptures
- PyExtremes library: https://github.com/georgebv/pyextremes
- Process Capability Index: https://en.wikipedia.org/wiki/Process_capability_index
- Extreme Value Theory: https://en.wikipedia.org/wiki/Extreme_value_theory
- Peak Over Threshold method: https://en.wikipedia.org/wiki/Peaks-over-threshold_method
