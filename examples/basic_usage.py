"""
Basic usage example for cpk_rupture library.

This example demonstrates:
1. Creating synthetic time series data with change points
2. Using TimeSeriesSegmenter to detect segments
3. Calculating Cpk for each segment
4. Visualizing the results
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cpk_rupture import TimeSeriesSegmenter


def generate_sample_data(n_samples=1000, n_regimes=4, seed=42):
    """
    Generate synthetic time series data with multiple regimes.

    Each regime has different mean/variance to simulate process changes.
    """
    np.random.seed(seed)

    # Create regime boundaries
    boundaries = np.linspace(0, n_samples, n_regimes + 1, dtype=int)

    test_values = []
    regimes_info = []

    for i in range(n_regimes):
        start = boundaries[i]
        end = boundaries[i + 1]
        n = end - start

        # Different mean and std for each regime
        mean = np.random.uniform(-1, 1)
        std = np.random.uniform(0.3, 0.8)

        values = np.random.normal(mean, std, n)
        test_values.extend(values)

        regimes_info.append({
            'regime': i,
            'start': start,
            'end': end,
            'mean': mean,
            'std': std
        })

    # Create DataFrame with specification limits
    data = pd.DataFrame({
        'test_values': test_values,
        'upper_limit': 2.5,
        'lower_limit': -2.5
    })

    return data, regimes_info


def plot_results(data, segments, true_regimes=None):
    """
    Visualize the segmentation and Cpk results.
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # Plot 1: Time series with detected segments
    ax1 = axes[0]
    ax1.plot(data['test_values'].values, 'b-', alpha=0.6, label='Test Values')
    ax1.axhline(data['upper_limit'].iloc[0], color='r', linestyle='--',
                linewidth=2, label='Upper Limit')
    ax1.axhline(data['lower_limit'].iloc[0], color='r', linestyle='--',
                linewidth=2, label='Lower Limit')

    # Mark detected breakpoints
    for seg in segments:
        ax1.axvline(seg.end_idx, color='green', linestyle='-', alpha=0.7, linewidth=2)

    # Mark true regime boundaries if provided
    if true_regimes:
        for regime in true_regimes[1:]:  # Skip first boundary
            ax1.axvline(regime['start'], color='orange', linestyle=':', alpha=0.5,
                       linewidth=2, label='True Boundary' if regime == true_regimes[1] else '')

    ax1.set_xlabel('Sample Index')
    ax1.set_ylabel('Value')
    ax1.set_title('Time Series with Detected Change Points (Green) and True Boundaries (Orange)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Cpk values for each segment
    ax2 = axes[1]
    segment_ids = range(len(segments))
    cpk_values = [seg.cpk_result.cpk for seg in segments]
    colors = ['green' if cpk >= 1.33 else 'orange' if cpk >= 1.0 else 'red'
              for cpk in cpk_values]

    ax2.bar(segment_ids, cpk_values, color=colors, alpha=0.7)
    ax2.axhline(1.33, color='green', linestyle='--', linewidth=2,
                label='Capable Threshold (1.33)')
    ax2.axhline(1.0, color='orange', linestyle='--', linewidth=2,
                label='Minimum Threshold (1.0)')
    ax2.set_xlabel('Segment ID')
    ax2.set_ylabel('Cpk Value')
    ax2.set_title('Process Capability Index (Cpk) per Segment')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # Plot 3: Segment statistics
    ax3 = axes[2]
    x_positions = [(seg.start_idx + seg.end_idx) / 2 for seg in segments]
    means = [seg.cpk_result.mean for seg in segments]
    stds = [seg.cpk_result.std for seg in segments]

    ax3.errorbar(x_positions, means, yerr=stds, fmt='o', markersize=8,
                capsize=5, capthick=2, label='Mean ± Std')
    ax3.axhline(data['upper_limit'].iloc[0], color='r', linestyle='--',
                linewidth=2, label='Specification Limits')
    ax3.axhline(data['lower_limit'].iloc[0], color='r', linestyle='--', linewidth=2)
    ax3.set_xlabel('Segment Center Position')
    ax3.set_ylabel('Value')
    ax3.set_title('Segment Means and Standard Deviations')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def main():
    """Main example execution."""
    print("=" * 60)
    print("CPK Rupture Library - Basic Usage Example")
    print("=" * 60)

    # Generate sample data
    print("\n1. Generating synthetic time series data...")
    data, true_regimes = generate_sample_data(n_samples=1000, n_regimes=4)
    print(f"   Generated {len(data)} samples with {len(true_regimes)} true regimes")

    # Create segmenter
    print("\n2. Creating TimeSeriesSegmenter...")
    segmenter = TimeSeriesSegmenter(
        model="l2",        # L2 cost function (least squares)
        n_bkps=5,          # Detect up to 5 breakpoints
        min_size=30,       # Minimum 30 samples per segment
        jump=1             # No subsampling
    )
    print(f"   Model: {segmenter.model_name}")
    print(f"   Max breakpoints: {segmenter.n_bkps}")
    print(f"   Min segment size: {segmenter.min_size}")

    # Segment and analyze
    print("\n3. Detecting change points and calculating Cpk...")
    segments = segmenter.fit_predict(data, algorithm="dynp")
    print(f"   Detected {len(segments)} segments")

    # Print segment details
    print("\n4. Segment Analysis:")
    print("-" * 60)
    for i, seg in enumerate(segments):
        print(f"\n   Segment {i}:")
        print(f"      Range: [{seg.start_idx}:{seg.end_idx}]")
        print(f"      Samples: {seg.cpk_result.n_samples}")
        print(f"      Mean: {seg.cpk_result.mean:.4f}")
        print(f"      Std: {seg.cpk_result.std:.4f}")
        print(f"      Cpk: {seg.cpk_result.cpk:.4f}")
        print(f"      Cpu: {seg.cpk_result.cpu:.4f}")
        print(f"      Cpl: {seg.cpk_result.cpl:.4f}")
        print(f"      Capable: {'✓ Yes' if seg.cpk_result.is_capable() else '✗ No'}")

    # Get summary
    print("\n5. Summary DataFrame:")
    print("-" * 60)
    summary_df = segmenter.get_summary(segments)
    print(summary_df.to_string())

    # Calculate overall statistics
    print("\n6. Overall Statistics:")
    print("-" * 60)
    capable_segments = sum(1 for seg in segments if seg.cpk_result.is_capable())
    print(f"   Total segments: {len(segments)}")
    print(f"   Capable segments (Cpk >= 1.33): {capable_segments}")
    print(f"   Capability rate: {capable_segments / len(segments) * 100:.1f}%")
    print(f"   Average Cpk: {summary_df['cpk'].mean():.4f}")
    print(f"   Min Cpk: {summary_df['cpk'].min():.4f}")
    print(f"   Max Cpk: {summary_df['cpk'].max():.4f}")

    # Visualize results
    print("\n7. Creating visualization...")
    fig = plot_results(data, segments, true_regimes)

    # Save figure
    output_file = 'segmentation_results.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"   Saved plot to: {output_file}")

    # Show plot
    plt.show()

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
