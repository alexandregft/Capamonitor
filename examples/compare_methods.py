"""
Comparison of Normal and POT methods for Cpk calculation.

This example demonstrates the differences between the traditional Normal
distribution method and the Peak Over Threshold (POT) method using
Extreme Value Theory.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cpk_rupture import TimeSeriesSegmenter, calculate_cpk_normal, calculate_cpk_pot


def generate_non_normal_data(n_samples=1000, seed=42):
    """
    Generate non-normal time series data with heavy tails.

    This simulates a process with extreme values that violate normal
    distribution assumptions.
    """
    np.random.seed(seed)

    # Create multiple regimes with different characteristics
    regime1 = np.random.gamma(2, 0.5, 250) - 1  # Skewed distribution
    regime2 = np.random.laplace(0, 0.5, 300)    # Heavy tails
    regime3 = np.random.exponential(0.7, 250) - 0.7  # Right-skewed
    regime4 = np.random.normal(0, 0.5, 200)     # Normal

    # Add some extreme outliers
    outliers = np.random.choice([0, 3, -3], size=1000, p=[0.95, 0.025, 0.025])

    test_values = np.concatenate([regime1, regime2, regime3, regime4]) + outliers

    data = pd.DataFrame({
        'test_values': test_values,
        'upper_limit': 3.0,
        'lower_limit': -3.0
    })

    return data


def compare_single_segment(data):
    """Compare Normal and POT methods on a single segment."""
    print("=" * 70)
    print("Single Segment Comparison: Normal vs POT")
    print("=" * 70)

    test_values = data['test_values'].values
    upper_limit = data['upper_limit'].iloc[0]
    lower_limit = data['lower_limit'].iloc[0]

    # Calculate using Normal method
    result_normal = calculate_cpk_normal(
        test_values=test_values,
        upper_limit=upper_limit,
        lower_limit=lower_limit
    )

    # Calculate using POT method
    try:
        result_pot = calculate_cpk_pot(
            test_values=test_values,
            upper_limit=upper_limit,
            lower_limit=lower_limit,
            threshold_value=0.95
        )
    except Exception as e:
        print(f"POT method failed: {e}")
        result_pot = None

    # Print comparison
    print(f"\nData characteristics:")
    print(f"  Samples: {len(test_values)}")
    print(f"  Mean: {np.mean(test_values):.4f}")
    print(f"  Median: {np.median(test_values):.4f}")
    print(f"  Std: {np.std(test_values):.4f}")
    print(f"  Skewness: {pd.Series(test_values).skew():.4f}")
    print(f"  Kurtosis: {pd.Series(test_values).kurtosis():.4f}")

    print(f"\n{'Method':<15} {'Cpk':<10} {'Cpu':<10} {'Cpl':<10} {'Capable?':<10}")
    print("-" * 70)
    print(f"{'Normal':<15} {result_normal.cpk:<10.4f} {result_normal.cpu:<10.4f} "
          f"{result_normal.cpl:<10.4f} {str(result_normal.is_capable()):<10}")

    if result_pot:
        print(f"{'POT':<15} {result_pot.cpk:<10.4f} {result_pot.cpu:<10.4f} "
              f"{result_pot.cpl:<10.4f} {str(result_pot.is_capable()):<10}")

        # Show quantiles used in POT
        print(f"\nPOT Quantiles:")
        if result_pot.quantiles:
            for key, value in result_pot.quantiles.items():
                print(f"  {key}: {value:.4f}")

        # Show POT parameters
        print(f"\nPOT Parameters:")
        if result_pot.pot_params:
            print(f"  Upper extremes: {result_pot.pot_params['n_extremes_high']}")
            print(f"  Lower extremes: {result_pot.pot_params['n_extremes_low']}")

    return result_normal, result_pot


def compare_segmentation(data):
    """Compare Normal and POT methods in time series segmentation."""
    print("\n" + "=" * 70)
    print("Time Series Segmentation Comparison")
    print("=" * 70)

    # Segment using Normal method
    print("\nSegmenting with Normal method...")
    segmenter_normal = TimeSeriesSegmenter(
        model="l2",
        n_bkps=5,
        min_size=50,
        cpk_method="normal"
    )
    segments_normal = segmenter_normal.fit_predict(data)
    summary_normal = segmenter_normal.get_summary(segments_normal)

    # Segment using POT method
    print("Segmenting with POT method...")
    try:
        segmenter_pot = TimeSeriesSegmenter(
            model="l2",
            n_bkps=5,
            min_size=50,
            cpk_method="pot",
            cpk_kwargs={"threshold_value": 0.95}
        )
        segments_pot = segmenter_pot.fit_predict(data)
        summary_pot = segmenter_pot.get_summary(segments_pot)
    except Exception as e:
        print(f"POT segmentation failed: {e}")
        segments_pot = None
        summary_pot = None

    # Print summaries
    print(f"\nNormal Method - {len(segments_normal)} segments:")
    print(summary_normal[['segment_id', 'n_samples', 'cpk', 'cpu', 'cpl', 'is_capable']])

    if summary_pot is not None:
        print(f"\nPOT Method - {len(segments_pot)} segments:")
        print(summary_pot[['segment_id', 'n_samples', 'cpk', 'cpu', 'cpl', 'is_capable']])

    return segments_normal, segments_pot, summary_normal, summary_pot


def plot_comparison(data, segments_normal, segments_pot, summary_normal, summary_pot):
    """Visualize the comparison of both methods."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))

    # Plot 1: Time series with segments
    ax1 = axes[0]
    ax1.plot(data['test_values'].values, 'b-', alpha=0.6, label='Test Values')
    ax1.axhline(data['upper_limit'].iloc[0], color='r', linestyle='--',
                linewidth=2, label='Specification Limits')
    ax1.axhline(data['lower_limit'].iloc[0], color='r', linestyle='--', linewidth=2)

    for seg in segments_normal:
        ax1.axvline(seg.end_idx, color='green', linestyle='-', alpha=0.5, linewidth=1.5)

    ax1.set_xlabel('Sample Index')
    ax1.set_ylabel('Value')
    ax1.set_title('Time Series with Detected Change Points')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Cpk comparison (Normal method)
    ax2 = axes[1]
    segment_ids = summary_normal['segment_id'].values
    cpk_normal = summary_normal['cpk'].values
    colors_normal = ['green' if cpk >= 1.33 else 'orange' if cpk >= 1.0 else 'red'
                     for cpk in cpk_normal]

    x_pos = np.arange(len(segment_ids))
    width = 0.35

    ax2.bar(x_pos - width/2, cpk_normal, width, label='Normal', color=colors_normal, alpha=0.7)

    if summary_pot is not None:
        cpk_pot = summary_pot['cpk'].values
        colors_pot = ['green' if cpk >= 1.33 else 'orange' if cpk >= 1.0 else 'red'
                      for cpk in cpk_pot]
        ax2.bar(x_pos + width/2, cpk_pot, width, label='POT', color=colors_pot, alpha=0.7)

    ax2.axhline(1.33, color='green', linestyle='--', linewidth=2, label='Capable (1.33)')
    ax2.axhline(1.0, color='orange', linestyle='--', linewidth=2, label='Minimum (1.0)')
    ax2.set_xlabel('Segment ID')
    ax2.set_ylabel('Cpk Value')
    ax2.set_title('Cpk Comparison: Normal vs POT')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(segment_ids)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # Plot 3: Difference between methods
    ax3 = axes[2]
    if summary_pot is not None:
        cpk_diff = cpk_pot - cpk_normal
        colors_diff = ['green' if d > 0 else 'red' for d in cpk_diff]
        ax3.bar(segment_ids, cpk_diff, color=colors_diff, alpha=0.7)
        ax3.axhline(0, color='black', linestyle='-', linewidth=1)
        ax3.set_xlabel('Segment ID')
        ax3.set_ylabel('Cpk Difference (POT - Normal)')
        ax3.set_title('Cpk Difference: POT minus Normal (positive = POT higher)')
        ax3.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    return fig


def analyze_distribution_fit(data):
    """Analyze how well each method fits the data distribution."""
    print("\n" + "=" * 70)
    print("Distribution Fit Analysis")
    print("=" * 70)

    test_values = data['test_values'].values

    # Test for normality
    from scipy import stats

    # Shapiro-Wilk test
    stat, p_value = stats.shapiro(test_values[:5000])  # Limit to 5000 samples
    print(f"\nShapiro-Wilk Normality Test:")
    print(f"  Statistic: {stat:.6f}")
    print(f"  P-value: {p_value:.6f}")
    print(f"  Normal? {p_value > 0.05}")

    # Anderson-Darling test
    result = stats.anderson(test_values)
    print(f"\nAnderson-Darling Test:")
    print(f"  Statistic: {result.statistic:.6f}")
    print(f"  Critical values: {result.critical_values}")
    print(f"  Significance levels: {result.significance_level}%")

    # Kolmogorov-Smirnov test
    stat, p_value = stats.kstest(test_values, 'norm',
                                   args=(np.mean(test_values), np.std(test_values)))
    print(f"\nKolmogorov-Smirnov Test:")
    print(f"  Statistic: {stat:.6f}")
    print(f"  P-value: {p_value:.6f}")

    # Recommendation
    print(f"\nRecommendation:")
    if p_value > 0.05:
        print("  Data appears normally distributed → Normal method is appropriate")
    else:
        print("  Data is NOT normally distributed → POT method recommended")


def main():
    """Main execution function."""
    print("=" * 70)
    print("CPK Rupture - Method Comparison: Normal vs POT")
    print("=" * 70)

    # Generate non-normal data
    print("\n1. Generating non-normal time series data...")
    data = generate_non_normal_data(n_samples=1000)
    print(f"   Generated {len(data)} samples")

    # Analyze distribution
    analyze_distribution_fit(data)

    # Compare on single segment
    print("\n2. Comparing methods on full dataset...")
    result_normal, result_pot = compare_single_segment(data)

    # Compare in segmentation
    print("\n3. Comparing methods in time series segmentation...")
    segments_normal, segments_pot, summary_normal, summary_pot = compare_segmentation(data)

    # Visualize
    print("\n4. Creating visualization...")
    fig = plot_comparison(data, segments_normal, segments_pot, summary_normal, summary_pot)

    # Save figure
    output_file = 'method_comparison.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"   Saved plot to: {output_file}")

    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print("\nKey Differences:")
    print("1. Normal method assumes Gaussian distribution")
    print("2. POT method uses Extreme Value Theory for tail modeling")
    print("3. POT is more robust for non-normal data with outliers")
    print("4. Normal method requires fewer samples (min 2 vs 30)")
    print("5. POT method provides better estimates for extreme quantiles")

    print("\nWhen to use each method:")
    print("- Normal: Data is normally distributed, no heavy tails")
    print("- POT: Non-normal data, heavy tails, extreme values present")

    plt.show()

    print("\n" + "=" * 70)
    print("Comparison completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
