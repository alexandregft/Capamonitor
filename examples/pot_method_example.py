"""
Peak Over Threshold (POT) method example.

This example demonstrates how to use the POT method for Cpk calculation
with the cpk_rupture library.
"""

import numpy as np
import pandas as pd
from cpk_rupture import TimeSeriesSegmenter, calculate_cpk_pot, calculate_cpk


def main():
    """Main example for POT method."""
    print("=" * 60)
    print("POT Method Example for Cpk Calculation")
    print("=" * 60)

    # Generate sample data with heavy tails (non-normal)
    np.random.seed(42)
    n_samples = 500

    # Create data with heavy tails using Student's t-distribution
    test_values = np.random.standard_t(df=3, size=n_samples) * 0.7

    data = pd.DataFrame({
        'test_values': test_values,
        'upper_limit': 3.0,
        'lower_limit': -3.0
    })

    print(f"\nGenerated {n_samples} samples with heavy-tailed distribution")
    print(f"Mean: {np.mean(test_values):.4f}")
    print(f"Median: {np.median(test_values):.4f}")
    print(f"Std: {np.std(test_values):.4f}")

    # Example 1: Calculate Cpk using POT method directly
    print("\n" + "-" * 60)
    print("Example 1: Direct POT Cpk calculation")
    print("-" * 60)

    try:
        result_pot = calculate_cpk_pot(
            test_values=test_values,
            upper_limit=3.0,
            lower_limit=-3.0,
            threshold_value=0.95  # Use 95th percentile as threshold
        )

        print(f"\nPOT Method Results:")
        print(f"  Cpk: {result_pot.cpk:.4f}")
        print(f"  Cpu: {result_pot.cpu:.4f}")
        print(f"  Cpl: {result_pot.cpl:.4f}")
        print(f"  Median: {result_pot.mean:.4f}")
        print(f"  Std: {result_pot.std:.4f}")
        print(f"  Capable: {result_pot.is_capable()}")

        if result_pot.quantiles:
            print(f"\n  Quantiles used:")
            print(f"    Q_0.135 (≈-3σ): {result_pot.quantiles['q_0.135']:.4f}")
            print(f"    Q_50 (median): {result_pot.quantiles['q_50']:.4f}")
            print(f"    Q_99.865 (≈+3σ): {result_pot.quantiles['q_99.865']:.4f}")

        if result_pot.pot_params:
            print(f"\n  POT Parameters:")
            print(f"    Upper extremes detected: {result_pot.pot_params['n_extremes_high']}")
            print(f"    Lower extremes detected: {result_pot.pot_params['n_extremes_low']}")

    except Exception as e:
        print(f"Error: {e}")

    # Example 2: Using wrapper function with method parameter
    print("\n" + "-" * 60)
    print("Example 2: Using wrapper function")
    print("-" * 60)

    # Normal method
    result_normal = calculate_cpk(
        test_values=test_values,
        upper_limit=3.0,
        lower_limit=-3.0,
        method="normal"
    )

    # POT method
    try:
        result_pot = calculate_cpk(
            test_values=test_values,
            upper_limit=3.0,
            lower_limit=-3.0,
            method="pot",
            threshold_value=0.95
        )

        print(f"\n{'Method':<10} {'Cpk':<10} {'Cpu':<10} {'Cpl':<10}")
        print("-" * 60)
        print(f"{'Normal':<10} {result_normal.cpk:<10.4f} {result_normal.cpu:<10.4f} {result_normal.cpl:<10.4f}")
        print(f"{'POT':<10} {result_pot.cpk:<10.4f} {result_pot.cpu:<10.4f} {result_pot.cpl:<10.4f}")

    except Exception as e:
        print(f"Error: {e}")

    # Example 3: Time series segmentation with POT
    print("\n" + "-" * 60)
    print("Example 3: Time series segmentation with POT method")
    print("-" * 60)

    # Create multi-regime data
    regime1 = np.random.standard_t(df=3, size=200) * 0.5
    regime2 = np.random.standard_t(df=3, size=200) * 0.7 + 0.5
    regime3 = np.random.standard_t(df=3, size=200) * 0.6 - 0.3

    data_multi = pd.DataFrame({
        'test_values': np.concatenate([regime1, regime2, regime3]),
        'upper_limit': 3.0,
        'lower_limit': -3.0
    })

    # Segment using POT method
    try:
        segmenter = TimeSeriesSegmenter(
            model="l2",
            n_bkps=3,
            min_size=50,
            cpk_method="pot",
            cpk_kwargs={
                "threshold_value": 0.95
            }
        )

        segments = segmenter.fit_predict(data_multi)
        summary = segmenter.get_summary(segments)

        print(f"\nDetected {len(segments)} segments using POT method:")
        print(summary[['segment_id', 'start_idx', 'end_idx', 'cpk', 'method', 'is_capable']])

        # Show detailed results for each segment
        print("\nDetailed segment analysis:")
        for i, seg in enumerate(segments):
            print(f"\n  Segment {i}:")
            print(f"    Range: [{seg.start_idx}:{seg.end_idx}]")
            print(f"    Samples: {seg.cpk_result.n_samples}")
            print(f"    Cpk: {seg.cpk_result.cpk:.4f}")
            print(f"    Method: {seg.cpk_result.method}")
            if seg.cpk_result.quantiles:
                print(f"    Quantiles: Q_0.135={seg.cpk_result.quantiles['q_0.135']:.3f}, "
                      f"Q_50={seg.cpk_result.quantiles['q_50']:.3f}, "
                      f"Q_99.865={seg.cpk_result.quantiles['q_99.865']:.3f}")

    except Exception as e:
        print(f"Error during segmentation: {e}")

    # Example 4: Adjusting POT threshold
    print("\n" + "-" * 60)
    print("Example 4: Effect of different POT thresholds")
    print("-" * 60)

    thresholds = [0.90, 0.95, 0.98]
    print(f"\n{'Threshold':<12} {'Cpk':<10} {'N_extremes':<15}")
    print("-" * 60)

    for threshold in thresholds:
        try:
            result = calculate_cpk_pot(
                test_values=test_values,
                upper_limit=3.0,
                lower_limit=-3.0,
                threshold_value=threshold
            )
            n_extremes = (result.pot_params['n_extremes_high'] +
                         result.pot_params['n_extremes_low'])
            print(f"{threshold:<12} {result.cpk:<10.4f} {n_extremes:<15}")
        except Exception as e:
            print(f"{threshold:<12} Error: {e}")

    print("\n" + "=" * 60)
    print("POT Method Guidelines:")
    print("=" * 60)
    print("""
1. Threshold Selection:
   - Lower threshold (0.90): More extremes, more stable estimates
   - Higher threshold (0.98): Fewer extremes, focus on true extremes
   - Typical range: 0.90 - 0.95

2. Minimum Samples:
   - POT method requires at least 30 samples (default)
   - More samples = better extreme value estimates

3. When to use POT:
   - Non-normal distributions
   - Heavy-tailed data
   - Presence of outliers/extremes
   - Skewed distributions

4. Advantages over Normal method:
   - Better tail modeling
   - Robust to outliers
   - No normality assumption
   - More accurate for extreme quantiles
    """)

    print("Example completed!")


if __name__ == "__main__":
    main()
