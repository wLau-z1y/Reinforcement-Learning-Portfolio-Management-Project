# ============================================================
# ultimate_pipeline.py
#
# FINAL REPLICATION PIPELINE
#
# Produces:
#
# Table 1
# Table 2
# Figure 5
# Figure 6
#
# Uses:
#
# ensemble_engine.py
# benchmark_engine.py
# report_generator.py
#
# ============================================================

import pandas as pd

from ensemble_engine import (
    execute_ensemble_strategy,
)

from benchmark_engine import (
    build_benchmarks,
)

from report_generator import (
    generate_report,
)

# ============================================================
# LOAD LOG
# ============================================================

ROLLING_LOG_PATH = (
    "models/rolling/"
    "rolling_training_log.csv"
)

# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "ULTIMATE PIPELINE"
    )
    print("=" * 70)

    print(
        "\nLoading rolling log..."
    )

    rolling_log = pd.read_csv(
        ROLLING_LOG_PATH
    )

    print(
        f"Loaded "
        f"{len(rolling_log)} "
        f"quarters."
    )

    # ========================================================
    # ENSEMBLE
    # ========================================================

    print(
        "\nRunning ensemble strategy..."
    )

    (
        ensemble_values,
        table1,
    ) = (
        execute_ensemble_strategy(
            rolling_log
        )
    )

    print(
        "Ensemble complete."
    )

    # ========================================================
    # BENCHMARKS
    # ========================================================

    print(
        "\nRunning benchmarks..."
    )

    results = (
        build_benchmarks(
            rolling_log
        )
    )

    print(
        "Benchmarks complete."
    )

    # ========================================================
    # ADD ENSEMBLE
    # ========================================================

    results[
        "Ensemble"
    ] = ensemble_values

    print(
    "\nFINAL VALUES"
)

    # ========================================================
    # DEBUG
    # ========================================================

    print("\nFINAL VALUES")
    print("=" * 70)

    for name, vals in results.items():

        print(
            f"{name:<15}"
            f" Length={len(vals):<6}"
            f" Final=${vals[-1]:,.2f}"
        )



    # ========================================================
    # REPORTS
    # ========================================================

    print(
        "\nGenerating reports..."
    )

    table2 = (
        generate_report(
            table1,
            results
        )
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    print()

    print("=" * 70)
    print(
        "TABLE 1 PREVIEW"
    )
    print("=" * 70)

    print(
        table1.head()
    )

    print()

    print("=" * 70)
    print(
        "TABLE 2"
    )
    print("=" * 70)

    print(
        table2.to_string(
            index=False
        )
    )

    print()

    print("=" * 70)
    print(
        "FILES GENERATED"
    )
    print("=" * 70)

    print(
        "table1_quarterly_selection.csv"
    )

    print(
        "table2_results.csv"
    )

    print(
        "figure5_cumulative_return.png"
    )

    print(
        "figure6_covid_comparison.png"
    )

    print()

    print("=" * 70)
    print(
        "PIPELINE COMPLETE"
    )
    print("=" * 70)

# ============================================================
# ENTRY
# ============================================================

if __name__ == "__main__":
    main()