import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from config import (
    INDICATOR_FILES,
)

from data_loader import (
    load_real_indicator_csvs,
    select_date_period,
)


TEST_START = "2016-01-01"
TEST_END = "2020-05-08"

COVID_START = "2020-01-02"
COVID_END = "2020-05-08"


# ============================================================
# DATES
# ============================================================

def get_test_dates():
    data, _ = load_real_indicator_csvs(
        INDICATOR_FILES
    )

    test_data = select_date_period(
        data,
        TEST_START,
        TEST_END,
    )

    return pd.DatetimeIndex(
        sorted(
            test_data["date"].unique()
        )
    )


def validate_result_lengths(
    results,
    dates,
):
    expected = len(dates)

    problems = {}

    for name, values in results.items():
        if len(values) != expected:
            problems[name] = len(values)

    if problems:
        details = ", ".join(
            f"{name}={length}"
            for name, length
            in problems.items()
        )

        raise ValueError(
            "Portfolio series do not align with "
            f"the {expected} trading dates. "
            f"Mismatched lengths: {details}. "
            "Ensure rolling_strategy() and the ensemble "
            "keep every quarter's opening valuation."
        )


# ============================================================
# PERFORMANCE METRICS
# ============================================================

def calculate_metrics(
    portfolio_values,
    trading_days=252,
):
    values = pd.Series(
        portfolio_values,
        dtype=float,
    )

    returns = (
        values
        .pct_change()
        .dropna()
    )

    if returns.empty:
        return {
            "Cumulative Return": 0.0,
            "Annual Return": 0.0,
            "Annual Volatility": 0.0,
            "Sharpe Ratio": 0.0,
            "Max Drawdown": 0.0,
        }

    cumulative_return = (
        values.iloc[-1]
        / values.iloc[0]
        - 1.0
    )

    periods = max(
        len(returns),
        1,
    )

    annual_return = (
        (
            values.iloc[-1]
            / values.iloc[0]
        )
        ** (
            trading_days
            / periods
        )
        - 1.0
    )

    annual_volatility = (
        returns.std(ddof=1)
        * np.sqrt(trading_days)
    )

    sharpe_ratio = (
        (
            returns.mean()
            / returns.std(ddof=1)
        )
        * np.sqrt(trading_days)
        if returns.std(ddof=1) > 0
        else 0.0
    )

    running_max = values.cummax()

    drawdown = (
        values
        / running_max
        - 1.0
    )

    return {
        "Cumulative Return":
            float(cumulative_return),

        "Annual Return":
            float(annual_return),

        "Annual Volatility":
            float(annual_volatility),

        "Sharpe Ratio":
            float(sharpe_ratio),

        "Max Drawdown":
            float(drawdown.min()),
    }


# ============================================================
# TABLE 1
# ============================================================

def export_table1(
    table1,
):
    table1.to_csv(
        "table1_quarterly_selection.csv",
        index=False,
    )

    print(
        "Saved: "
        "table1_quarterly_selection.csv"
    )


# ============================================================
# TABLE 2
# ============================================================

def export_table2(
    results,
):
    rows = []

    for strategy, values in (
        results.items()
    ):
        metrics = calculate_metrics(
            values
        )

        rows.append({
            "Strategy": strategy,

            "Cumulative Return":
                f"{metrics['Cumulative Return']:.2%}",

            "Annual Return":
                f"{metrics['Annual Return']:.2%}",

            "Annual Volatility":
                f"{metrics['Annual Volatility']:.2%}",

            "Sharpe Ratio":
                f"{metrics['Sharpe Ratio']:.3f}",

            "Max Drawdown":
                f"{metrics['Max Drawdown']:.2%}",
        })

    table2 = pd.DataFrame(
        rows
    )

    table2.to_csv(
        "table2_results.csv",
        index=False,
    )

    print(
        "Saved: table2_results.csv"
    )

    return table2


# ============================================================
# COLOURS
# ============================================================

COLOURS = {
    "Frozen PPO": "#4C78A8",
    "Frozen A2C": "#59A14F",
    "Frozen DDPG": "#8E5EA2",

    "Rolling PPO": "#1F4E79",
    "Rolling A2C": "#006400",
    "Rolling DDPG": "#9400D3",

    "DJIA": "#F28E2B",
    "Ensemble": "#E31A1C",
}


# ============================================================
# FIGURE 5
# ============================================================

def create_figure5(
    results,
):
    dates = get_test_dates()

    validate_result_lengths(
        results,
        dates,
    )

    # The paper mainly compares the active quarterly
    # strategies, the ensemble, and the market benchmark.
    paper_style_names = [
        "Rolling PPO",
        "Rolling A2C",
        "Rolling DDPG",
        "DJIA",
        "Ensemble",
    ]

    available_names = [
        name
        for name in paper_style_names
        if name in results
    ]

    fig, ax = plt.subplots(
        figsize=(13, 6.5)
    )

    for name in available_names:
        values = np.asarray(
            results[name],
            dtype=float,
        )

        cumulative_return = (
            values
            / values[0]
            - 1.0
        )

        ax.plot(
            dates,
            cumulative_return,
            label=name.replace(
                "Rolling ",
                "",
            ),
            color=COLOURS[name],
            linewidth=(
                2.8
                if name == "Ensemble"
                else 1.8
            ),
        )

    ax.set_title(
        "Cumulative Return with Transaction Cost"
    )

    ax.set_xlabel(
        "Date"
    )

    ax.set_ylabel(
        "Cumulative Return"
    )

    ax.set_xlim(
        pd.Timestamp("2016-01-04"),
        pd.Timestamp("2020-05-08"),
    )

    # Approximately every four months, similar to
    # the paper's date-based presentation.
    ax.xaxis.set_major_locator(
        mdates.MonthLocator(
            interval=4
        )
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter(
            "%b %d\n%Y"
        )
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend(
        loc="upper left",
        ncol=2,
    )

    fig.autofmt_xdate(
        rotation=0
    )

    fig.tight_layout()

    fig.savefig(
        "figure5_cumulative_return.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Saved: "
        "figure5_cumulative_return.png"
    )


# ============================================================
# OPTIONAL FULL BENCHMARK FIGURE
# ============================================================

def create_all_benchmarks_figure(
    results,
):
    dates = get_test_dates()

    validate_result_lengths(
        results,
        dates,
    )

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    for name, values in results.items():
        values = np.asarray(
            values,
            dtype=float,
        )

        cumulative_return = (
            values
            / values[0]
            - 1.0
        )

        ax.plot(
            dates,
            cumulative_return,
            label=name,
            color=COLOURS.get(
                name,
                None,
            ),
            linewidth=(
                2.8
                if name == "Ensemble"
                else 1.5
            ),
        )

    ax.set_title(
        "Cumulative Return: "
        "All Replication Benchmarks"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel(
        "Cumulative Return"
    )

    ax.xaxis.set_major_locator(
        mdates.MonthLocator(
            interval=4
        )
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter(
            "%b %Y"
        )
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend(
        loc="upper left",
        ncol=2,
    )

    fig.autofmt_xdate()

    fig.tight_layout()

    fig.savefig(
        "figure5_all_benchmarks.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Saved: "
        "figure5_all_benchmarks.png"
    )


# ============================================================
# FIGURE 6
# ============================================================

def create_figure6(
    results,
):
    dates = get_test_dates()

    validate_result_lengths(
        results,
        dates,
    )

    covid_mask = (
        (dates >= pd.Timestamp(
            COVID_START
        ))
        &
        (dates <= pd.Timestamp(
            COVID_END
        ))
    )

    covid_dates = dates[
        covid_mask
    ]

    if len(covid_dates) == 0:
        raise ValueError(
            "No trading dates were found "
            "for the COVID period."
        )

    # Daily turbulence is common across all stocks.
    data, _ = load_real_indicator_csvs(
        INDICATOR_FILES
    )

    covid_data = select_date_period(
        data,
        COVID_START,
        COVID_END,
    )

    turbulence = (
        covid_data[
            ["date", "turbulence"]
        ]
        .drop_duplicates("date")
        .sort_values("date")
        .set_index("date")
        .reindex(covid_dates)
        ["turbulence"]
    )

    fig, ax = plt.subplots(
        figsize=(13, 6.5)
    )

    paper_style_names = [
        "Rolling PPO",
        "Rolling A2C",
        "Rolling DDPG",
        "DJIA",
        "Ensemble",
    ]

    for name in paper_style_names:
        if name not in results:
            continue

        full_values = np.asarray(
            results[name],
            dtype=float,
        )

        covid_values = full_values[
            covid_mask
        ]

        # Rebase every strategy at the first
        # COVID-period trading date.
        covid_return = (
            covid_values
            / covid_values[0]
            - 1.0
        )

        ax.plot(
            covid_dates,
            covid_return,
            label=name.replace(
                "Rolling ",
                "",
            ),
            color=COLOURS[name],
            linewidth=(
                2.6
                if name == "Ensemble"
                else 1.7
            ),
        )

    ax.set_title(
        "Performance During the "
        "2020 Stock-Market Crash"
    )

    ax.set_xlabel(
        "Date"
    )

    ax.set_ylabel(
        "Cumulative Return"
    )

    ax.set_xlim(
        pd.Timestamp("2020-01-02"),
        pd.Timestamp("2020-05-08"),
    )

    ax.xaxis.set_major_locator(
        mdates.DayLocator(
            interval=14
        )
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter(
            "%b %d"
        )
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    # Paper-style turbulence axis.
    ax2 = ax.twinx()

    ax2.plot(
        covid_dates,
        turbulence.values,
        color="#D62728",
        linestyle="--",
        linewidth=2.0,
        label="Turbulence Index",
        alpha=0.85,
    )

    ax2.set_ylabel(
        "Turbulence Index"
    )

    lines1, labels1 = (
        ax.get_legend_handles_labels()
    )

    lines2, labels2 = (
        ax2.get_legend_handles_labels()
    )

    ax.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(
            0.5,
            1.13,
        ),
        ncol=3,
    )

    fig.autofmt_xdate(
        rotation=0
    )

    fig.tight_layout()

    fig.savefig(
        "figure6_covid_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Saved: "
        "figure6_covid_comparison.png"
    )


# ============================================================
# MASTER REPORT
# ============================================================

def generate_report(
    ensemble_table,
    results,
):
    dates = get_test_dates()

    validate_result_lengths(
        results,
        dates,
    )

    export_table1(
        ensemble_table
    )

    table2 = export_table2(
        results
    )

    create_figure5(
        results
    )

    create_all_benchmarks_figure(
        results
    )

    create_figure6(
        results
    )

    return table2