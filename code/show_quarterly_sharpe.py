import pandas as pd
import matplotlib.pyplot as plt


TABLE1_PATH = "table1_quarterly_selection.csv"
OUTPUT_CSV = "quarterly_sharpe_summary.csv"
OUTPUT_FIGURE = "quarterly_sharpe_ratios.png"


def main():
    table = pd.read_csv(
        TABLE1_PATH
    )

    required_columns = {
        "Quarter",
        "PPO",
        "A2C",
        "DDPG",
        "Winner",
    }

    missing_columns = (
        required_columns.difference(
            table.columns
        )
    )

    if missing_columns:
        raise ValueError(
            "Table 1 is missing columns: "
            f"{sorted(missing_columns)}"
        )

    table = table[
        [
            "Quarter",
            "PPO",
            "A2C",
            "DDPG",
            "Winner",
        ]
    ].copy()

    table["Quarter"] = (
        pd.to_numeric(
            table["Quarter"],
            errors="raise",
        )
        .astype(int)
    )

    for model in [
        "PPO",
        "A2C",
        "DDPG",
    ]:
        table[model] = pd.to_numeric(
            table[model],
            errors="raise",
        )

    table = table.sort_values(
        "Quarter"
    ).reset_index(
        drop=True
    )

    print()
    print("=" * 72)
    print("QUARTERLY VALIDATION SHARPE RATIOS")
    print("=" * 72)

    print(
        table.to_string(
            index=False,
            formatters={
                "PPO": lambda value: (
                    f"{value:.3f}"
                ),
                "A2C": lambda value: (
                    f"{value:.3f}"
                ),
                "DDPG": lambda value: (
                    f"{value:.3f}"
                ),
            },
        )
    )

    print()
    print("=" * 72)
    print("WINNER COUNTS")
    print("=" * 72)

    winner_counts = (
        table["Winner"]
        .value_counts()
        .reindex(
            [
                "PPO",
                "A2C",
                "DDPG",
            ],
            fill_value=0,
        )
    )

    print(
        winner_counts.to_string()
    )

    table.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    figure, axis = plt.subplots(
        figsize=(13, 6.5)
    )

    axis.plot(
        table["Quarter"],
        table["PPO"],
        marker="o",
        linewidth=2,
        color="blue",
        label="PPO",
    )

    axis.plot(
        table["Quarter"],
        table["A2C"],
        marker="s",
        linewidth=2,
        color="green",
        label="A2C",
    )

    axis.plot(
        table["Quarter"],
        table["DDPG"],
        marker="^",
        linewidth=2,
        color="purple",
        label="DDPG",
    )

    axis.axhline(
        y=0,
        color="black",
        linewidth=1,
        linestyle="--",
        alpha=0.6,
    )

    # Mark the selected model in every quarter.
    model_colours = {
        "PPO": "blue",
        "A2C": "green",
        "DDPG": "purple",
    }

    for _, row in table.iterrows():
        winner = row["Winner"]

        axis.scatter(
            row["Quarter"],
            row[winner],
            s=130,
            facecolors="none",
            edgecolors=model_colours[winner],
            linewidths=2.5,
            zorder=5,
        )

    axis.set_title(
        "Quarterly Validation Sharpe Ratios"
    )

    axis.set_xlabel(
        "Trading Quarter"
    )

    axis.set_ylabel(
        "Annualized Validation Sharpe Ratio"
    )

    axis.set_xticks(
        table["Quarter"]
    )

    axis.grid(
        True,
        alpha=0.3,
    )

    axis.legend(
        loc="best"
    )

    figure.tight_layout()

    figure.savefig(
        OUTPUT_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    print()
    print("=" * 72)
    print("FILES SAVED")
    print("=" * 72)

    print(
        OUTPUT_CSV
    )

    print(
        OUTPUT_FIGURE
    )


if __name__ == "__main__":
    main()