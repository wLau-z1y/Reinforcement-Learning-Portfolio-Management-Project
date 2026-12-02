"""Post-evaluation diagnostics for the DSC4107 replication.

This script does not retrain any model and does not change the verified
baseline pipeline. It reuses the saved quarterly models and matching
VecNormalize files to produce evidence requested by the academic review:

1. Counterfactual next-quarter returns for PPO, A2C, and DDPG from the
   same opening ensemble portfolio.
2. Selection accuracy and selection regret.
3. Measured turnover and transaction costs.
4. Daily equity exposure, turbulence, liquidation dates, and dates when
   the turbulence condition cleared.
5. Stable-Baselines3 version metadata.

Run after ultimate_pipeline.py has produced table1_quarterly_selection.csv.
"""

from copy import deepcopy
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import stable_baselines3
from stable_baselines3 import A2C, DDPG, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import (
    HMAX,
    INDICATOR_FILES,
    REWARD_SCALING,
    TURBULENCE_THRESHOLD,
)
from data_loader import load_real_indicator_csvs, select_date_period
from environment import FEA_StockTradingEnv

ROLLING_LOG_PATH = "models/rolling/rolling_training_log.csv"
SELECTION_TABLE_PATH = "table1_quarterly_selection.csv"
OUTPUT_DIR = Path("research_diagnostics")
COVID_START = pd.Timestamp("2020-01-02")
COVID_END = pd.Timestamp("2020-05-08")

ALGORITHMS = {
    "PPO": PPO,
    "A2C": A2C,
    "DDPG": DDPG,
}


def make_env(data, ticker_order):
    def _init():
        return FEA_StockTradingEnv(
            data=data,
            ticker_order=ticker_order,
            initial_cash=1_000_000.0,
            hmax=HMAX,
            reward_scaling=REWARD_SCALING,
            risk_mode="turbulence",
            turbulence_threshold=TURBULENCE_THRESHOLD,
            cost_mode="paper",
            buy_cost_pct=0.001,
            sell_cost_pct=0.001,
        )

    return _init


def derive_vec_path(model_path, model_name):
    token = model_name.lower()
    return (
        str(model_path)
        .replace(".zip", "")
        .replace(f"{token}_q", f"{token}_vec_q")
        + ".pkl"
    )


def load_quarter_model(row, model_name):
    model_path = row[f"{model_name.lower()}_model"]
    algo = ALGORITHMS[model_name]
    return algo.load(model_path), derive_vec_path(model_path, model_name)


def _execution_price_lookup(env_data, ticker_order):
    panel = env_data.copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    return (
        panel.pivot(index="date", columns="tic", values="close")
        .sort_index()
        .reindex(columns=ticker_order)
    )


def run_model_detailed(
    model,
    vec_path,
    env_data,
    ticker_order,
    portfolio_options=None,
):
    """Run one episode and retain custom portfolio info before VecEnv reset."""
    vec_env = DummyVecEnv([make_env(env_data, ticker_order)])
    env = VecNormalize.load(vec_path, vec_env)
    env.training = False
    env.norm_reward = False
    real_env = env.venv.envs[0]

    if portfolio_options is not None:
        real_env.default_initial_cash = float(
            portfolio_options.get("initial_cash", 1_000_000.0)
        )
        real_env.default_initial_holdings = real_env._coerce_holdings(
            portfolio_options.get("initial_holdings", None)
        )

    obs = env.reset()
    starting_value = float(real_env._total_asset())
    values = [starting_value]
    price_lookup = _execution_price_lookup(env_data, ticker_order)
    step_records = []
    done = False
    final_info = None

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _reward, dones, infos = env.step(action)
        info = infos[0]
        final_info = info
        values.append(float(info["total_asset"]))

        execution_date = pd.Timestamp(info["execution_date"]).normalize()
        valuation_date = pd.Timestamp(info["valuation_date"]).normalize()
        executions = np.asarray(info["agent_execution"], dtype=float) + np.asarray(
            info["forced_execution"], dtype=float
        )
        execution_prices = price_lookup.loc[execution_date].to_numpy(dtype=float)
        traded_notional = float(np.abs(executions * execution_prices).sum())
        total_asset = float(info["total_asset"])
        stock_value = float(info["stock_value"])

        step_records.append(
            {
                "execution_date": execution_date,
                "valuation_date": valuation_date,
                "cash": float(info["cash"]),
                "stock_value": stock_value,
                "total_asset": total_asset,
                "equity_exposure": (
                    stock_value / total_asset if total_asset > 0 else 0.0
                ),
                "turbulence": float(info["turbulence"]),
                "risk_signal": bool(info.get("risk_signal", False)),
                "risk_triggered": bool(info.get("risk_triggered", False)),
                "risk_resumed": bool(info.get("risk_resumed", False)),
                "action_blocked_by_risk": bool(
                    info.get("action_blocked_by_risk", False)
                ),
                "transaction_cost": float(info.get("transaction_cost", 0.0)),
                "forced_liquidation_fee": float(
                    info.get("forced_liquidation_fee", 0.0)
                ),
                "traded_notional": traded_notional,
                "forced_shares_sold": int(
                    -np.asarray(info["forced_execution"], dtype=int).clip(max=0).sum()
                ),
                "position_count": int(
                    sum(int(quantity) > 0 for quantity in info["holdings"].values())
                ),
                "terminal_observation_present": "terminal_observation" in info,
            }
        )
        done = bool(dones[0])

    if final_info is None:
        raise RuntimeError("Episode completed without terminal info.")

    required = {"cash", "stock_value", "total_asset", "holdings"}
    missing = required.difference(final_info)
    if missing:
        raise KeyError(f"Terminal custom info is missing: {sorted(missing)}")

    carry_state = {
        "initial_cash": float(final_info["cash"]),
        "initial_holdings": {
            str(tic): int(quantity)
            for tic, quantity in final_info["holdings"].items()
        },
        "risk_locked": bool(final_info.get("risk_locked", False)),
        "cooldown_count": int(final_info.get("cooldown_count", 0)),
        "previous_risk_signal": bool(
            final_info.get("previous_risk_signal", False)
        ),
    }

    reconstructed = float(final_info["cash"]) + float(final_info["stock_value"])
    reported = float(final_info["total_asset"])
    if not np.isclose(reconstructed, reported, rtol=1e-9, atol=1e-4):
        raise AssertionError(
            "Terminal accounting failed: "
            f"cash + stock_value={reconstructed:.6f}, total_asset={reported:.6f}"
        )

    history = pd.DataFrame(step_records)
    diagnostics = {
        "starting_value": starting_value,
        "ending_value": reported,
        "quarter_return": reported / starting_value - 1.0,
        "transaction_cost": float(history["transaction_cost"].sum()),
        "traded_notional": float(history["traded_notional"].sum()),
        "turnover": float(
            history["traded_notional"].sum() / starting_value
            if starting_value > 0
            else 0.0
        ),
        "risk_trigger_count": int(history["risk_triggered"].sum()),
        "risk_blocked_days": int(history["action_blocked_by_risk"].sum()),
        "history": history,
    }
    return values, carry_state, diagnostics


def analyse_counterfactual_selection(rolling_log, selections, data, ticker_order):
    """Evaluate all three candidates from the same opening ensemble portfolio."""
    carry_state = {"initial_cash": 1_000_000.0}
    summary_rows = []
    selected_histories = []

    selection_map = {
        int(row["Quarter"]): str(row["Winner"]).upper()
        for _, row in selections.iterrows()
    }

    for _, row in rolling_log.iterrows():
        quarter = int(row["quarter"])
        selected_name = selection_map[quarter]
        trade_data = select_date_period(
            data,
            row["trade_start"],
            row["trade_end"],
        )

        candidate_results = {}
        opening_state = deepcopy(carry_state)

        for model_name in ALGORITHMS:
            model, vec_path = load_quarter_model(row, model_name)
            values, candidate_carry, diag = run_model_detailed(
                model,
                vec_path,
                trade_data,
                ticker_order,
                deepcopy(opening_state),
            )
            candidate_results[model_name] = {
                "values": values,
                "carry": candidate_carry,
                "diag": diag,
            }

        trade_returns = {
            name: result["diag"]["quarter_return"]
            for name, result in candidate_results.items()
        }
        actual_best = max(trade_returns, key=trade_returns.get)
        selected_return = trade_returns[selected_name]
        best_return = trade_returns[actual_best]

        record = {
            "quarter": quarter,
            "validation_start": row["validation_start"],
            "validation_end": row["validation_end"],
            "trade_start": row["trade_start"],
            "trade_end": row["trade_end"],
            "selected_model": selected_name,
            "actual_best_trade_model": actual_best,
            "selected_was_actual_best": selected_name == actual_best,
            "selection_regret_percentage_points": 100.0
            * (best_return - selected_return),
        }
        for name in ALGORITHMS:
            diag = candidate_results[name]["diag"]
            key = name.lower()
            record[f"{key}_trade_return"] = diag["quarter_return"]
            record[f"{key}_transaction_cost"] = diag["transaction_cost"]
            record[f"{key}_turnover"] = diag["turnover"]
        summary_rows.append(record)

        selected = candidate_results[selected_name]
        carry_state = selected["carry"]
        selected_history = selected["diag"]["history"].copy()
        selected_history["quarter"] = quarter
        selected_history["strategy"] = "Ensemble"
        selected_history["selected_model"] = selected_name
        selected_histories.append(selected_history)

    summary = pd.DataFrame(summary_rows)
    history = pd.concat(selected_histories, ignore_index=True)
    return summary, history


def analyse_rolling_strategies(rolling_log, data, ticker_order):
    """Measure costs and turnover for the three actual rolling strategies."""
    summary_rows = []
    all_histories = []

    for model_name in ALGORITHMS:
        carry_state = {"initial_cash": 1_000_000.0}
        strategy_start = None
        strategy_end = None

        for _, row in rolling_log.iterrows():
            quarter = int(row["quarter"])
            trade_data = select_date_period(
                data,
                row["trade_start"],
                row["trade_end"],
            )
            model, vec_path = load_quarter_model(row, model_name)
            _values, carry_state, diag = run_model_detailed(
                model,
                vec_path,
                trade_data,
                ticker_order,
                carry_state,
            )
            if strategy_start is None:
                strategy_start = diag["starting_value"]
            strategy_end = diag["ending_value"]
            hist = diag["history"].copy()
            hist["quarter"] = quarter
            hist["strategy"] = f"Rolling {model_name}"
            hist["selected_model"] = model_name
            all_histories.append(hist)

        combined = pd.concat(
            [h for h in all_histories if h["strategy"].iloc[0] == f"Rolling {model_name}"],
            ignore_index=True,
        )
        summary_rows.append(
            {
                "strategy": f"Rolling {model_name}",
                "cumulative_return": strategy_end / strategy_start - 1.0,
                "total_transaction_cost": combined["transaction_cost"].sum(),
                "total_traded_notional": combined["traded_notional"].sum(),
                "turnover_to_initial_capital": (
                    combined["traded_notional"].sum() / strategy_start
                ),
                "risk_trigger_count": int(combined["risk_triggered"].sum()),
                "risk_blocked_days": int(
                    combined["action_blocked_by_risk"].sum()
                ),
            }
        )

    return pd.DataFrame(summary_rows), pd.concat(all_histories, ignore_index=True)


def add_ensemble_cost_summary(rolling_summary, ensemble_history):
    start_value = 1_000_000.0
    end_value = float(ensemble_history.iloc[-1]["total_asset"])
    row = pd.DataFrame(
        [
            {
                "strategy": "Ensemble",
                "cumulative_return": end_value / start_value - 1.0,
                "total_transaction_cost": ensemble_history[
                    "transaction_cost"
                ].sum(),
                "total_traded_notional": ensemble_history["traded_notional"].sum(),
                "turnover_to_initial_capital": (
                    ensemble_history["traded_notional"].sum() / start_value
                ),
                "risk_trigger_count": int(
                    ensemble_history["risk_triggered"].sum()
                ),
                "risk_blocked_days": int(
                    ensemble_history["action_blocked_by_risk"].sum()
                ),
            }
        ]
    )
    return pd.concat([rolling_summary, row], ignore_index=True)


def plot_covid_risk_diagnostics(ensemble_history):
    history = ensemble_history.copy()
    history["valuation_date"] = pd.to_datetime(history["valuation_date"])
    covid = history[
        (history["valuation_date"] >= COVID_START)
        & (history["valuation_date"] <= COVID_END)
    ].copy()
    if covid.empty:
        raise ValueError("No ensemble history records found for the COVID period.")

    fig, (ax1, ax3) = plt.subplots(
        2,
        1,
        figsize=(13, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )
    ax2 = ax1.twinx()
    ax1.plot(
        covid["valuation_date"],
        covid["equity_exposure"],
        color="#1f77b4",
        linewidth=2.2,
        label="Ensemble equity exposure",
    )
    ax1.set_ylabel("Equity exposure")
    ax1.set_ylim(-0.02, 1.02)

    ax2.plot(
        covid["valuation_date"],
        covid["turbulence"],
        color="#d62728",
        linewidth=1.6,
        alpha=0.8,
        label="Turbulence",
    )
    ax2.axhline(
        TURBULENCE_THRESHOLD,
        color="#d62728",
        linestyle="--",
        linewidth=1.4,
        label=f"Threshold = {TURBULENCE_THRESHOLD:g}",
    )
    ax2.set_ylabel("Turbulence index")

    trigger_dates = covid.loc[covid["risk_triggered"], "execution_date"]
    resumed_dates = covid.loc[covid["risk_resumed"], "execution_date"]
    for i, date in enumerate(trigger_dates):
        ax1.axvline(
            date,
            color="#8b0000",
            linestyle=":",
            linewidth=1.4,
            label="Liquidation signal" if i == 0 else None,
        )
    for i, date in enumerate(resumed_dates):
        ax1.axvline(
            date,
            color="#2ca02c",
            linestyle=":",
            linewidth=1.4,
            label="Risk condition cleared" if i == 0 else None,
        )

    ax3.bar(
        covid["valuation_date"],
        covid["transaction_cost"],
        color="#9467bd",
        width=1.0,
        label="Daily transaction cost",
    )
    ax3.set_ylabel("Transaction cost (USD)")
    ax3.set_xlabel("Date")
    ax3.grid(True, alpha=0.25)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2)
    ax1.grid(True, alpha=0.25)
    ax1.set_title("COVID-Period Equity Exposure, Turbulence, and Risk Events")
    ax3.legend(loc="upper left")
    ax3.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.autofmt_xdate(rotation=0)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "figure_covid_risk_diagnostics.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_metadata():
    metadata = pd.DataFrame(
        [
            {
                "stable_baselines3_version": stable_baselines3.__version__,
                "turbulence_threshold": TURBULENCE_THRESHOLD,
                "counterfactual_opening_state": (
                    "same actual ensemble opening cash and holdings for all candidates"
                ),
                "notes": (
                    "terminal_observation is supplied by SB3 VecEnv; cash, holdings, "
                    "stock_value and total_asset are custom environment info fields"
                ),
            }
        ]
    )
    metadata.to_csv(OUTPUT_DIR / "evaluation_metadata.csv", index=False)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    rolling_log = pd.read_csv(ROLLING_LOG_PATH)
    selections = pd.read_csv(SELECTION_TABLE_PATH)
    data, ticker_order = load_real_indicator_csvs(INDICATOR_FILES)

    counterfactual, ensemble_history = analyse_counterfactual_selection(
        rolling_log,
        selections,
        data,
        ticker_order,
    )
    counterfactual.to_csv(
        OUTPUT_DIR / "ensemble_counterfactual_by_quarter.csv",
        index=False,
    )
    ensemble_history.to_csv(
        OUTPUT_DIR / "ensemble_daily_diagnostics.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    rolling_summary, rolling_history = analyse_rolling_strategies(
        rolling_log,
        data,
        ticker_order,
    )
    cost_summary = add_ensemble_cost_summary(rolling_summary, ensemble_history)
    cost_summary.to_csv(
        OUTPUT_DIR / "strategy_cost_turnover_summary.csv",
        index=False,
    )
    rolling_history.to_csv(
        OUTPUT_DIR / "rolling_daily_diagnostics.csv",
        index=False,
        date_format="%Y-%m-%d",
    )

    plot_covid_risk_diagnostics(ensemble_history)
    save_metadata()

    selection_accuracy = counterfactual["selected_was_actual_best"].mean()
    mean_regret = counterfactual["selection_regret_percentage_points"].mean()
    switch_count = (
        counterfactual["selected_model"]
        .ne(counterfactual["selected_model"].shift())
        .sum()
        - 1
    )

    summary = pd.DataFrame(
        [
            {
                "quarters": len(counterfactual),
                "selection_accuracy": selection_accuracy,
                "mean_selection_regret_percentage_points": mean_regret,
                "model_switches": int(switch_count),
                "ensemble_total_transaction_cost": ensemble_history[
                    "transaction_cost"
                ].sum(),
                "ensemble_total_traded_notional": ensemble_history[
                    "traded_notional"
                ].sum(),
                "ensemble_risk_trigger_count": int(
                    ensemble_history["risk_triggered"].sum()
                ),
            }
        ]
    )
    summary.to_csv(OUTPUT_DIR / "research_summary.csv", index=False)

    print("\nRESEARCH DIAGNOSTICS COMPLETE")
    print(summary.to_string(index=False))
    print(f"\nFiles saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
