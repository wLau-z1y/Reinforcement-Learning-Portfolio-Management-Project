import numpy as np
import pandas as pd

from stable_baselines3 import (
    PPO,
    A2C,
    DDPG,
)

from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecNormalize,
)

from data_loader import (
    load_real_indicator_csvs,
    select_date_period,
)

from config import (
    INDICATOR_FILES,
    HMAX,
    REWARD_SCALING,
    TURBULENCE_THRESHOLD,
)

from environment import (
    FEA_StockTradingEnv,
)

# ============================================================
# ENV CREATOR
# ============================================================

def make_env(
    data,
    ticker_order,
):

    def _init():

        return FEA_StockTradingEnv(
            data=data,

            ticker_order=ticker_order,

            initial_cash=1_000_000.0,

            hmax=HMAX,

            reward_scaling=
            REWARD_SCALING,

            risk_mode="turbulence",

            turbulence_threshold=
            TURBULENCE_THRESHOLD,

            cost_mode="paper",

            buy_cost_pct=0.001,

            sell_cost_pct=0.001,
        )

    return _init

# ============================================================
# SHARPE
# ============================================================

def annualized_sharpe(
    portfolio_values
):

    values = pd.Series(
        portfolio_values
    )

    returns = (
        values
        .pct_change()
        .dropna()
    )

    if len(returns) == 0:
        return 0.0

    if returns.std() == 0:
        return 0.0

    return float(
        (
            returns.mean()
            * np.sqrt(252)
        )
        /
        returns.std()
    )

# ============================================================
# RUN MODEL
# ============================================================

def run_model(
    model,
    vec_path,
    env_data,
    ticker_order,
    portfolio_options=None,
):
    """
    Run one complete validation or trading episode.

    DummyVecEnv automatically resets the raw environment after
    the terminal step. Therefore terminal cash and holdings must
    be read from final_info, not from real_env after done=True.
    """

    vec_env = DummyVecEnv(
        [
            make_env(
                env_data,
                ticker_order,
            )
        ]
    )

    env = VecNormalize.load(
        vec_path,
        vec_env,
    )

    env.training = False
    env.norm_reward = False

    real_env = env.venv.envs[0]

    # Configure the opening portfolio before resetting through
    # the complete VecNormalize -> DummyVecEnv wrapper chain.
    if portfolio_options is not None:
        real_env.default_initial_cash = float(
            portfolio_options.get(
                "initial_cash",
                1_000_000.0,
            )
        )

        real_env.default_initial_holdings = (
            real_env._coerce_holdings(
                portfolio_options.get(
                    "initial_holdings",
                    None,
                )
            )
        )

    obs = env.reset()

    starting_cash = float(
        real_env.cash
    )

    starting_holdings = {
        tic: int(quantity)
        for tic, quantity in zip(
            real_env.tickers,
            real_env.holdings,
        )
    }

    starting_value = float(
        real_env._total_asset()
    )

    portfolio_values = [
        starting_value
    ]

    done = False
    final_info = None

    while not done:
        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        (
            obs,
            _reward,
            dones,
            infos,
        ) = env.step(action)

        final_info = infos[0]

        portfolio_values.append(
            float(
                final_info["total_asset"]
            )
        )

        done = bool(
            dones[0]
        )

    if final_info is None:
        raise RuntimeError(
            "Episode completed without final info."
        )

    required_fields = {
        "cash",
        "stock_value",
        "total_asset",
        "holdings",
    }

    missing_fields = required_fields.difference(
        final_info.keys()
    )

    if missing_fields:
        raise KeyError(
            "environment.py final info is missing: "
            f"{sorted(missing_fields)}. "
            "Replace _base_info() with the corrected version."
        )

    final_holdings = {
        str(tic): int(quantity)
        for tic, quantity in (
            final_info["holdings"].items()
        )
    }

    carry_state = {
        "initial_cash": float(
            final_info["cash"]
        ),

        "initial_holdings": final_holdings,

        "risk_locked": bool(
            final_info.get(
                "risk_locked",
                False,
            )
        ),

        "cooldown_count": int(
            final_info.get(
                "cooldown_count",
                0,
            )
        ),

        "previous_risk_signal": bool(
            final_info.get(
                "previous_risk_signal",
                False,
            )
        ),
    }

    reconstructed_total = (
        float(
            final_info["cash"]
        )
        + float(
            final_info["stock_value"]
        )
    )

    reported_total = float(
        final_info["total_asset"]
    )

    if not np.isclose(
        reconstructed_total,
        reported_total,
        rtol=1e-9,
        atol=1e-4,
    ):
        raise AssertionError(
            "Terminal portfolio reconciliation failed: "
            f"cash + stock_value = "
            f"{reconstructed_total:.6f}; "
            f"total_asset = {reported_total:.6f}"
        )

    diagnostics = {
        "starting_cash": starting_cash,
        "starting_holdings": starting_holdings,
        "starting_value": starting_value,
        "ending_cash": float(
            final_info["cash"]
        ),
        "ending_holdings": final_holdings,
        "ending_value": reported_total,
    }

    return (
        portfolio_values,
        carry_state,
        diagnostics,
    )

# ============================================================
# MAIN ENGINE
# ============================================================

def execute_ensemble_strategy(
    rolling_log,
):
    dow30_data, ticker_order = (
        load_real_indicator_csvs(
            INDICATOR_FILES
        )
    )

    # Each quarter's result already contains its opening
    # valuation date, so no separate initial point is needed.
    ensemble_values = []

    carry_state = {
        "initial_cash": 1_000_000.0
    }

    table1_records = []

    for _, row in rolling_log.iterrows():
        quarter = int(
            row["quarter"]
        )

        validation_data = (
            select_date_period(
                dow30_data,
                row["validation_start"],
                row["validation_end"],
            )
        )

        models = {}

        for (
            model_name,
            algo,
            model_column,
            vec_token,
        ) in [
            (
                "PPO",
                PPO,
                "ppo_model",
                "ppo_vec_q",
            ),
            (
                "A2C",
                A2C,
                "a2c_model",
                "a2c_vec_q",
            ),
            (
                "DDPG",
                DDPG,
                "ddpg_model",
                "ddpg_vec_q",
            ),
        ]:
            model_path = row[
                model_column
            ]

            vec_path = (
                model_path
                .replace(".zip", "")
                .replace(
                    model_name.lower() + "_q",
                    vec_token,
                )
                + ".pkl"
            )

            models[model_name] = (
                algo.load(model_path),
                vec_path,
            )

        sharpes = {}

        for name, (
            model,
            vec_path,
        ) in models.items():
            (
                validation_values,
                _,
                _,
            ) = run_model(
                model,
                vec_path,
                validation_data,
                ticker_order,
            )

            sharpes[name] = (
                annualized_sharpe(
                    validation_values
                )
            )

        best_model = max(
            sharpes,
            key=sharpes.get,
        )

        table1_records.append({
            "Quarter": quarter,
            "PPO": round(
                sharpes["PPO"],
                3,
            ),
            "A2C": round(
                sharpes["A2C"],
                3,
            ),
            "DDPG": round(
                sharpes["DDPG"],
                3,
            ),
            "Winner": best_model,
        })

        trade_data = (
            select_date_period(
                dow30_data,
                row["trade_start"],
                row["trade_end"],
            )
        )

        model, vec_path = models[
            best_model
        ]

        (
            quarter_values,
            carry_state,
            diagnostics,
        ) = run_model(
            model,
            vec_path,
            trade_data,
            ticker_order,
            carry_state,
        )

        print(
            f"Q{quarter}: "
            f"{best_model} | "
            f"start="
            f"${diagnostics['starting_value']:,.2f} | "
            f"end="
            f"${diagnostics['ending_value']:,.2f}"
        )

        # Keep each quarter's opening valuation date.
        ensemble_values.extend(
            quarter_values
        )

    table1 = pd.DataFrame(
        table1_records
    )

    return (
        ensemble_values,
        table1,
    )