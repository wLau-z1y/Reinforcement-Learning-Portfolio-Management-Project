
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
    load_real_index_csvs,
    select_date_period,
)

from config import (
    INDICATOR_FILES,
    INDEX_FILES,
    HMAX,
    REWARD_SCALING,
    TURBULENCE_THRESHOLD,
)

from environment import (
    FEA_StockTradingEnv,
)

# ============================================================
# SETTINGS
# ============================================================

TEST_START = "2016-01-01"
TEST_END = "2020-05-08"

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
# MODEL RUNNER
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
# BUILD DJIA
# ============================================================

def build_djia_benchmark():

    djia = (
        load_real_index_csvs(
            INDEX_FILES
        )
    )

    djia = djia[
        (
            djia["date"]
            >= TEST_START
        )
        &
        (
            djia["date"]
            <= TEST_END
        )
    ]

    djia = (
        djia
        .sort_values("date")
    )

    values = [
        1_000_000.0
    ]

    for r in (
        djia["close"]
        .pct_change()
        .fillna(0)
    ):

        values.append(
            values[-1]
            * (1.0 + r)
        )

    return values[1:]

# ============================================================
# FROZEN BENCHMARK
# ============================================================

def frozen_strategy(
    algo,
    model_path,
    vec_path,
):

    data, ticker_order = (
        load_real_indicator_csvs(
            INDICATOR_FILES
        )
    )

    test_data = (
        select_date_period(
            data,
            TEST_START,
            TEST_END
        )
    )

    model = algo.load(
        model_path
    )

    values, _, _ = run_model(
        model,

        vec_path,

        test_data,

        ticker_order,
    )

    return values

# ============================================================
# ROLLING BENCHMARK
# ============================================================

def rolling_strategy(
    algo_name,
    rolling_log,
):
    data, ticker_order = (
        load_real_indicator_csvs(
            INDICATOR_FILES
        )
    )

    carry_state = {
        "initial_cash": 1_000_000.0
    }

    # Do not add a separate initial value here.
    # Every quarter_values series already contains its
    # opening-date portfolio value.
    values = []

    if algo_name == "PPO":
        algo = PPO
    elif algo_name == "A2C":
        algo = A2C
    elif algo_name == "DDPG":
        algo = DDPG
    else:
        raise ValueError(
            f"Unsupported algorithm: {algo_name}"
        )

    for _, row in rolling_log.iterrows():
        trade_data = select_date_period(
            data,
            row["trade_start"],
            row["trade_end"],
        )

        model_path = row[
            f"{algo_name.lower()}_model"
        ]

        model = algo.load(
            model_path
        )

        vec_path = (
            model_path
            .replace(".zip", "")
            .replace(
                algo_name.lower() + "_q",
                algo_name.lower() + "_vec_q",
            )
            + ".pkl"
        )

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
            f"{algo_name} "
            f"Q{int(row['quarter'])}: "
            f"start="
            f"${diagnostics['starting_value']:,.2f} | "
            f"end="
            f"${diagnostics['ending_value']:,.2f}"
        )

        # Each quarterly date range is disjoint.
        # Keep the opening valuation of every quarter.
        values.extend(
            quarter_values
        )

    return values


# ============================================================
# MAIN FUNCTION
# ============================================================

def build_benchmarks(
    rolling_log,
):

    results = {}

    # -----------------------------------
    # Frozen
    # -----------------------------------

    results["Frozen PPO"] = (
        frozen_strategy(
            PPO,

            "models/rolling/ppo_q1.zip",

            "models/rolling/ppo_vec_q1.pkl",
        )
    )

    results["Frozen A2C"] = (
        frozen_strategy(
            A2C,

            "models/rolling/a2c_q1.zip",

            "models/rolling/a2c_vec_q1.pkl",
        )
    )

    results["Frozen DDPG"] = (
        frozen_strategy(
            DDPG,

            "models/rolling/ddpg_q1.zip",

            "models/rolling/ddpg_vec_q1.pkl",
        )
    )

    # -----------------------------------
    # Rolling
    # -----------------------------------

    results["Rolling PPO"] = (
        rolling_strategy(
            "PPO",
            rolling_log
        )
    )

    results["Rolling A2C"] = (
        rolling_strategy(
            "A2C",
            rolling_log
        )
    )

    results["Rolling DDPG"] = (
        rolling_strategy(
            "DDPG",
            rolling_log
        )
    )

    # -----------------------------------
    # DJIA
    # -----------------------------------

    results["DJIA"] = (
        build_djia_benchmark()
    )

    return results