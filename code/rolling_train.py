import os
import numpy as np
import pandas as pd

from stable_baselines3 import PPO, A2C, DDPG
from stable_baselines3.common.noise import NormalActionNoise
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

# ====================================================
# SETTINGS
# ====================================================

TRAIN_START = "2009-01-01"

REPLICATION_END = "2020-05-08"

TEST_START = "2016-01-01"

TIMESTEPS = 25000

SEED = 42

ROLLING_DIR = "models/rolling"

os.makedirs(ROLLING_DIR, exist_ok=True)

# ====================================================
# QUARTER WINDOWS
# ====================================================

def get_quarterly_windows(
    start_date,
    end_date,
):
    windows = []

    current = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    while current < end:

        val_start = (
            current
            - pd.DateOffset(months=3)
        )

        val_end = (
            current
            - pd.DateOffset(days=1)
        )

        trade_end = min(
            current
            + pd.DateOffset(
                months=3,
                days=-1
            ),
            end,
        )

        windows.append(
            {
                "train_end":
                    (
                        val_start
                        - pd.DateOffset(days=1)
                    ).strftime("%Y-%m-%d"),

                "val":
                    (
                        val_start.strftime("%Y-%m-%d"),
                        val_end.strftime("%Y-%m-%d"),
                    ),

                "trade":
                    (
                        current.strftime("%Y-%m-%d"),
                        trade_end.strftime("%Y-%m-%d"),
                    ),
            }
        )

        current += pd.DateOffset(months=3)

    return windows

# ====================================================
# ENV FACTORY
# ====================================================

def make_env(
    data,
    ticker_order,
):
    def _init():

        return FEA_StockTradingEnv(
            data=data,

            ticker_order=ticker_order,

            hmax=HMAX,

            reward_scaling=
            REWARD_SCALING,

            risk_mode="turbulence",

            turbulence_threshold=
            TURBULENCE_THRESHOLD,

            cost_mode="paper",

            buy_cost_pct=0.001,
            sell_cost_pct=0.001,

            strict_accounting=True,
        )

    return _init

# ====================================================
# LOAD DATA
# ====================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

dow30_data, ticker_order = (
    load_real_indicator_csvs(
        INDICATOR_FILES
    )
)

replication_data = (
    select_date_period(
        dow30_data,
        TRAIN_START,
        REPLICATION_END,
    )
)

windows = get_quarterly_windows(
    TEST_START,
    REPLICATION_END,
)

training_log = []

# ====================================================
# TRAINING LOOP
# ====================================================

for q, window in enumerate(
    windows,
    start=1,
):

    print("\n" + "=" * 70)

    print(
        f"QUARTER {q}"
    )

    print(
        f"TRAIN END: "
        f"{window['train_end']}"
    )

    print("=" * 70)

    train_data = (
        select_date_period(
            replication_data,
            TRAIN_START,
            window["train_end"],
        )
    )

    # ============================================
    # ENV
    # ============================================

    vec_env = DummyVecEnv(
        [
            make_env(
                train_data,
                ticker_order,
            )
        ]
    )

    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
    )

    # ============================================
    # PPO
    # ============================================

    print("Training PPO...")

    ppo = PPO(
        "MlpPolicy",

        vec_env,

        verbose=0,

        seed=SEED,
    )

    ppo.learn(
        total_timesteps=TIMESTEPS,
        progress_bar=True,
    )

    ppo_model_path = (
        f"{ROLLING_DIR}/ppo_q{q}.zip"
    )

    ppo_vec_path = (
        f"{ROLLING_DIR}/ppo_vec_q{q}.pkl"
    )

    ppo.save(
        ppo_model_path
    )

    vec_env.save(
        ppo_vec_path
    )

    # ============================================
    # A2C
    # ============================================

    print("Training A2C...")

    a2c = A2C(
        "MlpPolicy",

        vec_env,

        verbose=0,

        seed=SEED,
    )

    a2c.learn(
        total_timesteps=TIMESTEPS,
        progress_bar=True,
    )

    a2c_model_path = (
        f"{ROLLING_DIR}/a2c_q{q}.zip"
    )

    a2c_vec_path = (
        f"{ROLLING_DIR}/a2c_vec_q{q}.pkl"
    )

    a2c.save(
        a2c_model_path
    )

    vec_env.save(
        a2c_vec_path
    )

    # ============================================
    # DDPG
    # ============================================

    print("Training DDPG...")

    n_actions = (
        vec_env.action_space.shape[-1]
    )

    action_noise = (
        NormalActionNoise(
            mean=np.zeros(n_actions),
            sigma=0.1 * np.ones(
                n_actions
            ),
        )
    )

    ddpg = DDPG(
        "MlpPolicy",

        vec_env,

        action_noise=
        action_noise,

        verbose=0,

        seed=SEED,
    )

    ddpg.learn(
        total_timesteps=TIMESTEPS,
        progress_bar=True,
    )

    ddpg_model_path = (
        f"{ROLLING_DIR}/ddpg_q{q}.zip"
    )

    ddpg_vec_path = (
        f"{ROLLING_DIR}/ddpg_vec_q{q}.pkl"
    )

    ddpg.save(
        ddpg_model_path
    )

    vec_env.save(
        ddpg_vec_path
    )

    training_log.append(
        {
            "quarter":
                q,

            "train_end":
                window["train_end"],

            "validation_start":
                window["val"][0],

            "validation_end":
                window["val"][1],

            "trade_start":
                window["trade"][0],

            "trade_end":
                window["trade"][1],

            "ppo_model":
                ppo_model_path,

            "a2c_model":
                a2c_model_path,

            "ddpg_model":
                ddpg_model_path,
        }
    )

# ====================================================
# SAVE TRAINING LOG
# ====================================================

log_df = pd.DataFrame(
    training_log
)

log_path = (
    f"{ROLLING_DIR}/"
    "rolling_training_log.csv"
)

log_df.to_csv(
    log_path,
    index=False,
)

print("\n" + "=" * 70)
print("ALL ROLLING MODELS TRAINED")
print("=" * 70)

print(
    f"Training log saved to:\n"
    f"{log_path}"
)