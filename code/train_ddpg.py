# ============================================================
# train_ddpg.py
# DDPG Training Script for Dow-30 Environment
# ============================================================

import os
import numpy as np

from stable_baselines3 import DDPG
from stable_baselines3.common.noise import (
    NormalActionNoise
)
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecNormalize,
)

from config import (
    INDICATOR_FILES,
    HMAX,
    REWARD_SCALING,
    TURBULENCE_THRESHOLD,
)

from data_loader import (
    load_real_indicator_csvs,
)

from environment import (
    FEA_StockTradingEnv,
)

# ============================================================
# SETTINGS
# ============================================================

MODEL_DIR = "models"

MODEL_NAME = "ddpg"

TOTAL_TIMESTEPS = 50_000

SEED = 42

# ============================================================
# ENVIRONMENT FACTORY
# ============================================================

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

            strict_accounting=True,

            render_mode=None,
        )
    return _init

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 60)
    print("Loading Dow-30 data...")
    print("=" * 60)

    dow30_data, ticker_order = (
        load_real_indicator_csvs(
            INDICATOR_FILES
        )
    )

    print(
        f"Rows: {len(dow30_data):,}"
    )

    print(
        f"Tickers: {len(ticker_order)}"
    )

    vec_env = DummyVecEnv(
        [
            make_env(
                dow30_data,
                ticker_order,
            )
        ]
    )

    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )

    # ========================================================
    # ACTION NOISE
    # ========================================================

    n_actions = (
        vec_env.action_space.shape[-1]
    )

    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=0.1 * np.ones(n_actions)
    )

    print("=" * 60)
    print("Training DDPG...")
    print("=" * 60)

    model = DDPG(
        policy="MlpPolicy",

        env=vec_env,

        action_noise=action_noise,

        learning_rate=1e-3,

        batch_size=256,

        gamma=0.99,

        learning_starts=1000,

        train_freq=(1, "step"),

        gradient_steps=1,

        verbose=1,

        seed=SEED,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=True,
    )

    model_path = (
        f"{MODEL_DIR}/{MODEL_NAME}.zip"
    )

    vec_path = (
        f"{MODEL_DIR}/{MODEL_NAME}_vec.pkl"
    )

    model.save(model_path)

    vec_env.save(vec_path)

    print("=" * 60)
    print("TRAINING FINISHED")
    print("=" * 60)

    print(
        f"Model saved: {model_path}"
    )

    print(
        f"VecNormalize saved: {vec_path}"
    )

    print("=" * 60)