# ============================================================
# train_ppo.py
# PPO Training Script for Dow-30 Environment
# ============================================================

import os

from stable_baselines3 import PPO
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

MODEL_NAME = "ppo"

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

    # --------------------------------------------------------
    # Create Environment
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # PPO
    # --------------------------------------------------------

    print("=" * 60)
    print("Training PPO...")
    print("=" * 60)

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,

        learning_rate=3e-4,

        n_steps=2048,

        batch_size=64,

        n_epochs=10,

        gamma=0.99,

        gae_lambda=0.95,

        clip_range=0.2,

        ent_coef=0.0,

        vf_coef=0.5,

        max_grad_norm=0.5,

        verbose=1,

        seed=SEED,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=True,
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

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