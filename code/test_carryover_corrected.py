import pandas as pd
from stable_baselines3 import DDPG
from config import INDICATOR_FILES
from data_loader import load_real_indicator_csvs, select_date_period
from benchmark_engine import run_model

log = pd.read_csv("models/rolling/rolling_training_log.csv")
data, ticker_order = load_real_indicator_csvs(INDICATOR_FILES)

def vec_path(model_path):
    return model_path.replace(".zip", "").replace("ddpg_q", "ddpg_vec_q") + ".pkl"

q1 = log.iloc[0]
q1_data = select_date_period(data, q1["trade_start"], q1["trade_end"])
q1_values, q1_carry, q1_diag = run_model(
    DDPG.load(q1["ddpg_model"]), vec_path(q1["ddpg_model"]),
    q1_data, ticker_order
)

q2 = log.iloc[1]
q2_data = select_date_period(data, q2["trade_start"], q2["trade_end"])
q2_values, q2_carry, q2_diag = run_model(
    DDPG.load(q2["ddpg_model"]), vec_path(q2["ddpg_model"]),
    q2_data, ticker_order, q1_carry
)

print(f"Q1 start: ${q1_diag['starting_value']:,.2f}")
print(f"Q1 end:   ${q1_diag['ending_value']:,.2f}")
print(f"Q2 start: ${q2_diag['starting_value']:,.2f}")
print(f"Q2 end:   ${q2_diag['ending_value']:,.2f}")
assert q2_diag["starting_cash"] == q1_carry["initial_cash"]
assert q2_diag["starting_holdings"] == q1_carry["initial_holdings"]
print("CARRY-OVER STATE PASSED")
