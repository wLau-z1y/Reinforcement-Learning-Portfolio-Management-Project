# Ensemble Deep Reinforcement Learning for Dow-30 Stock Trading

## Project Overview

This repository contains an independent replication of the ensemble deep reinforcement learning methodology proposed by Yang et al. (2020) for automated stock trading.

The project trains three reinforcement learning algorithms:

- **Proximal Policy Optimization (PPO)**
- **Advantage Actor-Critic (A2C)**
- **Deep Deterministic Policy Gradient (DDPG)**

The models are trained using expanding historical windows. For each trading quarter, PPO, A2C, and DDPG are evaluated on the preceding validation quarter. The model with the highest validation Sharpe ratio is selected to trade during the next quarter.

The main replication evaluates whether this quarterly model-selection approach can outperform the individual rolling agents and the Dow Jones Industrial Average (DJIA) benchmark.

---

## Research Questions

1. Can the growing-window PPO-A2C-DDPG ensemble methodology be independently reconstructed using Dow-30 market data?
2. Do Rolling PPO, Rolling A2C, and Rolling DDPG outperform the DJIA buy-and-hold benchmark?
3. Does quarterly model selection based on validation Sharpe ratio outperform the individual rolling agents?
4. How does turbulence-triggered liquidation affect strategy behaviour during the 2020 COVID-19 market crash?

---

## Experimental Scope

- **Historical training begins:** 2009
- **Out-of-sample trading period:** January 2016 to 8 May 2020
- **Stock universe:** Dow-30 stocks
- **Initial portfolio value:** USD 1,000,000
- **Transaction cost:** 0.1% on purchases and sales
- **Maximum trade size:** 100 shares per stock per step
- **Reward scaling:** 1e-4
- **Turbulence threshold:** 140
- **Training budget:** 25,000 environment timesteps per model
- **Primary random seed:** 42
- **Quarterly windows:** 18
- **Quarterly models trained:** 54

Data after May 2020 is reserved for a future extension and is not used in the main replication evaluation.

---

## Trading Environment

The common trading environment supplies the same state, action rules, costs, and constraints to PPO, A2C, and DDPG.

### State Space

The baseline state contains **182 variables**:

| Feature group | Variables |
|---|---:|
| Cash balance | 1 |
| Stock prices | 30 |
| Stock holdings | 30 |
| MACD | 30 |
| RSI | 30 |
| CCI | 30 |
| ADX | 30 |
| Turbulence index | 1 |
| **Total** | **182** |

### Action Space

Each model produces one continuous action per stock in the range `[-1, 1]`.

The requested number of shares is calculated as:

```text
requested shares = trunc(action × HMAX)
```

With `HMAX = 100`:

- `+0.80` requests the purchase of 80 shares
- `-0.35` requests the sale of 35 shares
- `0.00` produces no trade

### Trading Constraints

- No short selling
- No leverage
- No negative cash balance
- Cannot sell more shares than currently held
- Transaction costs deducted from cash
- Portfolio accounting checked at each step

### Reward

```text
reward = (next portfolio value - current portfolio value) × 1e-4
```

---

## Turbulence Risk Control

The turbulence index represents how unusual the joint pattern of stock returns is relative to historical market behaviour. It is commonly interpreted through a squared Mahalanobis distance involving current returns, historical mean returns, and the historical covariance matrix.

When turbulence reaches or exceeds `140`, the environment:

1. Liquidates current stock holdings
2. Deducts selling transaction costs
3. Blocks the agent's normal action for that step
4. Holds the portfolio mainly in cash

This risk rule explains the relatively flat portfolio sections during parts of the COVID-19 market crash. The flat sections represent reduced equity exposure, not successful prediction of the crash.

---

## Growing-Window Methodology

The training start remains fixed in 2009, while the training end expands by one quarter.

| Trading quarter | Training period | Validation period | Trading period |
|---|---|---|---|
| Q1 | Jan 2009-Sep 2015 | Oct-Dec 2015 | Jan-Mar 2016 |
| Q2 | Jan 2009-Dec 2015 | Jan-Mar 2016 | Apr-Jun 2016 |
| Q3 | Jan 2009-Mar 2016 | Apr-Jun 2016 | Jul-Sep 2016 |

For every quarter:

1. Train PPO, A2C, and DDPG
2. Save each model and its matching `VecNormalize` statistics
3. Evaluate all three models on the validation period
4. Calculate annualized validation Sharpe ratios
5. Select the model with the highest validation Sharpe
6. Use the selected model to trade the following quarter
7. Carry terminal cash and holdings into the next trading quarter

Training and validation begin with USD 1,000,000 and zero holdings. The live rolling and ensemble trading portfolios preserve cash and positions between quarters.

---

## Project Structure

```text
DSC4107/
├── config.py
├── data_loader.py
├── environment.py
├── rolling_train.py
├── ensemble_engine.py
├── benchmark_engine.py
├── report_generator.py
├── ultimate_pipeline.py
├── research_diagnostics.py
├── test_carryover_corrected.py
├── requirements.txt
│
├── data/
├── models/
│   └── rolling/
├── results/
└── research_diagnostics/
```

### Main Files

| File | Purpose |
|---|---|
| `config.py` | Stores data paths and shared experiment parameters |
| `data_loader.py` | Loads, cleans, validates, and filters market data |
| `environment.py` | Defines the trading environment, risk control, reward, execution, and accounting |
| `rolling_train.py` | Trains quarterly PPO, A2C, and DDPG models using growing windows |
| `ensemble_engine.py` | Calculates validation Sharpe ratios, selects quarterly winners, and runs ensemble trading |
| `benchmark_engine.py` | Produces rolling-agent, frozen-control, and DJIA benchmark portfolios |
| `report_generator.py` | Calculates metrics and generates final tables and figures |
| `ultimate_pipeline.py` | Runs the integrated evaluation and reporting workflow |
| `research_diagnostics.py` | Runs counterfactual selection, turnover, transaction-cost, and COVID exposure diagnostics |
| `test_carryover_corrected.py` | Verifies quarter-to-quarter cash and holdings transfer |

---

## Installation

### 1. Create a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

Core packages include:

- NumPy
- pandas
- Matplotlib
- Gymnasium
- Stable-Baselines3
- PyTorch

To record the installed Stable-Baselines3 version:

```powershell
python -c "import stable_baselines3; print(stable_baselines3.__version__)"
```

---

## Running the Project

### 1. Train the quarterly models

```powershell
python rolling_train.py
```

This creates:

- 18 PPO models
- 18 A2C models
- 18 DDPG models
- Matching `VecNormalize` files
- `models/rolling/rolling_training_log.csv`

### 2. Verify portfolio carry-over

```powershell
python test_carryover_corrected.py
```

Expected final message:

```text
CARRY-OVER STATE PASSED
```

### 3. Generate final results

```powershell
python ultimate_pipeline.py
```

Expected outputs include:

```text
table1_quarterly_selection.csv
table2_results.csv
figure5_cumulative_return.png
figure6_covid_comparison.png
```

### 4. Generate supplementary diagnostics

```powershell
python research_diagnostics.py
```

Expected diagnostic outputs:

```text
research_diagnostics/
├── ensemble_counterfactual_by_quarter.csv
├── ensemble_daily_diagnostics.csv
├── rolling_daily_diagnostics.csv
├── strategy_cost_turnover_summary.csv
├── research_summary.csv
├── evaluation_metadata.csv
└── figure_covid_risk_diagnostics.png
```

---

## Main Replication Results

| Strategy | Cumulative Return | Sharpe Ratio | Maximum Drawdown |
|---|---:|---:|---:|
| Rolling PPO | 26.53% | 0.561 | -14.77% |
| Rolling A2C | 51.59% | 0.731 | -24.77% |
| Rolling DDPG | **67.45%** | **0.803** | -25.24% |
| DJIA | 41.88% | 0.503 | -37.09% |
| Ensemble | 19.74% | 0.357 | -29.16% |

### Main Findings

- Rolling DDPG generated the highest cumulative return and Sharpe ratio in the main comparison.
- Rolling DDPG and Rolling A2C outperformed the DJIA.
- Rolling PPO produced a lower return but the smallest maximum drawdown among the rolling agents.
- The Ensemble did not outperform the individual rolling agents.
- The original paper's ensemble-superiority result was not reproduced under the current data, seed, training budget, and implementation.

---

## Model-Selection Diagnostics

Each candidate model was evaluated counterfactually using the same opening Ensemble portfolio and the same trading-period data.

| Measure | Result |
|---|---:|
| Trading quarters evaluated | 18 |
| Correct next-quarter selections | 1 |
| Selection accuracy | 5.56% |
| Mean selection regret | 2.40 percentage points per quarter |
| Model switches | 11 |
| Ensemble transaction costs | USD 59,181.07 |
| Ensemble traded notional | USD 59.18 million |
| Risk triggers | 14 |

The strongest measured explanation for the weak Ensemble result is that previous-quarter validation Sharpe rarely selected the model that subsequently achieved the highest trading-period return.

Transaction costs should only be treated as a confirmed explanation after comparison with the corresponding costs of Rolling PPO, Rolling A2C, and Rolling DDPG.

---

## Portfolio Carry-Over Correction

An earlier evaluation read cash and holdings after the vectorized environment had automatically reset. This caused every new trading quarter to restart with USD 1,000,000 and zero holdings.

The corrected pipeline:

1. Captures terminal cash, holdings, stock value, and total asset from the custom environment information dictionary
2. Transfers terminal cash and holdings into the next trading quarter
3. Verifies that:

```text
cash + stock value = total asset
```

4. Regenerates all rolling strategies, Ensemble results, tables, and figures

Following this correction, Rolling DDPG's estimated cumulative return changed from approximately 7.5% to 67.45%.

Stable-Baselines3 supplies `terminal_observation` for the final episode observation. The portfolio fields used for carry-over are custom fields added by `FEA_StockTradingEnv`.

---

## Reproducibility and Limitations

- The primary experiment uses seed `42` for reproducibility.
- One seed does not establish robustness across random initializations.
- Every model receives a fixed 25,000-timestep budget even though later training windows are longer.
- A three-month validation period may generate unstable Sharpe rankings.
- A fixed Dow-30 universe may introduce survivorship or composition bias.
- Execution timing, spread, liquidity, slippage, and market impact are simplified.
- The turbulence rule reacts to market stress; it does not predict the COVID-19 event.

---

## Future Work

- Evaluate multiple random seeds and report mean performance with standard deviation
- Scale training timesteps with the growing historical window
- Test six-month or multi-quarter validation periods
- Require a minimum Sharpe improvement before switching models
- Test a Sharpe-weighted action ensemble
- Compare turbulence control with VIX and distribution-day signals
- Add spread, delay, liquidity, slippage, and market-impact assumptions
- Extend the evaluation through 2025 using leakage-safe growing windows

---

## Data and Model Files

Raw datasets, trained model `.zip` files, and `VecNormalize` `.pkl` files may be excluded from GitHub because of file size or redistribution restrictions.

The digital project submission should include or provide access to:

- Source datasets
- Quarterly trained models
- Matching normalization files
- Final CSV outputs
- Final figures
- Report and presentation

Never use globally trained 2009-2025 debug models in the 2016-2020 replication results because doing so would introduce future-data leakage.

---

## Reference

Yang, H., Liu, X.-Y., Zhong, S., and Walid, A. (2020). *Deep Reinforcement Learning for Automated Stock Trading: An Ensemble Strategy*. Proceedings of the ACM International Conference on AI in Finance.

---

## Authors

DSC4107 Group Project

(A) Chan Chak Ching (SID: 59285947) 

(B) Ngan Chi Long (SID: 59288833)  

(C) Wong Wai Lau (SID: 59292035) 

(D) Yeung Lok Tin Tivon (SID: 59291710) 


---

## Licence

This repository is intended for academic coursework and research replication. Add an open-source licence only after confirming that the group is permitted to redistribute the source code and datasets.
