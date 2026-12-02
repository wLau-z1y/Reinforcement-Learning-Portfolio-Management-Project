# ============================================================
# ONE-CELL REAL-DATA DOW-30 TRADING ENVIRONMENT
#
# Baseline:
#   risk_mode="turbulence"
#   cost_mode="paper"
#
# Innovation (only if REAL vix/distribution columns are provided):
#   risk_mode="vix_distribution"
#   cost_mode="ibkr"
#
# No synthetic data is generated anywhere in this cell.
# ============================================================

from pathlib import Path
from collections.abc import Mapping
import warnings

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from config import (
    TECHNICAL_FEATURES,
)

from data_loader import (
    normalise_columns,
    parse_binary_column,
    validate_complete_panel,
)

# ============================================================
# 3. REAL-DATA TRADING ENVIRONMENT
# ============================================================

class FEA_StockTradingEnv(gym.Env):
    """
    Multi-stock Gymnasium environment using real CSV data only.

    Baseline replication:
        risk_mode="turbulence"
        cost_mode="paper"

    Innovation:
        risk_mode="vix_distribution"
        cost_mode="ibkr"

    Baseline state:
        cash
        prices
        holdings
        macd
        rsi
        cci
        adx
        turbulence

    Action:
        one value per stock in [-1, 1]

        shares = trunc(action * hmax)

    Constraints:
        no short selling
        no leverage
        no negative cash
    """

    metadata = {
        "render_modes": ["human"],
        "render_fps": 4,
    }

    def __init__(
        self,
        data,
        initial_cash=1_000_000.0,
        initial_holdings=None,
        ticker_order=None,
        hmax=100,
        reward_scaling=1e-4,
        risk_mode="turbulence",
        turbulence_threshold=140.0,
        cost_mode="paper",
        buy_cost_pct=0.001,
        sell_cost_pct=0.001,
        trigger_vix=30.0,
        resume_vix=27.5,
        cooldown_days=3,
        strict_accounting=True,
        render_mode=None,
    ):
        super().__init__()

        if risk_mode not in {
            "none",
            "turbulence",
            "vix_distribution",
        }:
            raise ValueError(
                f"不支援 risk_mode={risk_mode!r}"
            )

        if cost_mode not in {
            "paper",
            "ibkr",
        }:
            raise ValueError(
                f"不支援 cost_mode={cost_mode!r}"
            )

        if render_mode not in {
            None,
            "human",
        }:
            raise ValueError(
                "render_mode 只支援 None 或 'human'。"
            )

        if int(hmax) <= 0:
            raise ValueError("hmax 必須大於 0。")

        if initial_cash < 0:
            raise ValueError(
                "initial_cash 不可以係負數。"
            )

        if reward_scaling <= 0:
            raise ValueError(
                "reward_scaling 必須大於 0。"
            )

        if not 0 <= buy_cost_pct < 1:
            raise ValueError(
                "buy_cost_pct 必須介乎 0 至 1。"
            )

        if not 0 <= sell_cost_pct < 1:
            raise ValueError(
                "sell_cost_pct 必須介乎 0 至 1。"
            )

        if risk_mode == "turbulence":
            if turbulence_threshold is None:
                raise ValueError(
                    "turbulence mode 需要 threshold。"
                )

        if resume_vix >= trigger_vix:
            raise ValueError(
                "resume_vix 必須低過 trigger_vix。"
            )

        if cooldown_days < 0:
            raise ValueError(
                "cooldown_days 不可以係負數。"
            )

        self.risk_mode = risk_mode
        self.cost_mode = cost_mode
        self.hmax = int(hmax)
        self.reward_scaling = float(reward_scaling)
        self.turbulence_threshold = float(
            turbulence_threshold
        )
        self.buy_cost_pct = float(buy_cost_pct)
        self.sell_cost_pct = float(sell_cost_pct)
        self.trigger_vix = float(trigger_vix)
        self.resume_vix = float(resume_vix)
        self.cooldown_days = int(cooldown_days)
        self.strict_accounting = bool(
            strict_accounting
        )
        self.render_mode = render_mode

        self.feature_columns = tuple(
            TECHNICAL_FEATURES
        )

        self.data = normalise_columns(data)

        required = {
            "date",
            "tic",
            "close",
            "macd",
            "rsi",
            "cci",
            "adx",
            "turbulence",
        }

        if self.risk_mode == "vix_distribution":
            required.update({
                "vix",
                "is_distribution_day",
            })

        missing = required.difference(
            self.data.columns
        )

        if missing:
            raise ValueError(
                f"Environment data 缺少："
                f"{sorted(missing)}"
            )

        self.data["date"] = pd.to_datetime(
            self.data["date"],
            dayfirst=True,
            errors="raise",
        ).dt.normalize()

        self.data["tic"] = (
            self.data["tic"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        numeric_columns = [
            "close",
            "macd",
            "rsi",
            "cci",
            "adx",
            "turbulence",
        ]

        if self.risk_mode == "vix_distribution":
            numeric_columns.append("vix")

            self.data["is_distribution_day"] = (
                parse_binary_column(
                    self.data["is_distribution_day"],
                    "is_distribution_day",
                )
            )

        for column in numeric_columns:
            self.data[column] = pd.to_numeric(
                self.data[column],
                errors="raise",
            )

        self.tickers = list(
            validate_complete_panel(
                self.data,
                ticker_order=ticker_order,
            )
        )

        self.n_assets = len(self.tickers)

        if self.n_assets != 30:
            warnings.warn(
                f"CSV 實際有 {self.n_assets} 隻固定股票，"
                "所以 action dimension 會跟真實資料，"
                "程式唔會虛構到 30 隻。",
                stacklevel=2,
            )

        prices = (
            self.data.pivot(
                index="date",
                columns="tic",
                values="close",
            )
            .sort_index()
            .reindex(columns=self.tickers)
        )

        if prices.isna().any().any():
            raise ValueError(
                "部分 date-tic 缺少 close。"
            )

        if len(prices) < 2:
            raise ValueError(
                "Environment 至少需要兩個交易日期。"
            )

        self.dates = pd.DatetimeIndex(
            prices.index
        )

        self.n_dates = len(self.dates)

        self.prices = prices.to_numpy(
            dtype=np.float64
        )

        feature_arrays = []

        for feature in self.feature_columns:
            wide = (
                self.data.pivot(
                    index="date",
                    columns="tic",
                    values=feature,
                )
                .sort_index()
                .reindex(
                    index=self.dates,
                    columns=self.tickers,
                )
            )

            if wide.isna().any().any():
                raise ValueError(
                    f"{feature} 有缺失 date-tic。"
                )

            feature_arrays.append(
                wide.to_numpy(
                    dtype=np.float64
                )
            )

        # Shape: [date, feature, ticker]
        self.features = np.stack(
            feature_arrays,
            axis=1,
        )

        daily_market = (
            self.data.groupby("date")
            .first()
            .reindex(self.dates)
        )

        self.turbulence = (
            daily_market["turbulence"]
            .to_numpy(dtype=np.float64)
        )

        if self.risk_mode == "vix_distribution":
            self.vix = (
                daily_market["vix"]
                .to_numpy(dtype=np.float64)
            )

            self.distribution_day = (
                daily_market[
                    "is_distribution_day"
                ]
                .to_numpy(dtype=np.int8)
                .astype(bool)
            )
        else:
            self.vix = np.full(
                self.n_dates,
                np.nan,
                dtype=np.float64,
            )

            self.distribution_day = np.zeros(
                self.n_dates,
                dtype=bool,
            )

        self.default_initial_cash = float(
            initial_cash
        )

        self.default_initial_holdings = (
            self._coerce_holdings(
                initial_holdings
            )
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_assets,),
            dtype=np.float32,
        )

        # cash + prices + holdings
        # + 4 technical indicator vectors
        # + turbulence
        self.observation_dimension = (
            1
            + self.n_assets
            + self.n_assets
            + len(self.feature_columns)
            * self.n_assets
            + 1
        )

        if self.risk_mode == "vix_distribution":
            # vix, distribution, risk lock, cooldown progress
            self.observation_dimension += 4

        float32_max = np.finfo(
            np.float32
        ).max

        self.observation_space = spaces.Box(
            low=np.full(
                self.observation_dimension,
                -float32_max,
                dtype=np.float32,
            ),
            high=np.full(
                self.observation_dimension,
                float32_max,
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

        self.observation_feature_names = (
            ["cash"]
            + [
                f"price_{tic}"
                for tic in self.tickers
            ]
            + [
                f"holding_{tic}"
                for tic in self.tickers
            ]
            + [
                f"{feature}_{tic}"
                for feature in self.feature_columns
                for tic in self.tickers
            ]
            + ["turbulence"]
        )

        if self.risk_mode == "vix_distribution":
            self.observation_feature_names += [
                "vix",
                "is_distribution_day",
                "risk_locked",
                "cooldown_progress",
            ]

        self.current_index = 0
        self.cash = self.default_initial_cash
        self.holdings = (
            self.default_initial_holdings.copy()
        )
        self.risk_locked = False
        self.cooldown_count = 0
        self.previous_risk_signal = False
        self._episode_done = False
        self._history = []

    # --------------------------------------------------------
    # Holdings and accounting helpers
    # --------------------------------------------------------

    def _coerce_holdings(self, holdings):
        if holdings is None:
            return np.zeros(
                self.n_assets,
                dtype=np.int64,
            )

        if isinstance(holdings, Mapping):
            normalised = {
                str(tic).strip().upper(): quantity
                for tic, quantity in holdings.items()
            }

            unknown = set(normalised).difference(
                self.tickers
            )

            if unknown:
                raise ValueError(
                    "Holdings 包含未知 ticker："
                    f"{sorted(unknown)}"
                )

            values = np.array(
                [
                    normalised.get(tic, 0)
                    for tic in self.tickers
                ],
                dtype=np.float64,
            )
        else:
            values = np.asarray(
                holdings,
                dtype=np.float64,
            )

        if values.shape != (self.n_assets,):
            raise ValueError(
                "Holdings shape 應該係 "
                f"{(self.n_assets,)}，"
                f"實際係 {values.shape}。"
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Holdings 有 NaN 或無限值。"
            )

        if np.any(values < 0):
            raise ValueError(
                "不允許負數 holdings。"
            )

        if not np.allclose(
            values,
            np.rint(values),
        ):
            raise ValueError(
                "Holdings 必須係整股。"
            )

        return np.rint(values).astype(
            np.int64
        )

    def _stock_value(self, prices=None):
        if prices is None:
            prices = self.prices[
                self.current_index
            ]

        return float(
            np.dot(
                self.holdings.astype(np.float64),
                prices,
            )
        )

    def _total_asset(self, prices=None):
        return float(
            self.cash
            + self._stock_value(prices)
        )

    def _commission(self, quantity, price, side):
        quantity = abs(int(quantity))

        if quantity == 0:
            return 0.0

        trade_value = float(
            quantity * price
        )

        if self.cost_mode == "paper":
            rate = (
                self.buy_cost_pct
                if side == "buy"
                else self.sell_cost_pct
            )

            return float(
                trade_value * rate
            )

        # IBKR-like aggregate order commission:
        # $0.005/share, minimum $1,
        # capped at 1% of trade value.
        per_share_fee = quantity * 0.005
        minimum_fee = 1.0
        maximum_fee = trade_value * 0.01

        return float(
            min(
                max(
                    per_share_fee,
                    minimum_fee,
                ),
                maximum_fee,
            )
        )

    def _max_affordable_quantity(
        self,
        desired_quantity,
        price,
    ):
        desired_quantity = int(
            desired_quantity
        )

        if desired_quantity <= 0:
            return 0

        low = 0
        high = desired_quantity

        while low < high:
            middle = (
                low + high + 1
            ) // 2

            fee = self._commission(
                middle,
                price,
                side="buy",
            )

            total_cost = (
                middle * price
                + fee
            )

            if total_cost <= self.cash + 1e-10:
                low = middle
            else:
                high = middle - 1

        return int(low)

    def _liquidate_all(self, prices):
        forced_execution = np.zeros(
            self.n_assets,
            dtype=np.int64,
        )

        total_fee = 0.0
        total_notional = 0.0

        for asset_index in np.flatnonzero(
            self.holdings > 0
        ):
            quantity = int(
                self.holdings[asset_index]
            )

            price = float(
                prices[asset_index]
            )

            fee = self._commission(
                quantity,
                price,
                side="sell",
            )

            gross_proceeds = (
                quantity * price
            )

            self.cash += (
                gross_proceeds - fee
            )

            self.holdings[asset_index] = 0

            forced_execution[
                asset_index
            ] = -quantity

            total_fee += fee
            total_notional += gross_proceeds

        return {
            "forced_execution": forced_execution,
            "forced_fee": float(total_fee),
            "forced_notional": float(
                total_notional
            ),
        }

    # --------------------------------------------------------
    # Risk control
    # --------------------------------------------------------

    def _process_risk(self, prices):
        result = {
            "risk_signal": False,
            "risk_triggered": False,
            "risk_resumed": False,
            "block_action": False,
            "forced_execution": np.zeros(
                self.n_assets,
                dtype=np.int64,
            ),
            "forced_fee": 0.0,
            "forced_notional": 0.0,
        }

        if self.risk_mode == "none":
            self.risk_locked = False
            self.cooldown_count = 0
            self.previous_risk_signal = False
            return result

        if self.risk_mode == "turbulence":
            signal = bool(
                self.turbulence[
                    self.current_index
                ]
                >= self.turbulence_threshold
            )

            result["risk_signal"] = signal
            result["risk_triggered"] = bool(
                signal
                and not self.previous_risk_signal
            )
            result["risk_resumed"] = bool(
                not signal
                and self.previous_risk_signal
            )
            result["block_action"] = signal

            if signal:
                result.update(
                    self._liquidate_all(prices)
                )

            self.risk_locked = False
            self.cooldown_count = 0
            self.previous_risk_signal = signal

            return result

        # Innovation mode:
        current_vix = float(
            self.vix[self.current_index]
        )

        current_distribution = bool(
            self.distribution_day[
                self.current_index
            ]
        )

        signal = bool(
            current_vix > self.trigger_vix
            and current_distribution
        )

        was_locked = bool(
            self.risk_locked
        )

        if signal:
            self.risk_locked = True
            self.cooldown_count = 0

        elif self.risk_locked:
            calm_market = bool(
                current_vix <= self.resume_vix
                and not current_distribution
            )

            if self.cooldown_days == 0:
                self.risk_locked = False
                self.cooldown_count = 0

            elif calm_market:
                self.cooldown_count += 1

                if (
                    self.cooldown_count
                    >= self.cooldown_days
                ):
                    self.risk_locked = False
                    self.cooldown_count = 0
            else:
                self.cooldown_count = 0

        if self.risk_locked:
            result.update(
                self._liquidate_all(prices)
            )

        result["risk_signal"] = signal
        result["risk_triggered"] = bool(
            signal and not was_locked
        )
        result["risk_resumed"] = bool(
            was_locked
            and not self.risk_locked
        )
        result["block_action"] = bool(
            self.risk_locked
        )

        self.previous_risk_signal = signal

        return result

    # --------------------------------------------------------
    # Action execution
    # --------------------------------------------------------

    def _convert_action(self, action):
        action = np.asarray(
            action,
            dtype=np.float64,
        )

        if action.shape != (self.n_assets,):
            raise ValueError(
                "Action shape 應該係 "
                f"{(self.n_assets,)}，"
                f"實際係 {action.shape}。"
            )

        if not np.isfinite(action).all():
            raise ValueError(
                "Action 有 NaN 或無限值。"
            )

        clipped_action = np.clip(
            action,
            -1.0,
            1.0,
        )

        requested_shares = np.trunc(
            clipped_action * self.hmax
        ).astype(np.int64)

        return clipped_action, requested_shares

    def _execute_agent_action(
        self,
        clipped_action,
        requested_shares,
        prices,
        block_action=False,
    ):
        executed_shares = np.zeros(
            self.n_assets,
            dtype=np.int64,
        )

        result = {
            "executed_shares": executed_shares,
            "agent_fee": 0.0,
            "buy_notional": 0.0,
            "sell_notional": 0.0,
            "buy_orders": 0,
            "sell_orders": 0,
            "blocked_buy_shares": 0,
            "cash_limited_buy_shares": 0,
            "unfilled_sell_shares": 0,
        }

        if block_action:
            result["blocked_buy_shares"] = int(
                requested_shares[
                    requested_shares > 0
                ].sum()
            )

            result["unfilled_sell_shares"] = int(
                -requested_shares[
                    requested_shares < 0
                ].sum()
            )

            return result

        # Sell first.
        sell_indices = sorted(
            np.flatnonzero(
                requested_shares < 0
            ).tolist(),
            key=lambda index: (
                int(requested_shares[index]),
                self.tickers[index],
            ),
        )

        for asset_index in sell_indices:
            requested_quantity = int(
                -requested_shares[
                    asset_index
                ]
            )

            available_quantity = int(
                self.holdings[
                    asset_index
                ]
            )

            sell_quantity = min(
                requested_quantity,
                available_quantity,
            )

            result[
                "unfilled_sell_shares"
            ] += (
                requested_quantity
                - sell_quantity
            )

            if sell_quantity == 0:
                continue

            price = float(
                prices[asset_index]
            )

            fee = self._commission(
                sell_quantity,
                price,
                side="sell",
            )

            gross_proceeds = (
                sell_quantity * price
            )

            self.cash += (
                gross_proceeds - fee
            )

            self.holdings[
                asset_index
            ] -= sell_quantity

            executed_shares[
                asset_index
            ] = -sell_quantity

            result["agent_fee"] += fee
            result[
                "sell_notional"
            ] += gross_proceeds
            result["sell_orders"] += 1

        # Buy strongest positive actions first.
        buy_indices = sorted(
            np.flatnonzero(
                requested_shares > 0
            ).tolist(),
            key=lambda index: (
                -float(clipped_action[index]),
                self.tickers[index],
            ),
        )

        for asset_index in buy_indices:
            desired_quantity = int(
                requested_shares[
                    asset_index
                ]
            )

            price = float(
                prices[asset_index]
            )

            affordable_quantity = (
                self._max_affordable_quantity(
                    desired_quantity,
                    price,
                )
            )

            result[
                "cash_limited_buy_shares"
            ] += (
                desired_quantity
                - affordable_quantity
            )

            if affordable_quantity == 0:
                continue

            fee = self._commission(
                affordable_quantity,
                price,
                side="buy",
            )

            gross_cost = (
                affordable_quantity * price
            )

            total_cost = (
                gross_cost + fee
            )

            if total_cost > self.cash + 1e-8:
                raise AssertionError(
                    "No-leverage accounting failure。"
                )

            self.cash -= total_cost

            self.holdings[
                asset_index
            ] += affordable_quantity

            executed_shares[
                asset_index
            ] = affordable_quantity

            result["agent_fee"] += fee
            result[
                "buy_notional"
            ] += gross_cost
            result["buy_orders"] += 1

        if -1e-8 < self.cash < 0:
            self.cash = 0.0

        if self.cash < -1e-8:
            raise AssertionError(
                "No-leverage violation：cash < 0。"
            )

        if np.any(self.holdings < 0):
            raise AssertionError(
                "No-short-selling violation。"
            )

        return result

    # --------------------------------------------------------
    # Observation and history
    # --------------------------------------------------------

    def _get_observation(self):
        current_prices = self.prices[
            self.current_index
        ]

        current_features = (
            self.features[
                self.current_index
            ]
            .reshape(-1)
        )

        components = [
            np.array(
                [self.cash],
                dtype=np.float64,
            ),
            current_prices.astype(
                np.float64
            ),
            self.holdings.astype(
                np.float64
            ),
            current_features.astype(
                np.float64
            ),
            np.array(
                [
                    self.turbulence[
                        self.current_index
                    ]
                ],
                dtype=np.float64,
            ),
        ]

        if self.risk_mode == "vix_distribution":
            cooldown_progress = (
                self.cooldown_count
                / max(self.cooldown_days, 1)
            )

            components.append(
                np.array(
                    [
                        self.vix[
                            self.current_index
                        ],
                        float(
                            self.distribution_day[
                                self.current_index
                            ]
                        ),
                        float(
                            self.risk_locked
                        ),
                        float(
                            cooldown_progress
                        ),
                    ],
                    dtype=np.float64,
                )
            )

        observation = np.concatenate(
            components
        ).astype(np.float32)

        if observation.shape != (
            self.observation_dimension,
        ):
            raise AssertionError(
                "Observation dimension 不正確。"
            )

        if not np.isfinite(
            observation
        ).all():
            raise AssertionError(
                "Observation 有 NaN 或無限值。"
            )

        return observation

    def _base_info(self):
        stock_value = self._stock_value()
        total_asset = self.cash + stock_value

        return {
            "date": self.dates[self.current_index],
            "cash": float(self.cash),
            "stock_value": float(stock_value),
            "total_asset": float(total_asset),
            # Snapshot terminal positions before DummyVecEnv auto-resets.
            "holdings": {
                tic: int(quantity)
                for tic, quantity in zip(self.tickers, self.holdings)
            },
            "turbulence": float(self.turbulence[self.current_index]),
            "risk_mode": self.risk_mode,
            "cost_mode": self.cost_mode,
            "risk_locked": bool(self.risk_locked),
            "cooldown_count": int(self.cooldown_count),
            "previous_risk_signal": bool(self.previous_risk_signal),
            "n_assets": int(self.n_assets),
        }


    def _record_history(
        self,
        event,
        execution_date,
        requested_shares,
        agent_execution,
        forced_execution,
        transaction_cost,
        reward,
        starting_asset,
        accounting_error,
        risk_result,
    ):
        current_prices = self.prices[
            self.current_index
        ]

        stock_value = self._stock_value(
            current_prices
        )

        total_asset = (
            self.cash + stock_value
        )

        row = {
            "event": event,
            "date": self.dates[
                self.current_index
            ],
            "execution_date": execution_date,
            "risk_mode": self.risk_mode,
            "cost_mode": self.cost_mode,
            "cash": float(self.cash),
            "stock_value": float(
                stock_value
            ),
            "portfolio_value": float(
                total_asset
            ),
            "starting_portfolio_value": float(
                starting_asset
            ),
            "reward": float(reward),
            "transaction_cost": float(
                transaction_cost
            ),
            "accounting_error": float(
                accounting_error
            ),
            "turbulence": float(
                self.turbulence[
                    self.current_index
                ]
            ),
            "vix": (
                float(
                    self.vix[
                        self.current_index
                    ]
                )
                if self.risk_mode
                == "vix_distribution"
                else np.nan
            ),
            "is_distribution_day": (
                bool(
                    self.distribution_day[
                        self.current_index
                    ]
                )
                if self.risk_mode
                == "vix_distribution"
                else False
            ),
            "risk_signal": bool(
                risk_result.get(
                    "risk_signal",
                    False,
                )
            ),
            "risk_triggered": bool(
                risk_result.get(
                    "risk_triggered",
                    False,
                )
            ),
            "risk_resumed": bool(
                risk_result.get(
                    "risk_resumed",
                    False,
                )
            ),
            "risk_locked": bool(
                self.risk_locked
            ),
            "cooldown_count": int(
                self.cooldown_count
            ),
            "position_count": int(
                np.count_nonzero(
                    self.holdings
                )
            ),
            "total_held_shares": int(
                self.holdings.sum()
            ),
        }

        total_execution = (
            agent_execution
            + forced_execution
        )

        for index, tic in enumerate(
            self.tickers
        ):
            row[f"price_{tic}"] = float(
                current_prices[index]
            )

            row[f"holding_{tic}"] = int(
                self.holdings[index]
            )

            row[
                f"requested_shares_{tic}"
            ] = int(
                requested_shares[index]
            )

            row[
                f"agent_execution_{tic}"
            ] = int(
                agent_execution[index]
            )

            row[
                f"forced_execution_{tic}"
            ] = int(
                forced_execution[index]
            )

            row[
                f"total_execution_{tic}"
            ] = int(
                total_execution[index]
            )

        self._history.append(row)

    # --------------------------------------------------------
    # Gymnasium API
    # --------------------------------------------------------

    def reset(
        self,
        *,
        seed=None,
        options=None,
    ):
        super().reset(seed=seed)

        if seed is not None:
            self.action_space.seed(seed)

        options = dict(options or {})

        self.current_index = 0

        self.cash = float(
            options.get(
                "initial_cash",
                self.default_initial_cash,
            )
        )

        if self.cash < 0:
            raise ValueError(
                "Reset initial_cash 不可以係負數。"
            )

        self.holdings = self._coerce_holdings(
            options.get(
                "initial_holdings",
                self.default_initial_holdings,
            )
        )

        if self.risk_mode == "vix_distribution":
            self.risk_locked = bool(
                options.get(
                    "risk_locked",
                    False,
                )
            )

            self.cooldown_count = int(
                options.get(
                    "cooldown_count",
                    0,
                )
            )

            self.previous_risk_signal = bool(
                options.get(
                    "previous_risk_signal",
                    False,
                )
            )
        else:
            self.risk_locked = False
            self.cooldown_count = 0
            self.previous_risk_signal = False

        if self.cooldown_count < 0:
            raise ValueError(
                "cooldown_count 不可以係負數。"
            )

        self._episode_done = False
        self._history = []

        zero_action = np.zeros(
            self.n_assets,
            dtype=np.int64,
        )

        empty_risk = {
            "risk_signal": False,
            "risk_triggered": False,
            "risk_resumed": False,
        }

        initial_asset = self._total_asset()

        self._record_history(
            event="reset",
            execution_date=pd.NaT,
            requested_shares=zero_action,
            agent_execution=zero_action,
            forced_execution=zero_action,
            transaction_cost=0.0,
            reward=0.0,
            starting_asset=initial_asset,
            accounting_error=0.0,
            risk_result=empty_risk,
        )

        observation = self._get_observation()
        info = self._base_info()

        info["tickers"] = tuple(
            self.tickers
        )

        return observation, info

    def step(self, action):
        if self._episode_done:
            raise RuntimeError(
                "Episode 已完結，請先呼叫 reset()。"
            )

        execution_index = (
            self.current_index
        )

        execution_date = self.dates[
            execution_index
        ]

        execution_prices = self.prices[
            execution_index
        ]

        starting_asset = self._total_asset(
            execution_prices
        )

        (
            clipped_action,
            requested_shares,
        ) = self._convert_action(action)

        # Risk logic is checked before the agent order.
        risk_result = self._process_risk(
            execution_prices
        )

        agent_result = (
            self._execute_agent_action(
                clipped_action=clipped_action,
                requested_shares=requested_shares,
                prices=execution_prices,
                block_action=risk_result[
                    "block_action"
                ],
            )
        )

        total_transaction_cost = float(
            risk_result["forced_fee"]
            + agent_result["agent_fee"]
        )

        asset_after_execution = (
            self._total_asset(
                execution_prices
            )
        )

        expected_after_execution = (
            starting_asset
            - total_transaction_cost
        )

        execution_accounting_error = float(
            asset_after_execution
            - expected_after_execution
        )

        if self.strict_accounting:
            if not np.isclose(
                asset_after_execution,
                expected_after_execution,
                rtol=1e-10,
                atol=1e-5,
            ):
                raise AssertionError(
                    "Trade accounting reconciliation 失敗。\n"
                    f"Before={starting_asset}\n"
                    f"After={asset_after_execution}\n"
                    f"Fees={total_transaction_cost}\n"
                    f"Error={execution_accounting_error}"
                )

        # Advance one real trading date.
        self.current_index += 1

        ending_asset = self._total_asset(
            self.prices[
                self.current_index
            ]
        )

        raw_reward = float(
            ending_asset
            - starting_asset
        )

        reward = float(
            raw_reward
            * self.reward_scaling
        )

        terminated = bool(
            ending_asset <= 0
        )

        truncated = bool(
            self.current_index
            >= self.n_dates - 1
            and not terminated
        )

        self._episode_done = bool(
            terminated or truncated
        )

        forced_execution = risk_result[
            "forced_execution"
        ]

        agent_execution = agent_result[
            "executed_shares"
        ]

        self._record_history(
            event="step",
            execution_date=execution_date,
            requested_shares=requested_shares,
            agent_execution=agent_execution,
            forced_execution=forced_execution,
            transaction_cost=total_transaction_cost,
            reward=reward,
            starting_asset=starting_asset,
            accounting_error=execution_accounting_error,
            risk_result=risk_result,
        )

        observation = self._get_observation()

        info = self._base_info()

        info.update({
            "execution_date": execution_date,
            "valuation_date": self.dates[
                self.current_index
            ],
            "requested_shares": (
                requested_shares.copy()
            ),
            "agent_execution": (
                agent_execution.copy()
            ),
            "forced_execution": (
                forced_execution.copy()
            ),
            "transaction_cost": float(
                total_transaction_cost
            ),
            "agent_fee": float(
                agent_result["agent_fee"]
            ),
            "forced_liquidation_fee": float(
                risk_result["forced_fee"]
            ),
            "raw_portfolio_change": float(
                raw_reward
            ),
            "portfolio_return": float(
                ending_asset
                / starting_asset
                - 1.0
                if starting_asset > 0
                else 0.0
            ),
            "risk_signal": bool(
                risk_result["risk_signal"]
            ),
            "risk_triggered": bool(
                risk_result["risk_triggered"]
            ),
            "risk_resumed": bool(
                risk_result["risk_resumed"]
            ),
            "action_blocked_by_risk": bool(
                risk_result["block_action"]
            ),
            "blocked_buy_shares": int(
                agent_result[
                    "blocked_buy_shares"
                ]
            ),
            "cash_limited_buy_shares": int(
                agent_result[
                    "cash_limited_buy_shares"
                ]
            ),
            "unfilled_sell_shares": int(
                agent_result[
                    "unfilled_sell_shares"
                ]
            ),
            "accounting_error": float(
                execution_accounting_error
            ),
        })

        if self.render_mode == "human":
            self.render()

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )

    # --------------------------------------------------------
    # Public utilities
    # --------------------------------------------------------

    @property
    def history(self):
        return pd.DataFrame(
            self._history
        ).copy()

    def save_history_csv(self, csv_path):
        self.history.to_csv(
            csv_path,
            index=False,
            date_format="%Y-%m-%d",
        )

    def portfolio_state(self):
        return {
            "date": self.dates[
                self.current_index
            ],
            "cash": float(self.cash),
            "holdings": {
                tic: int(quantity)
                for tic, quantity in zip(
                    self.tickers,
                    self.holdings,
                )
            },
            "risk_locked": bool(
                self.risk_locked
            ),
            "cooldown_count": int(
                self.cooldown_count
            ),
            "previous_risk_signal": bool(
                self.previous_risk_signal
            ),
        }

    def portfolio_reset_options(self):
        """
        Pass this dictionary to the next quarterly environment:

        next_env.reset(
            options=previous_env.portfolio_reset_options()
        )
        """
        state = self.portfolio_state()

        return {
            "initial_cash": state["cash"],
            "initial_holdings": (
                state["holdings"]
            ),
            "risk_locked": (
                state["risk_locked"]
            ),
            "cooldown_count": (
                state["cooldown_count"]
            ),
            "previous_risk_signal": (
                state[
                    "previous_risk_signal"
                ]
            ),
        }

    def render(self):
        stock_value = self._stock_value()
        total_asset = self.cash + stock_value

        print(
            f"Date={self.dates[self.current_index].date()} | "
            f"Cash=${self.cash:,.2f} | "
            f"Stock=${stock_value:,.2f} | "
            f"Portfolio=${total_asset:,.2f} | "
            f"Turbulence="
            f"{self.turbulence[self.current_index]:.4f} | "
            f"RiskMode={self.risk_mode} | "
            f"RiskLocked={self.risk_locked}"
        )

    def close(self):
        pass



# ============================================================
# AVAILABLE OBJECTS AFTER THIS CELL
# ============================================================
#
# dow30_data
#     Combined real 2009-2025 indicator DataFrame.
#
# dow_index_data
#     Combined real DJIA benchmark, or None if files are absent.
#
# ticker_order
#     Fixed real ticker order used by the action/state spaces.
#
# baseline_env
#     Official baseline environment:
#         risk_mode="turbulence"
#         cost_mode="paper"
#
#
# QUARTERLY USAGE EXAMPLE:
#
# quarter_data = select_date_period(
#     dow30_data,
#     "2021-01-01",
#     "2021-03-31",
# )
#
# quarter_env = FEA_StockTradingEnv(
#     data=quarter_data,
#     ticker_order=ticker_order,
#     initial_cash=1_000_000.0,
#     hmax=100,
#     reward_scaling=1e-4,
#     risk_mode="turbulence",
#     turbulence_threshold=140.0,
#     cost_mode="paper",
#     buy_cost_pct=0.001,
#     sell_cost_pct=0.001,
# )
#
# observation, info = quarter_env.reset(seed=42)
#
#
# PORTFOLIO CARRY-OVER:
#
# carry_options = quarter_env.portfolio_reset_options()
# observation, info = next_quarter_env.reset(
#     options=carry_options
# )
#
#
# SAVE TRADING RESULT AS CSV:
#
# quarter_env.save_history_csv(
#     "quarter_trade_history.csv"
# )
#
#
# INNOVATION MODE:
#
# Only use this after REAL columns are merged into data:
#     vix
#     is_distribution_day
#
# innovation_env = FEA_StockTradingEnv(
#     data=real_innovation_data,
#     ticker_order=ticker_order,
#     risk_mode="vix_distribution",
#     trigger_vix=30.0,
#     resume_vix=27.5,
#     cooldown_days=3,
#     cost_mode="ibkr",
# )
#
# No VIX or distribution values are generated by this code.
# ============================================================