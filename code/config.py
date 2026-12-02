INDICATOR_FILES = [
    "data/dow30_indicators_2009-2020.csv",
    "data/dow30_indicators_2020-2025.csv",
]

INDEX_FILES = [
    "data/dow_index_2009-2020.csv",
    "data/dow_index_2020-2025.csv",
]

BASE_COLUMNS = [
    "date",
    "tic",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "macd",
    "rsi",
    "cci",
    "adx",
    "turbulence",
]

TECHNICAL_FEATURES = [
    "macd",
    "rsi",
    "cci",
    "adx",
]

INITIAL_CASH = 1_000_000.0

HMAX = 100

BUY_COST = 0.001

SELL_COST = 0.001

TURBULENCE_THRESHOLD = 140.0

REWARD_SCALING = 1e-4