from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    BASE_COLUMNS,
)

def normalise_columns(df):
    """Normalise real CSV column names without creating data."""
    result = df.copy()

    result.columns = [
        str(column)
        .replace("\ufeff", "")
        .strip()
        .lower()
        for column in result.columns
    ]

    # Remove accidental saved-index columns.
    result = result.loc[
        :,
        ~result.columns.str.startswith("unnamed")
    ]

    aliases = {
        "ticker": "tic",
        "symbol": "tic",
        "rsi_30": "rsi",
        "cci_30": "cci",
        "dx_30": "adx",
        "distribution": "is_distribution_day",
        "distribution_day": "is_distribution_day",
    }

    for old_name, new_name in aliases.items():
        if old_name in result.columns:
            if new_name in result.columns and old_name != new_name:
                raise ValueError(
                    f"CSV 同時包含 {old_name!r} 同 {new_name!r}，"
                    "無法安全自動改名。"
                )

            result = result.rename(
                columns={old_name: new_name}
            )

    return result


def parse_real_dates(series):
    """
    Screenshot confirms dates are DD/MM/YYYY:
        2/1/2009  = 2 January 2009
        13/1/2009 = 13 January 2009
    """
    parsed = pd.to_datetime(
        series.astype(str).str.strip(),
        dayfirst=True,
        errors="coerce",
    )

    if parsed.isna().any():
        bad_examples = (
            series.loc[parsed.isna()]
            .astype(str)
            .head(10)
            .tolist()
        )

        raise ValueError(
            "部分 date 無法按 DD/MM/YYYY 讀取。"
            f"例子：{bad_examples}"
        )

    return parsed.dt.normalize()


def parse_binary_column(series, column_name):
    """Accept real 0/1, True/False or yes/no values."""
    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    text = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": 1,
            "false": 0,
            "yes": 1,
            "no": 0,
        })
    )

    result = numeric.fillna(text)

    if result.isna().any():
        raise ValueError(
            f"{column_name} 包含無法識別嘅值。"
        )

    if not result.isin([0, 1]).all():
        raise ValueError(
            f"{column_name} 必須係 0/1 或 True/False。"
        )

    return result.astype(np.int8)


def validate_complete_panel(df, ticker_order=None):
    """
    Ensure every date has exactly the same ticker universe.

    No missing ticker is fabricated or forward-filled.
    """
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

    missing = required.difference(df.columns)

    if missing:
        raise ValueError(
            f"資料缺少必要欄位：{sorted(missing)}"
        )

    duplicated = df.duplicated(
        ["date", "tic"],
        keep=False,
    )

    if duplicated.any():
        examples = (
            df.loc[
                duplicated,
                ["date", "tic"]
            ]
            .head(10)
        )

        raise ValueError(
            "資料仍然有重複 date-tic：\n"
            f"{examples}"
        )

    date_ticker_sets = (
        df.groupby("date", sort=True)["tic"]
        .agg(lambda x: frozenset(x))
    )

    if date_ticker_sets.empty:
        raise ValueError("CSV 清理後沒有交易日期。")

    if ticker_order is None:
        expected_set = date_ticker_sets.iloc[0]
        final_order = tuple(sorted(expected_set))
    else:
        final_order = tuple(
            str(tic).strip().upper()
            for tic in ticker_order
        )

        if len(final_order) != len(set(final_order)):
            raise ValueError(
                "ticker_order 不可以包含重複 ticker。"
            )

        expected_set = frozenset(final_order)

    bad_dates = [
        date
        for date, actual_set in date_ticker_sets.items()
        if actual_set != expected_set
    ]

    if bad_dates:
        first_bad_date = bad_dates[0]
        actual_set = date_ticker_sets.loc[first_bad_date]

        missing_tickers = sorted(
            expected_set.difference(actual_set)
        )

        extra_tickers = sorted(
            actual_set.difference(expected_set)
        )

        raise ValueError(
            "每日 ticker 組合唔一致，而程式唔會製造或填補股票資料。\n"
            f"第一個問題日期：{first_bad_date.date()}\n"
            f"缺少 ticker：{missing_tickers}\n"
            f"額外 ticker：{extra_tickers}\n"
            f"問題日期總數：{len(bad_dates)}"
        )

    market_columns = [
        column
        for column in [
            "turbulence",
            "vix",
            "is_distribution_day",
        ]
        if column in df.columns
    ]

    for column in market_columns:
        daily_unique = (
            df.groupby("date")[column]
            .nunique(dropna=False)
        )

        if (daily_unique > 1).any():
            bad_date = daily_unique[
                daily_unique > 1
            ].index[0]

            raise ValueError(
                f"同一日期不同 ticker 嘅 {column} 不一致："
                f"{bad_date.date()}"
            )

    return final_order


def read_indicator_csv(csv_path):
    """Read one real indicator CSV."""
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"找不到檔案：{csv_path.resolve()}"
        )

    df = pd.read_csv(
        csv_path,
        sep=",",
        low_memory=False,
    )

    df = normalise_columns(df)

    missing = set(BASE_COLUMNS).difference(df.columns)

    if missing:
        raise ValueError(
            f"{csv_path.name} 缺少欄位：{sorted(missing)}\n"
            f"實際欄位：{df.columns.tolist()}"
        )

    df["date"] = parse_real_dates(df["date"])

    if df["tic"].isna().any():
        raise ValueError(
            f"{csv_path.name} 嘅 tic 有缺失值。"
        )

    df["tic"] = (
        df["tic"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    if df["tic"].eq("").any():
        raise ValueError(
            f"{csv_path.name} 嘅 tic 有空字串。"
        )

    numeric_columns = [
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

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    invalid_numeric = (
        df[numeric_columns]
        .replace([np.inf, -np.inf], np.nan)
        .isna()
        .any(axis=1)
    )

    if invalid_numeric.any():
        bad_rows = (
            df.loc[
                invalid_numeric,
                ["date", "tic"]
            ]
            .head(10)
        )

        raise ValueError(
            f"{csv_path.name} 有 NaN、無限值或非數字資料。\n"
            f"例子：\n{bad_rows}"
        )

    if not df["close"].gt(0).all():
        raise ValueError(
            f"{csv_path.name} 有 close <= 0。"
        )

    if not df["volume"].ge(0).all():
        raise ValueError(
            f"{csv_path.name} 有 volume < 0。"
        )

    duplicated = df.duplicated(
        ["date", "tic"],
        keep=False,
    )

    if duplicated.any():
        examples = (
            df.loc[
                duplicated,
                ["date", "tic"]
            ]
            .head(10)
        )

        raise ValueError(
            f"{csv_path.name} 本身有重複 date-tic：\n"
            f"{examples}"
        )

    return (
        df.sort_values(["date", "tic"])
        .reset_index(drop=True)
    )


def load_real_indicator_csvs(csv_paths):
    """
    Combine the two real CSV files.

    If 2020 overlaps, the later file in INDICATOR_FILES wins.
    """
    if len(csv_paths) == 0:
        raise ValueError("未提供 indicator CSV。")

    frames = []

    for source_rank, csv_path in enumerate(csv_paths):
        frame = read_indicator_csv(csv_path)
        frame["_source_rank"] = source_rank
        frame["_source_file"] = Path(csv_path).name
        frames.append(frame)

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    overlap_rows = combined.duplicated(
        ["date", "tic"],
        keep=False,
    )

    overlap_count = (
        combined.loc[
            overlap_rows,
            ["date", "tic"]
        ]
        .drop_duplicates()
        .shape[0]
    )

    if overlap_count > 0:
        print(
            f"發現 {overlap_count:,} 個跨 CSV 重疊 date-tic；"
            "已優先使用後面嘅 2020-2025 CSV。"
        )

    combined = (
        combined.sort_values(
            ["date", "tic", "_source_rank"]
        )
        .drop_duplicates(
            ["date", "tic"],
            keep="last",
        )
        .drop(
            columns=[
                "_source_rank",
                "_source_file",
            ]
        )
        .sort_values(["date", "tic"])
        .reset_index(drop=True)
    )

    ticker_order = validate_complete_panel(combined)

    return combined, ticker_order


def load_real_index_csvs(csv_paths):
    """
    Load real DJIA index CSV for external evaluation only.

    This data is not inserted into the trading environment.
    """
    frames = []

    for source_rank, csv_path in enumerate(csv_paths):
        csv_path = Path(csv_path)

        if not csv_path.exists():
            raise FileNotFoundError(
                f"找不到 index CSV：{csv_path.resolve()}"
            )

        frame = pd.read_csv(
            csv_path,
            sep=",",
            low_memory=False,
        )

        frame = normalise_columns(frame)

        required = {"date", "close"}
        missing = required.difference(frame.columns)

        if missing:
            raise ValueError(
                f"{csv_path.name} 缺少：{sorted(missing)}"
            )

        frame["date"] = parse_real_dates(
            frame["date"]
        )

        if "tic" in frame.columns:
            frame["tic"] = (
                frame["tic"]
                .astype(str)
                .str.strip()
                .str.upper()
            )

        for column in [
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]:
            if column in frame.columns:
                frame[column] = pd.to_numeric(
                    frame[column],
                    errors="raise",
                )

        frame["_source_rank"] = source_rank
        frames.append(frame)

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    duplicate_keys = ["date"]

    if "tic" in combined.columns:
        duplicate_keys.append("tic")

    combined = (
        combined.sort_values(
            duplicate_keys + ["_source_rank"]
        )
        .drop_duplicates(
            duplicate_keys,
            keep="last",
        )
        .drop(columns="_source_rank")
        .sort_values(duplicate_keys)
        .reset_index(drop=True)
    )

    return combined


def select_date_period(data, start_date, end_date):
    """
    Cut train/validation/trade windows outside the environment.
    Both boundaries are inclusive.
    """
    start_date = pd.Timestamp(start_date).normalize()
    end_date = pd.Timestamp(end_date).normalize()

    if start_date > end_date:
        raise ValueError(
            "start_date 不可以遲過 end_date。"
        )

    subset = data.loc[
        data["date"].between(
            start_date,
            end_date,
            inclusive="both",
        )
    ].copy()

    if subset.empty:
        raise ValueError(
            f"{start_date.date()} 至 "
            f"{end_date.date()} 沒有資料。"
        )

    validate_complete_panel(subset)

    return (
        subset.sort_values(["date", "tic"])
        .reset_index(drop=True)
    )


def fit_turbulence_threshold(
    training_data,
    quantile=0.90,
):
    """
    Optional:
    fit threshold from training data only to avoid leakage.

    Use fixed 140.0 instead if the group follows that setting.
    """
    if not 0 < quantile < 1:
        raise ValueError(
            "quantile 必須介乎 0 至 1。"
        )

    daily_turbulence = (
        training_data[
            ["date", "turbulence"]
        ]
        .drop_duplicates("date")
        ["turbulence"]
    )

    return float(
        daily_turbulence.quantile(quantile)
    )

