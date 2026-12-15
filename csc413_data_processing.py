
import numpy as np
import pandas as pd
import yfinance as yf
import math, torch, torch.nn as nn

TICKERS = ["META", "AAPL", "AMZN", "NFLX", "GOOGL"]
RAW_COLS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
COMPANY_COLS = [f"company_{t}" for t in TICKERS]

NUMERIC_FEATURES = [
    "Close_rel",
    "Adj_Close_rel",
    "log_volume_ratio",
    "log_return",
    "ma_ratio_10",
    "ma_ratio_20",
    "rolling_vol_20",
    "rsi_14"
]

FEATURE_COLS = NUMERIC_FEATURES + COMPANY_COLS

SEQ_LEN = 30
HORIZON = 5
LENGTH = "10y"

def download_data(tickers: list[str], period: str = LENGTH):
    raw = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=False,
        group_by="ticker",
        progress=False,
    )

    output = {}

    for ticker in tickers:
        df = raw[ticker][RAW_COLS].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        output[ticker] = df

    return output

def clean(df: pd.DataFrame):
    df = df.copy()

    df = df.sort_index()

    # Removes invlid dates
    df = df[~df.index.duplicated(keep="first")].copy()
    df = df.replace([np.inf, -np.inf], np.nan)


    price_cols = ["Open", "High", "Low", "Close", "Adj Close"]

    mask = (
        df[price_cols].isna().any(axis=1)
        | (df[price_cols] <= 0).any(axis=1)
        | df["Volume"].isna()
        | (df["Volume"] < 0)
    )

    df = df[~mask].copy()

    return df


def compute_rsi(series: pd.Series, window: int = 14):
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def add_indicators_and_target(df: pd.DataFrame, ticker: str, horizon: int = HORIZON):
    output = df.copy()

    close = output["Close"]
    adj_close = output["Adj Close"]

    for t in TICKERS:
        output[f"company_{t}"] = 1.0 if t == ticker else 0.0

    prev_close = close.shift(1)

    output["Open_rel"] = output["Open"] / prev_close - 1
    output["High_rel"] = output["High"] / prev_close - 1
    output["Low_rel"] = output["Low"] / prev_close - 1
    output["Close_rel"] = close / prev_close - 1

    # Calculates relative adjusted close
    output["Adj_Close_rel"] = adj_close / adj_close.shift(1) - 1

    # Calculates log returns
    output["log_return"] = np.log(adj_close / adj_close.shift(1))

    # Calculates relative volume
    log_volume = np.log1p(output["Volume"])
    volume_average = log_volume.rolling(window=20, min_periods=20).mean()
    output["log_volume_ratio"] = log_volume - volume_average

    # Calculates moving average ratiosn
    ma_10 = adj_close.rolling(window=10, min_periods=10).mean()
    ma_20 = adj_close.rolling(window=20, min_periods=20).mean()

    output["ma_ratio_10"] = adj_close / ma_10 - 1
    output["ma_ratio_20"] = adj_close / ma_20 - 1
    output["ma_cross_ratio"] = ma_10 / ma_20 - 1

    # Calculates rolling volatility
    output["rolling_vol_20"] = (output["log_return"].rolling(window=20, min_periods=20).std())

    # Calculates RSI
    output["rsi_14"] = compute_rsi(adj_close, window=14)

    # Gets sequence target
    future_price = adj_close.shift(-horizon)
    output["target_r5"] = ((future_price - adj_close) / adj_close) * 100.0
    output["target_end_date"] = pd.Series(output.index,index=output.index).shift(-horizon)

    # Remove invalid entries
    output = output.replace([np.inf, -np.inf], np.nan)
    output = output.dropna().copy()

    return output


def get_split_dates(dfs):
    dates = sorted(
        set().union(*(set(df.index) for df in dfs))
    )

    n = len(dates)

    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_cut = dates[train_end]
    val_cut = dates[val_end]

    return train_cut, val_cut


def build_sequences(df: pd.DataFrame, feature_cols: list[str], sample_mask: pd.Series, ticker: str, target_col: str = "target_r5", seq_len: int = SEQ_LEN):
    features = df[feature_cols].to_numpy(dtype=np.float32)
    targets = df[target_col].to_numpy(dtype=np.float32)
    sample_mask = np.asarray(sample_mask, dtype=bool)

    x_seqs, y_seqs = [], []
    tickers, prediction_dates, target_dates = [], [], []

    for end in range(seq_len - 1, len(df)):
        if not sample_mask[end]:
            continue

        start = end - seq_len + 1

        x_seqs.append(features[start:end + 1])
        y_seqs.append(targets[end])

        tickers.append(ticker)
        prediction_dates.append(df.index[end])
        target_dates.append(df["target_end_date"].iloc[end])

    if not x_seqs:
        return (
            np.empty((0, seq_len, len(feature_cols)),dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.array([], dtype=str),
            np.array([], dtype="datetime64[ns]"),
            np.array([], dtype="datetime64[ns]")
        )

    return (
        np.stack(x_seqs),
        np.array(y_seqs, dtype=np.float32),
        np.array(tickers),
        np.array(prediction_dates, dtype="datetime64[ns]"),
        np.array(target_dates, dtype="datetime64[ns]")
    )

def prepare_dataset(tickers: list[str] = TICKERS, period: str = LENGTH, seq_len: int = SEQ_LEN):
    raw = download_data(tickers, period=period)

    features = {}

    for ticker in tickers:
        cleaned = clean(raw[ticker])
        temp = add_indicators_and_target(cleaned, ticker=ticker, horizon=HORIZON)
        features[ticker] = temp

    train_cut, val_cut = get_split_dates(list(features.values()))

    train_dfs = [df.loc[df.index < train_cut] for df in features.values()]

    train_concat = pd.concat(train_dfs, axis=0)

    mean = train_concat[NUMERIC_FEATURES].mean()
    std = train_concat[NUMERIC_FEATURES].std().replace(0.0, 1.0)

    x_train_list, y_train_list = [], []
    x_val_list, y_val_list = [], []
    x_test_list, y_test_list = [], []
    train_metadata = []
    val_metadata = []
    test_metadata = []

    for ticker, df in features.items():
        train_mask = ((df.index < train_cut) & (df["target_end_date"] < train_cut))
        val_mask = ((df.index >= train_cut) & (df.index < val_cut) & (df["target_end_date"] < val_cut) )
        test_mask = ((df.index >= val_cut) & (df["target_end_date"] <= df.index.max()))
        normed = df.copy()
        normed[NUMERIC_FEATURES] = (normed[NUMERIC_FEATURES] - mean) / std

        # Builds training set
        x_seq, y_seq, tickers_seq, dates_seq, target_dates_seq = build_sequences(normed, FEATURE_COLS, train_mask, ticker=ticker, seq_len=seq_len)

        x_train_list.append(x_seq)
        y_train_list.append(y_seq)

        train_metadata.append(pd.DataFrame({
            "ticker": tickers_seq,
            "prediction_date": dates_seq,
            "target_end_date": target_dates_seq,
            "actual_return": y_seq
        }))

        # Builds validation set
        x_seq, y_seq, tickers_seq, dates_seq, target_dates_seq = build_sequences(normed, FEATURE_COLS, val_mask, ticker=ticker, seq_len=seq_len)

        x_val_list.append(x_seq)
        y_val_list.append(y_seq)

        val_metadata.append(pd.DataFrame({
            "ticker": tickers_seq,
            "prediction_date": dates_seq,
            "target_end_date": target_dates_seq,
            "actual_return": y_seq
        }))

        # Builds testing set
        x_seq, y_seq, tickers_seq, dates_seq, target_dates_seq = build_sequences(normed, FEATURE_COLS, test_mask, ticker=ticker, seq_len=seq_len)

        x_test_list.append(x_seq)
        y_test_list.append(y_seq)

        test_metadata.append(pd.DataFrame({
            "ticker": tickers_seq,
            "prediction_date": dates_seq,
            "target_end_date": target_dates_seq,
            "actual_return": y_seq
        }))

    dataset = {
        "X_train": np.concatenate(x_train_list, axis=0),
        "y_train": np.concatenate(y_train_list, axis=0),

        "X_val": np.concatenate(x_val_list, axis=0),
        "y_val": np.concatenate(y_val_list, axis=0),

        "X_test": np.concatenate(x_test_list, axis=0),
        "y_test": np.concatenate(y_test_list, axis=0),

        "train_metadata": pd.concat(train_metadata, ignore_index=True),
        "val_metadata": pd.concat(val_metadata, ignore_index=True),
        "test_metadata": pd.concat(test_metadata, ignore_index=True),

        "scaler_mean": mean,
        "scaler_std": std,

        "train_cut": train_cut,
        "val_cut": val_cut,
    }

    return dataset

dataset = prepare_dataset()

assert len(dataset["X_train"]) == len(dataset["train_metadata"])
assert len(dataset["X_val"]) == len(dataset["val_metadata"])
assert len(dataset["X_test"]) == len(dataset["test_metadata"])

assert np.allclose(
     dataset["y_test"],
     dataset["test_metadata"]["actual_return"].to_numpy()
)

np.savez_compressed(
     "frozen_stock_dataset.npz",
     X_train=dataset["X_train"],
     y_train=dataset["y_train"],
     X_val=dataset["X_val"],
     y_val=dataset["y_val"],
     X_test=dataset["X_test"],
     y_test=dataset["y_test"],
     train_metadata=dataset["train_metadata"],
     val_metadata=dataset["val_metadata"],
     test_metadata=dataset["test_metadata"],
     scaler_mean=dataset["scaler_mean"].to_numpy(),
     scaler_std=dataset["scaler_std"].to_numpy(),
)
