"""
Core forecasting engine for ForecastPH (Streamlit edition).

Implements three REAL, trained models for next-day (t+1) closing price
forecasting on uploaded OHLCV data:

  1. Lag-Informed Regression  -> scikit-learn LinearRegression on lag features
  2. ARIMA                    -> statsmodels ARIMA on the Close series
  3. LSTM                     -> TensorFlow/Keras sequence model on scaled Close

All three are trained on a chronological 70/15/15 train/validation/test split
(no shuffling, no data leakage) and evaluated on the held-out test split using
RMSE, MAE, MAPE, and R^2 -- mirroring the methodology described in the
original ForecastPH dashboard.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

import warnings
warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------
# Data loading / validation
# --------------------------------------------------------------------------

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def load_and_validate_csv(uploaded_file) -> pd.DataFrame:
    """Read an uploaded CSV, validate OHLCV columns, return a clean, sorted df."""
    df = pd.read_csv(uploaded_file)

    # Normalize column names (case/whitespace-insensitive matching)
    col_map = {c.strip().lower(): c for c in df.columns}
    rename = {}
    for needed in ["date"] + REQUIRED_COLUMNS:
        key = needed.lower()
        if key in col_map:
            rename[col_map[key]] = needed
    df = df.rename(columns=rename)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required column(s): {', '.join(missing)}. "
            f"Expected columns: Date (optional), Open, High, Low, Close, Volume."
        )

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
        df["Date"] = pd.bdate_range(end=pd.Timestamp.today(), periods=len(df))

    for c in REQUIRED_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)

    if len(df) < 40:
        raise ValueError(
            f"Only {len(df)} valid rows found after cleaning. "
            "Please upload at least ~40 rows of daily OHLCV data for a "
            "meaningful train/validation/test split."
        )

    return df[["Date"] + REQUIRED_COLUMNS]


# --------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------

def build_lag_features(df: pd.DataFrame, n_lags: int = 5) -> pd.DataFrame:
    """Build lag + rolling features from Close/Volume for the regression model."""
    feat = pd.DataFrame(index=df.index)
    for lag in range(1, n_lags + 1):
        feat[f"close_lag_{lag}"] = df["Close"].shift(lag)
    feat["volume_lag_1"] = df["Volume"].shift(1)
    feat["ma_5"] = df["Close"].shift(1).rolling(5).mean()
    feat["ma_10"] = df["Close"].shift(1).rolling(10).mean()
    feat["momentum_5"] = df["Close"].shift(1) - df["Close"].shift(6)
    feat["target"] = df["Close"]
    return feat.dropna().reset_index(drop=True)


def chrono_split(n: int, train=0.70, val=0.15):
    """Return index boundaries for a chronological 70/15/15 split."""
    train_end = int(n * train)
    val_end = int(n * (train + val))
    return train_end, val_end


# --------------------------------------------------------------------------
# Metric helpers
# --------------------------------------------------------------------------

def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1e-9, y_true))) * 100)
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")
    return {"rmse": rmse, "mae": mae, "mape": mape, "r2": r2}


def naive_baseline_metrics(close: pd.Series, test_start: int) -> dict:
    """Naive 'tomorrow = today' baseline evaluated on the test split."""
    y_true = close.iloc[test_start:].values
    y_pred = close.shift(1).iloc[test_start:].values
    mask = ~np.isnan(y_pred)
    return compute_metrics(y_true[mask], y_pred[mask])


# --------------------------------------------------------------------------
# Model 1: Lag-Informed Regression
# --------------------------------------------------------------------------

def run_lag_regression(df: pd.DataFrame, n_lags: int = 5):
    feat = build_lag_features(df, n_lags=n_lags)
    X = feat.drop(columns=["target"])
    y = feat["target"]

    n = len(feat)
    train_end, val_end = chrono_split(n)

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred_test = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred_test)

    # Next-day forecast using the most recent available row
    last_row = X.iloc[[-1]]
    next_pred = float(model.predict(last_row)[0])

    return {
        "metrics": metrics,
        "test_dates": df["Date"].iloc[-len(X_test):].values if "Date" in df else None,
        "y_test": y_test.values,
        "y_pred_test": y_pred_test,
        "next_day_prediction": next_pred,
    }


# --------------------------------------------------------------------------
# Model 2: ARIMA
# --------------------------------------------------------------------------

def run_arima(df: pd.DataFrame, order=(5, 1, 0)):
    from statsmodels.tsa.arima.model import ARIMA

    close = df["Close"].reset_index(drop=True)
    n = len(close)
    train_end, val_end = chrono_split(n)

    train = close.iloc[:val_end]  # ARIMA uses train+val history to forecast test
    test = close.iloc[val_end:]

    preds = []
    history = list(train.values)
    for actual in test.values:
        try:
            model = ARIMA(history, order=order)
            fit = model.fit()
            pred = float(fit.forecast(steps=1)[0])
        except Exception:
            pred = history[-1]  # fallback: naive
        preds.append(pred)
        history.append(actual)  # walk-forward validation

    metrics = compute_metrics(test.values, preds)

    # Final next-day forecast using the entire series
    try:
        final_model = ARIMA(close.values, order=order)
        final_fit = final_model.fit()
        next_pred = float(final_fit.forecast(steps=1)[0])
    except Exception:
        next_pred = float(close.iloc[-1])

    return {
        "metrics": metrics,
        "test_dates": df["Date"].iloc[val_end:].values if "Date" in df else None,
        "y_test": test.values,
        "y_pred_test": np.array(preds),
        "next_day_prediction": next_pred,
    }


# --------------------------------------------------------------------------
# Model 3: LSTM
# --------------------------------------------------------------------------

def run_lstm(df: pd.DataFrame, window: int = 10, epochs: int = 30):
    import tensorflow as tf
    tf.random.set_seed(42)
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense

    close = df["Close"].values.reshape(-1, 1)
    n = len(close)
    train_end, val_end = chrono_split(n)

    scaler = MinMaxScaler()
    scaler.fit(close[:train_end])  # fit scaler on train only (no leakage)
    scaled = scaler.transform(close)

    def make_sequences(arr, window):
        X, y = [], []
        for i in range(window, len(arr)):
            X.append(arr[i - window:i, 0])
            y.append(arr[i, 0])
        return np.array(X), np.array(y)

    X_all, y_all = make_sequences(scaled, window)
    # Sequence i predicts original index (i + window); adjust split boundaries
    seq_train_end = max(train_end - window, 1)
    seq_val_end = max(val_end - window, seq_train_end + 1)

    X_train, y_train = X_all[:seq_train_end], y_all[:seq_train_end]
    X_test, y_test = X_all[seq_val_end:], y_all[seq_val_end:]

    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    model = Sequential([
        LSTM(32, input_shape=(window, 1)),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train, y_train, epochs=epochs, batch_size=16, verbose=0)

    pred_scaled = model.predict(X_test, verbose=0).flatten()
    y_pred_test = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    metrics = compute_metrics(y_test_actual, y_pred_test)

    # Next-day forecast using the most recent `window` closes
    last_window = scaled[-window:].reshape(1, window, 1)
    next_scaled = model.predict(last_window, verbose=0).flatten()[0]
    next_pred = float(scaler.inverse_transform([[next_scaled]])[0][0])

    test_dates = None
    if "Date" in df:
        test_dates = df["Date"].values[-len(y_test_actual):]

    return {
        "metrics": metrics,
        "test_dates": test_dates,
        "y_test": y_test_actual,
        "y_pred_test": y_pred_test,
        "next_day_prediction": next_pred,
    }


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def run_all_models(df: pd.DataFrame, lstm_epochs: int = 30) -> dict:
    """Run all three models plus the naive baseline and return a unified dict."""
    results = {}
    results["lag_reg"] = run_lag_regression(df)
    results["arima"] = run_arima(df)
    results["lstm"] = run_lstm(df, epochs=lstm_epochs)

    n = len(df)
    _, val_end = chrono_split(n)
    results["naive"] = {"metrics": naive_baseline_metrics(df["Close"], val_end)}

    return results
