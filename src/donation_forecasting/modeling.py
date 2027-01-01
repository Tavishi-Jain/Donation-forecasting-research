from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor


MODEL_NAMES = (
    "Naive",
    "ARIMA",
    "ETS",
    "Prophet",
    "Prophet+US holidays",
    "XGBoost",
    "LSTM",
)
XGB_FEATURES = (
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_12",
    "rolling_mean_4",
    "rolling_std_4",
    "month_sin",
    "month_cos",
)


def load_monthly_sales(csv_path: str) -> pd.Series:
    frame = pd.read_csv(csv_path, encoding="ISO-8859-1")
    required = {"Order Date", "Sales"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    dates = pd.to_datetime(frame["Order Date"], errors="coerce")
    sales = pd.to_numeric(frame["Sales"], errors="coerce")
    valid = dates.notna() & sales.notna()
    if not valid.any():
        raise ValueError("Dataset has no rows with valid Order Date and Sales values")

    observations = pd.Series(sales[valid].to_numpy(), index=dates[valid])
    monthly = observations.resample("ME").sum().astype(float)
    full_index = pd.date_range(monthly.index.min(), monthly.index.max(), freq="ME")
    monthly = monthly.reindex(full_index, fill_value=0.0)
    monthly.name = "Sales"
    if len(monthly) < 38 or not np.isfinite(monthly.to_numpy()).all():
        raise ValueError("Expected at least 38 finite monthly observations")
    return monthly


def build_feature_frame(series: pd.Series) -> pd.DataFrame:
    values = series.astype(float).sort_index()
    frame = pd.DataFrame(index=values.index)
    for lag in (1, 2, 4, 12):
        frame[f"lag_{lag}"] = values.shift(lag)

    prior = values.shift(1)
    frame["rolling_mean_4"] = prior.rolling(4).mean()
    frame["rolling_std_4"] = prior.rolling(4).std(ddof=0)
    month_angle = 2 * math.pi * values.index.month / 12
    frame["month_sin"] = np.sin(month_angle)
    frame["month_cos"] = np.cos(month_angle)
    frame["target"] = values
    return frame


def validation_indices(
    series_length: int, test_start: int, validation_months: int = 6
) -> range:
    start = test_start - validation_months
    if start < 24 or test_start >= series_length:
        raise ValueError("Insufficient pre-test history for validation and testing")
    return range(start, test_start)


def rolling_test_indices(series_length: int, test_start: int) -> range:
    if not 24 <= test_start < series_length:
        raise ValueError("test_start must leave at least 24 training months and 1 test month")
    return range(test_start, series_length)


def calculate_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float]:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    if actual_values.shape != predicted_values.shape or actual_values.size == 0:
        raise ValueError("actual and predicted must have the same non-empty shape")
    if np.any(actual_values == 0):
        raise ValueError("MAPE is undefined when an actual value is zero")
    return {
        "RMSE": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "MAE": float(mean_absolute_error(actual_values, predicted_values)),
        "MAPE": float(
            np.mean(np.abs((actual_values - predicted_values) / actual_values)) * 100
        ),
    }


def _next_month_features(history: pd.Series) -> pd.DataFrame:
    next_date = history.index[-1] + pd.offsets.MonthEnd(1)
    with_next = pd.concat(
        [history, pd.Series([np.nan], index=pd.DatetimeIndex([next_date]))]
    )
    return build_feature_frame(with_next).iloc[[-1]][list(XGB_FEATURES)]


def _fit_xgboost(
    history: pd.Series, params: dict[str, int]
) -> tuple[float, dict[str, Any]]:
    frame = build_feature_frame(history).dropna()
    model = XGBRegressor(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=0.05,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
        tree_method="hist",
        verbosity=0,
    )
    model.fit(frame[list(XGB_FEATURES)], frame["target"])
    prediction = float(model.predict(_next_month_features(history))[0])
    return prediction, {"model": model}


def _fit_lstm(
    history: pd.Series, params: dict[str, int]
) -> tuple[float, dict[str, Any]]:
    sequence_length = params["sequence_length"]
    raw = history.to_numpy(dtype=np.float32)
    minimum = float(raw.min())
    scale = float(raw.max() - minimum) or 1.0
    scaled = (raw - minimum) / scale
    inputs = np.asarray(
        [scaled[index - sequence_length : index] for index in range(sequence_length, len(raw))]
    )
    targets = np.asarray(scaled[sequence_length:])
    if len(inputs) < 2:
        raise ValueError("Not enough observations to train the selected LSTM sequence")

    class ForecastLSTM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = torch.nn.LSTM(1, params["hidden_size"], batch_first=True)
            self.output = torch.nn.Linear(params["hidden_size"], 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            sequence, _ = self.lstm(x)
            return self.output(sequence[:, -1, :])

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = ForecastLSTM()
    x_train = torch.tensor(inputs[:, :, None], dtype=torch.float32)
    y_train = torch.tensor(targets[:, None], dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = torch.nn.MSELoss()
    losses: list[float] = []
    for _ in range(params["epochs"]):
        optimizer.zero_grad()
        loss = loss_function(model(x_train), y_train)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    next_sequence = torch.tensor(scaled[-sequence_length:][None, :, None])
    with torch.no_grad():
        scaled_prediction = float(model(next_sequence).item())
    return minimum + scaled_prediction * scale, {"model": model, "losses": losses}


def _forecast_one_step(
    model_name: str,
    history: pd.Series,
    xgb_params: dict[str, int],
    lstm_params: dict[str, int],
) -> tuple[float, dict[str, Any]]:
    if model_name == "Naive":
        return float(history.iloc[-1]), {}
    if model_name == "ARIMA":
        fitted = ARIMA(
            history.astype(float),
            order=(1, 1, 1),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit()
        return float(fitted.forecast(1).iloc[0]), {"model": fitted}
    if model_name == "ETS":
        fitted = ExponentialSmoothing(
            history.astype(float),
            trend="add",
            seasonal="add",
            seasonal_periods=12,
            initialization_method="estimated",
        ).fit()
        return float(fitted.forecast(1).iloc[0]), {"model": fitted}
    if model_name in ("Prophet", "Prophet+US holidays"):
        training = pd.DataFrame({"ds": history.index, "y": history.to_numpy()})
        fitted = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            uncertainty_samples=0,
        )
        if model_name == "Prophet+US holidays":
            fitted.add_country_holidays(country_name="US")
        fitted.fit(training)
        next_date = history.index[-1] + pd.offsets.MonthEnd(1)
        result = fitted.predict(pd.DataFrame({"ds": [next_date]}))
        return float(result["yhat"].iloc[0]), {
            "model": fitted,
            "prediction": result,
        }
    if model_name == "XGBoost":
        return _fit_xgboost(history, xgb_params)
    if model_name == "LSTM":
        return _fit_lstm(history, lstm_params)
    raise ValueError(f"Unknown model: {model_name}")


def tune_parameters(
    series: pd.Series, test_start: int
) -> tuple[dict[str, dict[str, int]], pd.DataFrame]:
    candidates = {
        "XGBoost": [
            {"n_estimators": estimators, "max_depth": depth}
            for estimators in (50, 100)
            for depth in (2, 3)
        ],
        "LSTM": [
            {"sequence_length": length, "hidden_size": 16, "epochs": 30}
            for length in (6, 12)
        ],
    }
    origins = validation_indices(len(series), test_start)
    best: dict[str, dict[str, int]] = {}
    rows: list[dict[str, Any]] = []

    for model_name, parameter_sets in candidates.items():
        scored: list[tuple[float, float, str, dict[str, int]]] = []
        for params in parameter_sets:
            actuals: list[float] = []
            predictions: list[float] = []
            for origin in origins:
                history = series.iloc[:origin]
                if model_name == "XGBoost":
                    prediction, _ = _fit_xgboost(history, params)
                else:
                    prediction, _ = _fit_lstm(history, params)
                actuals.append(float(series.iloc[origin]))
                predictions.append(prediction)
            metrics = calculate_metrics(actuals, predictions)
            parameter_text = json.dumps(params, sort_keys=True)
            rows.append(
                {
                    "Model": model_name,
                    "Parameters": parameter_text,
                    "Validation months": len(origins),
                    **metrics,
                }
            )
            scored.append((metrics["MAPE"], metrics["RMSE"], parameter_text, params))
        best[model_name] = min(scored, key=lambda item: item[:3])[3]

    return best, pd.DataFrame(rows)


def rolling_origin_evaluation(
    series: pd.Series,
    test_start: int,
    xgb_params: dict[str, int],
    lstm_params: dict[str, int],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    first_origin_models: dict[str, dict[str, Any]] = {}
    for origin in rolling_test_indices(len(series), test_start):
        history = series.iloc[:origin]
        actual = float(series.iloc[origin])
        target_date = series.index[origin]
        for model_name in MODEL_NAMES:
            prediction, diagnostic = _forecast_one_step(
                model_name, history, xgb_params, lstm_params
            )
            rows.append(
                {
                    "date": target_date,
                    "origin": history.index[-1],
                    "horizon_months": 1,
                    "model": model_name,
                    "actual": actual,
                    "forecast": prediction,
                }
            )
            if origin == test_start:
                first_origin_models[model_name] = diagnostic

    forecasts = pd.DataFrame(rows)
    date_sets = forecasts.groupby("model")["date"].apply(tuple)
    if date_sets.nunique() != 1 or forecasts["horizon_months"].ne(1).any():
        raise RuntimeError("Model forecasts do not share dates and one-month horizons")
    return forecasts, first_origin_models


def summarize_metrics(forecasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, group in forecasts.groupby("model", sort=False):
        rows.append(
            {
                "Model": name,
                "Test months": len(group),
                **calculate_metrics(group["actual"], group["forecast"]),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["MAPE", "RMSE", "Model"], kind="stable"
    ).reset_index(drop=True)


def drought_flags(
    series: pd.Series, forecasts: pd.DataFrame, best_model: str
) -> pd.DataFrame:
    selected = forecasts.loc[forecasts["model"] == best_model].copy()
    rows = []
    for _, row in selected.iterrows():
        history = series.loc[series.index < row["date"]].tail(8)
        threshold = float(history.mean() * 0.70)
        rows.append(
            {
                "date": row["date"],
                "model": best_model,
                "actual": row["actual"],
                "forecast": row["forecast"],
                "threshold_from_prior_8_months": threshold,
                "actual_shortfall": bool(row["actual"] < threshold),
                "forecast_shortfall_flag": bool(row["forecast"] < threshold),
            }
        )
    return pd.DataFrame(rows)
