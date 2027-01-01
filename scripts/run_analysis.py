from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL

from donation_forecasting.modeling import (
    MODEL_NAMES,
    drought_flags,
    load_monthly_sales,
    rolling_origin_evaluation,
    summarize_metrics,
    rolling_test_indices,
    tune_parameters,
)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _label_month_ends(ax: plt.Axes, dates: pd.Index) -> None:
    ax.set_xticks(dates)
    ax.set_xticklabels(pd.DatetimeIndex(dates).strftime("%b %Y"), rotation=45, ha="right")


def _make_figures(
    series: pd.Series,
    test_start: int,
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    drought: pd.DataFrame,
    first_origin_models: dict[str, dict],
    figure_dir: Path,
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    train = series.iloc[:test_start]
    test = series.iloc[test_start:]
    colors = dict(zip(MODEL_NAMES, plt.cm.tab10.colors))

    stl = STL(train, period=12, robust=True).fit()
    fig = stl.plot()
    fig.set_size_inches(11, 7)
    fig.suptitle("Monthly Superstore sales: STL decomposition (training data)")
    _save(fig, figure_dir / "01_stl_decomposition.png")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    plot_acf(train, lags=18, ax=axes[0], zero=False)
    plot_pacf(train, lags=18, ax=axes[1], zero=False, method="ywm")
    axes[0].set_title("Training-series autocorrelation")
    axes[1].set_title("Training-series partial autocorrelation")
    _save(fig, figure_dir / "02_acf_pacf.png")

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(series.index, series, color="black", label="Monthly sales")
    ax.axvspan(test.index[0], test.index[-1], color="tab:orange", alpha=0.2, label="Rolling test months")
    ax.axvline(test.index[0], color="tab:orange", linestyle="--")
    ax.set(title="Temporal holdout used for rolling-origin evaluation", ylabel="Sales (USD)")
    ax.legend()
    _save(fig, figure_dir / "03_train_test_split.png")

    model_forecasts = forecasts.pivot(index="date", columns="model", values="forecast")
    actual = forecasts.drop_duplicates("date").set_index("date")["actual"]

    def single_model_figure(name: str, title: str, filename: str) -> None:
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(actual.index, actual, color="black", marker="o", label="Actual")
        ax.plot(
            model_forecasts.index,
            model_forecasts[name],
            color=colors[name],
            marker="o",
            linestyle="--",
            label=f"{name} one-month forecast",
        )
        ax.set(title=title, ylabel="Sales (USD)")
        _label_month_ends(ax, actual.index)
        ax.legend()
        _save(fig, figure_dir / filename)

    single_model_figure("ARIMA", "ARIMA: rolling one-month forecasts", "04_arima_forecast.png")

    arima = forecasts.loc[forecasts["model"] == "ARIMA"].copy()
    arima["residual"] = arima["actual"] - arima["forecast"]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axhline(0, color="black", linewidth=1)
    ax.bar(arima["date"], arima["residual"], width=20, color="tab:red", alpha=0.75)
    ax.set(title="ARIMA one-month forecast residuals", ylabel="Actual - forecast (USD)")
    _save(fig, figure_dir / "05_arima_residuals.png")

    single_model_figure("Prophet", "Prophet: rolling one-month forecasts", "06_prophet_forecast.png")

    prophet_model = first_origin_models["Prophet"]["model"]
    prophet_frame = prophet_model.predict(pd.DataFrame({"ds": series.index}))
    fig = prophet_model.plot_components(prophet_frame)
    fig.set_size_inches(11, 7)
    fig.suptitle("Prophet components; model fit ends before the test period")
    _save(fig, figure_dir / "07_prophet_components.png")

    holiday_model = first_origin_models["Prophet+US holidays"]["model"]
    holiday_frame = holiday_model.predict(pd.DataFrame({"ds": series.index}))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(holiday_frame["ds"], holiday_frame["holidays"], color="tab:purple")
    ax.axvspan(test.index[0], test.index[-1], color="tab:orange", alpha=0.15)
    ax.set(
        title="Prophet US-holiday component (monthly endpoint observations)",
        ylabel="Holiday contribution (USD)",
    )
    _save(fig, figure_dir / "08_us_holiday_component.png")

    xgb_model = first_origin_models["XGBoost"]["model"]
    importances = pd.Series(xgb_model.feature_importances_, index=xgb_model.feature_names_in_)
    importances = importances.sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    importances.plot.barh(ax=ax, color="tab:green")
    ax.set(title="XGBoost feature importance (training data only)", xlabel="Importance")
    _save(fig, figure_dir / "09_xgboost_feature_importance.png")

    losses = first_origin_models["LSTM"]["losses"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(1, len(losses) + 1), losses, color="tab:orange")
    ax.set(title="LSTM training loss for first test origin", xlabel="Epoch", ylabel="MSE")
    _save(fig, figure_dir / "10_lstm_training_loss.png")

    single_model_figure("LSTM", "LSTM: rolling one-month forecasts", "11_lstm_forecast.png")

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(actual.index, actual, color="black", marker="o", label="Actual")
    for name in ("ARIMA", "ETS"):
        ax.plot(model_forecasts.index, model_forecasts[name], marker="o", linestyle="--", label=name)
    ax.set(title="Classical models: rolling one-month forecasts", ylabel="Sales (USD)")
    _label_month_ends(ax, actual.index)
    ax.legend()
    _save(fig, figure_dir / "12_classical_models.png")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(actual.index, actual, color="black", marker="o", linewidth=2, label="Actual")
    for name in MODEL_NAMES:
        ax.plot(model_forecasts.index, model_forecasts[name], marker=".", linestyle="--", label=name, color=colors[name])
    ax.set(title="All models evaluated on identical one-month rolling origins", ylabel="Sales (USD)")
    ax.legend(ncol=2)
    _label_month_ends(ax, actual.index)
    _save(fig, figure_dir / "13_all_models_comparison.png")

    single_model_figure("XGBoost", "XGBoost: rolling one-month forecasts", "14_xgboost_forecast.png")

    best_name = str(metrics.iloc[0]["Model"])
    threshold = drought.set_index("date")["threshold_from_prior_8_months"]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(actual.index, actual, color="black", marker="o", label="Actual")
    ax.plot(model_forecasts.index, model_forecasts[best_name], marker="o", linestyle="--", label=best_name)
    ax.plot(threshold.index, threshold, color="tab:red", linestyle=":", label="70% of prior 8-month mean")
    flagged = drought.loc[drought["forecast_shortfall_flag"]]
    if not flagged.empty:
        ax.scatter(flagged["date"], flagged["forecast"], color="tab:red", marker="x", s=90, label="Forecast shortfall flag")
    ax.set(title="Heuristic shortfall flags; not a significance test", ylabel="Sales (USD)")
    _label_month_ends(ax, actual.index)
    ax.legend()
    _save(fig, figure_dir / "15_heuristic_shortfall_flags.png")

    metric_plot = metrics.sort_values("MAPE", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(metric_plot["Model"], metric_plot["MAPE"], color="tab:blue")
    ax.set(title="Rolling-origin test MAPE by model", xlabel="MAPE (%)")
    _save(fig, figure_dir / "16_test_metrics.png")


def run(data_path: Path, output_dir: Path) -> pd.DataFrame:
    series = load_monthly_sales(str(data_path))
    test_start = int(len(series) * 0.8)
    validation_range = range(test_start - 6, test_start)
    tuned, tuning = tune_parameters(series, test_start)
    forecasts, first_models = rolling_origin_evaluation(
        series,
        test_start,
        tuned["XGBoost"],
        tuned["LSTM"],
    )
    metrics = summarize_metrics(forecasts)
    winner = str(metrics.iloc[0]["Model"])
    drought = drought_flags(series, forecasts, winner)

    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(
        [
            {
                "observations": len(series),
                "start_month": series.index[0].date().isoformat(),
                "end_month": series.index[-1].date().isoformat(),
                "mean_sales": series.mean(),
                "standard_deviation_sales": series.std(ddof=1),
                "minimum_sales": series.min(),
                "minimum_month": series.idxmin().date().isoformat(),
                "maximum_sales": series.max(),
                "maximum_month": series.idxmax().date().isoformat(),
            }
        ]
    )
    summary.to_csv(table_dir / "dataset_summary.csv", index=False)
    tuning.to_csv(table_dir / "validation_tuning.csv", index=False)
    forecasts.to_csv(table_dir / "rolling_forecasts.csv", index=False, date_format="%Y-%m-%d")
    metrics.to_csv(table_dir / "model_metrics.csv", index=False, float_format="%.6f")
    drought.to_csv(table_dir / "heuristic_shortfall_flags.csv", index=False, date_format="%Y-%m-%d")
    split = {
        "observations": len(series),
        "validation_months": [series.index[i].date().isoformat() for i in validation_range],
        "test_months": [
            series.index[i].date().isoformat()
            for i in rolling_test_indices(len(series), test_start)
        ],
        "forecast_horizon_months": 1,
        "xgboost_parameters_selected_on_validation_only": tuned["XGBoost"],
        "lstm_parameters_selected_on_validation_only": tuned["LSTM"],
        "winner_by_test_mape": winner,
        "test_mape": float(metrics.iloc[0]["MAPE"]),
    }
    (output_dir / "evaluation_protocol.json").write_text(
        json.dumps(split, indent=2) + "\n", encoding="utf-8"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        _make_figures(series, test_start, forecasts, metrics, drought, first_models, figure_dir)

    print(
        f"Monthly observations: {len(series)} "
        f"({series.index[0].date()} through {series.index[-1].date()})"
    )
    print(
        f"Validation: {series.index[test_start - 6].date()} through "
        f"{series.index[test_start - 1].date()}; test: "
        f"{series.index[test_start].date()} through {series.index[-1].date()}"
    )
    print("Forecast horizon: 1 month at each expanding rolling origin")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"Observed test-set MAPE winner: {winner}")
    print("Drought flags are heuristic diagnostics; no significance test was run.")
    print(f"Artifacts written to {output_dir.resolve()}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leakage-safe rolling-origin analysis.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data") / "Sample - Superstore.csv",
        help="Path to the Kaggle Sample - Superstore.csv file",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if not args.data.is_file():
        raise SystemExit(
            f"Dataset not found: {args.data}. Run `uv run python scripts/fetch_dataset.py` first."
        )
    run(args.data, args.output_dir)


if __name__ == "__main__":
    main()
