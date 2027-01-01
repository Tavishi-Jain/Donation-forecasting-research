import numpy as np
import pandas as pd
import pytest

from donation_forecasting.modeling import (
    XGB_FEATURES,
    build_feature_frame,
    calculate_metrics,
    rolling_test_indices,
    validation_indices,
)


def test_rolling_features_only_use_values_before_the_target():
    dates = pd.date_range("2020-01-31", periods=16, freq="ME")
    sales = pd.Series(np.arange(1, 17, dtype=float), index=dates)

    features = build_feature_frame(sales)
    target_month = dates[15]

    assert "target" not in XGB_FEATURES
    assert features.loc[target_month, "target"] == 16
    assert features.loc[target_month, "lag_1"] == 15
    assert features.loc[target_month, "rolling_mean_4"] == pytest.approx(13.5)


def test_validation_and_test_months_are_disjoint_and_ordered():
    validation = list(validation_indices(series_length=48, test_start=38))
    test = list(rolling_test_indices(series_length=48, test_start=38))

    assert validation == list(range(32, 38))
    assert test == list(range(38, 48))
    assert set(validation).isdisjoint(test)


def test_metric_calculation_rejects_zero_actuals_for_mape():
    with pytest.raises(ValueError, match="zero"):
        calculate_metrics([0, 2], [1, 2])
