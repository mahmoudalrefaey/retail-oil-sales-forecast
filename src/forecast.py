"""
Simple next-month forecasts for each store-SKU.
"""


def predict_trailing_avg(sales, window=3, skip_zeros=False):
    """Average units of the previous `window` months, per store-SKU.

    window=1 gives the "same as last month" baseline.
    skip_zeros=True ignores months with zero sales (they could be stockouts) when averaging.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    for col in ["store_id", "sku", "date", "units_sold"]:
        if col not in sales.columns:
            raise ValueError(f"Missing column: {col}")

    sales = sales.sort_values(["store_id", "sku", "date"])

    units = sales["units_sold"]
    if skip_zeros:
        # A zero becomes NaN here, and the rolling mean skips NaN
        units = units.where(units > 0)

    def average_of_previous_months(series):
        # shift(1) first, so the month being predicted is never part of its own average.
        # This assumes no months are missing inside a store-SKU (checked in notebook 01)
        needed = 1 if skip_zeros else window
        return series.shift(1).rolling(window, min_periods=needed).mean()

    return units.groupby([sales["store_id"], sales["sku"]]).transform(average_of_previous_months)


def mean_abs_error(actual, predicted):
    """Average absolute difference. Rows without a prediction are left out."""
    has_prediction = predicted.notna()
    if not has_prediction.any():
        raise ValueError("No predictions to score")
    return (actual[has_prediction] - predicted[has_prediction]).abs().mean()
