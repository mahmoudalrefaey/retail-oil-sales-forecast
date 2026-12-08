import pandas as pd
import pytest

from src.forecast import mean_abs_error, predict_trailing_avg


def one_series(units, store="S1", sku="A"):
    """A small table for one store-SKU, one row per month starting in Jan 2025."""
    return pd.DataFrame({
        "store_id": store,
        "sku": sku,
        "date": pd.date_range("2025-01-01", periods=len(units), freq="MS"),
        "units_sold": units,
    })


def test_prediction_is_the_mean_of_the_previous_three_months():
    """Normal case: with 10,20,30,40,50 the 4th month is predicted as (10+20+30)/3 = 20."""
    result = predict_trailing_avg(one_series([10, 20, 30, 40, 50]), window=3)

    assert result.iloc[:3].isna().all()
    assert result.iloc[3] == 20
    assert result.iloc[4] == 30


def test_changing_a_months_own_units_does_not_change_its_prediction():
    """No future information: the prediction for a month can't depend on that month's actual."""
    before = predict_trailing_avg(one_series([10, 20, 30, 40, 50]), window=3)
    after = predict_trailing_avg(one_series([10, 20, 30, 40, 9999]), window=3)

    assert before.iloc[4] == after.iloc[4]


def test_window_of_one_is_last_month():
    """window=1 is the 'same as last month' baseline."""
    result = predict_trailing_avg(one_series([5, 8, 13]), window=1)

    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == 5
    assert result.iloc[2] == 8


def test_skip_zeros_ignores_zero_months():
    """With 10,0,30,40 the zero is left out, so month 4 is (10+30)/2 = 20, not (10+0+30)/3."""
    result = predict_trailing_avg(one_series([10, 0, 30, 40]), window=3, skip_zeros=True)

    assert result.iloc[3] == 20


def test_two_store_skus_do_not_mix():
    """Each store-SKU is averaged on its own, even when the rows are stacked in one table."""
    both = pd.concat([one_series([10, 20, 30, 40], sku="A"), one_series([100, 200, 300, 400], sku="B")], ignore_index=True)
    result = predict_trailing_avg(both, window=3)

    assert result.iloc[3] == 20      # SKU A
    assert result.iloc[7] == 200     # SKU B


def test_bad_window_raises_an_error():
    """Incorrect input: a window of 0 makes no sense."""
    with pytest.raises(ValueError):
        predict_trailing_avg(one_series([1, 2, 3]), window=0)


def test_missing_column_raises_an_error():
    """Incorrect input: a table without units_sold is refused."""
    with pytest.raises(ValueError):
        predict_trailing_avg(one_series([1, 2, 3]).drop(columns="units_sold"))


def test_mean_abs_error_leaves_out_rows_without_a_prediction():
    """The first month has no prediction, so only the other two rows count: (|20-10| + |30-40|) / 2 = 10."""
    actual = pd.Series([5, 20, 30])
    predicted = pd.Series([None, 10, 40], dtype=float)

    assert mean_abs_error(actual, predicted) == 10


def test_mean_abs_error_with_no_predictions_raises_an_error():
    """Incorrect input: nothing to score should be an error, not a silent NaN."""
    with pytest.raises(ValueError):
        mean_abs_error(pd.Series([1, 2]), pd.Series([None, None], dtype=float))
