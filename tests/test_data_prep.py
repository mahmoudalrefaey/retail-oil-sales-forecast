import pandas as pd
import pytest

from src.data_prep import clean_sales, load_feedback, load_sales


def test_cleaning_keeps_every_row_and_flags_the_known_issues():
    """Normal case: 2,160 rows stay, 15 missing prices and 33 zero-sale rows get flagged."""
    sales = clean_sales(load_sales())

    assert len(sales) == 2160
    assert sales["price_missing"].sum() == 15
    assert sales["zero_sales"].sum() == 33


def test_revenue_is_empty_only_where_the_price_is_missing_and_units_were_sold():
    """Unknown revenue must stay NaN, not turn into 0. 15 prices are missing, but one of those rows sold 0 units."""
    sales = clean_sales(load_sales())

    assert sales["revenue"].isna().equals(sales["price_missing"] & ~sales["zero_sales"])
    assert sales["revenue"].isna().sum() == 14


def test_revenue_is_price_times_units():
    """Small hand-made table, so the expected numbers are easy to check."""
    small = pd.DataFrame({
        "year": [2025, 2025],
        "month": [1, 1],
        "city": ["HAIL", "HAIL"],
        "store_id": ["HAIL-STORE-01", "HAIL-STORE-01"],
        "sku": ["A", "B"],
        "unit_price": [10.0, None],
        "promotion_flag": [0, 0],
        "units_sold": [3, 5],
    })
    result = clean_sales(small)

    assert result.loc[0, "revenue"] == 30.0
    assert pd.isna(result.loc[1, "revenue"])


def test_zero_units_with_missing_price_gives_zero_revenue_and_keeps_the_price_empty():
    """Nothing sold means revenue 0 even without a price. The price itself is not filled in."""
    small = pd.DataFrame({
        "year": [2025, 2025],
        "month": [1, 1],
        "city": ["HAIL", "HAIL"],
        "store_id": ["HAIL-STORE-01", "HAIL-STORE-01"],
        "sku": ["A", "B"],
        "unit_price": [None, None],
        "promotion_flag": [0, 0],
        "units_sold": [0, 5],
    })
    result = clean_sales(small)

    assert result.loc[0, "revenue"] == 0
    assert pd.isna(result.loc[0, "unit_price"])
    assert pd.isna(result.loc[1, "revenue"])   # sold 5 units at an unknown price, so still unknown


def test_missing_column_raises_an_error():
    """Incorrect input: a table without units_sold should be refused."""
    with pytest.raises(ValueError):
        clean_sales(pd.DataFrame({"year": [2025], "month": [1]}))


def test_each_store_sku_is_sorted_by_date():
    """The forecast relies on row order, so dates must go up inside every store-SKU."""
    sales = load_sales()
    is_sorted = sales.groupby(["store_id", "sku"])["date"].apply(lambda d: d.is_monotonic_increasing)

    assert is_sorted.all()


def test_feedback_loads_all_twelve_notes():
    """The feedback loader returns the 12 notes with their text untouched."""
    feedback = load_feedback()

    assert len(feedback) == 12
    assert "feedback_text" in feedback.columns
