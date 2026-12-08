"""Load the two CSV files and add the flag columns I decided on in notebook 01."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SALES_FILE = DATA_DIR / "retail_sales_monthly.csv"
FEEDBACK_FILE = DATA_DIR / "store_feedback.csv"

# Columns the rest of the project relies on
REQUIRED_COLUMNS = ["year", "month", "city", "store_id", "sku", "unit_price", "promotion_flag", "units_sold"]


def load_sales(path=SALES_FILE):
    """Read the sales file, add a date column and sort each store-SKU by month."""
    sales = pd.read_csv(path)
    sales["date"] = pd.to_datetime(dict(year=sales["year"], month=sales["month"], day=1))

    # The forecast uses row order inside each store-SKU, so the sorting matters
    sales = sales.sort_values(["store_id", "sku", "date"]).reset_index(drop=True)
    return sales


def clean_sales(sales):
    """Add price_missing, zero_sales and revenue. No rows are dropped and nothing is filled in."""
    missing = [col for col in REQUIRED_COLUMNS if col not in sales.columns]
    if missing:
        raise ValueError(f"Sales data is missing columns: {missing}")

    sales = sales.copy()

    # Flags only. I keep the rows as they are (see section 11 of notebook 01)
    sales["price_missing"] = sales["unit_price"].isna()
    sales["zero_sales"] = sales["units_sold"] == 0

    # Stays empty (NaN) when the price is missing, so unknown revenue is never counted as 0
    sales["revenue"] = sales["unit_price"] * sales["units_sold"]

    # The one exception: nothing sold means the revenue is 0 whatever the price was.
    sales.loc[sales["zero_sales"], "revenue"] = 0
    return sales


def load_feedback(path=FEEDBACK_FILE):
    """Read the store notes. The text is untrusted, this function doesn't interpret it."""
    return pd.read_csv(path)
