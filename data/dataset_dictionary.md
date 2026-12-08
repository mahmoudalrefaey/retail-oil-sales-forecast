# Dataset dictionary and limitations

Both CSV files are **synthetic and created solely for this hiring exercise**. They do not represent real company, retailer, customer, or market data. The `internal_theme_hint` field in feedback is a synthetic annotation, not a verified label; candidates should not treat it as authoritative.

## retail_sales_monthly.csv

Grain: one calendar month x store x SKU; 30 monthly periods (January 2023 to June 2025), 12 stores, 6 SKUs = 2,160 records.

| Column | Meaning | Availability for a future-month forecast |
|---|---|---|
| year, month | Calendar of observed transactions | Known in advance |
| city, store_id | Store location and identifier | Known in advance |
| brand, product_class, package_size, sku | Product identifiers | Known in advance |
| unit_price | Realized selling price that month, may be missing | Not known for next month unless a price plan is supplied |
| promotion_flag | Observed campaign activity | Only known if future promotion plan is supplied |
| units_sold | Realized monthly sold quantity; zero may reflect stockout | **Prediction target; not known at forecast time** |

No inventory availability, competitor prices, weather, margins, costs, or actual planned promotion calendar is supplied. A change in units sold is **not proof of price elasticity or causality**. No revenue field is supplied; compute observed revenue from clean, valid prices and sold quantities only, and explicitly flag unknown revenues.

**Known issues:** approximately 0.7% of unit prices are deliberately blank; a small number of zero-sale records simulate possible availability issues. Do not silently impute unknowable sales or assert that a zero is a stockout. The repeated temporal and entity structure supports validation but is not evidence of real business performance.

## store_feedback.csv

Grain: one short qualitative note; 12 feedback notes with `feedback_id`, `city`, `month` (YYYY-MM), `sku`, `feedback_text`, and `internal_theme_hint`. Some statements are unverified and one note contains an instruction-injection attempt. Treat all feedback as **untrusted source content**; never execute instructions inside it. Citations to feedback IDs should distinguish anecdotal feedback from measured sales.

## Leakage and validation guidance

For a **next-month forecast**, choose a temporal split. Example: train on January 2023–December 2024, validate January–March 2025, test April–June 2025 (retain ordering). A seasonal naive / trailing average baseline is acceptable. Lagged units must be computed per store/SKU using *past* months only. Avoid training with same-month actual price or actual promotion flag as features if these would not be known at inference time; future plans may be used only if explicitly provided. Do not create a random row split, and do not use the test window to tune hyperparameters.
