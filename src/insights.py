"""Part C: a short factual summary for one month, optionally for one city.

pandas computes every number and a template turns them into plain sentences. The AI side (src/ai.py) can
reword those sentences, but the reworded version is only used if it keeps the same numbers and the safety
model agrees it still says the same thing. Otherwise the template sentences are used.

Store feedback is untrusted. A note is only quoted if the safety model says it isn't an instruction to an AI.
"""

import json
import re
from pathlib import Path

import pandas as pd

from src import ai
from src.data_prep import clean_sales, load_feedback, load_sales

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

STANDING_LIMITATIONS = [
    "The data is synthetic and was made for this exercise, so it says nothing about a real business.",
    "Store feedback is anecdotal and unverified. It's quoted as what someone said, not as a measured result.",
    "These numbers show what happened, not why. A change next to a promotion or a feedback note doesn't prove one caused the other.",
]


def check_inputs(period, city, known_cities):
    """period must look like 2025-04, city must be one of the cities in the data (or None)."""
    if not isinstance(period, str) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", period):
        raise ValueError(f"period must look like YYYY-MM, got {period!r}")
    if city is None:
        return None
    if not isinstance(city, str) or city.strip().upper() not in known_cities:
        raise ValueError(f"city must be one of {known_cities}, got {city!r}")
    return city.strip().upper()


def sales_facts(sales, period, city=None):
    """All the numbers for one month, computed with pandas. None if there are no rows for it."""
    month = pd.Period(period, freq="M")
    in_city = sales if city is None else sales[sales["city"] == city]
    rows = in_city[in_city["date"].dt.to_period("M") == month]
    if rows.empty:
        return None

    previous = in_city[in_city["date"].dt.to_period("M") == month - 1]
    change = None
    if not previous.empty:
        change = round((rows["units_sold"].sum() / previous["units_sold"].sum() - 1) * 100, 1)

    by_sku = rows.groupby("sku")["units_sold"].sum().sort_values()
    by_city = rows.groupby("city")["units_sold"].sum().sort_values()

    return {
        "period": period,
        "city": city,
        "previous_period": str(month - 1),
        "total_units": int(rows["units_sold"].sum()),
        "change_pct": change,
        "best_sku": by_sku.index[-1],
        "best_sku_units": int(by_sku.iloc[-1]),
        "weakest_sku": by_sku.index[0],
        "weakest_sku_units": int(by_sku.iloc[0]),
        "top_city": by_city.index[-1] if city is None else None,
        "top_city_units": int(by_city.iloc[-1]) if city is None else None,
        "rows": len(rows),
        "promo_rows": int(rows["promotion_flag"].sum()),
        "promo_share_pct": round(rows["promotion_flag"].mean() * 100, 1),
        # sum() skips NaN, so rows with an unknown price are left out, not counted as 0
        "revenue_known": round(float(rows["revenue"].sum())),
        "revenue_unknown_rows": int(rows["revenue"].isna().sum()),
        "zero_sale_rows": int(rows["zero_sales"].sum()),
    }


def template(facts):
    """Plain sentences built straight from the facts. Always correct, so it's the fallback."""
    where = "all cities" if facts["city"] is None else facts["city"]
    first = f"In {facts['period']} the stores in {where} sold {facts['total_units']:,} units"
    if facts["change_pct"] is None:
        first += ", and there is no earlier month in the data to compare with."
    else:
        first += f", {facts['change_pct']:+.1f}% compared with {facts['previous_period']}."

    sentences = [
        first,
        f"The best-selling SKU was {facts['best_sku']} with {facts['best_sku_units']:,} units, "
        f"and the weakest was {facts['weakest_sku']} with {facts['weakest_sku_units']:,} units.",
    ]
    if facts["top_city"] is not None:
        sentences.append(f"{facts['top_city']} sold the most of any city, {facts['top_city_units']:,} units.")
    sentences.append(f"{facts['promo_rows']} of the {facts['rows']} store-SKU rows ({facts['promo_share_pct']}%) were on promotion this month.")

    revenue = f"Revenue from rows with a known price was {facts['revenue_known']:,}"
    if facts["revenue_unknown_rows"] > 0:
        revenue += f" (rows with no price left out: {facts['revenue_unknown_rows']})"
    sentences.append(revenue + ".")
    if facts["zero_sale_rows"] > 0:
        sentences.append(f"Store-SKU rows that sold nothing: {facts['zero_sale_rows']}.")
    return sentences


def same_numbers(original, reworded):
    """True if the reworded text has the same numbers as the original, in the same order. No API call needed."""
    def numbers(lines):
        return re.findall(r"[+-]?\d+(?:\.\d+)?", " ".join(lines).replace(",", ""))
    return numbers(original) == numbers(reworded)


def generate_insights(period, city=None):
    """Summary for one month (and optionally one city): period, city, insights, limitations, source_ids, written_by."""
    sales = clean_sales(load_sales())
    city = check_inputs(period, city, sorted(sales["city"].unique()))

    # Feedback for this month (and city). A note is only shown if the safety model says it's an ordinary comment.
    feedback = load_feedback()
    notes = feedback[(feedback["month"] == period) & ((feedback["city"] == city) if city else True)]
    is_safe = notes["feedback_text"].map(lambda text: ai.is_safe(ai.FEEDBACK_POLICY, text)).astype(bool)
    shown, hidden = notes[is_safe], notes[~is_safe]

    limitations = list(STANDING_LIMITATIONS)
    for note_id in hidden["feedback_id"]:
        limitations.append(f"{note_id} isn't shown: the safety check found it reads like an instruction to an AI, or couldn't check it.")

    facts = sales_facts(sales, period, city)
    if facts is None:
        first, last = sales["date"].min().strftime("%Y-%m"), sales["date"].max().strftime("%Y-%m")
        limitations.insert(0, f"There is no sales data for {period} (the data covers {first} to {last}), so nothing is estimated.")
        for note_id in shown["feedback_id"]:
            limitations.append(f"{note_id} is dated in this month, but there are no sales figures for it, so it isn't summarised.")
        return {"period": period, "city": city, "insights": [], "limitations": limitations, "source_ids": [], "written_by": "template"}

    if facts["change_pct"] is None:
        limitations.append(f"There is no data for {facts['previous_period']}, so there's no month-on-month change.")
    if facts["revenue_unknown_rows"] > 0:
        limitations.append("Revenue only counts rows with a known price, so the real total is higher than the one shown.")
    if facts["zero_sale_rows"] > 0:
        limitations.append("A zero-sale row could be a stockout, but there's no stock data to confirm it.")

    # The LLM rewording is only used if it keeps the numbers and the safety model agrees nothing else changed
    sentences, written_by = template(facts), "template"
    reworded = ai.reword(sentences)
    if reworded and same_numbers(sentences, reworded):
        both = "ORIGINAL:\n" + "\n".join(sentences) + "\n\nREWRITTEN:\n" + "\n".join(reworded)
        if ai.is_safe(ai.ANSWER_POLICY, both):
            sentences, written_by = reworded, "llm"

    # Feedback is added after the rewording, so its text never reaches the rewording model
    quotes = [f"Store feedback from {n.city} mentions: \"{n.feedback_text}\" [{n.feedback_id}]. "
              "This is one unverified note, not an explanation of the sales numbers." for n in shown.itertuples()]
    return {"period": period, "city": city, "insights": sentences + quotes, "limitations": limitations,
            "source_ids": list(shown["feedback_id"]), "written_by": written_by}


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)
    for period, city, file_name in [("2025-04", None, "insights_2025-04.json"),
                                    ("2025-04", "JEDDAH", "insights_2025-04_jeddah.json"),
                                    ("2025-11", None, "insights_2025-11.json")]:
        result = generate_insights(period, city)
        (OUTPUT_DIR / file_name).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{file_name}: written by {result['written_by']}, {len(result['insights'])} insights, sources {result['source_ids']}")
