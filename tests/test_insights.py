import pytest

from src import ai
from src.ai import ask
from src.data_prep import clean_sales, load_sales
from src.insights import generate_insights

# conftest.py makes sure no test calls the API. `ask` is imported before that swap, so the last test checks the real one.


def feedback_is_safe(model, instructions, text):
    """A fake AI: every feedback note passes the safety check, and there's no rewording."""
    return "0" if instructions == ai.FEEDBACK_POLICY else None


def test_normal_month_has_every_key_and_some_insights():
    """Normal case: April 2025 returns the full dictionary with insights in it."""
    result = generate_insights("2025-04")

    assert set(result) == {"period", "city", "insights", "limitations", "source_ids", "written_by"}
    assert result["period"] == "2025-04"
    assert len(result["insights"]) > 0
    assert len(result["limitations"]) > 0


def test_total_units_come_from_the_data():
    """The total in the first sentence is the same number pandas gets on its own."""
    sales = clean_sales(load_sales())
    expected = int(sales[sales["date"] == "2025-04-01"]["units_sold"].sum())

    assert f"{expected:,} units" in generate_insights("2025-04")["insights"][0]


def test_city_filter_cites_the_matching_feedback(monkeypatch):
    """Jeddah in April 2025 has one note, N004. Once it passes the safety check, it's cited with its id."""
    monkeypatch.setattr("src.ai.ask", feedback_is_safe)
    result = generate_insights("2025-04", city="jeddah")

    assert result["city"] == "JEDDAH"
    assert result["source_ids"] == ["N004"]
    assert any("[N004]" in sentence for sentence in result["insights"])


def test_feedback_is_never_given_as_the_reason(monkeypatch):
    """The feedback sentence is hedged and doesn't say 'because'."""
    monkeypatch.setattr("src.ai.ask", feedback_is_safe)
    feedback_line = [s for s in generate_insights("2025-04", city="JEDDAH")["insights"] if "[N004]" in s][0]

    assert "unverified" in feedback_line
    assert "because" not in feedback_line.lower()


def test_month_without_sales_returns_a_limitation_not_numbers(monkeypatch):
    """Empty input: no sales for 2025-07, so no insights. Its feedback note N007 is named, but not summarised."""
    monkeypatch.setattr("src.ai.ask", feedback_is_safe)
    result = generate_insights("2025-07")

    assert result["insights"] == []
    assert result["source_ids"] == []
    assert "no sales data for 2025-07" in result["limitations"][0].lower()
    assert any("N007" in line and "isn't summarised" in line for line in result["limitations"])
    assert "delivery arrived" not in str(result)


@pytest.mark.parametrize("period", ["April", "2025-4", "2025-13", "", None])
def test_badly_written_period_raises_an_error(period):
    """Incorrect input: the period has to look like YYYY-MM with a real month."""
    with pytest.raises(ValueError):
        generate_insights(period)


def test_unknown_city_raises_an_error():
    """Incorrect input: a city that isn't in the data."""
    with pytest.raises(ValueError):
        generate_insights("2025-04", city="DAMMAM")


def test_without_an_api_key_the_ai_answers_nothing(monkeypatch):
    """No key: the real ask returns None, so the template is used and notes are hidden."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("src.ai.load_dotenv", lambda *args, **kwargs: False)  # don't read the key back from .env

    assert ask(ai.SAFETY_MODEL, ai.FEEDBACK_POLICY, "any note") is None
    assert generate_insights("2025-04")["written_by"] == "template"
