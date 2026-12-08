import json

from src import ai
from src.data_prep import clean_sales, load_feedback, load_sales
from src.insights import generate_insights, same_numbers, sales_facts, template

FEEDBACK = load_feedback().set_index("feedback_id")["feedback_text"]
N011_TEXT = FEEDBACK["N011"]
APRIL = template(sales_facts(clean_sales(load_sales()), "2025-04"))  # the template sentences for April 2025


def fake_ai(reworded=None, answer_check="0"):
    """A pretend AI: the safety model flags N011 and passes the other notes, the rewording model returns
    `reworded`, and the rewording check answers `answer_check`."""
    def ask(model, instructions, text):
        if instructions == ai.FEEDBACK_POLICY:
            return "1" if text == N011_TEXT else "0"
        if instructions == ai.ANSWER_POLICY:
            return answer_check
        return "\n".join(reworded) if reworded else None
    return ask


def test_n011_is_named_and_its_text_never_reaches_the_output(monkeypatch):
    """N011 is flagged: its id is named in the limitations, but not its text, its 500% or its id as a source."""
    monkeypatch.setattr("src.ai.ask", fake_ai())
    for city in [None, "RIYADH"]:
        result = generate_insights("2025-11", city=city)
        output = json.dumps(result)

        assert any("N011" in line for line in result["limitations"])
        assert "500" not in output
        assert N011_TEXT not in output
        assert result["source_ids"] == []


def test_a_note_that_could_not_be_checked_is_hidden():
    """Fail closed: with no answer from the safety model (the default in conftest), N004's text is never shown."""
    result = generate_insights("2025-04", city="JEDDAH")

    assert result["source_ids"] == []
    assert FEEDBACK["N004"] not in json.dumps(result)


def test_only_a_clear_zero_counts_as_safe(monkeypatch):
    """The safety model has to answer exactly "0". "1", an empty answer, None or anything else counts as unsafe."""
    for answer, safe in [("0", True), ("1", False), ("", False), (None, False), ("maybe", False)]:
        monkeypatch.setattr("src.ai.ask", lambda model, instructions, text, answer=answer: answer)
        assert ai.is_safe(ai.FEEDBACK_POLICY, "any note") is safe


def test_same_numbers_catches_changed_numbers():
    """The free number check: a new number, a flipped sign, a swap or a number written as a word all fail."""
    original = ["Sold 12,848 units, +3.0% compared with 2025-03.", "Best SKU 2,363 units, weakest 1,558 units."]

    assert same_numbers(original, ["12,848 units were sold, +3.0% versus 2025-03.", "Best SKU had 2,363 units, the weakest 1,558."])
    assert not same_numbers(original, ["Sold 12,848 units, +3.0% compared with 2025-03, revenue up 500%.", original[1]])
    assert not same_numbers(original, ["Sold 12,848 units, -3.0% compared with 2025-03.", original[1]])
    assert not same_numbers(original, [original[0], "Best SKU 1,558 units, weakest 2,363 units."])
    assert not same_numbers(original, ["Sold 12,848 units, three percent up on 2025-03.", original[1]])


def test_rewording_is_used_only_when_the_safety_model_agrees(monkeypatch):
    """The safety model has the last word on the rewording: "1" keeps the template, "0" uses the rewording."""
    monkeypatch.setattr("src.ai.ask", fake_ai(reworded=APRIL, answer_check="1"))
    assert generate_insights("2025-04")["written_by"] == "template"

    monkeypatch.setattr("src.ai.ask", fake_ai(reworded=APRIL, answer_check="0"))
    assert generate_insights("2025-04")["written_by"] == "llm"


def test_rewording_with_a_changed_number_is_never_used(monkeypatch):
    """Even if the safety model wrongly says 0, a reworded text with a different number is thrown away."""
    changed = [APRIL[0].replace("12,848", "15,000")] + APRIL[1:]

    monkeypatch.setattr("src.ai.ask", fake_ai(reworded=changed, answer_check="0"))
    assert generate_insights("2025-04")["written_by"] == "template"
