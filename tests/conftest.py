import pytest


@pytest.fixture(autouse=True)
def no_api_calls(monkeypatch):
    """No test calls Groq. Every AI call goes through ai.ask, so replacing it is enough. By default it answers
    nothing, like having no key: notes are hidden and the template is used. A test can swap in its own fake."""
    monkeypatch.setattr("src.ai.ask", lambda model, instructions, text: None)
