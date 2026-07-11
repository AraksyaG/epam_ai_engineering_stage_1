"""Tests for the LangChain tools (with a fake retriever, no Azure / Milvus)."""
from __future__ import annotations

from langchain_core.documents import Document

from parking_chatbot.guardrails import Guardrails
from parking_chatbot.tools import build_tools


class FakeRetriever:
    """Minimal stand-in for a Milvus retriever."""

    def __init__(self, docs):
        self._docs = docs

    def invoke(self, query):
        return self._docs


def get_tool(tools, name):
    return next(t for t in tools if t.name == name)


def test_search_tool_redacts_pii_from_context():
    docs = [
        Document(
            page_content="Manager Robert Callahan, mobile +1-555-0142, plate NX18 7YT.",
            metadata={"source": "staff_directory.md"},
        )
    ]
    tools = build_tools(retriever=FakeRetriever(docs), guardrails=Guardrails(use_presidio=False))
    search = get_tool(tools, "search_parking_info")
    serialized, artifact = search.func(query="who is the manager")
    assert "555-0142" not in serialized
    assert "<PHONE>" in serialized
    assert artifact == docs  # the raw docs are still returned as the artifact


def test_prices_tool_reads_seeded_db():
    tools = build_tools(retriever=FakeRetriever([]), guardrails=Guardrails(use_presidio=False))
    prices = get_tool(tools, "get_parking_prices")
    out = prices.func()
    assert "Standard car" in out
    assert "USD" in out


def test_availability_tool_filters():
    tools = build_tools(retriever=FakeRetriever([]), guardrails=Guardrails(use_presidio=False))
    avail = get_tool(tools, "check_availability")
    out = avail.func(vehicle_type="electric")
    assert "Electric vehicle" in out
    assert "free" in out


def test_submit_reservation_validates():
    tools = build_tools(retriever=FakeRetriever([]), guardrails=Guardrails(use_presidio=False))
    submit = get_tool(tools, "submit_reservation")
    ok = submit.func(
        first_name="Anna", last_name="Smith", car_number="ab12cd", period="tomorrow 9-5"
    )
    assert "queued for approval" in ok
    bad = submit.func(first_name="Anna", last_name="Smith", car_number="!", period="x")
    assert "could not be validated" in bad
