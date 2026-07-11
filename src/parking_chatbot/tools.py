"""LangChain tools exposed to the agent.

The agent (see graph.py) decides which tool to call for a given user turn:

* ``search_parking_info``  — semantic search over the static knowledge base (Milvus).
                             Retrieved text is passed through the guardrails so any
                             personal data stored in the vector DB is redacted before
                             it can reach the model or the user.
* ``get_parking_prices``   — exact prices from the dynamic SQL store.
* ``get_working_hours``    — opening hours from the dynamic SQL store.
* ``check_availability``   — live free-space counts from the dynamic SQL store.

Tools are created by a factory so that tests can inject a fake retriever / guardrails
and so the (relatively expensive) Milvus connection is only opened when needed.
"""
from __future__ import annotations

from langchain_core.tools import tool

from . import dynamic_db
from .guardrails import Guardrails
from .reservation import Reservation


def build_tools(retriever=None, guardrails: Guardrails | None = None):
    """Build the list of tools, wiring in a retriever and a guardrails instance."""
    guard = guardrails or Guardrails()

    def _get_retriever():
        # Imported lazily so importing this module never forces a Milvus connection.
        nonlocal retriever
        if retriever is None:
            from .vector_store import get_retriever

            retriever = get_retriever(k=3)
        return retriever

    @tool(response_format="content_and_artifact")
    def search_parking_info(query: str):
        """Look up general information about the SmartPark garage: location, rules,
        facilities, accessibility, EV charging, the booking process and FAQs. Use
        this for any factual question that is not about live prices, opening hours
        or free-space availability."""
        docs = _get_retriever().invoke(query)
        # Redact any personal data before the context is serialised.
        safe_parts = []
        for doc in docs:
            safe_text = guard.redact(doc.page_content)
            safe_parts.append(f"Source: {doc.metadata.get('source', 'unknown')}\n{safe_text}")
        serialized = "\n\n".join(safe_parts) if safe_parts else "No relevant information found."
        return serialized, docs

    @tool
    def get_parking_prices() -> str:
        """Return the current parking prices for every vehicle category and unit
        (hour / day / month). Use this whenever the user asks about cost or rates."""
        rows = dynamic_db.get_pricing()
        if not rows:
            return "Pricing information is currently unavailable."
        lines = [
            f"- {r['category']} per {r['unit']}: {r['price']:.2f} {r['currency']}" for r in rows
        ]
        return "Current SmartPark prices:\n" + "\n".join(lines)

    @tool
    def get_working_hours() -> str:
        """Return the garage opening hours. Use this whenever the user asks when the
        garage is open or whether it is open now / at night / on weekends."""
        rows = dynamic_db.get_working_hours()
        if not rows:
            return "Opening-hours information is currently unavailable."
        if all(r["is_24h"] for r in rows):
            return "SmartPark Central is open 24 hours a day, 7 days a week."
        lines = [
            f"- {r['day_of_week']}: {'24 hours' if r['is_24h'] else r['opens'] + '-' + r['closes']}"
            for r in rows
        ]
        return "Opening hours:\n" + "\n".join(lines)

    @tool
    def check_availability(vehicle_type: str = "") -> str:
        """Return how many parking spaces are currently free. Optionally filter by
        vehicle type such as 'standard', 'EV', 'oversized' or 'motorcycle'. Use this
        whenever the user asks whether there is space or how many spots are free."""
        rows = dynamic_db.get_availability(vehicle_type or None)
        if not rows:
            return f"No availability information found for '{vehicle_type}'."
        lines = [
            f"- {r['vehicle_type']} (level {r['level']}): {r['available_spaces']} of "
            f"{r['total_spaces']} free"
            for r in rows
        ]
        return "Current availability:\n" + "\n".join(lines)

    @tool
    def submit_reservation(
        first_name: str, last_name: str, car_number: str, period: str
    ) -> str:
        """Submit a parking reservation once ALL four details have been collected and
        confirmed by the user: first_name, last_name, car_number and period. In this
        stage the reservation is validated and prepared for approval (a human
        administrator approves it in later stages)."""
        try:
            reservation = Reservation(
                first_name=first_name,
                last_name=last_name,
                car_number=car_number,
                period=period,
            )
        except Exception as exc:  # pydantic ValidationError
            return f"The reservation could not be validated: {exc}. Please check the details."
        # A short, deterministic reference derived from the details (no DB write yet).
        ref = f"SP-{abs(hash(reservation.car_number + reservation.period)) % 100000:05d}"
        return (
            f"Reservation prepared (reference {ref}) and queued for approval.\n"
            f"{reservation.summary()}"
        )

    return [
        search_parking_info,
        get_parking_prices,
        get_working_hours,
        check_availability,
        submit_reservation,
    ]
