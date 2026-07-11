"""Shared test fixtures.

The whole suite runs offline: no Azure calls, no VPN, no Milvus server. We point the
dynamic DB at a temporary SQLite file, force the regex guardrail backend (so no spaCy
model is needed), and set dummy Azure values so importing modules never fails.
"""
from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def _test_env(tmp_path_factory):
    db_path = tmp_path_factory.mktemp("data") / "parking_test.db"
    os.environ["DYNAMIC_DB_URL"] = f"sqlite:///{db_path}"
    os.environ["USE_PRESIDIO"] = "false"
    os.environ["AZURE_OPENAI_API_KEY"] = "test-key"
    os.environ["AZURE_OPENAI_ENDPOINT"] = "https://test.openai.azure.com/"
    os.environ["VECTOR_STORE_URI"] = str(tmp_path_factory.mktemp("milvus") / "test.db")

    # Settings are cached, so clear the cache after tweaking the environment.
    from parking_chatbot.config import get_settings

    get_settings.cache_clear()

    # Create and seed the dynamic DB once for the whole session.
    from parking_chatbot.dynamic_db import init_db

    init_db(seed=True, reset=True)
    yield
