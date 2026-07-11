"""Central configuration.

All settings are read from environment variables (or a local .env file) using
pydantic-settings, so nothing sensitive is ever hard-coded in the source.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = two levels up from this file (src/parking_chatbot/config.py).
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed application settings loaded from the environment."""

    # Azure OpenAI
    azure_openai_api_key: str = ""
    azure_openai_endpoint: str = ""
    openai_api_version: str = "2024-02-15-preview"
    azure_chat_deployment: str = "gpt-4o-mini"
    azure_embedding_deployment: str = "text-embedding-3-small-1"
    # Reasoning models (e.g. gpt-5-mini) only accept temperature=1. Standard chat
    # models accept 0 for determinism. Default to 1 so the shipped config just works.
    chat_temperature: float = 1.0

    # Vector store (Milvus). A local file path -> embedded Milvus Lite.
    # NOTE: we deliberately do NOT call this MILVUS_URI: pymilvus auto-reads a `.env`
    # file and treats a `MILVUS_URI` key as a server address, which would reject a
    # local Milvus Lite file path at import time. So the env var is VECTOR_STORE_URI.
    vector_store_uri: str = "./milvus_lite.db"
    milvus_collection: str = "parking_static_kb"

    # Dynamic data store (SQLite by default).
    dynamic_db_url: str = "sqlite:///data/dynamic/parking.db"

    # Guardrails
    use_presidio: bool = True

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def is_azure_configured(self) -> bool:
        """True only when both the key and endpoint are present."""
        return bool(self.azure_openai_api_key and self.azure_openai_endpoint)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read the environment only once)."""
    return Settings()
