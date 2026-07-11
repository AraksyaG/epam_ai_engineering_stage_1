"""Factories for the Azure OpenAI chat model and embedding model.

Keeping the construction in one place means the rest of the code never repeats
the Azure wiring, and tests can monkey-patch these two functions easily.
"""
from __future__ import annotations

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from .config import get_settings


def get_chat_model(temperature: float | None = None) -> AzureChatOpenAI:
    """Return the Azure chat model.

    ``temperature`` is only sent when explicitly provided. Some newer deployments
    (e.g. the gpt-5-mini reasoning model used by the course) only accept their default
    temperature and error if one is forced, so we leave it unset by default. This does
    not affect the retrieval evaluation, which never calls the chat model.
    """
    settings = get_settings()
    # LangChain always sends a temperature (its own default is 0.7), which reasoning
    # models reject, so we pass an explicit, model-appropriate value.
    temp = settings.chat_temperature if temperature is None else temperature
    return AzureChatOpenAI(
        azure_deployment=settings.azure_chat_deployment,
        api_version=settings.openai_api_version,
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        temperature=temp,
    )


def get_embeddings() -> AzureOpenAIEmbeddings:
    """Return the Azure embedding model (text-embedding-3-small)."""
    settings = get_settings()
    return AzureOpenAIEmbeddings(
        azure_deployment=settings.azure_embedding_deployment,
        api_version=settings.openai_api_version,
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
    )
