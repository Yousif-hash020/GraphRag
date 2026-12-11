
from functools import lru_cache

from google import genai
from google.genai import types

from github_graphrag.config import get_settings


@lru_cache
def get_gemini_client() -> genai.Client:

    settings = get_settings()
    if settings.gemini_api_key is None:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    client = genai.Client(
        api_key=settings.gemini_api_key.get_secret_value()
    )

    return client


@lru_cache
def get_gemini_embedding_client() -> genai.Client:
    """Return the shared Gemini client configured for embedding requests."""

    settings = get_settings()
    if settings.gemini_api_key is None:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    return genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        http_options=types.HttpOptions(
            timeout=round(settings.gemini_embedding_request_timeout * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
