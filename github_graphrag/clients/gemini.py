
from functools import lru_cache

from google import genai

from github_graphrag.config import get_settings


@lru_cache
def get_gemini_client() -> genai.Client:

    settings = get_settings()

    client = genai.Client(
        api_key=settings.gemini_api_key.get_secret_value()
    )

    return client
