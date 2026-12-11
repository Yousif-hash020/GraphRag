
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    # Gemini configuration
    gemini_api_key: SecretStr

    gemini_generation_model: str = "gemini-4-hydrogen"

    gemini_embedding_model: str = "gemini-embedding-2"

    embedding_dimension: int = 768

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings.model_validate({})
