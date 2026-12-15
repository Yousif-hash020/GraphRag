
from __future__ import annotations

from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    # Gemini configuration
    gemini_api_key: SecretStr | None = None

    gemini_generation_model: str = "gemini-4-hydrogen"

    gemini_embedding_model: str = "gemini-embedding-2"

    gemini_embedding_dimension: int = Field(
        default=1536,
        gt=0,
        validation_alias=AliasChoices(
            "GEMINI_EMBEDDING_DIMENSION",
            "EMBEDDING_DIMENSION",
            "gemini_embedding_dimension",
            "embedding_dimension",
        ),
    )
    gemini_embedding_max_concurrency: int = Field(default=1, ge=1, le=32)
    gemini_embedding_max_retries: int = Field(default=3, ge=0, le=20)
    gemini_embedding_request_timeout: float = Field(default=60.0, gt=0)
    gemini_embedding_min_request_interval: float = Field(default=0.0, ge=0)
    gemini_embedding_retry_backoff_base_seconds: float = Field(
        default=1.0,
        gt=0,
    )
    gemini_embedding_retry_backoff_max_seconds: float = Field(
        default=60.0,
        gt=0,
    )
    gemini_embedding_quota_pause_exit_nonzero: bool = False
    gemini_embedding_query_task: str = "search result"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_embedding_retry_backoff(self) -> Settings:
        if (
            self.gemini_embedding_retry_backoff_max_seconds
            < self.gemini_embedding_retry_backoff_base_seconds
        ):
            raise ValueError(
                "Maximum embedding retry backoff must not be less than the base."
            )
        return self

    @property
    def embedding_dimension(self) -> int:
        """Retain the original setting name for existing callers."""

        return self.gemini_embedding_dimension


@lru_cache
def get_settings() -> Settings:
    return Settings.model_validate({})
