from functools import lru_cache
from typing import Literal, Self

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# (chat model, embedding model) per provider
DEFAULT_MODELS = {
    "ollama": ("llama3.1:8b", "nomic-embed-text"),
    "openai": ("gpt-5.4-mini", "text-embedding-3-small"),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["ollama", "openai"] = "ollama"
    chat_model: str = ""  # empty = the provider's default
    embedding_model: str = ""
    judge_model: str = "gpt-5.4-mini"  # --auto-judge always uses OpenAI
    openai_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr
    # Empty = neurosearch-<provider>: each provider's embeddings get their own index.
    pinecone_index: str = ""

    @model_validator(mode="after")
    def _fill_provider_defaults(self) -> Self:
        if self.llm_provider == "openai" and self.openai_api_key is None:
            raise ValueError("LLM_PROVIDER=openai needs OPENAI_API_KEY")
        chat, embedding = DEFAULT_MODELS[self.llm_provider]
        self.chat_model = self.chat_model or chat
        self.embedding_model = self.embedding_model or embedding
        self.pinecone_index = self.pinecone_index or f"neurosearch-{self.llm_provider}"
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # keys come from the environment / .env
