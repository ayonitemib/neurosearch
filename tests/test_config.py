import pytest
from conftest import make_settings
from pydantic import SecretStr, ValidationError


def test_ollama_is_the_default():
    s = make_settings()
    assert (s.llm_provider, s.chat_model, s.embedding_model) == ("ollama", "llama3.1:8b", "nomic-embed-text")
    assert s.pinecone_index == "neurosearch-ollama"
    assert s.openai_api_key is None


def test_openai_defaults():
    s = make_settings(llm_provider="openai", openai_api_key=SecretStr("sk-test"))
    assert (s.chat_model, s.embedding_model) == ("gpt-5.4-mini", "text-embedding-3-small")
    assert s.pinecone_index == "neurosearch-openai"


def test_openai_provider_requires_a_key():
    with pytest.raises(ValidationError, match="OPENAI_API_KEY"):
        make_settings(llm_provider="openai")


def test_explicit_values_override_provider_defaults():
    s = make_settings(chat_model="qwen2.5:7b", embedding_model="mxbai-embed-large", pinecone_index="mine")
    assert (s.chat_model, s.embedding_model, s.pinecone_index) == ("qwen2.5:7b", "mxbai-embed-large", "mine")
