import pytest
from conftest import make_settings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr

from neurosearch import providers


def test_ollama_provider_builds_local_models():
    s = make_settings()
    chat = providers.chat_model(s)
    assert isinstance(chat, ChatOllama)
    assert (chat.model, chat.num_ctx, chat.temperature) == ("llama3.1:8b", 8192, 0)
    embeddings = providers.embeddings(s)
    assert isinstance(embeddings, OllamaEmbeddings)
    assert embeddings.model == "nomic-embed-text"


def test_openai_provider_builds_openai_models():
    s = make_settings(llm_provider="openai", openai_api_key=SecretStr("sk-test"))
    chat = providers.chat_model(s)
    assert isinstance(chat, ChatOpenAI)
    assert chat.model_name == "gpt-5.4-mini"
    assert isinstance(providers.embeddings(s), OpenAIEmbeddings)


def test_judge_is_openai_and_needs_a_key():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        providers.judge_model(make_settings())
    judge = providers.judge_model(make_settings(openai_api_key=SecretStr("sk-test")))
    assert isinstance(judge, ChatOpenAI)
    assert judge.model_name == "gpt-5.4-mini"
