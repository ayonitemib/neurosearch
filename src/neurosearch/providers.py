from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from neurosearch.config import Settings


def chat_model(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "openai":
        return ChatOpenAI(model=settings.chat_model, api_key=settings.openai_api_key, max_retries=6)
    # Ollama's default context window is small and it silently drops the start of longer prompts.
    # temperature=0 keeps local answers repeatable between eval runs.
    return ChatOllama(model=settings.chat_model, num_ctx=8192, temperature=0)


def embeddings(settings: Settings) -> Embeddings:
    if settings.llm_provider == "openai":
        return OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
    return OllamaEmbeddings(model=settings.embedding_model)


def judge_model(settings: Settings) -> BaseChatModel:
    # The judge reads whole documents, which a local 8B model can't hold, so it is always OpenAI.
    if settings.openai_api_key is None:
        raise ValueError("--auto-judge uses OpenAI: set OPENAI_API_KEY")
    return ChatOpenAI(model=settings.judge_model, api_key=settings.openai_api_key, max_retries=6)
