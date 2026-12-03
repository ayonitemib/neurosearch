import pytest
from fpdf import FPDF
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import Field, SecretStr

from neurosearch.config import Settings

SETTINGS_ENV = ("LLM_PROVIDER", "CHAT_MODEL", "EMBEDDING_MODEL", "JUDGE_MODEL", "OPENAI_API_KEY", "PINECONE_INDEX")


@pytest.fixture(autouse=True)
def _isolate_settings(monkeypatch):
    """Keep the developer's own environment out of the tests."""
    for var in SETTINGS_ENV:
        monkeypatch.delenv(var, raising=False)


def make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, pinecone_api_key=SecretStr("pc-test"), **overrides)  # type: ignore[call-arg]


class InMemoryChunkIndex:
    """Offline stand-in for PineconeChunkIndex with the same doc_id scoping."""

    def __init__(self) -> None:
        self.store = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))

    def add(self, chunks: list[Document]) -> None:
        ids = [f"{chunk.metadata['doc_id']}-{i}" for i, chunk in enumerate(chunks)]
        self.store.add_documents(chunks, ids=ids)

    def search(self, query: str, doc_id: str, k: int) -> list[Document]:
        return self.store.similarity_search(query, k=k, filter=lambda d: d.metadata["doc_id"] == doc_id)


class RecordingChatModel(FakeListChatModel):
    """Fake chat model that remembers the messages it was sent."""

    received: list = Field(default_factory=list)

    def _call(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(messages)
        return super()._call(messages, stop=stop, run_manager=run_manager, **kwargs)


def make_pdf(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text)
    return bytes(pdf.output())


@pytest.fixture
def index() -> InMemoryChunkIndex:
    return InMemoryChunkIndex()


@pytest.fixture
def llm() -> RecordingChatModel:
    return RecordingChatModel(responses=["The retention period is seven years [p. 2]."])
