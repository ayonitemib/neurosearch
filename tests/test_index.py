from types import SimpleNamespace

import pytest
from conftest import make_settings
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

import neurosearch.index as index_module
from neurosearch.index import PineconeChunkIndex


class FakePinecone:
    def __init__(self) -> None:
        self.indexes: dict[str, int] = {}
        self.created: list[tuple[str, int]] = []
        self.stores: list[FakeStore] = []

    def __call__(self, api_key: str) -> "FakePinecone":
        return self

    def has_index(self, name):
        return name in self.indexes

    def create_index(self, name, dimension, metric, spec):
        self.indexes[name] = dimension
        self.created.append((name, dimension))

    def describe_index(self, name):
        return SimpleNamespace(dimension=self.indexes[name])

    def Index(self, name):
        return name


class FakeStore:
    def __init__(self, index, embedding) -> None:
        self.index = index
        self.added: list[tuple[list[Document], dict]] = []

    def add_documents(self, documents, **kwargs):
        self.added.append((documents, kwargs))


@pytest.fixture
def pinecone(monkeypatch) -> FakePinecone:
    fake = FakePinecone()

    def make_store(index, embedding):
        fake.stores.append(FakeStore(index, embedding))
        return fake.stores[-1]

    monkeypatch.setattr(index_module, "Pinecone", fake)
    monkeypatch.setattr(index_module, "PineconeVectorStore", make_store)
    return fake


def test_creates_the_index_sized_to_the_embedding_model(pinecone):
    PineconeChunkIndex(make_settings(), DeterministicFakeEmbedding(size=32))
    assert pinecone.created == [("neurosearch-ollama", 32)]


def test_reuses_an_index_with_the_same_dimension(pinecone):
    pinecone.indexes["neurosearch-ollama"] = 32
    PineconeChunkIndex(make_settings(), DeterministicFakeEmbedding(size=32))
    assert pinecone.created == []


def test_rejects_an_index_built_for_another_embedding_model(pinecone):
    pinecone.indexes["neurosearch-ollama"] = 1536
    with pytest.raises(ValueError, match="1536-dimension vectors but nomic-embed-text produces 32"):
        PineconeChunkIndex(make_settings(), DeterministicFakeEmbedding(size=32))


def test_add_embeds_in_small_batches_with_deterministic_ids(pinecone):
    index = PineconeChunkIndex(make_settings(), DeterministicFakeEmbedding(size=32))
    chunks = [Document(page_content=f"chunk {i}", metadata={"doc_id": "abc", "page": 1}) for i in range(3)]
    index.add(chunks)
    [(documents, kwargs)] = pinecone.stores[0].added
    assert documents == chunks
    assert kwargs == {"ids": ["abc-0", "abc-1", "abc-2"], "embedding_chunk_size": 32}
