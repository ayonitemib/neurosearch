from typing import Protocol

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from neurosearch.config import Settings

# Ollama 0.40 fails /api/embed requests of ~1,000 texts (its runner starts refusing connections
# mid-batch); 32 per request is reliable. LangChain's default is 1,000.
EMBED_BATCH = 32


class ChunkIndex(Protocol):
    def add(self, chunks: list[Document]) -> None: ...

    def search(self, query: str, doc_id: str, k: int) -> list[Document]: ...


class PineconeChunkIndex:
    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        pc = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())
        name = settings.pinecone_index
        dimension = len(embeddings.embed_query("dimension probe"))
        if not pc.has_index(name):
            pc.create_index(
                name=name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        elif (existing := pc.describe_index(name).dimension) != dimension:
            raise ValueError(
                f"Pinecone index {name!r} holds {existing}-dimension vectors but {settings.embedding_model} "
                f"produces {dimension}; set PINECONE_INDEX to a new name."
            )
        self._store = PineconeVectorStore(index=pc.Index(name), embedding=embeddings)

    def add(self, chunks: list[Document]) -> None:
        # Deterministic ids: re-adding a document overwrites its vectors instead of duplicating them.
        ids = [f"{chunk.metadata['doc_id']}-{i}" for i, chunk in enumerate(chunks)]
        self._store.add_documents(chunks, ids=ids, embedding_chunk_size=EMBED_BATCH)

    def search(self, query: str, doc_id: str, k: int) -> list[Document]:
        return self._store.similarity_search(query, k=k, filter={"doc_id": {"$eq": doc_id}})
