from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from neurosearch.index import ChunkIndex

TOP_K = 5

# Both modes carry the same instruction to admit ignorance, so the eval isolates the effect of retrieval.
HONESTY = "If you don't know the answer, say so instead of guessing."

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about a document using only the excerpts provided. "
            "Cite the page of each claim as [p. N]. " + HONESTY,
        ),
        ("human", "Excerpts from {filename}:\n\n{context}\n\nQuestion: {question}"),
    ]
)

CLOSED_BOOK_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You answer questions about a document. " + HONESTY),
        ("human", "Document: {filename}\n\nQuestion: {question}"),
    ]
)


class DocumentNotIndexed(LookupError):
    pass


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[Document]


def page_of(chunk: Document) -> int:
    # Pinecone returns numeric metadata as floats.
    return int(chunk.metadata["page"])


def format_context(chunks: list[Document]) -> str:
    return "\n\n".join(f"[p. {page_of(c)}] {c.page_content}" for c in chunks)


def answer_with_retrieval(
    llm: BaseChatModel, index: ChunkIndex, question: str, doc_id: str, k: int = TOP_K
) -> Answer:
    chunks = index.search(question, doc_id=doc_id, k=k)
    if not chunks:
        raise DocumentNotIndexed(doc_id)
    chain = RAG_PROMPT | llm | StrOutputParser()
    text = chain.invoke(
        {"filename": chunks[0].metadata["filename"], "context": format_context(chunks), "question": question}
    )
    return Answer(text=text, sources=chunks)


def answer_closed_book(llm: BaseChatModel, question: str, filename: str) -> Answer:
    chain = CLOSED_BOOK_PROMPT | llm | StrOutputParser()
    return Answer(text=chain.invoke({"filename": filename, "question": question}), sources=[])
