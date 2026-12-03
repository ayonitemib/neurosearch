from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field
from pypdf.errors import PdfReadError

from neurosearch import providers
from neurosearch.config import get_settings
from neurosearch.index import ChunkIndex, PineconeChunkIndex
from neurosearch.pdf import chunk_pdf, parse_pdf
from neurosearch.rag import DocumentNotIndexed, answer_with_retrieval, page_of

app = FastAPI(title="NeuroSearch")


@lru_cache
def get_llm() -> BaseChatModel:
    return providers.chat_model(get_settings())


@lru_cache
def get_index() -> ChunkIndex:
    settings = get_settings()
    return PineconeChunkIndex(settings, providers.embeddings(settings))


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)


class Source(BaseModel):
    page: int
    text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/documents", status_code=201)
def upload_document(file: UploadFile, index: Annotated[ChunkIndex, Depends(get_index)]) -> IngestResponse:
    filename = file.filename or "upload.pdf"
    try:
        pdf = parse_pdf(file.file.read(), filename)
    except PdfReadError:
        raise HTTPException(400, f"{filename} is not a readable PDF.")
    chunks = chunk_pdf(pdf)
    if not chunks:
        raise HTTPException(422, f"{filename} has no extractable text (scanned PDFs need OCR, which isn't supported).")
    index.add(chunks)
    return IngestResponse(doc_id=pdf.doc_id, filename=filename, pages=len(pdf.pages), chunks=len(chunks))


@app.post("/documents/{doc_id}/query")
def query_document(
    doc_id: str,
    body: QueryRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    index: Annotated[ChunkIndex, Depends(get_index)],
) -> QueryResponse:
    try:
        answer = answer_with_retrieval(llm, index, body.question, doc_id)
    except DocumentNotIndexed:
        raise HTTPException(404, f"No indexed document with id {doc_id}.")
    return QueryResponse(
        answer=answer.text,
        sources=[Source(page=page_of(c), text=c.page_content) for c in answer.sources],
    )
